# Fourier interpolation (Eqn. 30 of Ransom, Eikenberry & Middleditch 2002)
# against the EXACT answer: the DTFT of the data, from a zero-padded FFT.
#
# Referee plan item S2.  The pins in test/ compare the tabulated kernel against
# the exact Eqn.-30 sum (method against method); nothing compares against the
# DTFT.  This script does, and separates the four error sources:
#
#   1. truncation to m terms
#   2. sinc in place of the exact periodic (Dirichlet) kernel
#   3. near DC: bins k < 0, which for a real series are conj(X[-k])
#   4. near Nyquist: the wrap at N/2, and PRESTO's packing of DC.re and
#      Nyquist.re into amps[1]
#
# Interpolators, all over the SAME m-bin window k = floor(r) + (-m/2+1 : m/2):
#   ship  — the shipped kernel (`fourier_interpolate` semantics): PRESTO-packed
#           amps, returns 0 where the window leaves the stored amplitudes
#   sincR — truncated sinc, bins outside 0..N/2 by conjugate reflection
#   dirR  — truncated Dirichlet (exact periodic kernel), reflected bins
#   full  — the full Dirichlet sum over all N bins (== DTFT; a sanity check)
#
#   ship  vs sincR  = edge handling (sources 3, 4)
#   sincR vs dirR   = sinc vs Dirichlet (source 2)
#   dirR  vs exact  = truncation alone (source 1)
#
# Usage:  julia --project=bench bench/interp_vs_dtft.jl [outdir]   (~1 min, -t 1)
#
# RESULTS (foops, 2026-12-02; zero-pad M = 8, checked against a direct DTFT
# and the full Dirichlet sum to 1e-14):
#  - Away from the edges the error is truncation alone, at every N (2^12–2^24)
#    and m (8–64): noise error power = 0.203/m of the bin power; a sinusoid at
#    a half-bin offset keeps 0.950 of its power at m = 16 (0.975 at a quarter).
#  - Sinc vs Dirichlet is negligible: ~1.3 m/N^2 in power at a half-bin offset
#    (2.5e-3 at N = 64, m = 8; 2e-5 at N = 1024, m = 16; invisible by 2^14).
#  - Near DC/Nyquist, conjugate reflection keeps the error at the truncation
#    level all the way to r = 0 and r = N/2.  The shipped kernel instead DROPS
#    harmonic h wherever h*r < m/2 - 1 (7 at m = 16) or within ~m/2 of Nyquist.
#    Gaussian pulses at r0 = 2.3 / 4.3–6.3 turns lose 10 / 3% of harmonic power
#    at 1% duty, 45 / 16% at 5%, 99 / 65% at 20%; from r0 >= 8 the shipped
#    kernel is indistinguishable from the reflected one.
#  - PRESTO's packing (Nyquist.re in imag(amps[1])) enters only for
#    h*r in [m/2-1, m/2), adding ~1e-3 of noise power there.  Negligible.

using CoherentSearch
using CoherentSearch: fourier_interp
using FFTW
using Random
using Printf
using Statistics

# ---------------------------------------------------------------- the truth
"""Exact DTFT X(j/M) for j = 0 .. M*N/2, by zero-padding x to M*N."""
function dtft_grid(x::Vector{Float64}, M::Int)
    N = length(x)
    xp = zeros(Float64, M * N)
    xp[1:N] .= x
    return rfft(xp)                       # index j+1 ↔ r = j/M
end

# Direct DTFT at r = j/M with the phase reduced exactly in integers; used only
# to check that the zero-padded FFT is itself accurate.
function dtft_direct(x::Vector{Float64}, j::Int, M::Int)
    N = length(x); MN = M * N
    s = zero(ComplexF64)
    for n in 0:N-1
        s += x[n+1] * cispi(-2 * mod(j * n, MN) / MN)
    end
    return s
end

# ------------------------------------------------------------ bin accessors
"""Bin k (any integer) of the full N-point DFT of a real series, from rfft X."""
@inline function getbin(X::AbstractVector{ComplexF64}, k::Int, N::Int)
    kk = mod(k, N)
    return kk <= N ÷ 2 ? X[kk+1] : conj(X[N-kk+1])
end

"""PRESTO-packed amplitudes: N/2 bins, amps[1] = X0.re + i*X_{N/2}.re."""
function presto_amps(X::AbstractVector{ComplexF64}, N::Int)
    a = X[1:N÷2]
    a[1] = complex(real(X[1]), real(X[N÷2+1]))
    return a
end

# ------------------------------------------------------------ interpolators
# Conjugated weights, so  Xhat(r) = Σ_k w(r-k) X_k.
@inline wsinc(x) = sinc(x) * cispi(-x)
@inline function wdir(x, N)
    abs(x) < 1e-12 && return one(ComplexF64)
    return cispi(-x * (N - 1) / N) * sinpi(x) / (N * sinpi(x / N))
end

# The shipped per-point kernel, with the shipped availability rule.
function interp_ship(amps, r, m, N)
    m2 = m ÷ 2
    r_int = floor(Int, r + 1e-15) + 1
    (r_int - m2 >= 0 && r_int + m2 <= length(amps) && r < N / 2) || return 0.0im
    return fourier_interp(r, amps, m)
end

function interp_window(X, r, m, N, kernel::Symbol)
    m2 = m ÷ 2
    rf = floor(Int, r + 1e-15)
    s = zero(ComplexF64)
    for j in (-m2+1):m2
        k = rf + j
        w = kernel === :sinc ? wsinc(r - k) : wdir(r - k, N)
        s += w * getbin(X, k, N)
    end
    return s
end

function interp_full(X, r, N)
    s = zero(ComplexF64)
    for k in 0:N-1
        s += wdir(r - k, N) * getbin(X, k, N)
    end
    return s
end

# ----------------------------------------------------------------- signals
noise(N, rng) = randn(rng, N)
sinusoid(N, r0, φ) = [cos(2π * r0 * n / N + φ) for n in 0:N-1]
# Gaussian pulse train, FWHM duty δ, fundamental r0 turns over the series.
function gpulse(N, r0, δ, φ)
    σ = δ / (2 * sqrt(2 * log(2)))
    return [begin
                ph = mod(r0 * n / N + φ, 1.0) - 0.5
                exp(-ph^2 / (2σ^2))
            end for n in 0:N-1]
end

# ----------------------------------------------------------- measurements
const METHODS = (:ship, :sincR, :dirR)

function evalall(X, amps, r, m, N)
    return (ship = interp_ship(amps, r, m, N),
            sincR = interp_window(X, r, m, N, :sinc),
            dirR = interp_window(X, r, m, N, :dir))
end

"""
Noise: mean |Xhat - X|^2 / mean |X|^2 over the grid points r = j/M inside
each r-bin, averaged over `nreal` realisations.  Returns rows
(region, rlo, rhi, method, err).
"""
function noise_vs_r(N, m, M, edges, nreal, rng)
    acc = Dict{Tuple{Int,Symbol},Vector{Float64}}()
    for _ in 1:nreal
        x = noise(N, rng)
        X = rfft(x); amps = presto_amps(X, N)
        Xe = dtft_grid(x, M)
        p0 = mean(abs2, @view X[2:end-1])           # mean bin power, ≈ N
        for (ib, (a, b)) in enumerate(edges)
            ja = ceil(Int, a * M); jb = floor(Int, b * M) - 1
            jb < ja && continue
            e = Dict(mm => 0.0 for mm in METHODS); n = 0
            for j in ja:jb
                r = j / M
                v = evalall(X, amps, r, m, N); t = Xe[j+1]
                for mm in METHODS
                    e[mm] += abs2(v[mm] - t)
                end
                n += 1
            end
            for mm in METHODS
                push!(get!(acc, (ib, mm), Float64[]), e[mm] / n / p0)
            end
        end
    end
    return [(edges[ib], mm, mean(v)) for ((ib, mm), v) in sort(collect(acc); by = first)]
end

"""
Sinusoid at r0 (on the j/M grid): recovered power |Xhat|^2/|X|^2 and complex
error |Xhat-X|^2/|X|^2 at r0, averaged over phases.
"""
function sinusoid_at(N, r0, m, M, nphase)
    pw = Dict(mm => 0.0 for mm in METHODS); er = Dict(mm => 0.0 for mm in METHODS)
    for φ in range(0, 2π; length = nphase + 1)[1:end-1]
        x = sinusoid(N, r0, φ)
        X = rfft(x); amps = presto_amps(X, N)
        j = round(Int, r0 * M)
        t = dtft_direct(x, j, M)
        v = evalall(X, amps, r0, m, N)
        for mm in METHODS
            pw[mm] += abs2(v[mm]) / abs2(t) / nphase
            er[mm] += abs2(v[mm] - t) / abs2(t) / nphase
        end
    end
    return pw, er
end

"""
Gaussian pulse: harmonic-stack error Σ_h |Xhat_h - X_h|^2 / Σ_h |X_h|^2 over
h = 1..H with h*r0 < N/2 (by Parseval, the fractional error of the folded
profile), averaged over phases.
"""
function gpulse_at(N, r0, δ, m, H, nphase; loss = false)
    er = Dict(mm => 0.0 for mm in METHODS)
    ls = Dict(mm => 0.0 for mm in METHODS)
    for φ in range(0, 1; length = nphase + 1)[1:end-1]
        x = gpulse(N, r0, δ, φ)
        x .-= sum(x) / N                         # the search holds DC at zero
        X = rfft(x); amps = presto_amps(X, N)
        num = Dict(mm => 0.0 for mm in METHODS); den = 0.0
        cr = Dict(mm => 0.0 for mm in METHODS)
        for h in 1:H
            r = h * r0
            r < N / 2 - 1 || break
            t = dtft_exact_point(x, r)
            v = evalall(X, amps, r, m, N)
            den += abs2(t)
            for mm in METHODS
                num[mm] += abs2(v[mm] - t)
                cr[mm] += real(conj(t) * v[mm])
            end
        end
        for mm in METHODS
            er[mm] += num[mm] / den / nphase
            ls[mm] += (1 - cr[mm] / den) / nphase
        end
    end
    return loss ? (er, ls) : er
end

# Exact DTFT at an arbitrary rational-ish r: use the direct sum with the phase
# reduced in Float64 via a two-part split (adequate to ~1e-13 at these N).
function dtft_exact_point(x, r)
    N = length(x)
    ri = floor(Int, r); rfrac = r - ri
    s = zero(ComplexF64)
    for n in 0:N-1
        ph = 2 * (mod(ri * n, N) / N) + 2 * rfrac * n / N
        s += x[n+1] * cispi(-ph)
    end
    return s
end

# ===================================================================== main
function main(outdir)
    mkpath(outdir)
    rng = MersenneTwister(20261202)
    out = open(joinpath(outdir, "interp_vs_dtft.txt"), "w")
    say(s) = (println(s); println(out, s); flush(out))

    # --- 0. the truth is the truth -------------------------------------
    let N = 4096, M = 8
        x = noise(N, rng); X = rfft(x); Xe = dtft_grid(x, M)
        js = rand(rng, 0:(M*N÷2), 50)
        d1 = maximum(abs(Xe[j+1] - dtft_direct(x, j, M)) for j in js) / sqrt(N)
        d2 = maximum(abs(Xe[j+1] - interp_full(X, j / M, N)) for j in js) / sqrt(N)
        rs = [j / M for j in js]
        d3 = maximum(abs(Xe[round(Int, r * M)+1] - dtft_exact_point(x, r)) for r in rs) / sqrt(N)
        say(@sprintf("# sanity, N=%d: zero-pad vs direct DTFT %.2e, vs full Dirichlet sum %.2e, vs dtft_exact_point %.2e (rel. to rms |X|)",
                     N, d1, d2, d3))
    end

    # --- 1. noise, error vs r, at the low end, the middle, the top --------
    M = 8
    for N in (1 << 12, 1 << 16, 1 << 20)
        for m in (8, 16, 32, 64)
            N ÷ 2 > 4m || continue
            lo = [(Float64(a), Float64(a + 1)) for a in 0:23]
            lo = vcat(lo, [(24.0, 32.0), (32.0, 64.0), (64.0, 128.0), (128.0, 200.0)])
            mid = [(N / 4, N / 4 + 200)]
            H = N ÷ 2
            hi = [(Float64(H - b), Float64(H - b + 1)) for b in 24:-1:1]
            edges = vcat(lo, mid, hi)
            nreal = N <= 1 << 16 ? 40 : 6
            rows = noise_vs_r(N, m, M, edges, nreal, rng)
            for ((a, b), mm, e) in rows
                say(@sprintf("noise N=%-8d m=%-3d r=[%9.1f,%9.1f) %-6s err=%.4e", N, m, a, b, mm, e))
            end
        end
    end

    # --- 2. sinusoids at fractional r, low r and vs N ---------------------
    for N in (64, 256, 1024, 1 << 14, 1 << 18), m in (8, 16, 32)
        N ÷ 2 > 2m || continue
        for r0 in (0.5, 1.5, 2.5, 3.5, 5.5, 7.5, 8.5, 12.5, 16.5, 24.5, 50.5, N / 4 + 0.5,
                   N / 2 - 8.5, N / 2 - 4.5, N / 2 - 1.5,
                   1.25, 7.25, 50.25, N / 4 + 0.25)
            0 < r0 < N / 2 || continue
            pw, er = sinusoid_at(N, r0, m, M, 16)
            say(@sprintf("sine  N=%-8d m=%-3d r0=%10.2f  P[ship,sincR,dirR]= %.9f %.9f %.9f  err= %.3e %.3e %.3e",
                         N, m, r0, pw[:ship], pw[:sincR], pw[:dirR], er[:ship], er[:sincR], er[:dirR]))
        end
    end

    # --- 3. Gaussian pulses: few turns, narrow duty -----------------------
    for N in (1 << 12, 1 << 16), δ in (0.01, 0.05, 0.2), m in (16,)
        for r0 in (2.3, 4.3, 6.3, 8.3, 12.3, 20.3, 50.3, 200.3)
            er = gpulse_at(N, r0, δ, m, 60, 8)
            say(@sprintf("gpuls N=%-8d m=%-3d duty=%.2f r0=%7.1f  err[ship,sincR,dirR]= %.3e %.3e %.3e",
                         N, m, δ, r0, er[:ship], er[:sincR], er[:dirR]))
        end
    end

    # --- 4. the same pulses on a fine grid of turns: the loss in S/N^2 ------
    # 1 - Re(sum conj(X) Xhat)/sum |X|^2.  For truncation Xhat = S_m X, so this
    # is 1 - S_m, the loss in squared S/N (the noise is scaled by S_m too); for
    # a dropped harmonic it is that harmonic's share of the power.  Unlike the
    # complex error of section 3 it does not count the leakage of the pulse's
    # own negative-frequency image, which adds error but, averaged over pulse
    # phase, not loss.
    for δ in (0.01, 0.05, 0.2)
        for r0 in 2.0:0.1:31.9
            r0 = r0 + 0.05                                # off the integer grid
            er, ls = gpulse_at(4096, r0, δ, 16, 60, 16; loss = true)
            say(@sprintf("gloss N=%-8d m=%-3d duty=%.2f r0=%7.2f  loss[ship,sincR,dirR]= %.4e %.4e %.4e",
                         4096, 16, δ, r0, ls[:ship], ls[:sincR], ls[:dirR]))
        end
    end
    close(out)
end

main(length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "interp_vs_dtft_out"))
