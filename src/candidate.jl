# Per-candidate pulse-profile reconstruction.
#
# This is the "brute-force, high-accuracy" path called for in
# `docs/Summary_and_Future_Work.md`: for the handful of surviving candidates we do
# not need the throughput-tuned approximations of the search hot loop.  Each
# harmonic is interpolated once at the candidate's exact Fourier frequency with
# a wide `fourier_interp` kernel, and a single inverse real FFT folds the
# harmonic stack into the pulse profile.  No plotting dependency lives here so
# the reconstruction is unit-tested alongside the rest of the search.

using FFTW: irfft

"""
    candidate_profile(ft, r, nharm; m=64, dips=false) -> Vector{Float64}

Reconstruct the coherent-fold pulse profile of a candidate whose fundamental
Fourier frequency is `r` (bins), summing as many of the first `nharm` harmonics
as physically fit below the Nyquist frequency.

For each harmonic `h`, the complex amplitude at `r*h` is obtained by a single
high-accuracy [`fourier_interp`](@ref) with an `m`-bin kernel (default `m=64`,
far wider than the search hot loop uses — cheap here since it runs on only a few
candidates).  Harmonics are summed contiguously from `h=1` upward and the sum
**stops** at the first harmonic whose interpolation window would cross the
Nyquist frequency or run off the end of the available amplitudes: the remainder
is *not* zero-padded.  The `H` amplitudes actually available (plus a zero DC
term) are inverse-real-FFT'd into a profile of `2*H` bins.

`nharm` is the number of harmonics *requested* (the search's `--nharms`),
independent of the harmonic-decimation factor `k` that found the candidate — so
every profile is folded at the full requested harmonic depth, much more closely
matching a true time-domain fold of the time series at `r`.  When the requested
depth exceeds Nyquist (fast candidates), only the available `H < nharm`
harmonics are used.  The returned profile is **not** rotated (see
[`rotate_to_peak`](@ref)).  `dips=true` returns it negated, i.e. the fold the
`--dips` search scored, in which a dip is a peak.
"""
function candidate_profile(ft::FFTFile, r::Real, nharm::Integer; m::Integer=64,
                           dips::Bool=false)
    amps = candidate_harmonics(ft, r, nharm; m=m, dips=dips)
    H = length(amps)
    H >= 1 || return zeros(Float64, 2)                   # nothing usable (degenerate)
    stack = zeros(ComplexF64, H + 1)                     # index 1 is DC, left at 0
    @views stack[2:end] .= amps
    return irfft(stack, 2H)
end

"""
    candidate_harmonics(ft, r, nharm; m=64, dips=false) -> Vector{ComplexF64}

The exactly interpolated complex amplitudes of harmonics `1, 2, …` of the
Fourier frequency `r` (bins), each from an `m`-bin [`fourier_interp`](@ref),
stopping (not zero-padding) at the first harmonic whose kernel would cross
Nyquist or run past the available amplitudes, or at `nharm`.  Element `h` is
harmonic `h`.  The stack [`candidate_profile`](@ref) inverse-transforms, and the
one [`remove_periodic`](@ref) inspects.  `dips=true` negates every amplitude,
as the `--dips` search does (see [`build_direct_plans`](@ref)).
"""
function candidate_harmonics(ft::FFTFile, r::Real, nharm::Integer; m::Integer=64,
                             dips::Bool=false)
    nharm >= 1 || throw(ArgumentError("nharm must be >= 1"))
    iseven(m) || throw(ArgumentError("m must be even"))

    m2 = m ÷ 2
    Nhalf = ft.N ÷ 2
    namps = length(ft.amps)

    amps = ComplexF64[]
    for h in 1:nharm
        rh = r * h
        # The kernel reads bins floor(rh)-m2+1 .. floor(rh)+m2 (1-based).  Stop
        # (rather than zero-pad) at the first harmonic that would cross Nyquist
        # or run past the available amplitudes; harmonics only get worse with h.
        rint = floor(Int, rh + 1e-15) + 1               # 0-based bin index (as in Python)
        (rint - m2 >= 0 && rint + m2 <= namps && rh < Nhalf) || break
        a = fourier_interp(rh, ft.amps, m)
        push!(amps, dips ? -a : a)
    end
    return amps
end

# The comb filter's defaults (PRESTO's `CS_PERIODIC_*`, include/coherentsearch.h).
const PERIODIC_NLOW = 4
const PERIODIC_MINHARM = 7
const PERIODIC_RATIO = 8.0
const PERIODIC_MINDIV = 5
const PERIODIC_KEEPFRAC = 0.7
const PERIODIC_WIDTHS = (1, 2, 3, 4, 6)

"""
    comb_snr(amps, d) -> Float64

Best boxcar S/N (widths `PERIODIC_WIDTHS`, any phase) of the fold of the
harmonics `amps` with every multiple of `d` left out (`d = 0`: none), each width
normalised by the exact noise sd of the harmonics kept.  The fold is the
search's own: `nb = 2H` bins, harmonic `H` its Nyquist term (real part only),
so `σ_w² = Σ_{h<H} 2|G_h(w)|² + ½|G_H(w)|²` with `G_h(w) = Σ_{t<w} e^{2πi h t/nb}`.
The bin count matters: a narrow-peaked comb's best boxcar depends on how its
peaks fall on the phase grid, so a fold on any other grid scores a different
S/N from the one the search reported.  The scale is arbitrary but common to
every `d`, which is all [`remove_periodic`](@ref) uses.
"""
function comb_snr(amps::AbstractVector{<:Complex}, d::Integer)
    H = length(amps)
    nb = 2H
    keep(h) = d == 0 || h % d != 0
    prof = zeros(Float64, nb)
    for h in 1:H
        keep(h) || continue
        a, g = amps[h], h < H ? 2.0 : 1.0
        for j in 0:nb-1
            s, c = sincospi(2h * j / nb)
            prof[j+1] += g * (real(a) * c - imag(a) * s)
        end
    end
    best = -Inf
    for w in PERIODIC_WIDTHS
        w < nb || break
        var = 0.0
        for h in 1:H
            keep(h) || continue
            var += (h < H ? 2.0 : 0.5) * (sinpi(h * w / nb) / sinpi(h / nb))^2
        end
        var > 0 || continue
        sw = sum(prof[t] for t in 1:w)
        top = sw
        for j in 1:nb-1                         # slide the window around the circle
            sw += prof[mod1(j + w, nb)] - prof[j]
            sw > top && (top = sw)
        end
        best = max(best, top / sqrt(var))
    end
    return best
end

"""
    remove_periodic(ft, cands; nlow=4, minharm=7, ratio=8.0, mindiv=5,
                    keepfrac=0.7, dips=false) -> Vector{Candidate}

Drop candidates whose refolded profile is a comb of many identical peaks.

A candidate is *flagged* when the strongest of its harmonics (from
[`candidate_harmonics`](@ref) at its own `r` and `nharm`) is number `t ≥ minharm`
and has more than `ratio` times the power of the strongest of harmonics `1:nlow`
— so of each of them, which means one low harmonic zapped by RFI excision cannot
trigger it.  A `d`-peak comb is exactly that: all its power sits at multiples of
`d`.  So a flagged candidate is *dropped* only if, for some divisor
`d ≥ mindiv` of `t`, refolding without the multiples of `d` ([`comb_snr`](@ref))
leaves less than `keepfrac` of the S/N.  A comb falls to noise; a pulse-like
profile keeps about `√(1 − 1/d)` of its S/N, since only one harmonic in `d` goes.
That second test exists because a faint narrow pulse spreads its power thinly
over many harmonics and chance trips the first one: simulated, it cut real
pulse shapes lost from up to 3.4% to at most 0.3%, while removing 7–40-peak
combs exactly as often.

Combs are almost always a strong signal — a bright pulsar's fundamental or one of
its harmonics, or RFI — landing on a high harmonic of a slow trial, and they
light up many slow trials at once, which harmonic collapse does not catch
because the trials are not harmonically related to each other in the `numharm`
sense.  Candidates with `nharm < minharm` cannot qualify and are kept.  Keeps
the input order.  `dips=true` refolds the negated amplitudes, so a `--dips`
candidate is judged on the boxcar its search scored.

The C port's `cs_remove_periodic()` (PRESTO, `src/cs_search.c`), same rule and
same defaults.
"""
function remove_periodic(ft::FFTFile, cands::AbstractVector{Candidate};
                         nlow::Integer=PERIODIC_NLOW, minharm::Integer=PERIODIC_MINHARM,
                         ratio::Real=PERIODIC_RATIO, mindiv::Integer=PERIODIC_MINDIV,
                         keepfrac::Real=PERIODIC_KEEPFRAC, dips::Bool=false)
    keep = trues(length(cands))
    for (i, c) in enumerate(cands)
        (c.nharm >= minharm && c.r > 0) || continue
        amps = candidate_harmonics(ft, c.r, c.nharm; dips=dips)
        lowmax, topmax, toph = 0.0, 0.0, 0
        for (h, a) in enumerate(amps)
            pw = abs2(a)
            h <= nlow && pw > lowmax && (lowmax = pw)
            pw > topmax && ((topmax, toph) = (pw, h))
        end
        (toph >= minharm && topmax > ratio * lowmax) || continue
        full = comb_snr(amps, 0)
        comb = full <= 0                         # nothing positive to keep: as before
        for d in mindiv:toph
            comb && break
            toph % d == 0 || continue
            comb = comb_snr(amps, d) < keepfrac * full
        end
        keep[i] = !comb
    end
    return cands[keep]
end

"""
    read_cohout(path, T) -> Vector{Candidate}

Read a candidate file written by [`main`](@ref) (or by PRESTO's
`coherentsearch`, whose `.cohout` files are the same) back into `Candidate`s,
recovering the fundamental Fourier frequency as `r = freq * T`.  Comment (`#`)
and blank lines are skipped.  Columns are whitespace-delimited: rank, S/N,
frequency (Hz), period (ms), harmonic count, then optionally the duty cycle in
percent (`-` if unmeasured) and a known-pulsar label, which is ignored.
"""
function read_cohout(path::AbstractString, T::Real)
    cands = Candidate[]
    for line in eachline(path)
        s = strip(line)
        (isempty(s) || startswith(s, "#")) && continue
        cols = split(s)
        length(cols) >= 5 || continue
        metric = parse(Float64, cols[2])
        freq = parse(Float64, cols[3])
        nharm = parse(Int, cols[5])
        ducy = NaN
        if length(cols) >= 6
            d = tryparse(Float64, cols[6])
            d === nothing || (ducy = d / 100)
        end
        push!(cands, Candidate(freq, metric, freq * T, nharm, ducy))
    end
    return cands
end

"""
    measure_ducy(ft, cands, params; m=64) -> Vector{Candidate}

Fill in each candidate's `ducy` — the duty cycle of the best-matching boxcar,
`width / profile bins`, as riptide's `rseek` reports it — and return the updated
candidates.  Input candidates are not modified (`Candidate` is immutable).

Each candidate is refolded at its own `r` with its own `nharm` harmonics, which
reproduces the geometry of the profile the search actually scored: a candidate
found at decimation `k` carries `r = k·r_fund` and `nharm = ⌊nharms/k⌋`, and the
decimated fold is exactly the `⌊nharms/k⌋`-harmonic fold of `k·r_fund`.  So the
`2·nharm`-bin profile here is the same fold, differing only in using the wide
`m`-bin exact kernel instead of the search's grid-snapped interpolation — i.e. a
more accurate estimate of the same thing.  Cheap: this runs on the reported
candidates only, never in the hot loop.

The width bank (`boxcar_fsp`, `boxcar_maxfrac` from `params`) matches the
search's.  Candidates whose profile cannot be reconstructed keep `ducy = NaN`.
"""
function measure_ducy(ft::FFTFile, cands::AbstractVector{Candidate},
                      params::SearchParams; m::Integer=64)
    out = Vector{Candidate}(undef, length(cands))
    for (i, c) in enumerate(cands)
        ducy = NaN
        if c.nharm >= 1 && c.r > 0
            prof = candidate_profile(ft, c.r, c.nharm; m=m, dips=params.dips)
            # `candidate_profile` truncates at Nyquist, so the profile can be
            # shorter than 2*nharm; the duty cycle is relative to what it returns.
            if length(prof) >= 2
                _, ducy = boxcar_best_width(prof; fsp=params.boxcar_fsp,
                                            maxfrac=params.boxcar_maxfrac)
            end
        end
        out[i] = Candidate(c.freq, c.metric, c.r, c.nharm, ducy)
    end
    return out
end

"""
    rotate_to_peak(prof) -> Vector{Float64}

Circularly shift a pulse profile so its maximum bin lands at the center
(phase 0.5).  Pulse phase is arbitrary, so this just makes a page of profiles
easy to compare by eye.
"""
function rotate_to_peak(prof::AbstractVector{<:Real})
    n = length(prof)
    n == 0 && return Float64.(prof)
    shift = (n ÷ 2 + 1) - argmax(prof)      # bring argmax to the center bin
    return Float64.(circshift(prof, shift))
end
