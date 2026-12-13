# The test pulsar, generated rather than shipped.
#
# The data tests need one PRESTO `.fft` with a known pulsar in it.  They used to
# read it from a sibling checkout of the Python `coherent_search` repository,
# which does not ship it either, so on a fresh clone the core tests were skipped
# or failed.  This makes the same observation from scratch in well under a second:
# 10^6 samples of 1 ms (T = 1000 s) of unit-variance white noise with a
# 10.0123456789123 Hz pulsar whose pulse is a Gaussian of 2% FWHM duty cycle.
#
# Two files are written to a temporary directory:
#   EXAMPLE_FFT      harmonics_hi.fft      the raw FFT: powers of ~N, NOT normalised
#   EXAMPLE_FFT_RED  harmonics_hi_red.fft  the same FFT with mean noise power 1
# The second is what PRESTO's `rednoise` would give up to its block-to-block
# scatter: the noise is white, so dividing by sqrt(N) normalises it exactly.
#
# Every test file that needs the data includes this one; the guard makes it run once.

using FFTW: rfft
using Random: MersenneTwister, randn

if !@isdefined(EXAMPLE_FFT)

const EXAMPLE_F0 = 10.0123456789123      # Hz
const EXAMPLE_SNR = 30.0                 # matched-filter S/N of the injected pulse train

function write_example_fft(dir::AbstractString; N::Int=1_000_000, dt::Float64=1.0e-3,
                           f0::Float64=EXAMPLE_F0, fwhm::Float64=0.02,
                           snr::Float64=EXAMPLE_SNR, seed::Integer=20261213)
    s = fwhm / (2sqrt(2log(2)))
    sig = [(d = mod((i + 0.5) * dt * f0, 1.0) - 0.5; exp(-0.5 * (d / s)^2)) for i in 0:N-1]
    sig .-= sum(sig) / N                             # every search removes the mean
    sig .*= snr / sqrt(sum(abs2, sig))
    F = rfft(sig .+ randn(MersenneTwister(seed), N))
    amps = ComplexF32.(F[1:N÷2])
    amps[1] = ComplexF32(real(F[1]), real(F[end]))   # PRESTO packs DC and Nyquist
    inf(name) = """
     Data file name without suffix          =  $name
     Telescope used                         =  None (Artificial Data Set)
     Number of bins in the time series      =  $N
     Width of each time series bin (sec)    =  $dt
     Any breaks in the data? (1 yes, 0 no)  =  0
    """
    for (name, scale) in (("harmonics_hi", 1.0f0), ("harmonics_hi_red", Float32(1 / sqrt(N))))
        write(joinpath(dir, name * ".fft"), amps .* scale)
        write(joinpath(dir, name * ".inf"), inf(name))
    end
    return joinpath(dir, "harmonics_hi.fft"), joinpath(dir, "harmonics_hi_red.fft")
end

const EXAMPLE_FFT, EXAMPLE_FFT_RED = write_example_fft(mktempdir())

end
