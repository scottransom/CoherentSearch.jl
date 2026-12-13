using Test
using CoherentSearch

include("fixtures.jl")          # EXAMPLE_FFT, the generated test pulsar

@testset "FFTFile / SimpleInf" begin
    ft = FFTFile(EXAMPLE_FFT)
    @test ft.N == 1_000_000
    @test ft.inf.dt ≈ 0.001
    @test ft.T ≈ 1000.0
    @test ft.df ≈ 1.0 / 1000.0
    @test length(ft.amps) == ft.N ÷ 2          # 500_000 complex bins
    @test eltype(ft.amps) == ComplexF32
    @test ft.dereddened == false
    # freqs covers DC .. just below Nyquist
    f = freqs(ft)
    @test length(f) == ft.N ÷ 2
    @test first(f) == 0.0
end
