using ProbabilityTransports
# not exported (clashes with TransformVariables.dimension); import explicitly
using ProbabilityTransports: dimension
using Distributions
using Random
using LinearAlgebra
import TransformVariables as TV
using Test
using Aqua

const PT = ProbabilityTransports

@testset "Aqua quality checks" begin
    Aqua.test_all(
        ProbabilityTransports;
        # `logpdf`/`insupport` are overloaded for our `<:Distribution` subtypes and are
        # ambiguous with Distributions' broad array fallbacks (e.g. the `AbstractMatrix`
        # multivariate `insupport`, the 0-dim and deprecated `logpdf` generics) only for
        # rank/eltype combinations we do not support — those calls are unreachable in
        # practice. Exclude just those two functions; every other ambiguity check stays on.
        ambiguities = (exclude = [Distributions.logpdf, Distributions.insupport],),
        # Test-only `[extras]` (Aqua, Test, Reactant_jll) need no `[compat]`; the weakdeps
        # (Reactant, TransformVariables) are still checked.
        deps_compat = (check_extras = false,),
    )
end

# ---- independent exactness oracle ------------------------------------------
# The package no longer computes a Jacobian for Std-space transports (logpdf_pfwd ==
# logpdf(reference) holds by construction), so `logpdf_pfwd ≈ logpdf(reference)` would be
# tautological. We instead reconstruct the pulled-back density with an INDEPENDENT
# finite-difference Jacobian of the transport map: a wrong map fails
#     logpdf(start, x) + logabsdet(∂x/∂y) ≈ logpdf_pfwd(dto, y).
# This works for any bijective (square) map and for the dimension-reducing
# stick-breaking / simplex maps (K → K-1), which drop the redundant last coordinate.
_flatten(x::Number) = [float(x)]
_flatten(x::AbstractArray) = vec(collect(float.(x)))
_flatten(x::Union{Tuple, NamedTuple}) =
    isempty(x) ? Float64[] : reduce(vcat, map(_flatten, values(x)))

function fd_logjac(dto, y)
    f = yy -> _flatten(latent_pfwd(dto, yy))
    n = length(y)
    g = length(f(y)) == n ? f : (yy -> f(yy)[1:n])   # dim-reducing: drop redundant coord
    h = 1.0e-6
    J = Matrix{Float64}(undef, n, n)
    for j in 1:n
        yp = collect(float.(y)); yp[j] += h
        ym = collect(float.(y)); ym[j] -= h
        J[:, j] .= (g(yp) .- g(ym)) ./ (2h)
    end
    return first(logabsdet(J))
end
fd_logjac(dto, y::Number) = fd_logjac(dto, [y])   # scalar-kind dtos draw scalar latents

# independent reconstruction of logpdf_pfwd; compare to the package's value.
fd_fwd(dto, start, y) = logpdf(start, latent_pfwd(dto, y)) + fd_logjac(dto, y)

# ---- a data-dependent pushforward map (x = exp.(z)) for the general-map tests ----
# Exercises the non-affine PushforwardDistribution path: `const_logdet(ExpMap()) ==
# false`, so the inverse log-det is computed per call via `with_logabsdet_jacobian`.
struct ExpMap end
struct LogMap end
(::ExpMap)(z) = exp.(z)
(::LogMap)(x) = log.(x)
PT.InverseFunctions.inverse(::ExpMap) = LogMap()
PT.InverseFunctions.inverse(::LogMap) = ExpMap()
PT.ChangesOfVariables.with_logabsdet_jacobian(::ExpMap, z) = (exp.(z), sum(z))
PT.ChangesOfVariables.with_logabsdet_jacobian(::LogMap, x) = (log.(x), -sum(log, x))

@testset "ProbabilityTransports.jl" begin

    @testset "Std distributions round-trip references" begin
        cases = [
            (StdNormal(), Normal(), 0.7),
            (StdUniform(), Uniform(), 0.3),
            (StdExponential(), Exponential(), 1.4),
            (StdTDist(5.0), TDist(5.0), 0.9),
            (StdInverseGamma(3.0), InverseGamma(3.0, 1.0), 0.8),
        ]
        for (std, ref, x) in cases
            @test logpdf(std, x) ≈ logpdf(ref, x)
            @test quantile(std, cdf(std, x)) ≈ x
        end
    end

    @testset "scalar round-trip (transport ∘ latent_pback)" begin
        rng = MersenneTwister(1)
        for D in (Normal(2.0, 3.0), Gamma(2.0, 1.5), Exponential(1.3), Beta(2.0, 3.0))
            for S in (StdNormal(), StdUniform())
                dto = transport_to(D, S)
                y = rand(rng, dto)   # scalar-kind ⇒ univariate: draws are scalars
                @test latent_pfwd(dto, latent_pback(dto, latent_pfwd(dto, y))) ≈ latent_pfwd(dto, y)
                @test latent_pback(dto, latent_pfwd(dto, y)) ≈ y
            end
        end
    end

    @testset "equal-dim coincidence: logpdf_pfwd == logpdf(StdNormal)" begin
        rng = MersenneTwister(2)
        for D in (Normal(1.0, 2.0), Gamma(2.7, 1.3), Exponential(0.8))
            dto = transport_to(D, StdNormal())
            y = randn(rng, dimension(dto))
            # sampler targets the reference; exactness checked independently (FD)
            @test logpdf(dto, y) ≈ logpdf(StdNormal(dimension(dto)), y)
            @test isapprox(fd_fwd(dto, D, y), logpdf_pfwd(dto, y); atol = 1.0e-5)
        end
    end

    @testset "StdUniform latent_pback density is flat (== 0)" begin
        rng = MersenneTwister(3)
        for D in (Gamma(2.0, 3.0), Beta(2.0, 2.0), product_distribution([Normal(), Gamma(2.0)]))
            dto = transport_to(D, StdUniform())
            u = rand(rng, dimension(dto))
            @test isapprox(logpdf_pfwd(dto, u), 0.0; atol = 1.0e-10)
            @test isapprox(fd_fwd(dto, D, u), logpdf_pfwd(dto, u); atol = 1.0e-5)   # exactness
        end
    end

    @testset "Product" begin
        rng = MersenneTwister(4)
        P = product_distribution([Normal(), Gamma(2.0), Uniform()])
        for S in (StdNormal(), StdUniform())
            dto = transport_to(P, S)
            @test dimension(dto) == 3
            y = rand(rng, dto)
            x = latent_pfwd(dto, y)
            @test latent_pback(dto, x) ≈ y
        end
    end

    @testset "regression: Product nested in a composite advances the index" begin
        rng = MersenneTwister(18)
        # Mixed families yield a genuine `Product` (Normals-only would collapse to
        # MvNormal and dodge this path). The component AFTER the Product must consume
        # fresh latent coordinates, not re-read the Product's.
        P = product_distribution([Gamma(2.0, 1.0), Exponential(0.5)])
        @test P isa Distributions.Product
        nd = (a = P, b = Normal(10.0, 0.1))
        for S in (StdNormal(), StdUniform())
            dto = transport_to(nd, S)
            @test dimension(dto) == 3
            y = rand(rng, dto)
            x = latent_pfwd(dto, y)
            bref = latent_pfwd(transport_to(Normal(10.0, 0.1), S), y[3:3])
            @test x.b ≈ bref
            @test latent_pback(dto, x) ≈ y
        end
        # plain-Tuple composite, Product first
        dto = transport_to(
            (product_distribution([Gamma(2.0, 1.0), Gamma(3.0, 1.0)]), Uniform(2.0, 3.0)),
            StdUniform(),
        )
        u = rand(MersenneTwister(19), dimension(dto))
        xt = latent_pfwd(dto, u)
        @test xt[2] ≈ 2.0 + u[3]
        @test latent_pback(dto, xt) ≈ u
    end

    @testset "build-time errors for unsupported transports" begin
        # multivariate with no exact array transport: error at build, not first use
        D = MvLogNormal(MvNormal(zeros(2), Matrix(1.0 * I, 2, 2)))
        @test_throws ArgumentError transport_to(D, StdNormal())
        # Std* bases are transportable distributions, not target spaces
        @test_throws ArgumentError transport_to(Normal(), StdExponential())
        @test_throws ArgumentError transport_to(Normal(), StdTDist(3.0))
    end

    @testset "nested NamedDist / TupleDist (mixed shapes, both spaces)" begin
        rng = MersenneTwister(5)
        nd = NamedDist(a = Normal(), b = (Uniform(), Exponential()), c = Gamma(2.0))
        for S in (StdNormal(), StdUniform())
            dto = transport_to(nd, S)
            @test dimension(dto) == 4
            y = rand(rng, dto)
            x = latent_pfwd(dto, y)
            @test x isa NamedTuple{(:a, :b, :c)}
            @test latent_pback(dto, x) ≈ y
        end
        # coincidence under StdNormal
        dto = transport_to(nd, StdNormal())
        y = randn(rng, dimension(dto))
        @test logpdf(dto, y) ≈ logpdf(StdNormal(dimension(dto)), y)
        @test isapprox(fd_fwd(dto, nd, y), logpdf_pfwd(dto, y); atol = 1.0e-5)
    end

    @testset "Affine / LocationScale pushforward" begin
        rng = MersenneTwister(6)
        D = 2.0 * Gamma(2.5, 1.3) + 1.0
        @test D isa Distributions.AffineDistribution
        dto = transport_to(D, StdNormal())
        base = transport_to(Gamma(2.5, 1.3), StdNormal())
        y = randn(rng, 1)
        @test latent_pfwd(dto, y) ≈ 1.0 + 2.0 * latent_pfwd(base, y)
        @test isapprox(fd_fwd(dto, D, y), logpdf_pfwd(dto, y); atol = 1.0e-5)
        @test latent_pback(dto, latent_pfwd(dto, y)) ≈ only(y)   # scalar-kind ⇒ scalar out
    end

    @testset "cheap scalar specializations (no erf/erfinv)" begin
        rng = MersenneTwister(7)
        Dn = Normal(3.0, 2.0)
        dn = transport_to(Dn, StdNormal())
        y = randn(rng, 1)
        @test latent_pfwd(dn, y) ≈ 3.0 + 2.0 * y[1]
        @test isapprox(fd_fwd(dn, Dn, y), logpdf_pfwd(dn, y); atol = 1.0e-5)
        Du = Uniform(2.0, 5.0)
        du = transport_to(Du, StdUniform())
        u = rand(rng, 1)
        @test latent_pfwd(du, u) ≈ 2.0 + 3.0 * u[1]
        @test isapprox(logpdf_pfwd(du, u), 0.0; atol = 1.0e-12)
        @test isapprox(fd_fwd(du, Du, u), logpdf_pfwd(du, u); atol = 1.0e-5)
    end

    @testset "MvNormal (affine / Cholesky) and DiagNormal" begin
        rng = MersenneTwister(8)
        Σ = [2.0 0.5; 0.5 1.0]
        μ = [1.0, -1.0]
        D = MvNormal(μ, Σ)
        dto = transport_to(D, StdNormal())
        @test dimension(dto) == 2
        y = randn(rng, 2)
        @test latent_pfwd(dto, y) ≈ μ .+ cholesky(Σ).L * y
        @test isapprox(fd_fwd(dto, D, y), logpdf_pfwd(dto, y); atol = 1.0e-5)   # logdet(L) term
        @test latent_pback(dto, latent_pfwd(dto, y)) ≈ y
        # generic space path
        dtoU = transport_to(D, StdUniform())
        u = rand(rng, 2)
        @test isapprox(logpdf_pfwd(dtoU, u), 0.0; atol = 1.0e-8)
        @test isapprox(fd_fwd(dtoU, D, u), logpdf_pfwd(dtoU, u); atol = 1.0e-5)
        @test latent_pback(dtoU, latent_pfwd(dtoU, u)) ≈ u
        # diagonal
        Dd = MvNormal([0.5, 1.0, -2.0], Diagonal([1.0, 4.0, 0.25]))
        dd = transport_to(Dd, StdNormal())
        yd = randn(rng, 3)
        @test isapprox(fd_fwd(dd, Dd, yd), logpdf_pfwd(dd, yd); atol = 1.0e-5)
        @test latent_pback(dd, latent_pfwd(dd, yd)) ≈ yd
    end

    @testset "Dirichlet (stick-breaking, dim K-1)" begin
        rng = MersenneTwister(9)
        for α in ([2.0, 3.0, 1.5], [1.0, 1.0, 1.0, 1.0], [0.7, 2.0])
            D = Dirichlet(α)
            K = length(α)
            dn = transport_to(D, StdNormal())
            @test dimension(dn) == K - 1
            y = randn(rng, K - 1)
            x = latent_pfwd(dn, y)
            @test sum(x) ≈ 1.0
            @test all(x .>= -1.0e-12)
            @test latent_pback(dn, x) ≈ y
            @test isapprox(fd_fwd(dn, D, y), logpdf_pfwd(dn, y); atol = 1.0e-5)   # dim-reducing
            du = transport_to(D, StdUniform())
            u = rand(rng, K - 1)
            xu = latent_pfwd(du, u)
            @test sum(xu) ≈ 1.0
            @test latent_pback(du, xu) ≈ u
            @test isapprox(logpdf_pfwd(du, u), 0.0; atol = 1.0e-8)
            @test isapprox(fd_fwd(du, D, u), logpdf_pfwd(du, u); atol = 1.0e-5)
        end
    end

    @testset "circular cannot be exactly transported to StdNormal/StdUniform" begin
        # No measure-preserving map from a circle to the line → must error (not
        # silently do a projected-normal embedding, which is a different distribution).
        for S in (StdNormal(), StdUniform())
            @test_throws ArgumentError transport_to(VonMises(0.0, 2.0), S)
            @test_throws ArgumentError transport_to(DiagonalVonMises([0.0, 1.0], [2.0, 3.0]), S)
            @test_throws ArgumentError transport_to(WrappedUniform(2π, 2), S)
        end
    end

    @testset "ProjectedNormal: directional, transports EXACTLY" begin
        rng = MersenneTwister(17)
        @test ProjectedNormal([0.0, 2.0]).μ ≈ π / 2
        @test ProjectedNormal([0.0, 2.0]).γ ≈ 2.0
        for (μ, γ) in [(0.0, 3.0), (π / 3, 1.5), (0.0, 0.0)]
            d = ProjectedNormal(μ, γ)
            @test length(d) == 2
            for S in (StdNormal(), StdUniform(), TVFlat())
                dto = transport_to(d, S)
                @test dimension(dto) == 2
                y = S === TVFlat() ? randn(rng, 2) : rand(rng, dto)
                x = latent_pfwd(dto, y)
                if S !== TVFlat()
                    @test isapprox(fd_fwd(dto, d, y), logpdf_pfwd(dto, y); atol = 1.0e-5)   # EXACT
                end
                @test latent_pback(dto, x) ≈ y
            end
        end
        # concentrates around μ as γ grows (von-Mises-like)
        function meanres(μ, γ)
            d = ProjectedNormal(μ, γ)
            s = 0.0
            for _ in 1:100_000
                x = rand(rng, d)
                s += cos(atan(x[2], x[1]) - μ)
            end
            s / 100_000
        end
        @test meanres(0.0, 0.0) < 0.05      # γ=0 ⇒ ~uniform
        @test meanres(0.0, 3.0) > 0.9       # γ=3 ⇒ tightly concentrated

        # multivariate: n independent directions (mirrors DiagonalVonMises)
        μv = [0.0, π / 3, -π / 2]
        γv = [2.0, 0.5, 3.0]
        d = ProjectedNormal(μv, γv)
        @test length(d) == 2length(μv)
        # direction i occupies coords (2i-1, 2i); its mean angle is μᵢ
        for i in eachindex(μv)
            @test atan(mean(d)[2i], mean(d)[2i - 1]) ≈ μv[i]
        end
        for S in (StdNormal(), StdUniform(), TVFlat())
            dto = transport_to(d, S)
            @test dimension(dto) == 2length(μv)
            y = S === TVFlat() ? randn(rng, length(d)) : rand(rng, dto)
            x = latent_pfwd(dto, y)
            if S !== TVFlat()
                @test isapprox(fd_fwd(dto, d, y), logpdf_pfwd(dto, y); atol = 1.0e-5)   # EXACT
            end
            @test latent_pback(dto, x) ≈ y
        end
        # product_distribution of scalar directions reconstructs the vector prior
        pd = product_distribution([ProjectedNormal(μv[i], γv[i]) for i in eachindex(μv)])
        @test length(pd) == length(d)
        @test mean(pd) ≈ mean(d)
    end

    @testset "AngularProjectedNormal: angle-valued, transports EXACTLY to Std" begin
        rng = MersenneTwister(23)
        # single-arg constructor reads μ, γ off the mean vector
        @test AngularProjectedNormal([0.0, 2.0]).μ ≈ π / 2
        @test AngularProjectedNormal([0.0, 2.0]).γ ≈ 2.0

        for (μ, γ) in [(0.0, 3.0), (π / 3, 1.5), (0.0, 0.0)]
            d = AngularProjectedNormal(μ, γ)
            pn = ProjectedNormal(μ, γ)
            @test length(d) == 1            # angle-valued (ProjectedNormal would be 2)
            for S in (StdNormal(), StdUniform())
                dto = transport_to(d, S)
                @test dimension(dto) == 2   # latent stays 2n
                y = rand(rng, dto)          # 2n latent draw
                θ = latent_pfwd(dto, y)     # n angle(s)
                @test length(θ) == 1
                # the angle is exactly atan² of the ProjectedNormal embedding at the same latent
                xpn = latent_pfwd(transport_to(pn, S), y)
                @test θ[1] ≈ atan(xpn[2], xpn[1])
                # angle round-trips through the unit-radius section
                @test latent_pfwd(dto, latent_pback(dto, θ)) ≈ θ
            end
        end

        # closed-form logpdf vs an independent numerical radius-integral
        #   f(θ) = ∫₀^∞ (1/2π) r exp(-½‖r·u(θ) - ν‖²) dr
        for (μ, γ, θ) in [(0.3, 2.0, 0.5), (0.0, 0.0, 1.0), (-0.7, 1.2, -2.0)]
            d = AngularProjectedNormal(μ, γ)
            u = (cos(θ), sin(θ));  ν = (γ * cos(μ), γ * sin(μ))
            rs = range(0, 30; length = 300_000); dr = step(rs)
            fnum = sum(
                r -> (1 / (2π)) * r *
                    exp(-((r * u[1] - ν[1])^2 + (r * u[2] - ν[2])^2) / 2), rs
            ) * dr
            @test exp(logpdf(d, [θ])) ≈ fnum rtol = 1.0e-2
        end

        # density normalizes over the circle (periodic Riemann sum is spectrally accurate)
        let d = AngularProjectedNormal(0.4, 1.7)
            θs = range(-π, π; length = 20_000); dθ = step(θs)
            @test sum(θ -> exp(logpdf(d, [θ])), θs) * dθ ≈ 1.0 atol = 1.0e-3
        end

        # concentrates around μ as γ grows (von-Mises-like)
        function meanres(μ, γ)
            d = AngularProjectedNormal(μ, γ); s = 0.0
            for _ in 1:100_000
                s += cos(rand(rng, d)[1] - μ)
            end
            return s / 100_000
        end
        @test meanres(0.0, 0.0) < 0.05
        @test meanres(0.0, 3.0) > 0.9

        # multivariate: n independent angles, and product_distribution reconstructs it
        μv = [0.0, π / 3, -π / 2];  γv = [2.0, 0.5, 3.0]
        d = AngularProjectedNormal(μv, γv)
        @test length(d) == 3
        dto = transport_to(d, StdNormal())
        @test dimension(dto) == 6
        y = rand(rng, dto);  θ = latent_pfwd(dto, y)
        @test length(θ) == 3
        xpn = latent_pfwd(transport_to(ProjectedNormal(μv, γv), StdNormal()), y)
        for i in 1:3
            @test θ[i] ≈ atan(xpn[2i], xpn[2i - 1])
        end
        pd = product_distribution([AngularProjectedNormal(μv[i], γv[i]) for i in eachindex(μv)])
        @test length(pd) == 3
        @test logpdf(pd, θ) ≈ logpdf(d, θ)
    end

    @testset "WrappedNormal: one latent per angle, transports EXACTLY to Std" begin
        rng = MersenneTwister(31)
        # brute-force wrapped sum over 101 sheets
        wn(θ, μ, σ) = sum(k -> exp(-(θ - μ + 2π * k)^2 / (2σ^2)), -50:50) / (σ * sqrt(2π))
        for σ in (0.05, 0.3, 1.5, π - 1.0e-9, π, 2.44, 6.0), (μ, θ) in ((0.0, 0.4), (2.9, -3.0), (-1.0, π))
            @test exp(logpdf(WrappedNormal(μ, σ), [θ])) ≈ wn(θ, μ, σ) rtol = 1.0e-10
        end
        for σ in (0.3, 2.44, 6.0)
            d = WrappedNormal(0.7, σ)
            θs = range(-π, π; length = 20_001)[1:(end - 1)]
            @test sum(θ -> exp(logpdf(d, [θ])), θs) * step(θs) ≈ 1.0 rtol = 1.0e-8
            # circular moments of the pushforward: E cos(k(θ − μ)) = exp(−k²σ²/2)
            dto = transport_to(d, StdNormal())
            θd = [only(latent_pfwd(dto, rand(rng, dto))) for _ in 1:200_000]
            for k in 1:2
                @test mean(cos.(k .* (θd .- 0.7))) ≈ exp(-k^2 * σ^2 / 2) atol = 0.005
            end
            @test all(x -> -π ≤ x ≤ π, θd)
        end
        # σ = 2.44 has the mean resultant length of VonMises(κ = 1/π²)
        κ = 1 / π^2
        θq = range(-π, π; length = 20_001)
        @test exp(-2.44^2 / 2) ≈ sum(θ -> cos(θ) * exp(κ * cos(θ)), θq) / sum(θ -> exp(κ * cos(θ)), θq) rtol = 0.01

        μv, σv = [0.3, -2.0, 3.0], [0.5, 2.44, 4.0]
        d = WrappedNormal(μv, σv)
        @test length(d) == 3
        for S in (StdNormal(), StdUniform())
            dto = transport_to(d, S)
            @test dimension(dto) == 3
            y = rand(rng, dto)
            θ = latent_pfwd(dto, y)
            # the latent density is the reference itself: logpdf_pfwd is N(0, I) (or U) at y
            @test logpdf_pfwd(dto, y) ≈ logpdf(S isa StdNormal ? StdNormal(3) : StdUniform(3), y)
            @test latent_pfwd(dto, latent_pback(dto, θ)) ≈ θ
        end
        dto = transport_to(d, StdNormal())
        y = randn(rng, 3)
        @test latent_pfwd(dto, y) ≈ mod.(μv .+ σv .* y .+ π, 2π) .- π
        # the inverse lands on the principal sheet
        @test latent_pback(dto, [0.3 + 0.1, -2.0 + 3.0, -3.0]) ≈ [0.1, 3.0, (-3.0 - 3.0 + 2π)] ./ σv
        @test logpdf(product_distribution([WrappedNormal(μv[i], σv[i]) for i in 1:3]), latent_pfwd(dto, y)) ≈
            logpdf(d, latent_pfwd(dto, y))
        @test_throws "WrappedNormal σ must be positive" WrappedNormal(0.0, 0.0)
        @test_throws "has no flat transport" transport_to(d, TVFlat())
    end

    @testset "flat space (TransformVariables extension)" begin
        rng = MersenneTwister(11)
        # univariate: scalar TV transform, vector-in/scalar-out convention
        for D in (Gamma(2.3, 1.1), Normal(1.0, 2.0), LogNormal(0.0, 1.0), Beta(2.0, 3.0))
            dto = transport_to(D, TVFlat())
            @test dimension(dto) == 1
            y = randn(rng)
            x_pt = latent_pfwd(dto, [y])
            @test latent_pfwd(dto, y) == x_pt   # scalar latent boxed at the driver
            @test logpdf_pfwd(dto, y) ≈ logpdf_pfwd(dto, [y])
            @test logpdf(dto, [y]) ≈ logpdf_pfwd(dto, [y])               # flat coincidence
            @test isapprox(fd_fwd(dto, D, [y]), logpdf_pfwd(dto, [y]); atol = 1.0e-5)  # exact density
            @test latent_pback(dto, x_pt) ≈ y   # scalar-kind ⇒ scalar out, like TV.inverse
        end
        # multivariate: matches asflat shape; round-trips
        for D in (MvNormal([1.0, -1.0], [2.0 0.5; 0.5 1.0]), Dirichlet([2.0, 3.0, 1.5]))
            dto = transport_to(D, TVFlat())
            y = randn(rng, dimension(dto))
            x = latent_pfwd(dto, y)
            @test logpdf(dto, y) ≈ logpdf_pfwd(dto, y)
            @test isapprox(fd_fwd(dto, D, y), logpdf_pfwd(dto, y); atol = 1.0e-5)
            @test latent_pback(dto, x) ≈ y
        end
        # nested NamedDist with a Dirichlet leaf
        nd = NamedDist(a = Normal(), b = Gamma(2.0), c = Dirichlet([1.0, 2.0, 3.0]))
        dto = transport_to(nd, TVFlat())
        y = randn(rng, dimension(dto))
        x = latent_pfwd(dto, y)
        @test x isa NamedTuple{(:a, :b, :c)}
        @test logpdf(dto, y) ≈ logpdf_pfwd(dto, y)
        @test latent_pback(dto, x) ≈ y
    end

    @testset "heterogeneous Product under TVFlat errors; homogeneous works" begin
        # `as(Vector, t, n)` applies one constraint to every coordinate, so mixed
        # supports must error at build instead of silently mis-transforming.
        Phet = product_distribution([Gamma(2.0, 1.0), Normal(0.0, 1.0)])
        @test_throws ArgumentError transport_to(Phet, TVFlat())
        # same support, different parameters: fine
        Phom = product_distribution([Gamma(2.0, 1.0), Exponential(0.5)])
        dto = transport_to(Phom, TVFlat())
        y = randn(MersenneTwister(20), dimension(dto))
        x = latent_pfwd(dto, y)
        @test all(>(0), x)
        @test isapprox(fd_fwd(dto, Phom, y), logpdf_pfwd(dto, y); atol = 1.0e-5)
        @test latent_pback(dto, x) ≈ y
    end

    @testset "PushforwardDistribution density / sampling" begin
        rng = MersenneTwister(21)
        # scalar ScaleShift over StdNormal ≡ Normal(μ, σ)
        d = PushforwardDistribution(PT.ScaleShift(1.0, 2.0), StdNormal())
        ref = Normal(1.0, 2.0)
        for x in (-0.7, 0.3, 2.9)
            @test logpdf(d, x) ≈ logpdf(ref, x)
            @test cdf(d, x) ≈ cdf(ref, x)
        end
        @test quantile(d, 0.3) ≈ quantile(ref, 0.3)
        @test mean(d) ≈ 1.0
        @test var(d) ≈ 4.0
        # array ScaleShift over an array base ≡ iid Normal(μᵢ, sᵢ); the cached
        # lognorm split must reproduce the full density (regression: the split once
        # double-counted lognorm(base)).
        μ = [0.5, -1.0, 2.0]
        s = [1.0, 2.0, 0.5]
        da = PushforwardDistribution(PT.ScaleShift(μ, s), StdNormal(3))
        xa = [0.2, 0.4, 1.9]
        @test logpdf(da, xa) ≈ sum(logpdf(Normal(μ[i], s[i]), xa[i]) for i in 1:3)
        @test logpdf(da, xa) ≈ PT.unnormed_logpdf(da, xa) + PT.lognorm(da)
        # AffineTransform over StdNormal(2) ≡ MvNormal(μ, L·Lᵀ)
        L = LowerTriangular([1.0 0.0; 0.4 0.8])
        μ2 = [1.0, -1.0]
        dm = PushforwardDistribution(PT.AffineTransform(μ2, L), StdNormal(2))
        refm = MvNormal(μ2, Matrix(L * L'))
        x2 = [0.3, -0.2]
        @test logpdf(dm, x2) ≈ logpdf(refm, x2)
        @test cov(dm) ≈ L * L'
        @test mean(dm) ≈ μ2
        # sampling sanity + exact transport over the matching space
        xs = rand(rng, da, 20_000)
        @test vec(sum(xs; dims = 2)) ./ 20_000 ≈ μ atol = 0.05
        dto = transport_to(da, StdNormal())
        y = rand(rng, dto)
        @test isapprox(fd_fwd(dto, da, y), logpdf_pfwd(dto, y); atol = 1.0e-5)
        @test latent_pback(dto, latent_pfwd(dto, y)) ≈ y
    end

    @testset "data-dependent pushforward map: exp ∘ StdNormal ≡ LogNormal" begin
        rng = MersenneTwister(23)
        dln = PushforwardDistribution(ExpMap(), StdNormal(3))
        x = [0.5, 1.2, 2.0]
        @test logpdf(dln, x) ≈ sum(logpdf.(LogNormal(), x))
        @test @inferred(logpdf(dln, x)) isa Float64
        # the split convention still holds: the per-call Jacobian lives in unnormed
        @test logpdf(dln, x) ≈ PT.unnormed_logpdf(dln, x) + PT.lognorm(dln)
        @test all(>(0), rand(rng, dln))
        # scalar (0-dim) base
        ds = PushforwardDistribution(ExpMap(), StdNormal())
        @test logpdf(ds, 1.3) ≈ logpdf(LogNormal(), 1.3)
        # exact transport: f over the matching-base identity (no cdf/quantile)
        dto = transport_to(dln, StdNormal())
        y = randn(rng, 3)
        @test latent_pfwd(dto, y) ≈ exp.(y)
        @test isapprox(fd_fwd(dto, dln, y), logpdf_pfwd(dto, y); atol = 1.0e-5)
        @test latent_pback(dto, latent_pfwd(dto, y)) ≈ y
        # flat path: TV threads the data-dependent Jacobian per call
        dtf = transport_to(dln, TVFlat())
        yf = randn(rng, 3)
        @test isapprox(fd_fwd(dtf, dln, yf), logpdf_pfwd(dtf, yf); atol = 1.0e-5)
        @test latent_pback(dtf, latent_pfwd(dtf, yf)) ≈ yf
    end

    @testset "type stability and eltype" begin
        rng = MersenneTwister(22)
        td = TupleDist((Normal(), Gamma(2.0)))
        xt = @inferred rand(rng, td)
        @test xt isa Tuple{Float64, Float64}

        nd = NamedDist(a = Normal(), b = (Uniform(), Exponential()), c = Gamma(2.0))
        for S in (StdNormal(), StdUniform())
            dto = transport_to(nd, S)
            y = rand(rng, dto)
            x = @inferred latent_pfwd(dto, y)
            @inferred latent_pback(dto, x)
            @inferred logpdf_pfwd(dto, y)
            @inferred latent_pfwd_and_logdensity(dto, y)
        end

        # eltype follows the latent reference
        dto32 = transport_to(Normal(1.0f0, 2.0f0), StdNormal{Float32}())
        @test eltype(dto32) == Float32
        @test eltype(rand(rng, dto32)) == Float32
        @test eltype(transport_to(Normal(), StdNormal())) == Float64
    end

    @testset "affine by reuse: LocationScale over Std bases" begin
        rng = MersenneTwister(12)
        # `loc + scale*Std*()` builds a Distributions.AffineDistribution (LocationScale);
        # PT transports it with no PT-specific affine type.
        affine = [
            (1.0 + 2.0 * StdNormal(), Normal(1.0, 2.0)),
            (2.0 + 3.0 * StdUniform(), Uniform(2.0, 5.0)),
            (2.0 * StdExponential(), Exponential(2.0)),
        ]
        for (d, refd) in affine
            @test d isa Distributions.AffineDistribution
            @test logpdf(d, 1.3) ≈ logpdf(refd, 1.3)
        end
        # transport over all three spaces; check internal consistency
        for d in (
                1.0 + 2.0 * StdNormal(), 2.0 + 3.0 * StdUniform(), 2.0 * StdExponential(),
                1.0 + 2.0 * StdTDist(5.0), 3.0 * StdInverseGamma(2.5),
            )
            for S in (StdNormal(), StdUniform(), TVFlat())
                dto = transport_to(d, S)
                y = S === TVFlat() ? randn(rng, dimension(dto)) : rand(rng, dto)
                x = latent_pfwd(dto, y)
                @test isapprox(fd_fwd(dto, d, y), logpdf_pfwd(dto, y); atol = 1.0e-5)
                @test latent_pback(dto, x) ≈ only(y)   # scalar-kind ⇒ scalar out
            end
        end
        # equal-dim coincidence over the Std spaces
        d = 1.0 + 2.0 * StdNormal()
        for S in (StdNormal(), StdUniform())
            dto = transport_to(d, S)
            y = rand(rng, dto)               # scalar-kind ⇒ scalar draw
            ref = S === StdNormal() ? StdNormal() : StdUniform()   # 0-dim reference
            @test logpdf_pfwd(dto, y) ≈ logpdf(ref, y)
        end
    end

    @testset "array Std bases + ScaleShift transport are EXACT" begin
        # exact transport ⇒ logpdf_pfwd(y) ≡ logpdf(reference, y) (NOT the tautological
        # logpdf_pfwd == logpdf(d, x)+lj). Guards the scalar-over-array n·log|s| Jacobian
        # and element-wise (vs matrix-product) scale.
        rng = MersenneTwister(16)
        # The matrix-parameter entries are a regression: per-element params kept their own
        # array shape, which broke the broadcast against the flattened latent block.
        for D in (
                StdNormal(3), StdNormal(2, 2), StdExponential(3), StdUniform(4),
                StdInverseGamma([2.5 3.0; 3.5 4.0]), StdTDist([5.0 8.0; 10.0 12.0]),
            )
            for S in (StdNormal(), StdUniform())
                dto = transport_to(D, S)
                n = dimension(dto)
                y = rand(rng, dto)
                @test isapprox(fd_fwd(dto, D, y), logpdf_pfwd(dto, y); atol = 1.0e-5)   # exactness
                @test latent_pback(dto, latent_pfwd(dto, y)) ≈ y
            end
        end
        # ScaleShift Jacobian: scalar s over an n-vector is n·log|s|; array is Σ log|sᵢ|
        f = PT.ScaleShift(zeros(3), 2.0)
        @test last(PT.with_logabsdet_jacobian(f, ones(3))) ≈ 3 * log(2)
        g = PT.ScaleShift(zeros(3), [2.0, 3.0, 4.0])
        @test last(PT.with_logabsdet_jacobian(g, ones(3))) ≈ log(2) + log(3) + log(4)
    end

    @testset "array Std bases with N ≥ 3 dimensions" begin
        rng = MersenneTwister(17)
        for dims in ((2, 3, 2), (2, 1, 2, 3))
            dto = transport_to(StdNormal(dims...), StdNormal())
            @test dimension(dto) == prod(dims)
            y = randn(rng, prod(dims))
            x = latent_pfwd(dto, y)
            @test x == reshape(y, dims)
            @test latent_pback(dto, x) ≈ y
        end
        y = randn(rng, 12)
        for B in (StdUniform, StdExponential)
            dto = transport_to(B(2, 3, 2), StdNormal())
            flat = transport_to(B(12), StdNormal())
            x = latent_pfwd(dto, y)
            @test size(x) == (2, 3, 2)
            @test vec(x) ≈ latent_pfwd(flat, y)
            @test latent_pback(dto, x) ≈ y
            @test logpdf_pfwd(dto, y) ≈ logpdf_pfwd(flat, y)
        end
        d = PushforwardDistribution(PT.ScaleShift(fill(1.0, 2, 3, 2), 0.3), StdNormal(2, 3, 2))
        for S in (StdNormal(), StdUniform())
            dto = transport_to(d, S)
            @test dimension(dto) == 12
            ys = rand(rng, dto)
            @test size(latent_pfwd(dto, ys)) == (2, 3, 2)
            @test isapprox(fd_fwd(dto, d, ys), logpdf_pfwd(dto, ys); atol = 1.0e-5)
            @test latent_pback(dto, latent_pfwd(dto, ys)) ≈ ys
        end
    end

    @testset "array-parameter StdTDist / StdInverseGamma" begin
        # Regression: the array-parameter path was unconstructible — the field type was set
        # from `eltype(param)` instead of `typeof(param)`, so a vector param failed to
        # convert — and therefore went entirely untested. Exercise construction, the
        # per-element logpdf split, sampling, moments, and the cdf/quantile kernels.
        rng = MersenneTwister(123)

        @testset "construction, shape, eltype" begin
            for d in (StdTDist([5.0, 8.0, 12.0]), StdInverseGamma([2.5, 3.0, 4.0]))
                @test size(d) == (3,)
                @test length(d) == 3
                @test eltype(d) == Float64
            end
            @test size(StdInverseGamma(fill(3.0, 2, 2))) == (2, 2)
            # integer params still yield a float output eltype (not Int)
            @test eltype(StdTDist([5, 8])) == Float64
            @test eltype(StdInverseGamma([2, 3])) == Float64
        end

        @testset "logpdf == Σ per-element reference, and the unnormed/lognorm split" begin
            νs = [5.0, 8.0, 12.0]; αs = [2.5, 3.0, 4.0]
            dt = StdTDist(νs); di = StdInverseGamma(αs)
            x = [0.3, -0.7, 1.1]; z = [0.4, 0.9, 1.7]
            @test logpdf(dt, x) ≈ sum(logpdf(TDist(ν), xi) for (ν, xi) in zip(νs, x))
            @test logpdf(di, z) ≈ sum(logpdf(InverseGamma(α, 1.0), zi) for (α, zi) in zip(αs, z))
            @test logpdf(dt, x) ≈ PT.unnormed_logpdf(dt, x) + PT.lognorm(dt)
            @test logpdf(di, z) ≈ PT.unnormed_logpdf(di, z) + PT.lognorm(di)
        end

        @testset "moments match the per-element reference" begin
            αs = [3.0, 4.0, 5.0]; di = StdInverseGamma(αs)   # α>2 ⇒ finite mean & var
            @test mean(di) ≈ [mean(InverseGamma(α, 1.0)) for α in αs]
            @test var(di) ≈ [var(InverseGamma(α, 1.0)) for α in αs]
            νs = [6.0, 9.0, 12.0]; dt = StdTDist(νs)          # ν>2 ⇒ zero mean, finite var
            @test mean(dt) ≈ zeros(3)
            @test var(dt) ≈ [ν / (ν - 2) for ν in νs]
        end

        @testset "in-place sampler fills distinct per-element draws" begin
            di = StdInverseGamma([3.0, 4.0, 5.0])
            x = zeros(3)
            Distributions._rand!(rng, di, x)
            @test all(>(0), x)
            @test length(unique(x)) == 3        # guards the old single-draw `x .=` bug
        end

        @testset "sampling mean converges to the analytic mean" begin
            n = 100_000
            di = StdInverseGamma([3.0, 4.0, 5.0])
            Xi = rand(rng, di, n)
            @test vec(sum(Xi; dims = 2)) ./ n ≈ mean(di) rtol = 0.05
            dt = StdTDist([8.0, 10.0, 12.0])
            Xt = rand(rng, dt, n)
            @test all(<(0.05), abs.(vec(sum(Xt; dims = 2)) ./ n))
        end

        @testset "element-wise cdf/quantile kernels round-trip" begin
            for α in (2.5, 3.0, 4.0), z in (0.4, 0.9, 1.7)
                @test PT._ig_elem_quantile(α, PT._ig_elem_cdf(α, z)) ≈ z
            end
        end

        @testset "lognorm = false skips the cache but stays first-class" begin
            # The uncached form (used by the per-element transport path) must be
            # indistinguishable from the cached one: `lognorm` recomputes on demand.
            for (dc, dl) in (
                    (StdInverseGamma(2.5), StdInverseGamma(2.5; lognorm = false)),
                    (StdTDist(5.0), StdTDist(5.0; lognorm = false)),
                    (StdInverseGamma([2.5, 3.0]), StdInverseGamma([2.5, 3.0]; lognorm = false)),
                )
                @test isnothing(dl.lognorm)
                @test PT.lognorm(dl) ≈ PT.lognorm(dc)
                xv = isempty(size(dc)) ? 0.7 : fill(0.7, size(dc))
                @test logpdf(dl, xv) ≈ logpdf(dc, xv)
            end
        end
    end

    @testset "scalar latents on scalar-kind transports (mirrors TV)" begin
        # The driver-level contract, mirroring TransformVariables' `ScalarTransform`
        # kind: a scalar-kind transport speaks scalars at every latent entry point —
        # in (`latent_pfwd`/`logpdf_pfwd`/`logpdf`) and out (`latent_pback`).
        rng = MersenneTwister(21)
        y = randn(rng)   # valid StdNormal / flat latent
        u = rand(rng)    # valid StdUniform latent
        for (space, ys) in ((StdNormal(), y), (StdUniform(), u), (TVFlat(), y))
            dto = transport_to(Gamma(2.3, 1.1), space)
            @test dimension(dto) == 1
            # scalar-kind ⇒ univariate distribution: rand draws scalars (flat has no
            # reference measure to sample, so only the Std spaces)
            if !(space isa TVFlat)
                @test rand(rng, dto) isa Number
                @test rand(rng, dto, 3) isa Vector{<:Number}
            end
            @test latent_pfwd(dto, ys) == latent_pfwd(dto, [ys])
            @test logpdf_pfwd(dto, ys) ≈ logpdf_pfwd(dto, [ys])
            @test logpdf(dto, ys) ≈ logpdf(dto, [ys])
            @test latent_pfwd_and_logdensity(dto, ys) == latent_pfwd_and_logdensity(dto, [ys])
            # scalar out, and the scalar round trip closes
            yb = latent_pback(dto, latent_pfwd(dto, ys))
            @test yb isa Number
            @test yb ≈ ys
        end
        # affine specializations wrap ScalarIdentity in a PushforwardTransport;
        # the kind must propagate through the wrapper
        dta = transport_to(Normal(1.5, 0.3), StdNormal())
        @test latent_pback(dta, latent_pfwd(dta, y)) isa Number
        # ...and equally through the flat PushforwardTransform: a pushforward of a
        # scalar base keeps the same kind on every space
        dpf = PushforwardDistribution(ExpMap(), StdNormal())
        for space in (StdNormal(), TVFlat())
            dtoP = transport_to(dpf, space)
            @test latent_pback(dtoP, latent_pfwd(dtoP, y)) isa Number
        end
        # the kind is static, NOT `dimension == 1`: a length-1 Product is
        # vector-kind, so it keeps vector semantics (exactly as TV's `as(Vector, 1)`)
        dtp = transport_to(product_distribution([Normal(2.0, 1.0)]), StdNormal())
        @test dimension(dtp) == 1
        @test latent_pback(dtp, latent_pfwd(dtp, [y])) isa AbstractVector
        @test_throws ArgumentError latent_pfwd(dtp, y)
        # a scalar latent for a multi-dimensional transport errors clearly
        dto2 = transport_to(StdNormal(2), StdNormal())
        @test_throws ArgumentError latent_pfwd(dto2, y)
        @test_throws ArgumentError logpdf_pfwd(dto2, y)
    end

    @testset "gamma sampler: finite for practical shapes, matches reference at extreme α" begin
        rng = MersenneTwister(2024)
        # For any practical shape the draws are finite and positive.
        for α in (0.1, 0.5, 1.0, 3.0)
            xs = [rand(rng, StdInverseGamma(α, ())) for _ in 1:5000]
            @test all(isfinite, xs)
            @test all(>(0), xs)
        end
        for ν in (0.5, 1.0, 5.0)
            @test all(isfinite, [rand(rng, StdTDist(ν, ())) for _ in 1:5000])
        end
        # At pathologically small shape some mass is genuinely above floatmax (Inf is correct,
        # not a sampler bug): our Inf rate must match `Distributions`' own InverseGamma sampler.
        for α in (0.001, 0.01)
            n = 20000
            ours = mean(!isfinite, [rand(rng, StdInverseGamma(α, ())) for _ in 1:n])
            ref = mean(!isfinite, rand(rng, InverseGamma(α, 1.0), n))
            @test ours ≈ ref atol = 0.03
        end
    end

    @testset "Truncated (Reactant-friendly), matches Distributions.truncated" begin
        rng = MersenneTwister(13)
        cases = [
            (PT.Truncated(Normal(), -1.0, 2.0), truncated(Normal(), -1.0, 2.0)),
            (PT.Truncated(Normal(); lower = 0.0), truncated(Normal(); lower = 0.0)),
            (PT.Truncated(Normal(); upper = 1.0), truncated(Normal(); upper = 1.0)),
            (PT.Truncated(Gamma(2.0, 1.5), 0.5, 4.0), truncated(Gamma(2.0, 1.5), 0.5, 4.0)),
        ]
        for (d, refd) in cases
            for x in (0.3, 0.7)
                insupport(refd, x) || continue
                @test logpdf(d, x) ≈ logpdf(refd, x)
                @test cdf(d, x) ≈ cdf(refd, x)
            end
            for p in (0.1, 0.5, 0.9)
                @test cdf(d, quantile(d, p)) ≈ p
            end
        end
        # transport over all three spaces (Truncated has quantile → generic scalar path)
        d = PT.Truncated(Normal(), -1.0, 2.0)
        for S in (StdNormal(), StdUniform(), TVFlat())
            dto = transport_to(d, S)
            y = S === TVFlat() ? randn(rng, dimension(dto)) : rand(rng, dto)
            x = latent_pfwd(dto, y)
            xv = x isa AbstractArray ? x[1] : x
            @test -1.0 <= xv <= 2.0
            @test isapprox(fd_fwd(dto, d, y), logpdf_pfwd(dto, y); atol = 1.0e-5)
            @test latent_pback(dto, x) ≈ only(y)   # scalar-kind ⇒ scalar out
        end

        # far latent tails of a one-sided truncation saturate at finite values in the
        # StdNormal space: the rescaled quantile argument is held inside (0, 1)
        @testset "one-sided truncation stays finite in the StdNormal tails" begin
            for (dt, side) in ((PT.Truncated(Normal(0.0, 0.1); lower = 0.0), 1), (PT.Truncated(Normal(); upper = 1.0), -1))
                t = transport_to(dt, StdNormal())
                ys = side .* [0.0, 4.0, 8.0, 8.2, 8.5, 12.0, 40.0]
                xs = [only(latent_pfwd(t, [y])) for y in ys]
                @test all(isfinite, xs)
                @test issorted(side .* xs)
                @test all(x -> insupport(dt, x), xs)
            end
            @test isfinite(quantile(PT.Truncated(Normal(0.0, 0.1); lower = 0.0), prevfloat(1.0)))
        end

        # regression: support endpoints intersect the truncation bounds with the BASE
        # support. A one-sided truncation of a bounded base must not widen its support —
        # `Truncated(Exponential(); upper=1)` once mapped ℝ → (-∞, 1) in flat space, letting
        # samplers reach a logpdf = -Inf region (negative flux + a frozen NUTS chain).
        @testset "one-sided truncation keeps the base support" begin
            dexp = PT.Truncated(Exponential(); upper = 1.0)
            refexp = truncated(Exponential(); upper = 1.0)
            @test minimum(dexp) == minimum(refexp) == 0.0
            @test maximum(dexp) == maximum(refexp) == 1.0
            # an explicit out-of-support bound must not widen the support either
            @test minimum(PT.Truncated(Exponential(), -5.0, 1.0)) == 0.0
            # insupport derives from the same endpoints (single source of truth)
            @test insupport(dexp, 0.0) && insupport(dexp, 1.0)
            @test !insupport(dexp, -eps()) && !insupport(dexp, nextfloat(1.0))
            @test !insupport(PT.Truncated(Exponential(), -5.0, 1.0), -1.0)
            # the flat transform respects the support for any latent value
            dto = transport_to(dexp, TVFlat())
            for y in (-30.0, 0.0, 30.0)
                x = latent_pfwd(dto, [y])
                @test 0.0 <= x <= 1.0
                @test isfinite(logpdf(dexp, max(x, eps())))
            end
            # scalar ScaleShift pushforward bases report their support; the scale is positive
            dscaled = PT.PushforwardDistribution(PT.ScaleShift(0.0, 0.1), StdExponential())
            @test minimum(dscaled) == 0.0 && maximum(dscaled) == Inf
            @test_throws "scale must be positive" PT.ScaleShift(0.0, -1.0)
            @test_throws "scale must be positive" PT.ScaleShift([0.0, 0.0], [1.0, 0.0])
            # ...so a one-sided truncation of a scaled base is bounded in flat space too
            dts = transport_to(PT.Truncated(dscaled; upper = 1.0), TVFlat())
            for y in (-30.0, 0.0, 30.0)
                x = latent_pfwd(dts, [y])
                @test 0.0 <= x <= 1.0
            end
        end

        @testset "pushforward by a monotone map: cdf, quantile, truncation" begin
            # exp is increasing: exp ∘ (0.3 + 0.8 z) is LogNormal(0.3, 0.8)
            dln = PT.PushforwardDistribution(exp, PT.PushforwardDistribution(PT.ScaleShift(0.3, 0.8), StdNormal()))
            refln = LogNormal(0.3, 0.8)
            @test minimum(dln) == 0.0 && maximum(dln) == Inf
            for x in (0.4, 1.3, 5.0)
                @test cdf(dln, x) ≈ cdf(refln, x)
                @test logcdf(dln, x) ≈ logcdf(refln, x)
                @test logccdf(dln, x) ≈ logccdf(refln, x)
            end
            for p in (0.1, 0.5, 0.9)
                @test quantile(dln, p) ≈ quantile(refln, p)
            end
            dt = PT.Truncated(dln; upper = 4.0)
            reft = truncated(refln; upper = 4.0)
            for x in (0.5, 2.0, 3.9)
                @test logpdf(dt, x) ≈ logpdf(reft, x)
                @test cdf(dt, x) ≈ cdf(reft, x)
            end
            dto = transport_to(dt, StdNormal())
            for y in (-3.0, 0.0, 3.0)
                x = latent_pfwd(dto, [y])
                xv = x isa AbstractArray ? x[1] : x
                @test 0.0 < xv <= 4.0
                @test isapprox(fd_fwd(dto, dt, [y]), logpdf_pfwd(dto, [y]); atol = 1.0e-5)
            end

            # a map not declared monotone has no cdf
            dexp = PushforwardDistribution(ExpMap(), StdNormal())
            @test_throws "not declared monotone" cdf(dexp, 1.0)
            @test_throws "not declared monotone" minimum(dexp)
        end
    end

    @testset "angular: DiagonalVonMises / WrappedUniform" begin
        rng = MersenneTwister(14)
        # logpdf matches a product of Distributions.VonMises
        d = DiagonalVonMises([0.0, 1.0], [2.0, 3.0])
        @test logpdf(d, [0.1, 0.9]) ≈ logpdf(VonMises(0.0, 2.0), 0.1) + logpdf(VonMises(1.0, 3.0), 0.9)
        @test logpdf(DiagonalVonMises(0.5, 2.0), 0.3) ≈ logpdf(VonMises(0.5, 2.0), 0.3)

        # sampler is type-generic: a Float32 (μ, κ) yields Float32 draws (the
        # Distributions sampler is hardcoded to Float64 and would promote).
        @test rand(rng, DiagonalVonMises(0.5f0, 3.0f0)) isa Float32
        @test eltype(rand(rng, DiagonalVonMises(Float32[0.0, 1.0], Float32[2.0, 5.0]))) == Float32
        @test rand(rng, DiagonalVonMises(0.5, 3.0)) isa Float64
        # statistical sanity: mean resultant length matches Distributions.VonMises
        let μ = 0.7, κ = 4.0, N = 100_000
            ours = [rand(rng, DiagonalVonMises(μ, κ)) for _ in 1:N]
            ref = rand(rng, VonMises(μ, κ), N)
            R(x) = hypot(sum(sin, x), sum(cos, x)) / length(x)
            @test isapprox(R(ours), R(ref); atol = 0.01)
            @test isapprox(atan(sum(sin, ours), sum(cos, ours)), μ; atol = 0.02)
        end

        # TVFlat: AngleTransform per angle (2 reals -> 1 angle); section, not bijection
        dto = transport_to(d, TVFlat())
        @test dimension(dto) == 4
        y = randn(rng, 4)
        x = latent_pfwd(dto, y)
        # dimension-reducing (2 reals -> 1 angle): no square Jacobian, so use TV directly
        x_tv, lj = TV.transform_and_logjac(PT.transport_node(dto), y)
        @test x isa AbstractVector && length(x) == 2 && all(-π .< x .<= π)
        @test logpdf(dto, y) ≈ logpdf_pfwd(dto, y)                 # flat: stop === nothing
        @test logpdf_pfwd(dto, y) ≈ logpdf(d, x_tv) + lj
        @test latent_pfwd(dto, latent_pback(dto, x)) ≈ x               # section holds one-way

        # StdNormal / StdUniform: no exact transport for a circular variable → error
        @test_throws ArgumentError transport_to(d, StdNormal())
        @test_throws ArgumentError transport_to(d, StdUniform())

        # WrappedUniform flat
        wu = WrappedUniform(2π, 3)
        dtw = transport_to(wu, TVFlat())
        @test dimension(dtw) == 6
        yw = randn(rng, 6)
        xw = latent_pfwd(dtw, yw)
        xw_tv, ljw = TV.transform_and_logjac(PT.transport_node(dtw), yw)
        @test length(xw) == 3
        @test logpdf_pfwd(dtw, yw) ≈ logpdf(wu, xw_tv) + ljw
    end

    @testset "DeltaDist (clamped parameter, 0-dim)" begin
        rng = MersenneTwister(15)
        # standalone: consumes no latent coordinates, always returns x0
        for S in (StdNormal(), StdUniform(), TVFlat())
            dto = transport_to(DeltaDist(5.0), S)
            @test dimension(dto) == 0
            @test latent_pfwd(dto, Float64[]) == 5.0
            @test isapprox(logpdf_pfwd(dto, Float64[]), 0.0; atol = 1.0e-12)
            @test length(latent_pback(dto, 5.0)) == 0
        end
        # inside a NamedDist: clamps that component, excluded from the latent dim
        nd = NamedDist(a = Normal(), b = DeltaDist([1.0, 2.0]), c = Gamma(2.0))
        for S in (StdNormal(), StdUniform())
            dto = transport_to(nd, S)
            @test dimension(dto) == 2
            y = rand(rng, dto)
            x = latent_pfwd(dto, y)
            @test x.b == [1.0, 2.0]
            @test latent_pback(dto, x) ≈ y
        end
    end

    @testset "StdInverseGamma logpdf is -Inf (not a DomainError) out of support" begin
        # The array path once called `log.(z)` directly and threw on a negative coordinate;
        # it must now mirror the scalar path and return -Inf so a sampler can't crash on it.
        for d in (StdInverseGamma(3.0), StdInverseGamma([2.5, 3.0, 4.0]))
            x = d isa StdInverseGamma{<:Any, <:Number} ? -0.3 : [-0.3, 0.5, 1.2]
            @test logpdf(d, x) == -Inf
        end
        # in-support array value still matches the per-element reference
        di = StdInverseGamma([2.5, 3.0, 4.0])
        z = [0.4, 0.9, 1.7]
        @test logpdf(di, z) ≈ sum(logpdf(InverseGamma(α, 1.0), zi) for (α, zi) in zip([2.5, 3.0, 4.0], z))
    end

    @testset "SphericalUnitVector scalar transform round-trips (latent_pback)" begin
        rng = MersenneTwister(31)
        for N in (1, 2, 3)
            t = spherical_unit_vector(N)
            y = randn(rng, N + 1)
            x = latent_pfwd(t, y)                       # unit vector (NTuple length N+1)
            @test length(x) == N + 1
            @test sum(abs2, x) ≈ 1.0
            yb = latent_pback(t, x)                # was a MethodError before the scalar inverse
            @test length(yb) == N + 1
            @test collect(latent_pfwd(t, yb)) ≈ collect(x)   # section: normalise(components) == x
        end
    end

end

# Reactant tracing tests, guarded: Reactant is a heavy test dep that frequently
# fails to load/precompile on Julia nightly. Skip with a warning rather than
# failing the whole suite when it is unavailable.
const REACTANT_AVAILABLE = try
    @eval using Reactant
    true
catch err
    @warn "Reactant unavailable — skipping Reactant tracing tests" exception = err
    false
end
if REACTANT_AVAILABLE
    include("reactant.jl")
end
