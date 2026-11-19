# V104 -- the optional ARMA(p, 1) residual of `LinReg` (`ar_theta` key, 2026-11-19; card analysis/cards/arma21.md)
# and the ARMA(2,1) fit `exp_square_HIT/tools/arma_fit.jl`.
#
# As V73, `time_series_methods.jl` is included bare with a stub `adapt` (CPU path only). Pinned:
#
#   * an ARMA file with θ = 0 is its AR file bit for bit (dQ and RNG stream), warm start and fallback included;
#     a pure AR state takes the old arithmetic (V73 covers that path unchanged);
#   * the ARMA path produces the ARMA's ACF, marginal variance and innovation covariance (one ξ draw per step);
#   * the warm start: after the replay the state's ξ is the Kalman filter (`arma_filter`) of the realised residuals,
#     and, converged, the inverse filter; the first forecast continues from it; the fallback zeroes ξ;
#   * the turbulence gate zeroes dQ but advances the ARMA state; malformed `ar_theta` is refused;
#   * the fit: the closed-form autocovariances against a Lyapunov solve and a simulation; `arma21_ls` recovers an
#     ARMA from its exact ACF, keeps its box, and is never worse than an `extra` candidate.

@testmodule LinRegARMA begin
    using LinearAlgebra
    using Statistics
    using Random
    using JLD2
    using Distributions

    const RF = normpath(joinpath(@__DIR__, ".."))
    const SRC = joinpath(RF, "src")

    adapt(::Any, x) = x
    adapt(::Any) = identity
    include(joinpath(SRC, "ts_scaling.jl"))
    include(joinpath(SRC, "ts_scale.jl"))
    include(joinpath(SRC, "ts_noise.jl"))
    include(joinpath(SRC, "time_series_methods.jl"))
    include(joinpath(RF, "exp_square_HIT", "tools", "arma_fit.jl"))

    acf(x, L) = (y = x .- mean(x); v = sum(abs2, y); [sum(y[1:(end - l)] .* y[(1 + l):end]) / v for l in L])

    "A synthetic `:q_star_q` LinReg file as V73's, with AR keys and optionally `ar_theta`."
    function synth_file(path; n = 3, h = 2, seed = 11, phi, S_xi, theta = nothing, cscale = 0.05, sig_eta = 0.1)
        rng = Xoshiro(seed)
        c = cscale .* randn(rng, n, n * (2h + 1) + 1)
        A = randn(rng, n, n)
        Sw = sig_eta^2 .* (A * A' ./ n + I)
        stoch_distr = MvNormal(0.01 .* randn(rng, n), Sw)
        sc = (; mu = reshape(1 .+ rand(rng, n), n, 1), sigma = reshape(0.2 .+ rand(rng, n), n, 1))
        jldopen(path, "w") do f
            f["c"] = c; f["stoch_distr"] = stoch_distr
            f["scaling"] = (; in_scaling = sc, out_scaling = sc)
            f["hist_var"] = :q_star_q; f["hist_len"] = h; f["include_predictor"] = true
            f["fitted_qois"] = collect(1:n)
            f["ar_phi"] = phi; f["ar_sigma_xi"] = S_xi
            theta === nothing || (f["ar_theta"] = theta)
        end
        return (; c, stoch_distr, sc, n, h)
    end

    function qstar_path(n, N; seed = 3, gate_at = Int[])
        rng = Xoshiro(seed)
        Q = 1.0 .+ 0.3 .* rand(rng, n, N)
        for t in gate_at
            Q[end, t] = 1e-3
        end
        return Q
    end

    drive(m, Q) = reduce(hcat, [copy(get_next_item_timeseries(m, Q[:, t])) for t in axes(Q, 2)])
    new_closure(file, seed, n, h, spin; kw...) = LinReg(file, Xoshiro(seed), Array; q_hist = zeros(2n, h),
                                                        spinnup_data = copy(spin), kw...)

    "The realised residual of each replayed step (the history the model holds before the step), n × nw."
    function realised(m, s, Q, spin)
        nw = size(spin, 2)
        z = zeros(s.n, nw)
        for t in 1:nw
            data = linreg_data(m, Q[:, t])
            lev = (Q[:, t] .+ spin[:, t] .- vec(s.sc.mu)) ./ vec(s.sc.sigma)
            z[:, t] = lev .- vec(s.c * data) .- mean(s.stoch_distr)
            get_next_item_timeseries(m, Q[:, t])
        end
        return z
    end
end

@testitem "V104 an ARMA file with θ = 0 is its AR file bit for bit (dQ, state, RNG)" default_imports = false setup = [LinRegARMA] begin
    using Test, Random, LinearAlgebra
    using .LinRegARMA: synth_file, qstar_path, drive, new_closure, ar_order, ma_order
    mktempdir() do d
        fa, fb = joinpath(d, "ar.jld2"), joinpath(d, "arma0.jld2")
        n, h = 3, 2
        phi = [1.2 0.5 0.3; -0.4 0.0 -0.1]
        S = [1.0 0.3 0.0; 0.3 1.0 -0.2; 0.0 -0.2 1.0] .* 1e-2
        synth_file(fa; n, h, phi, S_xi = S)
        synth_file(fb; n, h, phi, S_xi = S, theta = zeros(n))
        Q = qstar_path(n, 400; gate_at = [60, 61, 250])
        for (seed, nw) in ((1, 30), (2, 100), (7, h + 1))          # h + 1: the short-warm-up fallback
            spin = 0.05 .* randn(Xoshiro(seed + 10), n, nw)
            a, b = new_closure(fa, seed, n, h, spin), new_closure(fb, seed, n, h, spin)
            @test ar_order(b) == 2 && ma_order(b) == 1 && ma_order(a) == 0
            A, B = drive(a, Q), drive(b, Q)
            @test A == B
            @test a.ar.z == b.ar.z
            @test rand(a.rng) === rand(b.rng)
        end
    end
end

@testitem "V104 ARMA(2,1) draws reproduce the ACF, the marginal variance and Σ_ξ" default_imports = false setup = [LinRegARMA] begin
    using Test, Random, Statistics, LinearAlgebra
    using .LinRegARMA: synth_file, qstar_path, new_closure, draw_eta, acf, arma21_acf, get_next_item_timeseries
    mktempdir() do d
        f = joinpath(d, "arma.jld2")
        n, h, nw = 3, 2, 20
        phi = [1.6 0.3 1.2; -0.62 0.0 -0.34]
        theta = [-0.9, 0.14, 0.6]
        S = [1.0 0.3 0.0; 0.3 1.0 -0.2; 0.0 -0.2 1.0] .* 1e-2
        s = synth_file(f; n, h, phi, S_xi = S, theta)
        spin = 0.05 .* randn(Xoshiro(9), n, nw)
        Q = qstar_path(n, nw)
        m = new_closure(f, 1, n, h, spin)
        for t in 1:nw
            get_next_item_timeseries(m, Q[:, t])
        end
        N = 300_000
        z1, z2, x0 = m.ar.z[:, 1], m.ar.z[:, 2], copy(m.ar.xi)
        Z = zeros(n, N)
        for t in 1:N
            Z[:, t] .= draw_eta(m) .- m.ar.mu_eta
        end
        for i in 1:n
            r, g0 = arma21_acf(phi[1, i], phi[2, i], theta[i], 20)
            @test acf(Z[i, :], [1, 2, 5, 10, 20]) ≈ r[[2, 3, 6, 11, 21]] atol = 0.02
            @test var(Z[i, :]) ≈ S[i, i] * g0 rtol = 0.05
        end
        # the innovations, by inverting the recursion from the warm-start state, have covariance Σ_ξ
        X = zeros(n, N)
        for t in 1:N
            X[:, t] .= Z[:, t] .- phi[1, :] .* z1 .- phi[2, :] .* z2 .- theta .* x0
            z2, z1, x0 = z1, Z[:, t], X[:, t]
        end
        @test cov(X; dims = 2) ≈ S atol = 2e-4
        @test maximum(abs, X[:, end] .- m.ar.xi) < 1e-12        # the state's ξ is the last innovation
    end
end

@testitem "V104 ARMA warm start: the Kalman filter of the realised residual; first step; fallback" default_imports = false setup = [LinRegARMA] begin
    using Test, Random, Statistics, LinearAlgebra
    using .LinRegARMA: synth_file, qstar_path, new_closure, realised, arma_filter, get_next_item_timeseries,
                       AR_BURNIN
    mktempdir() do d
        f = joinpath(d, "arma.jld2")
        n, h, nw = 3, 2, 60
        phi = [1.6 0.3 1.2; -0.62 0.0 -0.34]
        theta = [-0.9, 0.14, 0.9999]                        # the last one: |θ| at the fit's bound
        S = Matrix(0.01I, 3, 3)
        s = synth_file(f; n, h, phi, S_xi = S, theta)
        spin = 0.05 .* randn(Xoshiro(9), n, nw)
        Q = qstar_path(n, nw + 5)
        m = new_closure(f, 1, n, h, spin)
        z = realised(m, s, Q, spin)
        @test m.ar.nz[] == 2
        @test m.ar.z[:, 1] ≈ z[:, nw] rtol = 1e-12
        @test m.ar.z[:, 2] ≈ z[:, nw - 1] rtol = 1e-12
        for i in 1:n
            mm, vv = arma_filter(z[i, (h + 1):nw], phi[1, i], phi[2, i], theta[i])   # rows with a full history
            @test m.ar.xi[i] ≈ mm[end] rtol = 1e-10
            @test m.ar.xiv[i] ≈ vv[end] rtol = 1e-10
        end
        @test m.ar.xiv[1] < 1e-4 && m.ar.xiv[2] < 1e-40     # converged where |θ| is inside
        @test 0.01 < m.ar.xiv[3] < 0.05                      # θ ≈ 1: v ≈ 1 / (steps filtered)
        # converged = the inverse filter from ξ = 0 (θ = -0.9: 0.9^56 ≈ 3e-3 of the start, which is 0 here)
        for i in 1:2
            x = 0.0
            zz = z[i, (h + 1):nw]
            for t in 3:length(zz)
                x = zz[t] - phi[1, i] * zz[t - 1] - phi[2, i] * zz[t - 2] - theta[i] * x
            end
            @test abs(m.ar.xi[i] - x) < 0.02 * std(zz)
        end
        @test rand(m.rng) === rand(Xoshiro(1))              # the replay drew nothing
        # the first forecast continues from the warm state: z = φ1 z0 + φ2 z-1 + θ m + ξ
        m2 = new_closure(f, 1, n, h, spin)
        for t in 1:nw
            get_next_item_timeseries(m2, Q[:, t])
        end
        z0, zm1, x0 = copy(m2.ar.z[:, 1]), copy(m2.ar.z[:, 2]), copy(m2.ar.xi)
        get_next_item_timeseries(m2, Q[:, nw + 1])
        xi = rand(Xoshiro(1), m2.ar.xi_distr)
        @test m2.ar.z[:, 1] ≈ phi[1, :] .* z0 .+ phi[2, :] .* zm1 .+ theta .* x0 .+ xi rtol = 1e-12
        @test m2.ar.xi == xi
        # fallback (warm-up h + 1): ξ zeroed, then AR_BURNIN + 1 draws, as the AR path
        m3 = new_closure(f, 1, n, h, spin[:, 1:(h + 1)])
        for t in 1:(h + 2)
            get_next_item_timeseries(m3, Q[:, t])
        end
        r = Xoshiro(1); zz = zeros(n, 2); x = zeros(n)
        for _ in 1:(AR_BURNIN + 1)
            e = rand(r, m3.ar.xi_distr)
            zn = phi[1, :] .* zz[:, 1] .+ phi[2, :] .* zz[:, 2] .+ e .+ theta .* x
            zz = [zn zz[:, 1]]; x = e
        end
        @test m3.ar.z ≈ zz rtol = 1e-10
        @test rand(m3.rng) === rand(r)
    end
end

@testitem "V104 the gate zeroes dQ but advances the ARMA state; malformed ar_theta refused" default_imports = false setup = [LinRegARMA] begin
    using Test, Random, LinearAlgebra, JLD2
    using .LinRegARMA: synth_file, qstar_path, new_closure, get_next_item_timeseries, load_ar_residual
    mktempdir() do d
        f = joinpath(d, "arma.jld2")
        n, h, nw = 3, 2, 10
        phi = [0.8 0.5 0.3; 0.1 0.0 0.0]
        S = Matrix(0.01I, 3, 3)
        s = synth_file(f; n, h, phi, S_xi = S, theta = [-0.5, 0.3, -0.9])
        spin = 0.05 .* randn(Xoshiro(9), n, nw)
        gated = [15, 16, 30]
        Qg, Qu = qstar_path(n, 60; gate_at = gated), qstar_path(n, 60)
        a, b = new_closure(f, 5, n, h, spin), new_closure(f, 5, n, h, spin)
        for t in 1:60
            dg = get_next_item_timeseries(a, Qg[:, t])
            get_next_item_timeseries(b, Qu[:, t])
            t in gated && @test all(dg .== 0)
            t > nw && @test a.ar.z == b.ar.z && a.ar.xi == b.ar.xi
        end
        @test rand(a.rng) === rand(b.rng)
        # malformed
        g = joinpath(d, "plain.jld2")
        synth_file(g; n, h, phi, S_xi = S)
        for (k, v) in (("ar_theta", [0.5, 1.0, 0.0]), ("ar_theta", [0.5, 0.2]), ("ar_theta", [NaN, 0.0, 0.0]),
                       ("ar_theta", [-1.2, 0.0, 0.0]))
            bad = joinpath(d, "bad.jld2"); cp(g, bad; force = true)
            jldopen(fh -> (fh[k] = v), bad, "a+")
            @test_throws ErrorException load_ar_residual(bad, s.stoch_distr)
        end
        # ar_theta without ar_phi
        bad = joinpath(d, "bad2.jld2")
        jldopen(bad, "w") do fh
            fh["ar_theta"] = zeros(3)
        end
        @test_throws ErrorException load_ar_residual(bad, s.stoch_distr)
    end
end

@testitem "V104 arma_fit: autocovariances, ACF recovery, box and candidates" default_imports = false setup = [LinRegARMA] begin
    using Test, Random, Statistics, LinearAlgebra
    using .LinRegARMA: arma21_acov, arma21_acf, arma21_ls, arma21_ok, arma_filter, ARMA_THETA, acf
    # closed form = the Lyapunov solve of the state-space form (Harvey: T = [φ1 1; φ2 0], R = [1; θ])
    for (a, b, t) in ((1.6, -0.62, -0.9), (0.3, 0.0, 0.14), (1.2, -0.34, 0.0), (0.5, -0.9, -0.5), (1.57, -0.64, 0.99))
        T = [a 1.0; b 0.0]; Rv = [1.0, t]
        P = reshape((I(4) - kron(T, T)) \ vec(Rv * Rv'), 2, 2)
        g = [(T^k * P)[1, 1] for k in 0:2]
        @test collect(arma21_acov(a, b, t)) ≈ g rtol = 1e-10
    end
    # against a simulation
    rng = Xoshiro(4); N = 400_000; a, b, t = 1.6, -0.62, -0.9
    e = randn(rng, N + 2000); y = zeros(N + 2000)
    for k in 3:length(y)
        y[k] = a * y[k - 1] + b * y[k - 2] + e[k] + t * e[k - 1]
    end
    y = y[2001:end]
    r, g0 = arma21_acf(a, b, t, 50)
    @test var(y) ≈ g0 rtol = 0.05
    @test acf(y, [1, 5, 20, 50]) ≈ r[[2, 6, 21, 51]] atol = 0.02
    # recovery from an exact ACF inside the box, and the box respected
    for (a, b, t) in ((1.6094, -0.6248, -0.8989), (1.6349, -0.6462, -0.9215), (0.4512, -0.0468, 0.0), (0.9, 0.0, -0.3),
                      (0.9967, -0.001, -0.9999))         # a near-unit pole nearly cancelled, θ at the box's end
        p1, p2, th, sse = arma21_ls(arma21_acf(a, b, t, 100)[1]; L = 100)
        @test sse < 1e-12
        @test arma21_acf(p1, p2, th, 100)[1] ≈ arma21_acf(a, b, t, 100)[1] atol = 1e-6
    end
    rpos = arma21_acf(1.07, -0.21, 0.9999, 100)[1]                 # a θ > 0 ACF: the fit stays at θ ≤ 0
    p1, p2, th, sse = arma21_ls(rpos; L = 100)
    @test ARMA_THETA[1] <= th <= ARMA_THETA[2] && arma21_ok(p1, p2, th, ARMA_THETA)
    @test p1 >= 0 && p2 <= 0
    # an extra candidate is never beaten by a worse fit
    p1, p2, th, sse = arma21_ls(rpos; L = 100, extra = [(1.2, -0.32, 0.0)])
    w = 2:101
    @test sse <= sum(abs2, arma21_acf(1.2, -0.32, 0.0, 100)[1][w] .- rpos[w]) + 1e-15
    # the filter: with v → 0 it is the inverse filter, and its residual is the innovation on simulated data
    m, v = arma_filter(y[1:5000], a, b, t)
    @test maximum(abs, m[4000:5000] .- e[2000 .+ (4000:5000)]) < 1e-6
end
