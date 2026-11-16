# V100 -- noise on the initial history of a LinReg member (2026-11-11, card analysis/cards/histnoise.md).
#
# `LinReg`'s optional `hist_eta` puts the window draws of training (paper Eq. window noise, anchored at the
# prediction step) on the history once, at the end of the replay; `tools/d6_lib.jl` draws them
# (`hist_noise_eta`, `hist_noise_seed`) and `tools/run_d6.jl` passes them in (`D6_HIST_NOISE`). Pinned:
#
#   * 🔴 Σ = 0 (`hist_eta = zeros`) is the clean closure bit for bit: outputs, history and RNG stream;
#   * the perturbation, in the regressor's scaled units, is training's window map times the draws
#     (`window_map`, `tools/lrs_noise_variant.jl`), and the first forecast correction moves by
#     D c dx exactly, with the member's own draw unchanged (the RNG is not consumed);
#   * the draws are N(0, D Σ D) per lag, independent across lags, from a stream apart from the member's;
#     on the deployed LinReg1_nt (where present) M (I ⊗ D Σ D) M' with Σ = cov(stoch_distr) is the file's
#     own training `noise_sigma_dx`, so the drawn Σ is the training Σ;
#   * an AR or scaled residual, a wrong size, and an unknown D6_HIST_NOISE are refused.

@testmodule HistNoise begin
    using LinearAlgebra
    using Random
    using JLD2
    const RF = normpath(joinpath(@__DIR__, ".."))
    include(joinpath(RF, "exp_square_HIT", "tools", "d6_lib.jl"))

    """
    Training's window map (`window_map`, tools/lrs_noise_variant.jl:55), for `n` QoIs: dx in the scaled
    regressor `[q*^n; q^{n-1}, q^{n-1*}; ...; 1]` per unit raw η^{n-j} of QoI i, column (j - 1) n + i.
    """
    function wmap(n, h, isg)
        M = zeros(n * (2h + 1) + 1, n * h)
        for j in 1:h, i in 1:n, k in 1:h
            q = n + 2(k - 1) * n + i
            k >= j + 1 && (M[q, (j - 1) * n + i] = -1 / isg[i])
            k >= j && (M[q + n, (j - 1) * n + i] = -1 / isg[i])
        end
        return M
    end
end

@testitem "V100 Σ = 0 on the initial history is the clean closure bit for bit" default_imports = false setup = [LinRegAR] begin
    using Test, Random
    using .LinRegAR: synth_file, qstar_path, drive, LinReg
    mktempdir() do d
        f = joinpath(d, "LinReg.jld2")
        for (n, h) in ((3, 2), (3, 5), (1, 1))
            s = synth_file(f; n, h)
            spin = 0.01 .* randn(Xoshiro(9), n, 12)
            Q = qstar_path(n, 80; gate_at = [40])
            for seed in (1, 77)
                a = LinReg(f, Xoshiro(seed), Array; q_hist = zeros(2n, h), spinnup_data = copy(spin))
                b = LinReg(f, Xoshiro(seed), Array; q_hist = zeros(2n, h), spinnup_data = copy(spin),
                           hist_eta = zeros(n, h))
                @test a.hist_eta === nothing && b.hist_eta == zeros(n, h)
                A, B = drive(a, Q), drive(b, Q)
                @test A == B && all(isfinite, A)
                @test a.q_hist == b.q_hist
                @test rand(a.rng) === rand(b.rng)
            end
        end
    end
end

@testitem "V100 the history draws are training's window noise; the member's draws are unchanged" default_imports = false setup = [LinRegAR, HistNoise] begin
    using Test, Random
    using .LinRegAR: synth_file, qstar_path, LinReg, get_next_item_timeseries
    using .HistNoise: wmap
    mktempdir() do d
        f = joinpath(d, "LinReg.jld2")
        for (n, h) in ((3, 4), (2, 1))
            s = synth_file(f; n, h)
            isg = vec(s.sc.sigma)
            nspin = 9
            spin = 0.01 .* randn(Xoshiro(2), n, nspin)
            Q = qstar_path(n, nspin + 3)
            E = 0.05 .* randn(Xoshiro(5), n, h)
            a = LinReg(f, Xoshiro(3), Array; q_hist = zeros(2n, h), spinnup_data = copy(spin))
            b = LinReg(f, Xoshiro(3), Array; q_hist = zeros(2n, h), spinnup_data = copy(spin), hist_eta = E)
            for t in 1:(nspin - 1)                       # before the last replayed step: no change yet
                get_next_item_timeseries(a, Q[:, t]); get_next_item_timeseries(b, Q[:, t])
                @test a.q_hist == b.q_hist
            end
            da = get_next_item_timeseries(a, Q[:, nspin]); db = get_next_item_timeseries(b, Q[:, nspin])
            @test da == db == spin[:, nspin]              # the replay is verbatim
            D = b.q_hist .- a.q_hist                      # 2n x h: rows 1:n q^{n-k}, n+1:2n q^{n-k*}
            @test all(iszero, D[1:n, 1])                  # q^{n-1} stays as replayed
            for k in 1:h                                  # each lag's dQ carries its own η once
                @test D[1:n, k] .- D[(n + 1):(2n), k] ≈ E[:, k] rtol = 1e-12
            end
            dx = [zeros(n); vec(vcat(D[1:n, :] ./ isg, D[(n + 1):(2n), :] ./ isg)); 0.0]
            @test dx ≈ wmap(n, h, isg) * vec(E) rtol = 1e-12
            # the first forecast step: the same draw, shifted by D c dx (to Float32 rounding of the scaled
            # level: the history path adds c x to the draw converted `.|> Float32`; the shift is ~1e-3)
            fa = get_next_item_timeseries(a, Q[:, nspin + 1]); fb = get_next_item_timeseries(b, Q[:, nspin + 1])
            @test maximum(abs, isg .* (s.c * dx)) > 1e-4
            @test isapprox(fb .- fa, isg .* (s.c * dx); atol = 1e-6)
            @test rand(a.rng) === rand(b.rng)
        end
    end
end

@testitem "V100 hist_noise_eta draws N(0, D Σ D) per lag from its own stream; LinReg1_nt's Σ is its training Σ" default_imports = false setup = [HistNoise] begin
    using Test, Random, LinearAlgebra, Statistics, JLD2, Distributions
    using .HistNoise: hist_noise_eta, hist_noise_seed, wmap
    A = randn(Xoshiro(1), 3, 3)
    S = A * A' / 3 + 0.5I
    osg = [2.0, 0.3, 50.0]
    L = cholesky(Symmetric(S)).L
    @test hist_noise_eta(S, osg, 5, Xoshiro(4)) ≈ osg .* (L * randn(Xoshiro(4), 3, 5)) rtol = 1e-14
    @test hist_noise_seed(12) == hist_noise_seed(12) && hist_noise_seed(12) != hist_noise_seed(13)
    @test hist_noise_seed(12) != UInt64(12)
    E = reduce(hcat, (vec(hist_noise_eta(S, osg, 2, Xoshiro(s))) for s in 1:40_000))
    C = cov(E; dims = 2)
    T = Diagonal(osg) * S * Diagonal(osg)
    sd = sqrt.(diag(C))
    @test maximum(abs, (C[1:3, 1:3] .- T) ./ (sd[1:3] * sd[1:3]')) < 0.03    # each lag: D Σ D
    @test maximum(abs, (C[4:6, 4:6] .- T) ./ (sd[4:6] * sd[4:6]')) < 0.03
    @test maximum(abs, C[1:3, 4:6] ./ (sd[1:3] * sd[4:6]')) < 0.03             # lags independent
    @test_throws ErrorException hist_noise_eta(S, osg[1:2], 2, Xoshiro(1))
    # the deployed closure (gitignored data; skipped on a clean clone)
    f = joinpath(HistNoise.RF, "exp_square_HIT", "output", "TO_LRS", "LinReg1_nt", "LinReg.jld2")
    if isfile(f)
        sdist, sc, h, Sdx = load(f, "stoch_distr", "scaling", "hist_len", "noise_sigma_dx")
        Sig = Matrix(cov(sdist))
        o = vec(sc.out_scaling.sigma)
        M = wmap(length(o), h, vec(sc.in_scaling.sigma))
        Sm = M * kron(Matrix(1.0I, h, h), Diagonal(o) * Sig * Diagonal(o)) * M'
        @test maximum(abs, Sm .- Sdx) <= 1e-10 * maximum(abs, Sdx)
        @info "V100 LinReg1_nt: M (I ⊗ D Σ D) M' = noise_sigma_dx, max rel $(maximum(abs, Sm .- Sdx) / maximum(abs, Sdx))"
    else
        @info "V100: no LinReg1_nt file, the training-Σ check is skipped"
    end
end

@testitem "V100 refusals: AR or scaled residual, wrong size, unknown D6_HIST_NOISE" default_imports = false setup = [LinRegAR, HistNoise] begin
    using Test, Random
    using .LinRegAR: synth_file, LinReg
    using .HistNoise: hist_noise_mode
    mktempdir() do d
        f = joinpath(d, "LinReg.jld2")
        synth_file(f; n = 3, h = 2, phi = [0.5 0.5 0.5; -0.2 -0.2 -0.2], S_xi = 0.01 * [1.0 0 0; 0 1 0; 0 0 1])
        @test_throws ErrorException LinReg(f, Xoshiro(1), Array; q_hist = zeros(6, 2), spinnup_data = zeros(3, 5),
                                           hist_eta = zeros(3, 2))
        synth_file(f; n = 3, h = 2)
        @test_throws ErrorException LinReg(f, Xoshiro(1), Array; q_hist = zeros(6, 2), spinnup_data = zeros(3, 5),
                                           hist_eta = zeros(3, 3))
        @test_throws ErrorException LinReg(f, Xoshiro(1), Array; q_hist = zeros(6, 2), spinnup_data = zeros(3, 5),
                                           hist_eta = fill(NaN, 3, 2))
    end
    withenv("D6_HIST_NOISE" => nothing) do
        @test hist_noise_mode() == "off"
    end
    for (v, w) in (("on", "on"), ("ZERO", "zero"), (" off ", "off"))
        withenv("D6_HIST_NOISE" => v) do
            @test hist_noise_mode() == w
        end
    end
    withenv("D6_HIST_NOISE" => "1") do
        @test_throws ErrorException hist_noise_mode()
    end
end
