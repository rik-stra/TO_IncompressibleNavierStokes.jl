# V99 -- the EMR offline gate (card `analysis/cards/emr.md`, script `analysis/emr_offline.jl`). Added 2026-11-11.
#
# What is pinned, each against an answer known before the code runs:
#   * the filter algebra (`fir_*`) against the same operations on an explicit series;
#   * `fir_cov` against circular lagged covariances, where the identity is exact;
#   * `block_lagsums` / `block_moments`: all blocks = the biased lagged covariances of `resid_lagcov` (+ the noise part);
#     a repeated block is that block's own moments; `centre` subtracts ū ū';
#   * `fit_emr`: its filters are `emr_filters` of its levels; without x and with p levels it IS the least-squares VAR(p)
#     (the levels' spans nest); for white input every level explains half its increment (R² = 1/2, KCG App. A); on a long
#     simulation of a known one-level EMR with an exogenous x it recovers the level (two levels are not recoverable one
#     by one: see the item);
#   * `emr_to_arx`: the ARX it reads off the last filter regenerates the simulated EMR path exactly, with the same ξ;
#     the last filter applied to the series IS ξ;
#   * `arx_pred_err`: k = 1 gives ξ; k > 1 equals the deterministic forecast from the true past and the recorded x;
#   * `arx_lagcov` against a direct Lyapunov solve (kron) and against `ar_lagcov` for a diagonal AR(2); `lrv_of` against
#     the AR(1) closed form; `arx_gain` against the steady state of a constant x.
#
# As `test_noise_ar.jl`: the script loads RikFlow and the record at top level, so the named top-level definitions are
# evaluated from the files' own text.

@testmodule EMR begin
    using LinearAlgebra
    using Statistics
    using Random
    using Printf

    const RFDIR = normpath(joinpath(@__DIR__, ".."))

    function defined_name(e)
        e isa Expr || return nothing
        if e.head === :macrocall && e.args[1] == GlobalRef(Core, Symbol("@doc"))
            return defined_name(e.args[end])
        elseif e.head === :const
            a = e.args[1]
            return a isa Expr && a.head === :(=) && a.args[1] isa Symbol ? a.args[1] : nothing
        elseif e.head === :function || (e.head === :(=) && e.args[1] isa Expr)
            s = e.args[1]
            while s isa Expr && s.head in (:where, :(::))
                s = s.args[1]
            end
            return s isa Expr && s.head === :call && s.args[1] isa Symbol ? s.args[1] : nothing
        end
        return nothing
    end

    "As `test_noise_ar.jl`'s: evaluate the named top-level definitions of `file` into `mod`, nothing else."
    function defs_from!(mod::Module, file::AbstractString, names)
        want = Set(Symbol.(names))
        found = Set{Symbol}()
        lnn = LineNumberNode(1, Symbol(file))
        for e in Meta.parseall(read(file, String); filename = file).args
            e isa LineNumberNode && (lnn = e; continue)
            n = defined_name(e)
            n in want || continue
            Core.eval(mod, Expr(:toplevel, lnn, e))
            push!(found, n)
        end
        isempty(setdiff(want, found)) ||
            error("defs_from!: $(sort(collect(setdiff(want, found)))) not defined at top level of $file")
        return mod
    end

    const TOOLS = joinpath(RFDIR, "exp_square_HIT", "tools")
    defs_from!(@__MODULE__, joinpath(TOOLS, "lrs_noise_ar_variant.jl"), (:ar_lagcov, :lagcov))
    defs_from!(@__MODULE__, joinpath(RFDIR, "analysis", "emr_offline.jl"),
               (:fir, :fir_span, :fir_hi, :fir_shift, :fir_mul, :fir_pad, :fir_add, :fir_vcat, :fir_cov, :fir_apply,
                :fit_emr, :emr_filters, :emr_to_arx, :arx_pred_err, :arx_companion, :lyap_doubling, :arx_lagcov, :lrv_of,
                :arx_gain, :emr_state, :psd_keep_trace, :lyap_level_noise, :block_lagsums, :block_moments))

    "The biased lagged covariances (1/N) Σ_{t>l} u_t u_{t-l}' of a series U (N × d), l = 0..L."
    lagcovs(U, L) = [U[(l + 1):end, :]' * U[1:(end - l), :] ./ size(U, 1) for l in 0:L]

    "Circular lagged covariances (1/N) Σ_t u_t u_{(t-l) mod N}'."
    circ_lagcovs(U, L) = [U' * circshift(U, l) ./ size(U, 1) for l in 0:L]

    "The filter applied circularly: y_t = Σ_i W_i u_{(t+lo+i-1) mod N}."
    function circ_apply(F, U)
        N, d = size(U)
        Y = zeros(N, size(F.W, 1))
        for i in 1:fir_span(F, d)
            Y .+= circshift(U, -(F.lo + i - 1)) * F.W[:, ((i - 1) * d + 1):(i * d)]'
        end
        return Y
    end

    "A random filter with `n` outputs on d components, offsets lo..hi."
    rand_fir(rng, n, d, lo, hi) = fir(lo, randn(rng, n, d * (hi - lo + 1)))

    """
    Simulate the EMR with levels `L` (level m: nq × (m+1) nq, [x; r_0; …; r_{m-1}]): T steps, x an AR(1) (φ_x) per
    component, ξ ~ N(0, Q). Returns U = [x e] (T × 2nq) and ξ (ξ[t] drives r_{p-1,t+1}).
    """
    function sim_emr(L, Q, T, rng; phix = 0.95, burn = 2000)
        p, nq = length(L), size(Q, 1)
        Tt = T + burn
        x = zeros(Tt, nq)
        for t in 2:Tt
            x[t, :] .= phix .* x[t - 1, :] .+ sqrt(1 - phix^2) .* randn(rng, nq)
        end
        cQ = cholesky(Symmetric(Q)).L
        xi = permutedims(cQ * randn(rng, nq, Tt))
        r = [zeros(nq) for _ in 1:p]
        e = zeros(Tt, nq)
        for t in 1:Tt
            e[t, :] .= r[1]
            rn = similar.(r)
            for m in 1:p
                z = vcat(x[t, :], r[1:m]...)
                rn[m] = r[m] .+ L[m] * z .+ (m < p ? r[m + 1] : xi[t, :])
            end
            r = rn
        end
        keep = (burn + 1):Tt
        return hcat(x[keep, :], e[keep, :]), xi[keep, :]
    end

    "A stable two-level EMR on nq = 3 with an exogenous restoring term."
    function true_levels(nq)
        L1 = hcat(-0.02 .* Matrix(1.0I, nq, nq) .+ 0.003 .* ones(nq, nq), -0.3 .* Matrix(1.0I, nq, nq))
        L2 = hcat(0.01 .* Matrix(1.0I, nq, nq), 0.05 .* Matrix(1.0I, nq, nq), -0.6 .* Matrix(1.0I, nq, nq) .+ 0.02)
        return [L1, L2]
    end
end

@testitem "V99 fir algebra: add, shift, mul, vcat, pad on an explicit series" default_imports = false setup = [EMR] begin
    using Test, LinearAlgebra, Random
    using .EMR: fir, fir_add, fir_shift, fir_mul, fir_vcat, fir_pad, fir_apply, fir_hi, rand_fir
    rng = Xoshiro(1)
    d, N = 4, 300
    U = randn(rng, N, d)
    F, H = rand_fir(rng, 2, d, -1, 2), rand_fir(rng, 2, d, 0, 4)
    rows(f) = fir_apply(f, U)[1]
    val(f) = fir_apply(f, U)[2]
    r = intersect(rows(F), rows(H))
    pick(f) = val(f)[indexin(collect(r), collect(rows(f))), :]
    S = fir_add(F, H, d; a = 2.0, b = -0.5)
    @test pick(S) ≈ 2 .* pick(F) .- 0.5 .* pick(H) atol = 1e-12
    @test fir_hi(S, d) == 4 && S.lo == -1
    # y_t = Σ W_i u_{t+lo+i-1}: one unit tap reads the series at that offset
    E2 = fir(2, Matrix(1.0I, d, d))
    t, Y = fir_apply(E2, U)
    @test Y == U[collect(t) .+ 2, :]
    # shift by s reads s steps later
    tF, YF = fir_apply(F, U)
    tS, YS = fir_apply(fir_shift(F, 3), U)
    @test YS ≈ YF[indexin(collect(tS) .+ 3, collect(tF)), :]
    A = randn(rng, 3, 2)
    @test val(fir_mul(A, F)) ≈ val(F) * A'
    V = fir_vcat([F, H], d)
    @test pick(V) ≈ hcat(pick(F), pick(H))
    P = fir_pad(F, d, -3, 5)                           # zero taps added: the same output where both are defined
    @test fir_hi(P, d) == 5 && P.lo == -3
    rp = intersect(rows(F), rows(P))
    @test val(P)[indexin(collect(rp), collect(rows(P))), :] ≈ val(F)[indexin(collect(rp), collect(rows(F))), :]
    @test_throws ErrorException fir_pad(F, d, 0, 5)
end

@testitem "V99 fir_cov is exact against circular lagged covariances" default_imports = false setup = [EMR] begin
    using Test, LinearAlgebra, Random
    using .EMR: fir_cov, circ_lagcovs, circ_apply, rand_fir
    rng = Xoshiro(2)
    d, N = 5, 400
    U = randn(rng, N, d) .+ 0.3 .* circshift(randn(rng, N, d), 1)
    G = circ_lagcovs(U, 12)
    for (lf, hf, lh, hh) in ((0, 0, 0, 0), (-2, 3, 0, 5), (1, 4, -3, -1), (-5, 0, 2, 6))
        F, H = rand_fir(rng, 3, d, lf, hf), rand_fir(rng, 2, d, lh, hh)
        @test fir_cov(G, F, H) ≈ circ_apply(F, U)' * circ_apply(H, U) ./ N rtol = 1e-11
    end
    @test_throws ErrorException fir_cov(G[1:3], rand_fir(rng, 1, d, 0, 5), rand_fir(rng, 1, d, 0, 0))
end

@testitem "V99 block moments: all blocks = the biased lagged covariances (+ noise); repeats; centring" default_imports = false setup = [EMR] begin
    using Test, LinearAlgebra, Random, Statistics
    using .EMR: block_lagsums, block_moments, lagcovs
    rng = Xoshiro(3)
    N, d, L = 1037, 4, 7
    U = randn(rng, N, d) .+ 0.5
    B = block_lagsums(U, L, 100)
    @test length(B.n) == 10 && sum(B.n) == N && B.n[end] == 137
    noise = [l < 2 ? randn(rng, d, d) : zeros(d, d) for l in 0:L]
    G = block_moments(B, 1:10, noise)
    Gd = lagcovs(U, L)
    @test all(G[l + 1] ≈ Gd[l + 1] .+ noise[l + 1] for l in 0:L)
    ub = vec(mean(U; dims = 1))
    Gc = block_moments(B, 1:10, noise; centre = true)
    @test all(Gc[l + 1] ≈ Gd[l + 1] .+ noise[l + 1] .- ub * ub' for l in 0:L)
    # a block drawn twice weighs as itself: its own lagged products over its own rows
    z = [zeros(d, d) for _ in 0:L]
    G3 = block_moments(B, [3, 3], z)
    r = B.edges[3]
    @test all(G3[l + 1] ≈ U[r, :]' * U[r .- l, :] ./ length(r) for l in 0:L)
end

@testitem "V99 fit_emr: filters = emr_filters(levels); no x = the least-squares VAR(p); white input R² = 1/2" default_imports = false setup = [EMR] begin
    using Test, LinearAlgebra, Random
    using .EMR: fit_emr, emr_filters, lagcovs, sim_emr, true_levels, fir_cov, fir, fir_vcat
    rng = Xoshiro(4)
    nq = 3
    U, _ = sim_emr(true_levels(nq), Matrix(Symmetric(0.01 .* (I + 0.3 .* ones(nq, nq)))), 20_000, rng)
    G = lagcovs(U, 8)
    for p in 1:3, exog in (true, false)
        f = fit_emr(G, nq; p, exog, ridge = 0.0)
        Fl = emr_filters(f.L, nq; exog)
        @test all(Fl[m].lo == f.F[m].lo && Fl[m].W ≈ f.F[m].W for m in 1:(p + 1))
        # least squares: the last level is orthogonal to every regressor of its level
        Fx = fir(0, hcat(Matrix(1.0I, nq, nq), zeros(nq, nq)))
        Z = fir_vcat(exog ? vcat([Fx], f.F[1:p]) : f.F[1:p], 2nq)
        @test maximum(abs, fir_cov(G, f.F[end], Z)) < 1e-12 * maximum(abs, fir_cov(G, Z, Z))
    end
    # without x, p levels = the joint least squares of e_{t+p} on [e_{t+p-1}; …; e_t] (block Toeplitz normal equations)
    ee(l) = (g = l >= 0 ? G[l + 1] : permutedims(G[1 - l]); g[(nq + 1):end, (nq + 1):end])
    for p in 1:3
        f = fit_emr(G, nq; p, exog = false, ridge = 0.0)
        Ryw = reduce(hcat, [ee(j) for j in 1:p])                              # E[e_{t+p} e_{t+p-j}']
        T = reduce(vcat, [reduce(hcat, [ee(jp - j) for jp in 1:p]) for j in 1:p])   # E[e_{t+p-j} e_{t+p-jp}']
        Phi = Ryw / T
        @test reduce(hcat, f.arx.Phi) ≈ Phi rtol = 1e-8
        @test all(iszero, reduce(hcat, f.arx.Psi))
    end
    # white e, x independent white: each level's increment is half explained (KCG App. A's signature)
    Gw = [l == 0 ? Matrix(1.0I, 2nq, 2nq) : zeros(2nq, 2nq) for l in 0:6]
    fw = fit_emr(Gw, nq; p = 3, exog = true)
    @test all(all(r .≈ 0.5) for r in fw.R2)
end

@testitem "V99 a known two-level EMR: the fit recovers it; its ARX regenerates the path; ξ and the k-step errors" default_imports = false setup = [EMR] begin
    using Test, LinearAlgebra, Random
    using .EMR: fit_emr, emr_filters, emr_to_arx, arx_pred_err, fir_apply, lagcovs, sim_emr, true_levels
    rng = Xoshiro(5)
    nq = 3
    Lt = true_levels(nq)
    Q = Matrix(Symmetric(0.01 .* (I + 0.3 .* ones(nq, nq))))
    U, xi = sim_emr(Lt, Q, 400_000, rng)
    x, e = U[:, 1:nq], U[:, (nq + 1):end]
    # the ARX read off the TRUE levels regenerates the path from its first p values, with the same ξ
    p = 2
    F = emr_filters(Lt, nq)
    arx = emr_to_arx(F[end], nq, p)
    eg = copy(e)
    for t in 1:(size(e, 1) - p)
        eg[t + p, :] .= sum(arx.Phi[j] * eg[t + p - j, :] .+ arx.Psi[j] * x[t + p - j, :] for j in 1:p) .+ xi[t, :]
    end
    @test maximum(abs, eg .- e) < 1e-9 * maximum(abs, e)
    # the last filter applied to the series is ξ; the one-step prediction error at τ is ξ_{τ+1-p}
    t, Xi = fir_apply(F[end], U)
    @test Xi ≈ xi[t, :] atol = 1e-12
    t1, E1 = fir_apply(arx_pred_err(merge(arx, (; Q)), nq, 1), U)
    @test E1 ≈ xi[t1 .+ (1 - p), :] atol = 1e-12
    # k steps: the deterministic forecast from the true past and the recorded x
    k = 7
    tk, Ek = fir_apply(arx_pred_err(merge(arx, (; Q)), nq, k), U)
    for τ in (tk[1], tk[100], tk[end])
        eh = Dict(j => e[τ + j, :] for j in (1 - p):0)
        for j in 1:k
            eh[j] = sum(arx.Phi[i] * eh[j - i] .+ arx.Psi[i] * x[τ + j - i, :] for i in 1:p)
        end
        @test Ek[τ - tk[1] + 1, :] ≈ e[τ + k, :] .- eh[k] atol = 1e-12
    end
    # recovery. One level: Δe_{t+1} = L_1 [x_t; e_t] + ξ_t with ξ_t a fresh innovation, so least squares is consistent
    # (sampling error ~ 1/√T). Two levels with an exogenous x are NOT recovered level by level (level 1's regressors miss
    # r_{1,t}, which correlates with e_t): measured 0.2 off on 400k steps, 2026-11-11. The fit's own identities are pinned
    # above and in the previous item; the gate reads the ARX the fit implies, not the levels one by one.
    L1 = [Lt[1]]
    U1, _ = sim_emr(L1, Q, 400_000, Xoshiro(15))
    f = fit_emr(lagcovs(U1, 4), nq; p = 1, exog = true, ridge = 0.0)
    @test maximum(abs, f.L[1][:, (nq + 1):end] .- L1[1][:, (nq + 1):end]) < 0.01
    @test maximum(abs, f.L[1][:, 1:nq] .- L1[1][:, 1:nq]) < 0.002            # the x-block, the gate's quantity
    @test maximum(abs, f.Q .- Q) < 0.03 * maximum(diag(Q))
end

@testitem "V99 arx_lagcov (Lyapunov), lrv_of, arx_gain against closed forms and direct solves" default_imports = false setup = [EMR] begin
    using Test, LinearAlgebra, Random
    using .EMR: arx_lagcov, arx_companion, lyap_doubling, lrv_of, arx_gain, ar_lagcov
    rng = Xoshiro(6)
    n = 3
    Phi = [0.5 .* Matrix(1.0I, n, n) .+ 0.05 .* randn(rng, n, n), -0.2 .* Matrix(1.0I, n, n) .+ 0.05 .* randn(rng, n, n)]
    Q = Matrix(Symmetric(I + 0.2 .* ones(n, n)))
    arx = (; Phi, Psi = [zeros(n, n), zeros(n, n)], Q)
    s = arx_lagcov(arx, 10)
    A = arx_companion(Phi)
    Qc = zeros(2n, 2n)
    Qc[1:n, 1:n] .= Q
    P = reshape((I - kron(A, A)) \ vec(Qc), 2n, 2n)
    @test s.G[1] ≈ P[1:n, 1:n] rtol = 1e-10
    @test s.G[2] ≈ Phi[1] * s.G[1] .+ Phi[2] * permutedims(s.G[2]) rtol = 1e-10        # Yule-Walker, lag 1
    @test s.G[4] ≈ Phi[1] * s.G[3] .+ Phi[2] * s.G[2] rtol = 1e-10
    @test lyap_doubling(A, Qc) ≈ P rtol = 1e-10
    # a diagonal AR(2): ar_lagcov's
    ph = [0.6 1.2 0.3; -0.1 -0.4 0.0]
    ad = (; Phi = [Matrix(Diagonal(ph[1, :])), Matrix(Diagonal(ph[2, :]))], Psi = [zeros(n, n), zeros(n, n)], Q)
    Ga = ar_lagcov(ph, Q, 30)
    sd = arx_lagcov(ad, 30)
    @test all(sd.G[k] ≈ Ga[k] for k in 1:31)
    # AR(1): lrv = 1 + 2 Σ_{k=1}^{K} φ^k
    a1 = (; Phi = [Matrix(Diagonal([0.9, 0.5, 0.0]))], Psi = [zeros(n, n)], Q = Matrix(1.0I, n, n))
    @test lrv_of(arx_lagcov(a1, 200).G) ≈ [1 + 2 * sum(f^k for k in 1:200) for f in (0.9, 0.5, 0.0)] rtol = 1e-10
    # unstable: no covariance
    @test arx_lagcov((; Phi = [1.01 .* Matrix(1.0I, n, n)], Psi = [zeros(n, n)], Q), 3).G === nothing
    # the steady state of a constant x
    Psi = [0.1 .* randn(rng, n, n), 0.1 .* randn(rng, n, n)]
    ax = (; Phi, Psi, Q)
    x0 = randn(rng, n)
    e = [zeros(n), zeros(n)]
    for _ in 1:2000
        push!(e, Phi[1] * e[end] .+ Phi[2] * e[end - 1] .+ (Psi[1] .+ Psi[2]) * x0)
    end
    @test arx_gain(ax) * x0 ≈ e[end] rtol = 1e-10
end

@testitem "V99 emr_state = the ARX's dynamics; the Lyapunov level noise is the least-squares one without x (Yule-Walker); PSD projection" default_imports = false setup = [EMR] begin
    using Test, LinearAlgebra, Random
    using .EMR: fit_emr, emr_state, emr_filters, emr_to_arx, arx_companion, arx_lagcov, lyap_level_noise, psd_keep_trace,
                lagcovs, sim_emr, true_levels, fir_apply
    rng = Xoshiro(8)
    nq = 3
    Lt = true_levels(nq)
    Q = Matrix(Symmetric(0.01 .* (I + 0.3 .* ones(nq, nq))))
    U, xi = sim_emr(Lt, Q, 50_000, rng)
    # the state space regenerates the hidden states the filters read off the series
    st = emr_state(Lt, nq)
    F = emr_filters(Lt, nq)
    S = reduce(hcat, [fir_apply(F[m], U)[2][1:1000, :] for m in 1:2])        # rows t: [r_0; r_1] at t
    @test maximum(maximum(abs, S[t + 1, :] .- (st.A * S[t, :] .+ st.B * U[t, 1:nq] .+ [zeros(nq); xi[t, :]])) for t in 1:999) < 1e-10
    @test st.R[1] ≈ I + Lt[1][:, (nq + 1):(2nq)] && st.R[2] ≈ I + Lt[2][:, (2nq + 1):(3nq)]
    # the same eigenvalues as the ARX companion (one system, two coordinates), fitted model too
    G = lagcovs(U, 8)
    for exog in (true, false), p in 1:3
        f = fit_emr(G, nq; p, exog)
        ev1 = sort(abs.(eigvals(emr_state(f.L, nq; exog).A)))
        ev2 = sort(abs.(eigvals(arx_companion(f.arx.Phi))))
        @test ev1 ≈ ev2 rtol = 1e-8
    end
    # without x the fit is Yule-Walker: its stationary covariance is the data's, so the Lyapunov noise IS the one-step one
    for p in 1:3
        f = fit_emr(G, nq; p, exog = false)
        ly = lyap_level_noise(f, G)
        @test ly.Qraw ≈ f.Q rtol = 1e-8
        @test ly.offrel < 1e-8
        g = arx_lagcov(f.arx, 1)
        @test g.G[1] ≈ G[1][(nq + 1):end, (nq + 1):end] rtol = 1e-8
    end
    # PSD projection: a PSD matrix is kept; an indefinite one becomes PSD with its trace
    P = Matrix(Symmetric(randn(rng, 4, 4) |> A -> A * A'))
    @test psd_keep_trace(P) ≈ P
    Qi = Matrix(Symmetric([2.0 1.5 0; 1.5 0.5 0; 0 0 1.0]))
    @test minimum(eigvals(Qi)) < 0
    Pq = psd_keep_trace(Qi)
    @test minimum(eigvals(Symmetric(Pq))) > -1e-12 && tr(Pq) ≈ tr(Qi)
end
