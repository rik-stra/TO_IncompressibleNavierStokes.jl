# M1, an explicit noise memory on step 4's best mean (card analysis/cards/noise_memory_k1.md, 2026-11-13): k1a's deployed
# mean frozen, its white draws replaced by a diagonal AR(2) on its own draws, fitted to the residual given the noisy
# history at the fixed point (as q1, `lrs_noise_ar_variant.jl`, whose AR helpers are reused unchanged in module Q1).
#
#     julia --startup-file=no --project=. exp_square_HIT/tools/noise_memory_k1.jl [closure] [--paths R]
#
# (from lib/RikFlow; default closure LinReg1_nt_CNN_crps_nt_headcorr = k1a under output/TO_LSTM/step3/closures). No fit
# of the mean, no Lux: the EXPORTED closure (plain arrays, `cnn_window!`, Float64), as gen_owndraws.jl.
#
# The noise z (standardised target units) is the head's draw: z^n = Φ1 z^{n-1} + Φ2 z^{n-2} + ξ^n, ξ ~ N(0, Σ_ξ), Φ
# diagonal; k1a is φ = 0 with its head's Σ (learned sds, the correlation of S_noisy). A path of z over the record
# enters every later window through the anchored window noise (step3_innoise.jl), as online; the residual is
# e^n = y^n - m(x^n + dx^n), m the closure's deployed mean (skip included) and y^n the record's target in the same frame.
#
# Fit (the card): rows 1-10 TU with a full window, R paths (500-step burn-in, fixed standard normals, so the map is
# deterministic), Γ_k = mean over pairs of e_t e_{t-k}' (about zero; the noise has no mean), k = 0..20, pooled over the
# paths; φ, R by `Q1.ar_from_lagcov` (ar2_ls restricted φ1 ≥ 0, φ2 ≤ 0); the level by
#   (a) q1's rule: the AR's marginal variance = diag Γ_0;
#   (b) k1a's level: the AR's marginal variance = k1a's learned sd² (only φ and R iterate).
# Stop when φ repeats and Σ_ξ changes by < 1e-8 relative; a φ cycle is broken as q1's `fit_noise_ar` does.
#
# Report: the fixed point; the colour match (drawn ACF against the residual's, 1-10 and 10-100 TU); the long-run variance
# ratios; the response to own draws and the noisy error / drawn sd on 10-100 TU (3 paths, the step-5 seeds; k1a's white
# path must reproduce gen_owndraws.jl's CRN numbers); a short-lead spread proxy; the white-limit check against S_noisy.
# Writes output/TO_LSTM/step3/noise_memory/<closure>_m1.jld2 (both variants' φ, Σ_ξ, sd, LR).

using RikFlow
using JLD2, Printf, Statistics, LinearAlgebra, Random, Dates
const RF = RikFlow

# k1a's data frame (card step5_skips.md: SKIP = LinReg1_nt, the target centred at the data, as k1 was trained);
# checked against the closure's own input map and target scaling below
for (k, v) in (("RIKFLOW_MLP_SKIP", "LinReg1_nt"), ("RIKFLOW_MLP_SKIP_CENTER", "data"))
    old = strip(get(ENV, k, ""))
    isempty(old) || old == v || error("$k = $old; this tool sets $v (k1a's frame)")
    ENV[k] = v
end
include(joinpath(@__DIR__, "step3_data.jl"))
include(joinpath(@__DIR__, "step3_innoise.jl"))
const Q1P = joinpath(@__DIR__, "lrs_noise_ar_variant.jl")
@eval module Q1
include($Q1P)
end

const NAME = (a = filter(x -> !startswith(x, "--") && tryparse(Int, x) === nothing, ARGS); isempty(a) ? "LinReg1_nt_CNN_crps_nt_headcorr" : a[1])
const NPATH = (i = findfirst(==("--paths"), ARGS); i === nothing ? 8 : parse(Int, ARGS[i + 1]))
const LMAX = 20
const BURN = 500
const TOL = 1e-8
const CDIR = joinpath(TO_folder, "step3", "closures", NAME)
const CFILE = joinpath(CDIR, only(filter(f -> startswith(f, "StochLSTM_seed") && endswith(f, ".jld2"), readdir(CDIR))))
fit = RF.load_stochlstm(CFILE)
sp, w = fit.spec, fit.weights
RF.is_generator(sp) && error("$NAME is a generator; M1 is for a step-4 closure (a Gaussian emission)")
sp.emission === :constant || error("emission $(sp.emission): the head must be constant")
all(iszero, w.Wd) || error("Wd is not zero: the head's sd depends on the state")
hasproperty(fit.scaling, :ar_phi) && error("$NAME already carries ar_phi")
maximum(abs, Float64.(fit.scaling.input_map) .- P) < 1e-10 * maximum(abs, P) || error("the closure's input map is not step3_data.jl's")
maximum(abs, vec(fit.scaling.out_scaling.sigma) .- so) < 1e-10 * maximum(so) &&
    maximum(abs, vec(fit.scaling.out_scaling.mu) .- mo) < 1e-12 * maximum(abs, so) ||
    error("the closure's target scaling is not step3_data.jl's")
all(diff(cols) .== 1) || error("the record columns are not contiguous")
const N = length(cols)
const WsX = Float64.(w.Ws) * Xf                                         # the skip's prediction, standardised target
let b = (cfg.h + 1):50:N
    e = maximum(abs, WsX[:, b] .- skipq(cols[b]) ./ so) / maximum(abs, skipq(cols[b]) ./ so)
    e < 1e-8 || error("$NAME's skip map is not $(SKIP)'s (max rel. diff $e)")
end
const YF = Yf .+ WsX                                                    # the target in the closure's own frame
const SD0 = exp.(Float64.(vec(w.bd)))                                   # k1a's learned sds
const LR0 = Float64.(w.LR)
const S0 = Diagonal(SD0) * (LR0 * LR0') * Diagonal(SD0)                 # k1a's deployed Σ (target units)
const FR = findall(n -> cfg.train_range[1] <= n <= cfg.train_range[2], cols)
const FIT = FR[FR .> cfg.h]                                             # fit rows with a full window
all(diff(FIT) .== 1) || error("the fit rows are not contiguous")
const HOR = HO[HO .> cfg.h]
fmt(v; d = 3) = join((@sprintf("%.*f", d, x) for x in v), " ")

st = RF.LSTMState(sp, Float64)
"The closure's deployed mean (standardised target, skip included) at every column of the mapped inputs Z."
mean_at(Z) = reduce(hcat, [copy(RF.cnn_window!(st, w, sp, reshape(view(Z, :, b), :, 1))[1]) for b in axes(Z, 2)])
# the skip's response in this frame is Ws P dx; it must be step3_data's skip_dy
let dx = window_noise(0.1 .* randn(Xoshiro(3), nq, cfg.h, 7) .* so)
    e = maximum(abs, Float64.(w.Ws) * (P * dx) .- skip_dy(dx)) / maximum(abs, skip_dy(dx))
    e < 1e-8 || error("Ws P dx is not skip_dy (rel. $e)")
end

"A path of the AR (phi 2 x nq, innovation factor L) driven by the standard normals E (nq x (BURN + n)): the last n."
function ar_path(phi, L, E)
    z = zeros(nq, size(E, 2))
    p1, p2 = phi[1, :], phi[2, :]
    for t in axes(E, 2)
        z[:, t] .= L * view(E, :, t)
        t > 1 && (z[:, t] .+= p1 .* z[:, t - 1])
        t > 2 && (z[:, t] .+= p2 .* z[:, t - 2])
    end
    return z[:, (BURN + 1):end]
end
"Window noise (raw, nq x h x n) of a path `et` (target units, column b = record column cols[b], b = 1..n)."
function path_eta(et)
    n = size(et, 2)
    eta = zeros(nq, cfg.h, n)
    for b in (cfg.h + 1):n, j in 1:cfg.h
        eta[:, j, b] = so .* et[:, b - j]
    end
    return eta
end
"The mean on the noisy history at the columns `rows`, for the noise path `et` (columns 1..last(rows))."
noisy_mean(et, rows) = mean_at(Xf[:, rows] .+ P * window_noise(path_eta(et))[:, rows])
"Lagged second moments about zero Γ_k (k = 0..L) of residuals over contiguous columns, summed with their pair counts."
function lagmom!(acc, cnt, e)
    n = size(e, 2)
    for k in 0:LMAX
        acc[k + 1] .+= view(e, :, (k + 1):n) * view(e, :, 1:(n - k))'
        cnt[k + 1] += n - k
    end
end

const NFIT = last(FIT)
const EFIT = [randn(Xoshiro(20261113 + r), nq, BURN + NFIT) for r in 1:NPATH]   # fixed: common random numbers
"Γ_k of the residual given the noisy history on the fit rows, for the AR (phi, S), pooled over the paths."
function resid_lagcov(phi, S)
    L = Matrix(cholesky(Symmetric(S)).L)
    acc = [zeros(nq, nq) for _ in 0:LMAX]
    cnt = zeros(Int, LMAX + 1)
    for E in EFIT
        et = ar_path(phi, L, E)
        lagmom!(acc, cnt, YF[:, FIT] .- noisy_mean(et, FIT))
    end
    return [acc[k] ./ cnt[k] for k in eachindex(acc)]
end
"The AR's innovation covariance for a marginal variance s2 (per QoI) with the correlation R of `a`."
function level_S(a, s2)
    sx = sqrt.([Q1.ar_innovation_var(s2[i], a.p1[i], a.p2[i]) for i in 1:nq])
    return Matrix(Symmetric(Diagonal(sx) * a.R * Diagonal(sx)))
end
"One step of the map: (phi, S) -> the AR of the residual (variant :a or :b); `phifix` holds φ."
function fpmap(phi, S, variant; phifix = nothing)
    G = resid_lagcov(phi, S)
    a = Q1.ar_from_lagcov(G; L = LMAX, nonneg = true, phi = phifix)
    afree = phifix === nothing ? a : Q1.ar_from_lagcov(G; L = LMAX, nonneg = true)
    S2 = variant === :a ? a.S : level_S(a, SD0 .^ 2)
    return (; G, a, afree, phi2 = Matrix(a.phi), S2)
end
function solve(phi, S, variant; phifix = nothing, maxit = 60)
    seen = Matrix{Float64}[]
    steps = Float64[]
    traj = Any[]                       # (φ, marginal sd / k1a's) per iteration: what a runaway looks like
    for it in 1:maxit
        s = fpmap(phi, S, variant; phifix)
        push!(steps, maximum(abs, s.S2 .- S) / maximum(diag(S)))
        same = s.phi2 == phi
        push!(traj, (; phi = copy(s.phi2), sdr = sqrt.(diag(Q1.ar_lagcov(s.phi2, s.S2, 0)[1])) ./ SD0))
        @printf("    it %2d: phi1 %s | phi2 %s | dS %.2e | sd / k1a %s
", it, fmt(s.phi2[1, :]), fmt(s.phi2[2, :]), last(steps),
                fmt(last(traj).sdr; d = 2)); flush(stdout)
        k = findlast(==(s.phi2), seen)
        if !same && k !== nothing && length(steps) > 8
            return (; converged = true, cycle = [seen[k:end]; [copy(phi)]], S = s.S2, iterations = it, traj)
        end
        push!(seen, copy(phi))
        phi, S = s.phi2, s.S2
        if same && last(steps) < TOL
            fin = fpmap(phi, S, variant; phifix)
            return (; fin..., converged = true, phi, S, iterations = it, steps, traj, cycle = nothing, cycle_gaps = nothing,
                    fixed = (maximum(abs, fin.S2 .- S) / maximum(diag(S)), fin.afree.phi == phi))
        end
    end
    @printf("    ⚠️ no fixed point in %d iterations (last change %.2e)
", maxit, last(steps))
    return (; converged = false, phi, S, iterations = maxit, steps, traj, cycle = nothing, cycle_gaps = nothing)
end
function fixed_point(variant)
    r0 = solve(zeros(2, nq), Matrix(S0), variant)
    (!r0.converged || r0.cycle === nothing) && return r0
    obj(p, racf) = sum(sum(abs2, Q1.ar2_acf(p[1, i], p[2, i], LMAX)[2:end] .- racf[2:(LMAX + 1), i]) for i in 1:nq)
    cands = [solve(c, r0.S, variant; phifix = c) for c in r0.cycle]
    gaps = [obj(x.phi, x.a.racf) - obj(x.afree.phi, x.a.racf) for x in cands]
    best = cands[argmin(gaps)]
    for (c, g) in zip(r0.cycle, gaps)
        @printf("    cycle candidate: phi1 %s | phi2 %s | excess ACF objective %.3e
", fmt(c[1, :]; d = 4), fmt(c[2, :]; d = 4), g)
    end
    return merge(best, (; cycle = r0.cycle, cycle_gaps = gaps, iterations = r0.iterations + best.iterations))
end

# --- the white limit (the check): φ = 0 and k1a's Σ; the residual's correlation against S_noisy ---------------------
t0 = time()
@printf("M1 on %s: %d fit rows (1-10 TU), %d paths, burn-in %d, lags 0-%d\n", NAME, length(FIT), NPATH, BURN, LMAX)
G0w = resid_lagcov(zeros(2, nq), Matrix(S0))
# S_noisy (cnn_mean_fit.jl) is the residual under the INJECTED head, the CRPS head's diagonal Σ (no correlation)
G0d = resid_lagcov(zeros(2, nq), Matrix(Diagonal(SD0 .^ 2)))
let pr = joinpath(TO_folder, String(get(fit.extras, :run, "step3/skipnth_LinReg1_nt_crps_wd1_s1")), "pred.jld2")
    if isfile(pr)
        Sn = load(pr, "S_noisy")[1]
        c(S) = S ./ sqrt.(diag(S) * diag(S)')
        @printf("white limit: residual given white draws of the injected (diagonal) head, continuous paths, against S_noisy\n")
        @printf("  (4 independent windows per row): sd / S_noisy sd %s; max |Δ corr| %.3f (card: <= 0.05)\n",
                fmt(sqrt.(diag(G0d[1]) ./ diag(Sn))), maximum(abs, c(G0d[1]) .- c(Sn)))
        @printf("  with k1a's deployed (correlated) Σ instead: max |Δ corr| %.3f; sd / k1a's learned sd %s\n",
                maximum(abs, c(G0w[1]) .- c(Sn)), fmt(sqrt.(diag(G0w[1])) ./ SD0))
    else
        @printf("white limit: no %s; S_noisy check skipped\n", pr)
    end
    rho = [G0w[k + 1][i, i] / G0w[1][i, i] for k in (1, 2, 5, 10, 20), i in 1:nq]
    @printf("  k1a's residual ACF given its own white draws, lags 1 2 5 10 20 (rows), per QoI:\n")
    for (j, k) in enumerate((1, 2, 5, 10, 20))
        @printf("    lag %2d  %s\n", k, fmt(rho[j, :]))
    end
    off = [i == j ? 0.0 : abs(G0w[2][i, j]) / sqrt(G0w[1][i, i] * G0w[1][j, j]) for i in 1:nq, j in 1:nq]
    @printf("  lag-1 cross-correlation max |off-diagonal| %.3f (diagonal lag-1 %s)\n", maximum(off), fmt(rho[1, :]))
end
@printf("(%.1f min)\n", (time() - t0) / 60); flush(stdout)

# --- the fixed points --------------------------------------------------------------------------------------------
res = Dict{Symbol,Any}()
for v in (:b, :a)
    @printf("\nfixed point, variant (%s) %s\n", v, v === :a ? "q1's rule: marginal variance = the residual's" :
                                                          "k1a's level: marginal variance = k1a's learned sd²")
    r = fixed_point(v)
    res[v] = r
    if !r.converged
        @printf("  NO FIXED POINT (a runaway): φ and the level, iterations 1 5 10 20 40 %d:
", r.iterations)
        for it in filter(<=(r.iterations), [1, 5, 10, 20, 40, r.iterations])
            x = r.traj[it]
            @printf("    it %2d: phi1 %s | phi2 %s | marginal sd / k1a's %s
", it, fmt(x.phi[1, :]), fmt(x.phi[2, :]), fmt(x.sdr; d = 2))
        end
        continue
    end
    sdm = sqrt.(diag(Q1.ar_lagcov(r.phi, r.S, 0)[1]))
    @printf("  %d iterations; last dS %.1e; φ by ar2_ls %s%s\n", r.iterations, r.fixed[1], r.fixed[2] ? "repeats" : "held (tie-break)",
            r.cycle === nothing ? "" : "; ⚠️ cycle of $(length(r.cycle)), gaps $(fmt(r.cycle_gaps; d = 6))")
    @printf("  phi1 %s\n  phi2 %s\n", fmt(r.phi[1, :]), fmt(r.phi[2, :]))
    @printf("  marginal sd / k1a's sd %s; innovation sd / marginal sd %s\n", fmt(sdm ./ SD0), fmt(sqrt.(diag(r.S)) ./ sdm))
    @printf("  residual sd (about zero) / k1a's sd %s\n", fmt(sqrt.(diag(r.G[1])) ./ SD0))
    @printf("(%.1f min)\n", (time() - t0) / 60); flush(stdout)
end

# --- the report on the fit rows and 10-100 TU ---------------------------------------------------------------------
const LAGS = (1, 2, 5, 10, 20)
racf_ar(phi, L) = reduce(hcat, [Q1.ar2_acf(phi[1, i], phi[2, i], L) for i in 1:nq])        # (L + 1) x nq
function report(lab, phi, S)
    L = Matrix(cholesky(Symmetric(S)).L)
    @printf("\n== %s\n", lab)
    # colour match on the fit rows (the fixed point's own residual)
    Gf = resid_lagcov(phi, S)
    ra = racf_ar(phi, 200)
    rf = [Gf[k + 1][i, i] / Gf[1][i, i] for k in 0:LMAX, i in 1:nq]
    # held out: 3 paths with the step-5 seeds (the same innovations as k1a's white path), burn-in from another stream
    acc = Dict(k => zeros(nq) for k in (:clean, :noisy, :noise, :resp))
    accm = [zeros(nq, nq) for _ in 0:200]
    cntm = zeros(Int, 201)
    mu_c = mean_at(Xf[:, HOR])
    for rep in 1:3
        E = hcat(randn(Xoshiro(4500 + rep), nq, BURN), randn(Xoshiro(4000 + rep), nq, N))
        et = ar_path(phi, L, E)
        mn = noisy_mean(et, HOR)
        acc[:clean] .+= rmsq(YF[:, HOR] .- mu_c) .^ 2 ./ 3
        acc[:noisy] .+= rmsq(YF[:, HOR] .- mn) .^ 2 ./ 3
        acc[:noise] .+= rmsq(et[:, HOR]) .^ 2 ./ 3
        acc[:resp] .+= rmsq(mn .- mu_c) .^ 2 ./ 3
        e = YF[:, HOR] .- mn
        n = size(e, 2)
        for k in 0:200
            accm[k + 1] .+= view(e, :, (k + 1):n) * view(e, :, 1:(n - k))'
            cntm[k + 1] += n - k
        end
    end
    Gh = [accm[k] ./ cntm[k] for k in eachindex(accm)]
    rh = [Gh[k + 1][i, i] / Gh[1][i, i] for k in 0:200, i in 1:nq]
    @printf("  ACF, lags %s; drawn AR | residual 1-10 TU | residual 10-100 TU, per QoI:\n", join(LAGS, " "))
    for k in LAGS
        @printf("    lag %2d  %s | %s | %s\n", k, fmt(ra[k + 1, :]), fmt(rf[k + 1, :]), fmt(rh[k + 1, :]))
    end
    lrv(r, K) = vec(1 .+ 2 .* sum(r[2:(K + 1), :]; dims = 1))
    @printf("  long-run variance ratio 1 + 2 Σρ: drawn AR (K 200) %s | residual 10-100 TU K 50 %s, K 200 %s\n",
            fmt(lrv(ra, 200); d = 2), fmt(lrv(rh, 50); d = 2), fmt(lrv(rh, 200); d = 2))
    a = Dict(k => sqrt.(v) for (k, v) in acc)
    @printf("  10-100 TU: response rms(noisy - clean mean) / noise sd %s\n", fmt(a[:resp] ./ a[:noise]))
    @printf("             noisy error / drawn sd %s | drawn sd / k1a's sd %s\n", fmt(a[:noisy] ./ a[:noise]), fmt(a[:noise] ./ SD0))
    # the spread proxy: Var Σ_{t<=L} z_t, AR over white at k1a's level
    s2 = diag(Q1.ar_lagcov(phi, S, 0)[1])
    for Ld in (25, 50, 100, 200)
        v = [s2[i] * (1 + 2 * sum((1 - k / Ld) * ra[k + 1, i] for k in 1:(Ld - 1))) / SD0[i]^2 for i in 1:nq]
        @printf("  spread proxy, lead %3d: sqrt(Var sum AR / Var sum white k1a) %s\n", Ld, fmt(sqrt.(v)))
    end
    return (; resp = a[:resp] ./ a[:noise], err = a[:noisy] ./ a[:noise], lrv_ar = lrv(ra, 200), lrv_res50 = lrv(rh, 50),
            lrv_res200 = lrv(rh, 200), racf_fit = rf, racf_ho = rh[1:(LMAX + 1), :])
end
rep0 = report("k1a (white, its own Σ): the check, gen_owndraws.jl CRN gives response 0.511 0.416 0.769 0.808 0.423 0.566",
              zeros(2, nq), Matrix(S0))
const CONV = [v for v in (:b, :a) if res[v].converged]
reps = Dict(v => report("M1 variant ($v)", res[v].phi, res[v].S) for v in CONV)
println("\nGATE 2: response to own draws / k1a's (<= 1.02 in every QoI)")
for v in CONV
    q = reps[v].resp ./ rep0.resp
    @printf("  variant (%s): %s -> %s\n", v, fmt(q), all(q .<= 1.02) ? "PASS" : "FAIL")
end

od = joinpath(TO_folder, "step3", "noise_memory")
mkpath(od)
out = joinpath(od, "$(NAME)_m1.jld2")
jldsave(out; closure = NAME, closure_file = CFILE, paths = NPATH, burn = BURN, lags = LMAX, tol = TOL,
        rows = (first(cols[FIT]), last(cols[FIT])), sd_k1a = SD0, S_k1a = Matrix(S0),
        variants = Dict(v => (; phi = res[v].phi, S_xi = res[v].S, sd = sqrt.(diag(res[v].S)),
                              R = Matrix(res[v].S ./ sqrt.(diag(res[v].S) * diag(res[v].S)')),
                              iterations = res[v].iterations, fixed = res[v].fixed, cycle = res[v].cycle,
                              cycle_gaps = res[v].cycle_gaps, report = reps[v]) for v in CONV),
        runaway = Dict(v => (; iterations = res[v].iterations, traj = res[v].traj) for v in (:a, :b) if !res[v].converged),
        report_k1a = rep0, written = string(Dates.now()))
@printf("\nwrote %s (%.1f min)\n", out, (time() - t0) / 60)
