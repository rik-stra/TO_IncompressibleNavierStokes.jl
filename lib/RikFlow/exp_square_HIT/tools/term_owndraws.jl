# Table skip-offline (App. C.2, 2026-12-03; the appendix session for Rik, "Apply all five"): the nonlinear term in the
# layout of Table tab: own-draws. No fit, no Lux: the EXPORTED step-4 closure (`cnn_window!`, Float64) and, as a check
# of the method against Table tab: own-draws, its frozen linear mean model alone (the skip + its MVG), each along paths
# of its OWN draws on 10-100 TU, as gen_owndraws.jl does for the generators.
#
#     RIKFLOW_MLP_SKIP=<LinReg1_nt | LinReg7> julia --startup-file=no --project=. exp_square_HIT/tools/term_owndraws.jl \
#         <closure name under output/TO_LSTM/step3/closures> ... [--paths=3]
#
# (from lib/RikFlow). Per closure: the mean on the RECORDED history; a path of its own draws η^m = D LR ε^m (D = exp(bd),
# the head it deploys, in its target units; ε shared by every model of a run: common random numbers) enters every later
# window through the anchored window noise (`window_noise`, step3_innoise.jl), and the mean is evaluated again on that
# NOISY history. Per QoI, raw dQ units, 10-100 TU: the rms one-step error on each history and the sd of the fitted noise,
# all over the unregularized baseline's (LinReg1's) rms error on the recorded history, Table tab: own-draws' unit. The
# skip's own row: its MVG Σ (`stoch_distr`) and its linear response, the method of net_noise_residual.jl's `load_lrs`.
# A generator (stage 1's G1 / G2, 2026-12-08, for the read-through session; Rik: "Yes, both"): its mean is the mean of
# RIKFLOW_OWNDRAWS_M draws (default 64) with common random numbers (the same deviates on the recorded and every noisy
# history, as gen_owndraws.jl's CRN); a path's noise η^m is one sample minus that mean (its own draws about its mean, as
# deployed); the noise column is the rms of η over the rows (its samples' sd about their mean). A generator carrying a
# frozen CNN mean (step 5's B) is refused: gen_owndraws.jl.
using RikFlow
using JLD2, Printf, Statistics, LinearAlgebra, Random
const RF = RikFlow
include(joinpath(@__DIR__, "step3_data.jl"))
include(joinpath(@__DIR__, "step3_innoise.jl"))
isempty(SKIP) && error("set RIKFLOW_MLP_SKIP to the closures' frozen mean model")
const NAMES = filter(a -> !startswith(a, "--"), ARGS)
const NREP = let a = findfirst(startswith("--paths="), ARGS)
    a === nothing ? 3 : parse(Int, split(ARGS[a], "=")[2])
end
const MG = parse(Int, strip(get(ENV, "RIKFLOW_OWNDRAWS_M", "64")))     # a generator's draws per sample mean
all(diff(cols) .== 1) || error("the record columns are not contiguous")
N = length(cols)
ho = HO[HO .> cfg.h]
dqt = rec.q[:, cols .+ 1] .- rec.q_star[:, cols]                     # the record's dQ^n (raw), the target of every model

"A deployed LinReg's predicted correction (raw) on `cols` (SKIPQ's construction, step3_data.jl)."
function linreg_pred(name)
    c, sc, hl = load(joinpath(TO_folder, "..", "TO_LRS", name, "LinReg.jld2"), "c", "scaling", "hist_len")
    s = sc.in_scaling
    sg = vec(s.sigma)
    hs = RF.HistorySpec(; h = hl, n_qoi = nq, hist_var = :q_star_q, include_predictor = true)
    a0, b0 = cfg.train_range[1], size(rec.q_star, 2)
    X, _, st = RF.build_history(hs, RF.scale_input(rec.q_star[:, a0:b0], s), RF.scale_input(rec.q[:, a0:(b0 + 1)], s))
    X = Float64.(X)
    cs = (a0 - 1) .+ st
    pred = permutedims((X * permutedims(Matrix{Float64}(c)) .- X[:, 1:nq]) .* sg')
    return pred[:, cols .- cs[1] .+ 1]
end
# the unit: LinReg1's rms one-step error on the recorded history, 10-100 TU, per QoI (raw)
const UNIT = rmsq(dqt[:, ho] .- linreg_pred("LinReg1")[:, ho])
fmtr(v) = join((@sprintf("%.2f", x) for x in v), " ")
zb(v) = join((@sprintf("%.1f/%.1f", v[2k - 1], v[2k]) for k in 1:3), " ")     # Z/E per band, Table own-draws' cells

"Window noise (raw, nq x h x N) of a path of raw noises `et` (column b = record column cols[b])."
function path_eta(et)
    eta = zeros(nq, cfg.h, N)
    for b in (cfg.h + 1):N, j in 1:cfg.h
        eta[:, j, b] = et[:, b - j]
    end
    return eta
end

# common random numbers: path r's standard normals, the same for every model of this run
const EPS = [randn(Xoshiro(7000 + r), nq, N) for r in 1:NREP]

function report(lab, clean, noisy, sdn)
    @printf("own-draws %-14s raw rms, recorded %s | noisy %s | noise sd %s\n", lab, fmtr(clean), fmtr(noisy), fmtr(sdn))
    @printf("own-draws %-14s / LinReg1's recorded: recorded %s | noisy %s | fitted noise %s\n", lab,
            zb(clean ./ UNIT), zb(noisy ./ UNIT), zb(sdn ./ UNIT))
end

# --- the frozen linear mean model alone (the check against Table own-draws) ------------------------------------------
let ds = load(joinpath(TO_folder, "..", "TO_LRS", SKIP, "LinReg.jld2"), "stoch_distr", "scaling")
    d, sc_ = ds
    sgo = vec(sc_.out_scaling.sigma)
    S = Matrix{Float64}(hasproperty(d.Σ, :mat) ? d.Σ.mat : d.Σ)
    Lr = Matrix(cholesky(Symmetric(Diagonal(sgo) * S * Diagonal(sgo))).L)       # raw
    pc = skipq(cols)
    clean = rmsq(dqt[:, ho] .- pc[:, ho])
    acc = zeros(nq)
    for E in EPS
        dx = window_noise(path_eta(Lr * E))
        acc .+= rmsq(dqt[:, ho] .- pc[:, ho] .- SKIPK * dx[:, ho]) .^ 2 ./ NREP
    end
    report(SKIP, clean, sqrt.(acc), sqrt.(diag(Lr * Lr')))
end

# --- the exported closures ------------------------------------------------------------------------------------------
for name in NAMES
    cdir = joinpath(TO_folder, "step3", "closures", name)
    fit = RF.load_stochlstm(joinpath(cdir, only(filter(f -> startswith(f, "StochLSTM_seed") && endswith(f, ".jld2"), readdir(cdir)))))
    sp, w = fit.spec, fit.weights
    GEN = RF.is_generator(sp)
    GEN && RF.cnn_mean_net(w) !== nothing && error("$name carries a frozen CNN mean: gen_owndraws.jl")
    maximum(abs, Float64.(fit.scaling.input_map) .- P) < 1e-10 * maximum(abs, P) || error("$name: input map differs")
    cso, cmo = vec(Float64.(fit.scaling.out_scaling.sigma)), vec(Float64.(fit.scaling.out_scaling.mu))
    wd = w
    st = GEN ? RF.LSTMState(sp, Float64) : RF.LSTMState(sp, eltype(w.Wx))
    # the skip inside the closure is this run's SKIP: Ws z = the skip's predicted correction minus nothing (raw / cso)
    let b = (cfg.h + 1):50:N
        e = maximum(abs, (wd.Ws * Xf[:, b]) .* cso .- skipq(cols[b])) / maximum(abs, skipq(cols[b]))
        e < 1e-6 || error("$name's skip is not $SKIP's (max rel. diff $e)")
    end
    if GEN
        "A generator's sample (raw, skip included) at mapped input column z for standard normals e."
        gsraw(z, e) = (RF.cnn_window!(st, wd, sp, z; eps = e); st.y .* cso .+ cmo)
        "Its mean over MG draws (raw), the same deviates on every history (common random numbers)."
        function gmeanraw(Z)
            rng, mu = Xoshiro(31), zeros(nq, size(Z, 2))
            for b in axes(Z, 2), _ in 1:MG
                mu[:, b] .+= gsraw(view(Z, :, b:b), randn(rng, nq)) ./ MG
            end
            return mu
        end
        @printf("own-draws %-14s skip %s, a generator: means of %d draws (common random numbers)\n", name, SKIP, MG)
        t0 = time()
        pc = gmeanraw(Xf)
        clean = rmsq(dqt[:, ho] .- pc[:, ho])
        acc, accn = zeros(nq), zeros(nq)
        for E in EPS
            et = reduce(hcat, [gsraw(view(Xf, :, b:b), E[:, b]) for b in 1:N]) .- pc     # its own draws about its mean
            dx = window_noise(path_eta(et))
            pn = gmeanraw(Xf .+ P * dx)
            acc .+= rmsq(dqt[:, ho] .- pn[:, ho]) .^ 2 ./ NREP
            accn .+= rmsq(et[:, ho]) .^ 2 ./ NREP
        end
        report(name, clean, sqrt.(acc), sqrt.(accn))
        @printf("own-draws %-14s %.1f min\n", name, (time() - t0) / 60); flush(stdout)
        continue
    end
    "The closure's deployed mean correction (raw) at every column of the mapped inputs Z."
    meanraw(Z) = reduce(hcat, [(RF.cnn_window!(st, wd, sp, view(Z, :, b:b)); st.y .* cso .+ cmo) for b in axes(Z, 2)])
    logd = (RF.cnn_window!(st, wd, sp, view(Xf, :, 1:1)); copy(st.logd))
    Lc = Diagonal(cso .* exp.(logd)) * Matrix(LowerTriangular(Float64.(wd.LR)))   # raw factor of the deployed noise
    @printf("own-draws %-14s skip %s, target sd / sd(dQ) %s, deployed sd (target units) %s, max |LR - I| %.2e\n", name,
            SKIP, fmtr(cso ./ vec(std(dqt[:, 1:ntr]; dims = 2))), fmtr(exp.(logd)), maximum(abs, Float64.(wd.LR) - I))
    t0 = time()
    pc = meanraw(Xf)
    clean = rmsq(dqt[:, ho] .- pc[:, ho])
    acc = zeros(nq)
    for E in EPS
        dx = window_noise(path_eta(Lc * E))
        pn = meanraw(Xf .+ P * dx)
        acc .+= rmsq(dqt[:, ho] .- pn[:, ho]) .^ 2 ./ NREP
    end
    report(name, clean, sqrt.(acc), sqrt.(diag(Lc * Lc')))
    @printf("own-draws %-14s %.1f min\n", name, (time() - t0) / 60); flush(stdout)
end
