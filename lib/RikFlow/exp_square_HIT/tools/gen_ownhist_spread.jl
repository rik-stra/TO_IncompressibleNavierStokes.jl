# The generators' spread and the residual of their mean on a history carrying their OWN training noise (2026-12-09, the
# read-through session for Rik: "a second version of Fig. C.16 on the own-noise history"; analysis/tieback_figs.jl
# `scale_own`). No fit, no Lux: the EXPORTED closure (`cnn_window!`, Float64), as term_owndraws.jl.
#
#     RIKFLOW_MLP_SKIP=<LinReg1 | LinReg1_nt | LinReg7> julia --startup-file=no --project=. \
#         exp_square_HIT/tools/gen_ownhist_spread.jl <closure>:<full | diag> ...          (from lib/RikFlow)
#
# Per closure under output/TO_LSTM/step3/closures: its own noise as in its training (GEN_HIST = owntot, cnn_mean_fit.jl
# `gen_tot_factor`): the Gaussian of its average total sample covariance -- the pooled covariance of its samples about
# each window's mean, the network's response to the draws included -- on the recorded history of the fit rows (here 2048
# rows of 1-10 TU, 16 draws each; training: 512 rows, 8 draws, refreshed as it trained), full (`full`, its Cholesky
# factor) or its sds only (`diag`, GEN_HIST_DIAG). On 10-100 TU every window gets fresh i.i.d. η = L ε per correction,
# anchored at the prediction step (`window_noise`, as training's `noisy_tensor`), so the predictor q^{n*} stays the
# record's; the frozen skip inside the closure reads the same noisy history. Per step, 32 samples on that history and,
# with the same deviates, on the recorded one: their sd about their mean, and target (the record's dQ) minus their mean.
# Raw dQ units. Writes analysis/output/gen_ownhist_spread_<closure>.jld2.
using RikFlow
using JLD2, Printf, Statistics, LinearAlgebra, Random
const RF = RikFlow
include(joinpath(@__DIR__, "step3_data.jl"))
include(joinpath(@__DIR__, "step3_innoise.jl"))
isempty(SKIP) && error("set RIKFLOW_MLP_SKIP to the closures' frozen mean model")
const SPECS = [(String(split(a, ":")[1]), Symbol(split(a, ":")[2])) for a in ARGS]
all(m in (:full, :diag) for (_, m) in SPECS) || error("arguments <closure>:<full | diag>")
const MS = 32                                                       # samples per step
const NROW, MROW = 2048, 16                                         # the noise factor's rows and draws
all(diff(cols) .== 1) || error("the record columns are not contiguous")
const N = length(cols)
const ho = HO[HO .> cfg.h]
const tr = findall(n -> cfg.train_range[1] <= n <= cfg.train_range[2], cols)   # 1-10 TU, the refit's rows
const dqt = rec.q[:, cols .+ 1] .- rec.q_star[:, cols]
fmt(v) = join((@sprintf("%.3f", x) for x in v), " ")

for (name, mode) in SPECS
    cdir = joinpath(TO_folder, "step3", "closures", name)
    fit = RF.load_stochlstm(joinpath(cdir, only(filter(f -> startswith(f, "StochLSTM_seed") && endswith(f, ".jld2"), readdir(cdir)))))
    sp, w = fit.spec, fit.weights
    RF.is_generator(sp) || error("$name is not a generator")
    RF.cnn_mean_net(w) !== nothing && error("$name carries a frozen CNN mean")
    maximum(abs, Float64.(fit.scaling.input_map) .- P) < 1e-10 * maximum(abs, P) || error("$name: input map differs")
    cso, cmo = vec(Float64.(fit.scaling.out_scaling.sigma)), vec(Float64.(fit.scaling.out_scaling.mu))
    st = RF.LSTMState(sp, Float64)
    let b = (cfg.h + 1):50:N
        e = maximum(abs, (w.Ws * Xf[:, b]) .* cso .- skipq(cols[b])) / maximum(abs, skipq(cols[b]))
        e < 1e-6 || error("$name's skip is not $SKIP's (max rel. diff $e)")
    end
    gsraw(z, e) = (RF.cnn_window!(st, w, sp, z; eps = e); st.y .* cso .+ cmo)
    t0 = time()
    # its own noise: the average total sample covariance on the recorded history of the fit rows (raw)
    rows = shuffle(Xoshiro(98), tr)[1:min(NROW, length(tr))]
    rng = Xoshiro(99)
    S = zeros(nq, nq)
    for b in rows
        X = reduce(hcat, [gsraw(view(Xf, :, b:b), randn(rng, nq)) for _ in 1:MROW])
        R = X .- mean(X; dims = 2)
        S .+= R * R' ./ (length(rows) * (MROW - 1))
    end
    L = mode === :full ? Matrix(cholesky(Symmetric(S)).L) : Matrix(Diagonal(sqrt.(diag(S))))
    # the history: fresh i.i.d. η = L ε per correction of every window, anchored at the prediction step
    eta = reshape(L * randn(Xoshiro(20261209), nq, cfg.h * length(ho)), nq, cfg.h, length(ho))
    Zn = Xf[:, ho] .+ P * window_noise(eta)
    out = Dict{Symbol,Matrix{Float64}}()
    for (lab, Z) in ((:rec, Xf[:, ho]), (:own, Zn))
        drng = Xoshiro(7)                                           # the same deviates on both histories
        mu, sd = zeros(nq, length(ho)), zeros(nq, length(ho))
        for b in eachindex(ho)
            X = reduce(hcat, [gsraw(view(Z, :, b:b), randn(drng, nq)) for _ in 1:MS])
            mu[:, b] = mean(X; dims = 2)
            sd[:, b] = std(X; dims = 2)
        end
        out[Symbol(lab, :_mean)] = mu
        out[Symbol(lab, :_sd)] = sd
        out[Symbol(lab, :_res)] = dqt[:, ho] .- mu
    end
    f = joinpath(@__DIR__, "..", "..", "analysis", "output", "gen_ownhist_spread_$name.jld2")
    jldsave(f; cols = cols[ho], mode, L, S, skip = SKIP, MS, NROW, MROW, out...)
    @printf("ownhist %-18s %s | noise sd (raw) %s | in target units %s\n", name, mode,
            fmt(sqrt.(diag(L * L'))), fmt(sqrt.(diag(L * L')) ./ cso))
    for lab in (:rec, :own)
        @printf("ownhist %-18s %-4s | samples' sd (rms, raw) %s | residual rms %s | sd / residual %s\n", name, lab,
                fmt(sqrt.(vec(mean(abs2, out[Symbol(lab, :_sd)]; dims = 2)))), fmt(rmsq(out[Symbol(lab, :_res)])),
                fmt(sqrt.(vec(mean(abs2, out[Symbol(lab, :_sd)]; dims = 2))) ./ rmsq(out[Symbol(lab, :_res)])))
    end
    @printf("ownhist %-18s wrote %s (%.1f min)\n", name, f, (time() - t0) / 60); flush(stdout)
end
