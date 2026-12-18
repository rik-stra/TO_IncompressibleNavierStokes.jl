# Table net-loss (App. C), rebuilt 2026-12-07 on the SEARCH fits, not the refitted networks (the Sec. 7 reading session;
# Rik: "the networks fitted on 1-8.2 / validation score and RMSE / for both table and fig. Then the tabl obviously also
# gets the exteded training domain", "Yes, drop them" (the 10-100 / 80-100 TU columns)).
#
#     julia --startup-file=no --project=analysis analysis/netloss_table.jl
#
# Two blocks, each the stage-1 split of its training window into fit rows (the first four fifths) and validation rows:
#   1-10 TU: fit rows 1-8.2 TU, validation 8.2-10 TU (`cnn_rmse/wd0.3`, `cnn_crps/wd0.3`, `cnn_{rmse,crps}_wd0/wd0`);
#   1-80 TU: fit rows 1-64 TU, validation 64-80 TU (`tend80_rmse/wd0.1`, `tend80_crps/wd0.03`).
# Units: those of the losses (App. B.4): the residual of the correction divided by the run's own target sd
# (`scaling.out_scaling.sigma`), per QoI; RMSE = the per-QoI RMSE summed over the QoIs; CRPS = the per-QoI mean CRPS of a
# Gaussian centred on the prediction, summed over the QoIs. Its sd: the network's own head for the CRPS-trained networks,
# else (RMSE-trained networks, the linear models) the per-QoI sd of the model's residual on the fit rows.
# Networks at their best validation iterate (`pred1` in pred.jld2: the search fit's predictions on every record row), seed
# means over 1-3; the never-stopped wd-0 fits also at their last iterate (update 100 000) from the stored `last` scores,
# where they exist. LinReg lambda = 0 and 1: refitted on the fit rows the way 5_train_LinReg.jl fits (target q^{n+1}, h = 5,
# exact ridge, intercept not penalized), checked against the deployed LinReg1 / LinReg7 when fitted on the whole 1-10 TU
# window; in the deployed model's scaling (`:normal` on q over 1-10 TU), as `skip_heldout.jl` refits the nonlinear terms'
# frozen models, so lambda = 1 is the same penalty in both blocks (2026-12-18, review round; before: `:normal` on the
# fitted window). Least squares (lambda = 0) does not depend on the scaling.
include(joinpath(@__DIR__, "plot_paper_secs45.jl"))
const NF = joinpath(OUTD, "TO_LSTM", "step3", "stage1_paired_snellius", "netloss_fetch")
const HSPEC = HistorySpec(; h = 5, n_qoi = NQ, hist_var = :q_star_q, include_predictor = true)
rmsq_(e) = vec(sqrt.(mean(abs2, e; dims = 2)))
crps_sum(r, s) = sum(mean(crps_gaussian(0.0, s[i], x) for x in r[i, :]) for i in axes(r, 1))
"Exact ridge as `RikFlow.fit_ridge` (src/ts_fit.jl): QR on the augmented system, the bias (last column) not penalized."
function ridge(X, Y, lambda)
    lambda == 0 && return X \ Y
    m = size(X, 2)
    P = Matrix{Float64}(I, m, m) * sqrt(lambda)
    P[m, m] = 0.0
    return [X; P] \ [Y; zeros(m, size(Y, 2))]
end

"Record columns n (of q^{n*}) of the training window a:b, split into fit and validation rows as the fits split them."
function split_rows(a, b)
    # the target q^{n+1} inside the window, so the last row is n = b - 1, as in the fits' own split (2026-12-18, review
    # round: the rows ran to n = b before, one validation row more than the networks were validated on)
    _, _, st = build_history(HSPEC, REC["q_star"][:, a:(b - 1)], REC["q"][:, a:b])
    cols = (a - 1) .+ st
    ntr = floor(Int, 0.8 * length(cols))
    return cols[1:ntr], cols[(ntr + 1):end]
end
dq(n) = REC["q"][:, n .+ 1] .- REC["q_star"][:, n]

"LinReg (5_train_LinReg.jl's fit) on the record columns `fitc`, in the scaling `scaling` or else a `:normal` scaling
fitted on q over `win`; returns a predictor of dQ (raw units) at columns n."
function linreg_fit(fitc, lambda; win = (first(fitc), last(fitc)), scaling = nothing)
    s = scaling === nothing ? _normalise(REC["q"][:, win[1]:win[2]]; normalization = :normal)[2] : scaling
    X, Y, st = build_history(HSPEC, scale_input(REC["q_star"], s), scale_input(REC["q"], s))
    nn = st                                             # build_history on the whole record: row k is column st[k]
    rows = findall(in(Set(fitc)), nn)
    length(rows) == length(fitc) || error("linreg_fit: rows")
    C = ridge(Float64.(X[rows, :]), Float64.(Y[rows, :]), lambda)
    pos = Dict(n => k for (k, n) in enumerate(nn))
    predq(n) = permutedims(X[[pos[k] for k in n], :] * C) .* vec(s.sigma) .+ vec(s.mu)   # q^{n+1}, raw
    return (; C, s, pred = n -> predq(n) .- REC["q_star"][:, n])
end

"Scores of a model with raw dQ predictions `p(n)` on fit / validation columns, in units `so`; `sd` = CRPS sd or nothing."
function score(p, fitc, valc, so; sd = nothing)
    rtr, rva = (dq(fitc) .- p(fitc)) ./ so, (dq(valc) .- p(valc)) ./ so
    s = sd === nothing ? vec(std(rtr; dims = 2)) : sd
    return (; fit = sum(rmsq_(rtr)), val = sum(rmsq_(rva)), crps = crps_sum(rva, s), rtr, rva)
end

const BLOCKS = (
    (; lab = "1-10 TU", a = 400, b = 4000, runs = (("CNN, RMSE", "cnn_rmse", "wd0.3", 0.3), ("CNN, CRPS", "cnn_crps", "wd0.3", 0.3),
                                                   ("CNN, RMSE", "cnn_rmse_wd0", "wd0", 0.0), ("CNN, CRPS", "cnn_crps_wd0", "wd0", 0.0))),
    (; lab = "1-80 TU", a = 400, b = 32000, runs = (("CNN, RMSE", "tend80_rmse", "wd0.1", 0.1), ("CNN, CRPS", "tend80_crps", "wd0.03", 0.03))))

# the LinReg refit, checked: with the deployed fits' rows (n = 405-3999, train_range (400, 4000)) and scaling window
# (q on 400-3999) it must give the deployed LinReg1 / LinReg7 (predictions; the coefficients of the collinear lag basis
# are less well determined)
for (nm, lam) in (("LinReg1", 0.0), ("LinReg7", 1.0))
    m = load(joinpath(OUTD, "TO_LRS", nm, "LinReg.jld2"))
    f = linreg_fit(collect(405:3999), lam; win = (400, 3999))
    s = m["scaling"].in_scaling
    X, _, st = build_history(HSPEC, scale_input(REC["q_star"], s), scale_input(REC["q"], s))
    k = findall(n -> 405 <= n <= 3999, st)
    pd = permutedims(X[k, :] * permutedims(m["c"])) .* vec(s.sigma) .+ vec(s.mu) .- REC["q_star"][:, st[k]]
    pf = f.pred(st[k])
    rs = rmsq_(dq(st[k]) .- pd)
    @printf("check: %s refitted on 1-10 TU: max |C - deployed| / max |deployed| = %.1e; predictions: max |diff| / residual rms = %.1e; scaling equal: %s\n",
            nm, maximum(abs.(f.C .- permutedims(m["c"]))) / maximum(abs.(m["c"])), maximum(abs.(pf .- pd) ./ rs),
            isapprox(vec(f.s.sigma), vec(s.sigma); rtol = 1e-12) && isapprox(vec(f.s.mu), vec(s.mu); rtol = 1e-12))
end

for B in BLOCKS
    fitc, valc = split_rows(B.a, B.b)
    dev = Float64[]
    @printf("\n== block %s: %d fit rows (%.2f-%.2f TU), %d validation rows (%.2f-%.2f TU)\n", B.lab, length(fitc),
            fitc[1] * DT, fitc[end] * DT, length(valc), valc[1] * DT, valc[end] * DT)
    so = nothing
    for (lab, rc, wtag, wd) in B.runs
        sc = []
        for s in 1:3
            d = joinpath(NF, rc, "$(wtag)_s$s")
            P, F = load(joinpath(d, "pred.jld2")), load(joinpath(d, "fits.jld2"))
            e = only(values(F["res"]))
            so_ = vec(P["scaling"].out_scaling.sigma)
            so === nothing ? (so = so_) : (so == so_ || error("$rc: another target scale"))
            pn = Dict(n => k for (k, n) in enumerate(P["cols"]))
            p1 = P["pred1"][only(P["seeds"])]
            pred(n) = p1[:, [pn[k] for k in n]]
            r0 = score(pred, fitc, valc, so)                                   # RMSE scores; CRPS with the fit-row sd
            hsd = e.loss === :crps ? e.head_ratio .* rmsq_(r0.rva) : nothing    # the CRPS head's sd (constant per QoI)
            r = e.loss === :crps ? score(pred, fitc, valc, so; sd = hsd) : r0
            # checks against what the fit stored at its best iterate
            ls_fit_code = rmsq_(r0.rtr) ./ e.fit_ratio
            chk = e.loss === :rmse ? (r.val, e.val_loss) : (r.crps, e.val_loss)
            push!(dev, abs(chk[1] / chk[2] - 1))                              # the fit's own rows: within 1e-6
            e.loss === :rmse && push!(dev, abs(r0.crps / e.crps_refit - 1))
            dev[end] < 1e-5 || error("$rc s$s: recomputed scores off the stored ones by $(dev[end])")
            lastfit = sum(e.last.fit_ratio .* ls_fit_code)
            k = argmin(e.hist.val)
            push!(sc, (; fit = r.fit, val = r.val, crps = r.crps, best = e.best_update, upd = e.updates, stop = e.stop,
                       lastfit, lastval = e.last.val, lastloss = e.loss,
                       ratio_best = r.fit / sqrt(2 * NQ * e.hist.fit[k]), ratio_last = lastfit / sqrt(2 * NQ * e.hist.fit[end])))
            @printf("  %-9s wd %-4g s%d: best %6d of %6d (%s) | fit RMSE %.4f | val RMSE %.4f | val CRPS %.4f%s | last: fit RMSE %.4f, val %s %.4f | sum-RMSE / sqrt(2 NQ half-SSE): best %.4f, last %.4f\n",
                    lab, wd, s, e.best_update, e.updates, e.stop, r.fit, r.val, r.crps, e.loss === :crps ? " (head)" : " (fit-row sd)",
                    lastfit, e.last === nothing ? "-" : uppercase(string(e.loss)), e.last.val, sc[end].ratio_best, sc[end].ratio_last)
        end
        m(f) = mean(getfield(x, f) for x in sc)
        @printf("ROW %-8s | %-9s | wd %-4g | best iterate | %.3f | %.3f | %.3f\n", B.lab, lab, wd, m(:fit), m(:val), m(:crps))
        wd == 0 && @printf("ROW %-8s | %-9s | wd %-4g | update 100k  | %.3f | %s | %s\n", B.lab, lab, wd, m(:lastfit),
                           sc[1].lastloss === :rmse ? @sprintf("%.3f", m(:lastval)) : "  -- ",
                           sc[1].lastloss === :crps ? @sprintf("%.3f", m(:lastval)) : "  -- ")
    end
    for (nm, lam, dep) in (("LinReg, l=0", 0.0, "LinReg1"), ("LinReg, l=1", 1.0, "LinReg7"))
        sd_ = load(joinpath(OUTD, "TO_LRS", dep, "LinReg.jld2"), "scaling").in_scaling      # the deployed model's scaling
        f = linreg_fit(fitc, lam; scaling = sd_)
        r = score(f.pred, fitc, valc, so)
        @printf("ROW %-8s | %-9s | --     | refit        | %.3f | %.3f | %.3f   (%.4f | %.4f | %.4f)\n", B.lab, nm, r.fit,
                r.val, r.crps, r.fit, r.val, r.crps)
        # the scaling fitted on the fitted window instead (the rows before 2026-12-18): no change for least squares
        w = score(linreg_fit(fitc, lam; win = (B.a, last(fitc))).pred, fitc, valc, so)
        @printf("    in the fitted window's scaling: %.4f | %.4f | %.4f\n", w.fit, w.val, w.crps)
        lam == 0 && max(abs(w.fit - r.fit), abs(w.val - r.val), abs(w.crps - r.crps)) > 1e-9 &&
            error("least squares depends on the scaling: $(w.val) against $(r.val)")
    end
    @printf("check: the best iterates' recomputed validation loss (and CRPS with the fit-row sd) within %.1e of the stored ones\n",
            maximum(dev))
end
