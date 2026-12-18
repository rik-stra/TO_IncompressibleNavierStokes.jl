# Fig. net-fitrows (App. C.1, figs/net_fitrows_curves.pdf), regenerated 2026-12-03 from the stage-1 fits of the current
# (three-layer) CNN mean model without weight decay and never stopped (the paired tree's cnn_rmse_wd0, cnn_crps_wd0,
# seeds 1-3; fetched to step3/stage1_paired_snellius/netloss_fetch, Rik: "Yes, fetch them"); no likelihood row (the
# appendix session, Rik: "Apply all five"). The old figure: scratch plot_fitrows_curves.jl on step3/fitrows_<loss>_wd0_refit.
#
#     PAPER_FIG_DIR=<paper>/figs julia --startup-file=no --project=analysis analysis/fitrows_fig.jl
#
# Per loss (rows) and seed, against the update: left, half the squared error on the stage-1 fit rows (1-8.2 TU), summed
# over the QoIs of the standardized correction (`hist.fit`); right, the validation loss on 8.2-10 TU in the loss's own
# units (`hist.val`: the summed per-QoI RMSE, the summed CRPS of the network's Gaussian), a dot at the lowest. Dashed:
# least squares on LinReg1's regressor fitted on the same fit rows, scored the same way (its validation half SSE and CRPS
# checked against the fits' stored `ls_sse`, `ls_crps`).
# 2026-12-07 (the Sec. 7 reading session; Rik: "[add lines for training with weight decay and early stopping?]", "Yes,
# send it"): also the search fits at the chosen weight decay (Table C.11: 0.3 for both losses; the paired tree's
# cnn_rmse/wd0.3_s<s>, cnn_crps/wd0.3_s<s>, same fit rows, learning-rate schedule and stopping rule), each to where its
# training stopped. Colour now marks the weight decay (blue 0, vermillion 0.3), the row label the loss.
# 2026-12-07, left panel in the training loss's own units (Rik: "crps training loss for the crps trained models and rmse
# training loss for the rmse trained models", "Yes, rerun them"): the twelve fits rerun on the desktop with
# RIKFLOW_CNN_FITLOG = 1 (step3/fitrows_rerun/<recipe>/wd<w>_s<s>; laptop copy step3/fitrows_rerun_desktop), which logs
# the loss on all fit rows at every validation (`hist.fit_loss`). The reruns reproduce the Snellius fits: hist.val and
# hist.fit within 3e-6 relative over every curve, the same best update and stop (scratch compare_rerun.jl). Left and right
# now share their units and, per row, the y axis. Dashed, left: least squares on the fit rows, its summed RMSE / its CRPS
# with the per-QoI sd of its fit-row residual.
include(joinpath(@__DIR__, "plot_paper_secs45.jl"))
const NF = joinpath(OUTD, "TO_LSTM", "step3", "fitrows_rerun_desktop")
const FR_RUNS = (("RMSE", "cnn_rmse_wd0", "cnn_rmse"), ("CRPS", "cnn_crps_wd0", "cnn_crps"))
# (folder tag, ω, colour); coloured again (2026-12-17, review round), in two colours no closure has (the closures'
# colours stand for closures): olive and indigo (Tol), apart from each other and from the dashed black line under
# protanopia, deuteranopia and tritanopia (OKLab distance >= 14)
const FR_WD = (("wd0", 0.0, to_color("#999933")), ("wd0.3", 0.3, to_color("#332288")))

"Least squares on LinReg1's regressor (h = 5, bias), fitted on the stage-1 fit rows of 1-10 TU, in a run's target units."
function ls_reference(P)
    s, o = P["scaling"].in_scaling, P["scaling"].out_scaling
    so, mo = vec(o.sigma), vec(o.mu)
    a, b = 400, 4000
    hist = HistorySpec(; h = 5, n_qoi = NQ, hist_var = :q_star_q, include_predictor = true)
    # the target q^{n+1} inside the window (last row n = b - 1), the networks' own validation rows (2026-12-18, review
    # round: one row more before)
    X, _, st = build_history(hist, scale_input(REC["q_star"][:, a:(b - 1)], s), scale_input(REC["q"][:, a:b], s))
    cols = (a - 1) .+ st
    X = hcat(Float64.(X), ones(length(cols)))
    Y = permutedims((REC["q"][:, cols .+ 1] .- REC["q_star"][:, cols] .- mo) ./ so)
    ntr = floor(Int, 0.8 * length(cols))                     # the library's split, val_frac = 0.2
    tr, va = 1:ntr, (ntr + 1):length(cols)
    C = X[tr, :] \ Y[tr, :]
    Rtr, Rva = Y[tr, :] .- X[tr, :] * C, Y[va, :] .- X[va, :] * C
    sd = vec(std(Rtr; dims = 1))
    crps = sum(mean(crps_gaussian(0.0, sd[i], x) for x in Rva[:, i]) for i in 1:NQ)
    fit_crps = sum(mean(crps_gaussian(0.0, sd[i], x) for x in Rtr[:, i]) for i in 1:NQ)
    return (; fit = 0.5 * sum(abs2, Rtr) / ntr, sse = 0.5 * sum(abs2, Rva) / length(va),
            rmse = sum(sqrt.(vec(mean(abs2, Rva; dims = 1)))), crps, ntr,
            fit_rmse = sum(sqrt.(vec(mean(abs2, Rtr; dims = 1)))), fit_crps)
end

function fig_fitrows()
    fig = Figure(size = (W, 300), figure_padding = (2, 8, 2, 2))
    xt = (; xscale = log10, xticks = ([1e2, 1e3, 1e4, 1e5], [L"10^{2}", L"10^{3}", L"10^{4}", L"10^{5}"]), yscale = log10,
          ytickformat = vs -> [@sprintf("%g", v) for v in vs])
    for (r, (lab, rc0, rcw)) in enumerate(FR_RUNS)
        F1 = load(joinpath(NF, rc0, "wd0_s1", "fits.jld2"))
        L = ls_reference(load(joinpath(NF, rc0, "wd0_s1", "pred.jld2")))
        Lv, Lf = lab == "RMSE" ? (L.rmse, L.fit_rmse) : (L.crps, L.fit_crps)
        @printf("fitrows: %-4s least squares on the %d fit rows: fit %s %.4f | val %s %.4f | val half SSE %.4f (stored %.4f) | val CRPS %.4f (stored %.4f)\n",
                lab, L.ntr, lab, Lf, lab, Lv, L.sse, F1["ls_sse"], L.crps, F1["ls_crps"])
        Label(fig[r, 0], "$lab loss"; rotation = pi / 2, fontsize = 9, tellheight = false)
        yt = lab == "RMSE" ? [0.5, 0.7, 1, 1.5, 2, 2.5] : [0.3, 0.5, 0.7, 1, 1.5, 2]
        axf = Axis(fig[r, 1]; ylabel = "training loss", xt..., yticks = yt,
                   xticklabelsvisible = r == 2, xlabel = r == 2 ? "update" : "")
        axv = Axis(fig[r, 2]; ylabel = "validation loss", xt..., yticks = yt,
                   xticklabelsvisible = r == 2, xlabel = r == 2 ? "update" : "")
        linkyaxes!(axf, axv)
        for (tag, wd, col) in FR_WD
            rc = wd == 0 ? rc0 : rcw
            for s in 1:3
                d = load(joinpath(NF, rc, "$(tag)_s$s", "fits.jld2"))
                d["ls_sse"] == F1["ls_sse"] || error("$rc $(tag)_s$s: other fit rows (ls_sse $(d["ls_sse"]))")
                e = only(values(d["res"]))
                h = e.hist
                haskey(h, :fit_loss) || error("$rc $(tag)_s$s: no fit_loss (not a FITLOG rerun)")
                k = argmin(h.val)
                lines!(axf, h.update, h.fit_loss; color = (col, 0.8), linewidth = 0.8)
                lines!(axv, h.update, h.val; color = (col, 0.8), linewidth = 0.8)
                scatter!(axf, [h.update[k]], [h.fit_loss[k]]; color = col, markersize = 5)
                scatter!(axv, [h.update[k]], [h.val[k]]; color = col, markersize = 5)
                @printf("fitrows: %-4s wd %-3g seed %d: %d updates, stopped %s | best update %d (stored %d) | val min %.4f, last %.4f (rise %+.1f %%; LS %.4f, min/LS %.3f) | fit loss at best %.4f, min %.4f, last %.4f (LS %.4f, at best/LS %.3f, min/LS %.3f)\n",
                        lab, wd, s, h.update[end], e.stop, h.update[k], e.best_update, h.val[k], h.val[end],
                        100 * (h.val[end] / h.val[k] - 1), Lv, h.val[k] / Lv, h.fit_loss[k], minimum(h.fit_loss), h.fit_loss[end],
                        Lf, h.fit_loss[k] / Lf, minimum(h.fit_loss) / Lf)
            end
        end
        hlines!(axf, [Lf]; color = C_REF, linestyle = :dash, linewidth = 0.8)
        hlines!(axv, [Lv]; color = C_REF, linestyle = :dash, linewidth = 0.8)
        xlims!(axf, 100, 1e5); xlims!(axv, 100, 1e5)
    end
    om = rich("ω"; font = :italic)
    Legend(fig[3, 0:2], [LineElement(color = FR_WD[1][3]), LineElement(color = FR_WD[2][3]),
                         MarkerElement(color = :gray35, marker = :circle, markersize = 5),
                         LineElement(color = C_REF, linestyle = :dash)],
           [rich(om, " = 0, never stopped (three seeds)"), rich(om, " = 0.3 (chosen), early stopping (three seeds)"),
            "lowest validation loss", rich("linear mean model of ", rich("λ"; font = :italic), " = 0")];
           orientation = :horizontal, tellwidth = false, nbanks = 2)
    rowgap!(fig.layout, 3); colgap!(fig.layout, 10); colgap!(fig.layout, 1, 4)
    savefig("net_fitrows_curves.pdf", fig)
end

(abspath(PROGRAM_FILE) == @__FILE__) && fig_fitrows()
