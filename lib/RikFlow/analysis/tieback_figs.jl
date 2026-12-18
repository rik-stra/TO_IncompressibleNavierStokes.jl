# Two appendix figures that tie the closures of Sec. 7 back to the departures of Sec. 5 (2026-12-03, the read-through
# session for Rik: "it would be nice if we tied back to the 3 points we found earlier that deviated. For example by
# plotting the ACF of the dQ in the coupled closures, or by checking the level dependence of the generator model?
# These can be appendix plots"; for own draws "Lag one only").
#
#     PAPER_FIG_DIR=<paper>/figs julia --startup-file=no --project=analysis analysis/tieback_figs.jl [acf] [scale]
#
#   tieback_dq_acf.pdf     colour and own draws: the ACF of dQ in the long runs against the tracked record's, in the
#                          format of Fig. colour-sweep (one panel per QoI, lags 1-200 on a log axis, the record's dQ
#                          dashed black). Per closure the mean over its five runs of the per-run ACF, gate / guard
#                          firings and the h steps after them left out and the first 100 steps skipped, as Fig.
#                          colour-dq-acf (`gate_keep`, `autocorr_masked`). Prints the lag one per closure, QoI and run,
#                          with the record's (a negative lag one: the correction over-corrects its own draws, Sec. 5.3).
#   tieback_gen_scale_lam0.pdf, tieback_gen_scale_lam1.pdf (one per block since 2026-12-14, review round)
#                          variance (2026-12-03, third version): the generators' spread per tenth of the level, offline
#                          and online, each over its value at q*/q_ref = 1, against the baseline's residual
#                          (`fig_tb_scale`, below; needs exp_square_HIT/tools/gen_online_spread.jl's output). The
#                          second version, `scale_ratio` (tieback_gen_scale_ratio.pdf), the spread-skill ratio per
#                          tenth against the plain closures with constant noise. The first version, `scale_levels`, writes
#   tieback_gen_scale_levels.pdf  the level dependence of the generators, in the format of Fig. colour-scale. Per
#                          QoI, tenths of the predicted level q*_i / q_ref (edges from 1-10 TU), on 10-100 TU of the
#                          recorded history, over the frozen mean model's residual sd on 1-10 TU (Fig. colour-scale's
#                          constant), both axes log: the sd of the generator's samples about their mean (per step, from
#                          the fit's `pred.jld2`: the refitted network, the deployed one, Mrec = 32 draws per step, rms
#                          over the tenth's steps), the rms error of the samples' mean (what a calibrated spread
#                          matches; on λ = 1 the generator's mean takes most of the frozen residual), and, once per
#                          frozen model, the spread of its residual about the tenth's mean and step 2's power law fitted
#                          on that residual on 1-10 TU, clipped as deployed. As analysis/gen_offline.jl.
include(joinpath(@__DIR__, "plot_paper_secs45.jl"))
using LinearAlgebra

const S3C = "TO_LSTM/step3/closures/"
# Table 6's names. Two figures since 2026-12-04 (Rik: "Yes, without AR(1)"): the linear closures and the networks.
# Earlier sets (the same day): the best closures with the baselines, then with LinReg^E, λ = 1 + AR(2) + power law.
# Colours: CCOL (plot_paper_secs45.jl), one per closure in every figure.
# (a) linear, figs/tieback_dq_acf.pdf: all solid.
const TB_ACF_LIN = (("LinReg1", "TO_LRS/LinReg1", DISP["LinReg1"], CCOL["LinReg1"], :solid),
                    ("LinReg7", "TO_LRS/LinReg7", DISP["LinReg7"], CCOL["LinReg7"], :solid),
                    ("LinReg7_ar2n", "TO_LRS/LinReg7_ar2n", rich(lam(1), " + AR(2)"), CCOL["LinReg7_ar2n"], :solid),
                    ("E0x7", "TO_LRS/Splice1_E0x7", rich("LinReg", superscript("E"), ", ", lam(1)), CCOL["E0x7"], :solid),
                    ("E0x7_ar2n", "TO_LRS/Splice1_E0x7_ar2n", rich("LinReg", superscript("E"), ", ", lam(1), " + AR(2)"),
                     CCOL["E0x7_ar2n"], :solid))
# (b) networks, figs/tieback_dq_acf_net.pdf: the frozen LinReg° as the reference line (solid); the CNN terms dotted, the
# generators dash-dotted. The two CNN terms, green and reddish purple, are 7.6 apart for deuteranopes (as in Fig. 7).
const TB_ACF_NET = (("LinReg1_nt", "TO_LRS/LinReg1_nt", "LinReg° ○", CCOL["LinReg1_nt"], :solid),
                    ("nt1_main", S3C * "stage1_nt1_main", "LinReg° + CNN term ○", CCOL["nt1_main"], :dot),
                    ("nt7_main", S3C * "stage1_nt7_main", rich(lam(1), " + CNN term ○"), CCOL["nt7_main"], :dot),
                    ("G1", S3C * "stage1_G1", rich(lam(0), " + generator"), CCOL["G1"], :dashdot),
                    ("G3_full", S3C * "stage1_G3_full", "LinReg° + generator ○", CCOL["G3_full"], :dashdot))
"The history length behind the gate mask: a power-law closure's folder has no LinReg.jld2 (its mean model's h = 5)."
tb_h(d) = (h = hist_len_of(d); h > 0 ? h : 5)

function fig_tb_acf(set, rows, file; L = 200)
    lags = 1:L
    dqref = REC["q"][:, 2:end] .- REC["q_star"]
    fig = Figure(size = (W, 262), figure_padding = (2, 6, 2, 2))
    axs = qoi_axes(fig; LAGAX...)
    runs = Dict(k => longruns(d) for (k, d, _, _, _) in set)
    keeps = Dict(k => [gate_keep(dq_of(r), tb_h(d))[101:end] for r in runs[k]] for (k, d, _, _, _) in set)
    for (k, d, _, _, _) in set
        @printf("tb-acf: %-12s h %d, steps left out per run (firing + h after): %s\n", k, tb_h(d),
                join((count(!, x) for x in keeps[k]), " "))
    end
    runacf(k, i) = reduce(hcat, [autocorr_masked(collect(dq_of(r)[i, 101:end]), x, L) for (r, x) in zip(runs[k], keeps[k])])
    lag1 = Dict{String,Vector{Float64}}()
    rec1 = zeros(NQ)
    for i in 1:NQ
        ar = autocorr(collect(dqref[i, :]), L)
        rec1[i] = ar[2]
        ax = axs[i]
        hlines!(ax, [0.0]; color = :gray70, linewidth = 0.5)
        for (k, _, _, col, ls) in set
            A = runacf(k, i)
            am = vec(mean(A; dims = 2))
            get!(lag1, k, zeros(NQ))[i] = am[2]
            @printf("tb-acf: %-8s %-12s lag1 %+.2f (record %+.2f; runs %s), max |mean - record| lags 1-%d %.2f, max |run - mean| %.2f\n",
                    LABELS[i], k, am[2], ar[2], join((@sprintf("%+.2f", v) for v in A[2, :]), " "), L,
                    maximum(abs, am[2:end] .- ar[2:end]), maximum(abs, A[2:end, :] .- am[2:end]))
            lines!(ax, lags, am[2:end]; color = col, linewidth = ls === :solid ? 1.0 : 1.3, linestyle = ls)
        end
        lines!(ax, lags, ar[2:end]; color = C_REF, linewidth = 1.1, linestyle = :dash)
        r, cc = pos(i)
        r == 2 ? (ax.xlabel = "lag (steps)") : (ax.xticklabelsvisible = false)
        cc == 1 ? (ax.ylabel = "autocorrelation") : (ax.yticklabelsvisible = false)
        xlims!(ax, 1, L); ylims!(ax, -0.3, 1.02)
    end
    println("tb-acf: lag one, QoIs ", join(LABELS, " "))
    @printf("tb-acf:   %-12s %s\n", "record", join((@sprintf("%+.2f", v) for v in rec1), " "))
    for (k, _, _, _, _) in set
        @printf("tb-acf:   %-12s %s\n", k, join((@sprintf("%+.2f", v) for v in lag1[k]), " "))
    end
    le(c, ls) = LineElement(color = c, linestyle = ls, linewidth = ls === :solid ? 1.0 : 1.3)
    gl = GridLayout(fig[3, 1:3])
    for (r, rr) in enumerate(rows)
        el = Any[le(c, ls) for (_, _, _, c, ls) in set[rr]]
        lb = Any[n for (_, _, n, _, _) in set[rr]]
        r == 1 && (pushfirst!(el, le(C_REF, :dash)); pushfirst!(lb, "tracked record"))
        Legend(gl[r, 1], el, lb; orientation = :horizontal, tellwidth = false, halign = :left)
    end
    rowgap!(gl, 1)
    rowgap!(fig.layout, 3); colgap!(fig.layout, 10)
    println("tb-acf: wrote ", file)
    savefig(file, fig)
end

# the deployed generators (decisions.txt of the paired tree: recipe, wd, seed) and the fits that hold their samples
const TB_FITS = "TO_LSTM/step3/stage1_paired_snellius/fits/"
const TB_GEN = ((("G1", TB_FITS * "g1_nol/wd3_s1", rich(lam(0), " + generator"), CCOL["G1"], :circle),
                 ("G3_full", TB_FITS * "g3_nol/wd3_s1", "LinReg° + generator ○", CCOL["G3_full"], :diamond)),
                (("G2", TB_FITS * "g2_nol/wd0.3_s2", rich(lam(1), " + generator"), CCOL["G2"], :circle),
                 ("G4_diag", TB_FITS * "g4_diag_nol/wd0.3_s1", rich(lam(1), " + generator, sd only ○"),
                  CCOL["G4_diag"], :diamond)))

"Per QoI and tenth of q*/q_ref: the samples' sd, the residual's spread, the power law, the error of the samples' mean."
function gen_scale_data(dir; nbin = 10)
    P = load(joinpath(OUTD, dir, "pred.jld2"))
    P["loss"] === :crps_gen || error("$dir is not a generator fit")
    g = P["gen"][only(P["seeds"])]
    cols = P["cols"]
    so = vec(P["scaling"].out_scaling.sigma)
    sd0 = sqrt.(diag(P["Sigma"]))
    Y = P["ytarget"]                                              # the frozen model's residual, target units
    dq = REC["q"][:, cols .+ 1] .- REC["q_star"][:, cols]
    qs = REC["q_star"][:, cols]
    tr = findall(n -> 400 <= n <= 4000, cols)
    ho = findall(n -> 10 < n * DT <= 100, cols)
    mu = (g.mean3 .- dq) ./ so .+ Y                               # the samples' mean, target units (gen_offline.jl)
    out = []
    for i in 1:NQ
        p = fit_powerlaw_scale(Y[i, tr], qs[i, tr])
        x = qs[i, :] ./ p.qref
        edges = quantile(x[tr], range(0, 1; length = nbin + 1)[2:(end - 1)])
        b = searchsortedfirst.(Ref(edges), x)
        rows = [ho[b[ho] .== k] for k in 1:nbin]
        xm = [exp(mean(log.(x[r]))) for r in rows]
        # over the frozen model's residual sd on 1-10 TU, Fig. colour-scale's constant (= the MVG's sd, sqrt diag
        # Sigma, for a model fitted on the recorded history; LinReg1_nt's deployed Sigma, fitted under its own
        # noise, is larger: printed as sd0)
        c = std(Y[i, tr])
        spr = [sqrt(mean(abs2, g.sd3[i, r])) / c for r in rows]
        emp = [std(Y[i, r]) / c for r in rows]
        err = [sqrt(mean(abs2, Y[i, r] .- mu[i, r])) / c for r in rows]
        # the plain closure (the frozen model + its constant MVG, as deployed): its mean's error is Y itself (the target
        # is centred at the MVG mean), its spread sd0 at every level
        ref = [sd0[i] / sqrt(mean(abs2, Y[i, r])) for r in rows]
        # the residual of the generator's own predicted mean (the frozen mean + the generator's mean output) about the
        # tenth's mean, on the same rows: what its spread should follow (2026-12-09, Rik via the read-through session)
        res = [std(Y[i, r] .- mu[i, r]) / c for r in rows]
        push!(out, (; xm, spr, emp, err, ref, res, p, c, sd0 = sd0[i], edges))
    end
    return (; d = out, Mrec = P["Mrec"], skip = P["skip"])
end

function fig_tb_scale_levels(; nbin = 10)
    fig = Figure(size = (W, 520), figure_padding = (2, 6, 2, 2))
    tick = (; xscale = log10, yscale = log10, xticks = [0.5, 1, 1.5],
            xtickformat = vs -> [@sprintf("%g", v) for v in vs], ytickformat = vs -> [@sprintf("%g", v) for v in vs])
    # the λ = 1 generators' spread and error reach 0.06-0.1 in the middle band: a longer axis there
    ylim = ((0.25, 2.1), (0.05, 2.1))
    yt = ([0.3, 0.5, 0.7, 1, 1.4, 2], [0.1, 0.2, 0.5, 1, 2])
    titles = (rich("generators on ", lam(0), " and on LinReg°"), rich("generators on the regularized baseline, ", lam(1)))
    for (blk, gens) in enumerate(TB_GEN)
        g = fig[2blk - 1, 1] = GridLayout()
        axs = [Axis(g[pos(i)...]; title = QLAB[i], yticks = yt[blk], tick...) for i in 1:NQ]
        D = Dict(k => gen_scale_data(dir; nbin) for (k, dir, _, _, _) in gens)
        for i in 1:NQ
            ax = axs[i]
            hlines!(ax, [1.0]; color = :gray55, linestyle = :dot, linewidth = 0.7)
            seen = Set{String}()
            for (k, _, _, col, mk) in gens
                d = D[k].d[i]
                # the frozen model's residual and power law once per frozen model (G2 and G4_diag share LinReg7)
                if !(D[k].skip in seen)
                    push!(seen, D[k].skip)
                    lo, hi = d.p.qclip ./ d.p.qref
                    xx = exp.(range(log(0.3), log(2.1); length = 200))
                    lines!(ax, xx, exp(d.p.logvar / 2) .* clamp.(xx, lo, hi) .^ d.p.beta ./ d.c; color = col,
                           linewidth = 0.8, linestyle = :dash)
                    scatter!(ax, d.xm, d.emp; color = :white, strokecolor = col, strokewidth = 0.7, markersize = 4.5,
                             marker = mk)
                end
                scatter!(ax, d.xm, d.err; color = col, marker = :xcross, markersize = 4.5)
                scatterlines!(ax, d.xm, d.spr; color = col, markercolor = col, markersize = 4.5, marker = mk,
                              linewidth = 1.0)
            end
            r, cc = pos(i)
            r == 2 ? (ax.xlabel = L"q^{n*}_i / q_{0,i}") : (ax.xticklabelsvisible = false)
            cc == 1 ? (ax.ylabel = "std. dev. / constant") : (ax.yticklabelsvisible = false)
            xlims!(ax, 0.3, 2.1); ylims!(ax, ylim[blk]...)
        end
        Label(g[0, 1:3], titles[blk]; fontsize = 8, halign = :left, tellwidth = false)
        rowgap!(g, 3); colgap!(g, 10)
        # the generators of the block by colour and marker
        Legend(fig[2blk, 1], [[MarkerElement(color = col, marker = mk, markersize = 4.5), LineElement(color = col)]
                              for (_, _, _, col, mk) in gens], Any[n for (_, _, n, _, _) in gens];
               orientation = :horizontal, tellwidth = false, halign = :left)
        for (k, _, _, _, _) in gens
            d = D[k]
            @printf("tb-scale: %-8s skip %s, Mrec %d (draws per step)\n", k, d.skip, d.Mrec)
            for i in 1:NQ
                e = d.d[i]
                @printf("tb-scale: %-8s %-8s beta %.2f | samples' sd %s | residual %s | power law at the tenths %s | error of the mean %s | deployed sd0 / residual sd 1-10 TU %.3f\n",
                        k, LABELS[i], e.p.beta, tbfmt(e.spr; d = 2), tbfmt(e.emp; d = 2),
                        tbfmt(exp(e.p.logvar / 2) .* clamp.(e.xm, (e.p.qclip ./ e.p.qref)...) .^ e.p.beta ./ e.c; d = 2),
                        tbfmt(e.err; d = 2), e.sd0 / e.c)
                @printf("tb-scale: %-8s %-8s highest / lowest tenth: samples %.2f, residual %.2f, power law %.2f, error %.2f\n",
                        k, LABELS[i], e.spr[end] / e.spr[1], e.emp[end] / e.emp[1],
                        (clamp(e.xm[end], (e.p.qclip ./ e.p.qref)...) / clamp(e.xm[1], (e.p.qclip ./ e.p.qref)...))^e.p.beta,
                        e.err[end] / e.err[1])
            end
        end
    end
    mk(f) = MarkerElement(color = f ? :gray35 : :white, strokecolor = :gray35, strokewidth = 0.7, marker = :circle,
                          markersize = 4.5)
    Legend(fig[5, 1], Any[[mk(true), LineElement(color = :gray35)],
                          MarkerElement(color = :gray35, marker = :xcross, markersize = 4.5), mk(false),
                          LineElement(color = :gray35, linestyle = :dash, linewidth = 0.8),
                          LineElement(color = :gray55, linestyle = :dot, linewidth = 0.7)],
           ["samples about their mean", "error of their mean", "frozen mean model's residual", "power law",
            "constant"]; orientation = :horizontal, tellwidth = false, halign = :left, nbanks = 2)
    rowgap!(fig.layout, 3)
    savefig("tieback_gen_scale_levels.pdf", fig)
end

# the generators of TB_GEN in one list, and the plain closures drawn as references: (label, the generator whose fit
# carries that frozen model, name, colour)
const TB_GEN4 = (TB_GEN[1]..., TB_GEN[2]...)
const TB_REF = (("LinReg1", "G1", rich(lam(0)), COL["LinReg1"]), ("LinReg1_nt", "G3_full", "LinReg° ○", to_color("#56B4E9")),
                ("LinReg7", "G2", rich(lam(1)), COL["LinReg7"]))

"""
The level dependence as a spread-skill ratio per tenth of the level (2026-12-03, the read-through session for Rik:
a view without the power law, "Yes, redraw"): per QoI and tenth of q*/q_ref (edges 1-10 TU, 10-100 TU of the recorded
history, 32 draws per step), the samples' sd over the rms error of their mean, one line per generator; dashed, the plain
closures with constant noise (the frozen model's MVG sd over its mean's rms error; `refs = false` drops them). The grey
band: Fig. res-spread's calibrated range 0.8-1.25.
"""
function fig_tb_scale_ratio(; nbin = 10, refs = true)
    fig = Figure(size = (W, 262), figure_padding = (2, 6, 2, 2))
    axs = qoi_axes(fig; xscale = log10, yscale = log10, xticks = [0.5, 1, 1.5],
                   yticks = [0.5, 0.8, 1, 1.25, 2, 3], xtickformat = vs -> [@sprintf("%g", v) for v in vs],
                   ytickformat = vs -> [@sprintf("%g", v) for v in vs])
    D = Dict(k => gen_scale_data(dir; nbin) for (k, dir, _, _, _) in TB_GEN4)
    for i in 1:NQ
        ax = axs[i]
        hspan!(ax, CAL_BAND...; color = (:gray50, 0.13))
        hlines!(ax, [1.0]; color = :gray55, linewidth = 0.5)
        refs && for (_, gk, _, col) in TB_REF
            d = D[gk].d[i]
            lines!(ax, d.xm, d.ref; color = col, linewidth = 0.9, linestyle = :dash)
        end
        for (k, _, _, col, mk) in TB_GEN4
            d = D[k].d[i]
            scatterlines!(ax, d.xm, d.spr ./ d.err; color = col, markercolor = col, markersize = 4, marker = mk,
                          linewidth = 1.0)
        end
        r, cc = pos(i)
        r == 2 ? (ax.xlabel = L"q^{n*}_i / q_{0,i}") : (ax.xticklabelsvisible = false)
        cc == 1 ? (ax.ylabel = "spread-skill ratio") : (ax.yticklabelsvisible = false)
        xlims!(ax, 0.5, 1.7); ylims!(ax, 0.4, 3.2)
    end
    gl = GridLayout(fig[3, 1:3])
    Legend(gl[1, 1], [[MarkerElement(color = col, marker = mk, markersize = 4), LineElement(color = col)]
                      for (_, _, _, col, mk) in TB_GEN4], Any[n for (_, _, n, _, _) in TB_GEN4];
           orientation = :horizontal, tellwidth = false, halign = :left, nbanks = 2)
    refs && Legend(gl[2, 1], [LineElement(color = col, linestyle = :dash, linewidth = 0.9) for (_, _, _, col) in TB_REF],
                   Any[rich(n, " with constant noise") for (_, _, n, _) in TB_REF]; orientation = :horizontal,
                   tellwidth = false, halign = :left)
    rowgap!(gl, 2)
    rowgap!(fig.layout, 3); colgap!(fig.layout, 10)
    println("tb-ratio: spread-skill ratio per tenth of the level (samples' sd / rms error of their mean), QoIs ",
            join(LABELS, " "))
    for (k, _, _, _, _) in TB_GEN4
        rr = [D[k].d[i].spr ./ D[k].d[i].err for i in 1:NQ]
        @printf("tb-ratio: %-10s lowest tenth %s | highest %s | max |log ratio| over the tenths %s\n", k,
                tbfmt([r[1] for r in rr]), tbfmt([r[end] for r in rr]), tbfmt([maximum(abs, log.(r)) for r in rr]))
    end
    for (lab, gk, _, _) in TB_REF
        rr = [D[gk].d[i].ref for i in 1:NQ]
        @printf("tb-ratio: %-10s (constant noise) lowest tenth %s | highest %s\n", lab, tbfmt([r[1] for r in rr]),
                tbfmt([r[end] for r in rr]))
    end
    savefig("tieback_gen_scale_ratio.pdf", fig)
end

"""
The generators' spread against the level, offline and online in one plot (2026-12-03, the read-through session for
Rik: "we do not need a reference to have a spread of the predictions. You could do this on online runs by taking
history from them and then sampling different noise", "Add both in the same plot, also offline just plot the sread and
not the ratio"). Per QoI and tenth of q*/q_ref (edges 1-10 TU), the samples' sd about their mean (rms over the tenth's
steps), each line over its own value in the tenth that holds q*/q_ref = 1: offline (solid, filled) on 10-100 TU of the
recorded history (`pred.jld2`, 32 draws per step); online (dashed, open) on the closure's own five long runs, every
10th step after the first 100, the history rebuilt from the run, 32 fresh draws per step, binned by the run's own q*
(beyond the outer edges into the end tenths), guard firings masked (exp_square_HIT/tools/gen_online_spread.jl ->
analysis/output/gen_online_spread_<closure>.jld2). The reference, `ref = :gen` (default since 2026-12-09; Rik via the
read-through session: "the reference to be the residual of the generators' predicted mean, not the frozen mean
model's residual"): per generator, dotted in its colour, the spread of the target minus its predicted mean (the frozen
mean + its mean output, `res`) about the tenth's mean, on the same rows and normalised alike. `ref = :frozen`, the
version before: black, the frozen baseline's residual spread (λ = 0's and LinReg°'s in the top block, λ = 1's in the
bottom one). Both references are printed either way.
"""
function fig_tb_scale(; nbin = 10, ref = :gen, file = "tieback_gen_scale.pdf")
    ref in (:gen, :frozen) || error("ref = :gen or :frozen")
    tick = (; xscale = log10, yscale = log10, xticks = [0.5, 1, 1.5], yticks = [0.5, 0.7, 1, 1.4, 2],
            xtickformat = vs -> [@sprintf("%g", v) for v in vs], ytickformat = vs -> [@sprintf("%g", v) for v in vs])
    titles = (rich("generators on ", DISP["LinReg1"], " and on LinReg°"), rich("generators on ", DISP["LinReg7"]))
    # the targets, black: the frozen models' residual spread (2026-12-04, the reviewers via the read-through session,
    # Rik: "do both": LinReg°'s own residual beside λ = 0's in the top block, dashed); (fit that carries it, name, style)
    tgt = ((("G1", rich("residual of ", lam(0)), :solid), ("G3_full", "residual of LinReg°", :dash)),
           (("G2", rich("residual of ", lam(1)), :solid),))
    tmark(ls) = ls === :solid ? (; color = C_REF) : (; color = :white, strokecolor = C_REF, strokewidth = 0.7)
    online(k) = load(joinpath(OUTD, "..", "..", "analysis", "output", "gen_online_spread_stage1_$k.jld2"))
    norm1(v, e) = v ./ v[searchsortedfirst(e, 1.0)]       # over the tenth that holds q*/q_ref = 1
    data = [(Dict(k => gen_scale_data(dir; nbin) for (k, dir, _, _, _) in gens),
             Dict(k => online(k) for (k, _, _, _, _) in gens)) for gens in TB_GEN]
    # block blk: its 2 x 3 panels in the grid g, its title above them unless `title = false`, its closures' legend at
    # `leg`; `prn` prints the numbers (once, for the combined figure)
    function block!(g, leg, blk; title = true, prn = false)
        gens = TB_GEN[blk]
        D, O = data[blk]
        axs = [Axis(g[pos(i)...]; title = QLAB[i], tick...) for i in 1:NQ]
        for i in 1:NQ
            ax = axs[i]
            for (tk, _, ls) in tgt[blk]
                t = D[tk].d[i]
                if ref === :frozen
                    lines!(ax, t.xm, norm1(t.emp, t.edges); color = C_REF, linewidth = 1.0, linestyle = ls)
                    scatter!(ax, t.xm, norm1(t.emp, t.edges); markersize = 3.5, tmark(ls)...)
                end
                prn && @printf("tb-spread: target %-8s %-8s highest / lowest tenth %.2f\n", D[tk].skip, LABELS[i],
                               t.emp[end] / t.emp[1])
            end
            e = D[first(tgt[blk])[1]].d[i]
            for (k, _, _, col, mk) in gens
                d = D[k].d[i]
                ref === :gen && lines!(ax, d.xm, norm1(d.res, d.edges); color = col, linewidth = 1.2, linestyle = :dot)
                prn && @printf("tb-spread: %-8s %-8s highest / lowest tenth: residual of its mean %.2f | its frozen model's residual %.2f | per tenth, normalised: own-mean residual %s | frozen %s\n",
                               k, LABELS[i], d.res[end] / d.res[1], d.emp[end] / d.emp[1], tbfmt(norm1(d.res, d.edges)),
                               tbfmt(norm1(d.emp, d.edges)))
                x = O[k]["qstar"][i, :] ./ d.p.qref
                b = searchsortedfirst.(Ref(d.edges), x)
                xo = [exp(mean(log.(x[b .== j]))) for j in 1:nbin]
                so_ = [sqrt(mean(abs2, O[k]["sd"][i, b .== j])) for j in 1:nbin]
                lines!(ax, xo, norm1(so_, d.edges); color = col, linewidth = 1.0, linestyle = :dash)
                scatter!(ax, xo, norm1(so_, d.edges); color = :white, strokecolor = col, strokewidth = 0.7,
                         markersize = 4, marker = mk)
                scatterlines!(ax, d.xm, norm1(d.spr, d.edges); color = col, markercolor = col, markersize = 4,
                              marker = mk, linewidth = 1.0)
                prn && @printf("tb-spread: %-8s %-8s highest / lowest tenth: offline %.2f | online %.2f | target %.2f | online steps per tenth %s\n",
                               k, LABELS[i], d.spr[end] / d.spr[1], so_[end] / so_[1], e.emp[end] / e.emp[1],
                               join((string(count(==(j), b)) for j in 1:nbin), " "))
            end
            r, cc = pos(i)
            r == 2 ? (ax.xlabel = L"q^{n*}_i / q_{0,i}") : (ax.xticklabelsvisible = false)
            cc == 1 ? (ax.ylabel = "spread / spread at 1") : (ax.yticklabelsvisible = false)
            xlims!(ax, 0.4, 1.7); ylims!(ax, 0.4, 2.4)
        end
        title && Label(g[0, 1:3], titles[blk]; fontsize = 8, halign = :left, tellwidth = false)
        rowgap!(g, 3); colgap!(g, 10)
        tl = ref === :frozen ? tgt[blk] : ()
        Legend(leg, Any[[[MarkerElement(color = col, marker = mk, markersize = 4), LineElement(color = col)]
                         for (_, _, _, col, mk) in gens];
                        [[MarkerElement(; marker = :circle, markersize = 3.5, tmark(ls)...),
                          LineElement(color = C_REF, linestyle = ls)] for (_, _, ls) in tl]],
               Any[[n for (_, _, n, _, _) in gens]; [n for (_, n, _) in tl]];
               orientation = :horizontal, tellwidth = false, halign = :left, nbanks = blk == 1 && ref === :frozen ? 2 : 1)
        return axs
    end
    # the line styles, shared by both blocks
    styles!(pos_) = Legend(pos_, Any[[[MarkerElement(color = :gray35, marker = :circle, markersize = 4), LineElement(color = :gray35)],
                                      [MarkerElement(color = :white, strokecolor = :gray35, strokewidth = 0.7, marker = :circle,
                                                     markersize = 4), LineElement(color = :gray35, linestyle = :dash)]];
                                     ref === :gen ? [LineElement(color = :gray35, linestyle = :dot, linewidth = 1.2)] : []],
                           Any[["generators offline, on the recorded history", "generators online, on their own long runs"];
                               ref === :gen ? ["residual of the generator's mean, recorded history"] : []];
                           orientation = :horizontal, tellwidth = false, halign = :left, nbanks = ref === :gen ? 2 : 1)
    fig = Figure(size = (W, 520), figure_padding = (2, 6, 2, 2))
    axss = [block!(GridLayout(fig[2blk - 1, 1]), fig[2blk, 1], blk; prn = true) for blk in eachindex(TB_GEN)]
    styles!(fig[5, 1])
    rowgap!(fig.layout, 3)
    # each block on its own, for subfigures (2026-12-14, review round): no title (the subcaption), the line styles'
    # legend under each, the panels at their size in the combined figure, which is laid out but not saved; files
    # <file>_lam0, <file>_lam1
    for blk in eachindex(TB_GEN)
        fb = Figure(size = (W, 300), figure_padding = (2, 6, 2, 2))
        g = fb[1, 1] = GridLayout()
        block!(g, fb[2, 1], blk; title = false)
        styles!(fb[3, 1])
        rowgap!(fb.layout, 3)
        match_panels!(fb, g, axss[blk])
        savefig(replace(file, ".pdf" => "_lam$(blk - 1).pdf"), fb)
    end
end

tbfmt(v; d = 2) = join((@sprintf("%.*f", d, x) for x in v), " ")

"""
Fig. C.16 on the own-noise history (2026-12-09, the read-through session for Rik: "a second version of Fig. C.16 on the
own-noise history, next to the recorded-history one"; G3_full and G4_diag, the generators trained under their own
noise). Per QoI and tenth (the same edges and normalisation as `fig_tb_scale`), on 10-100 TU of a history carrying the
generator's own noise as in its training (full / sds only; exp_square_HIT/tools/gen_ownhist_spread.jl ->
analysis/output/gen_ownhist_spread_<closure>.jld2): its samples' spread (solid, filled) and the spread of target minus
its mean about the tenth's mean (dotted), the residual it was trained against; faded, the same two on the recorded
history (`fig_tb_scale`'s curves); dashed, open, online on its own long runs. Printed: the highest / lowest tenth of
each, and the exported closure's recorded-history curves against the fit's (a check of the two code paths).
"""
function fig_tb_scale_own(; nbin = 10, file = "tieback_gen_scale_own.pdf",
                          gens = (TB_GEN[1][2], TB_GEN[2][2]), extra = ())
    fig = Figure(size = (W, 520), figure_padding = (2, 6, 2, 2))
    tick = (; xscale = log10, yscale = log10, xticks = [0.5, 1, 1.5], yticks = [0.5, 0.7, 1, 1.4, 2],
            xtickformat = vs -> [@sprintf("%g", v) for v in vs], ytickformat = vs -> [@sprintf("%g", v) for v in vs])
    titles = ("LinReg° + generator ○, own noise in full", rich(lam(1), " + generator, sd only ○, own noise as sds only"))
    online(k) = load(joinpath(OUTD, "..", "..", "analysis", "output", "gen_online_spread_stage1_$k.jld2"))
    ownh(k) = load(joinpath(OUTD, "..", "..", "analysis", "output", "gen_ownhist_spread_stage1_$k.jld2"))
    norm1(v, e) = v ./ v[searchsortedfirst(e, 1.0)]
    fade(c) = (c, 0.35)
    "Per tenth of x (edges e) on rows `ok`: the rms of sd and the sd of res about the tenth's mean."
    function tenths(x, e, sd, res)
        b = searchsortedfirst.(Ref(e), x)
        return ([sqrt(mean(abs2, sd[b .== j])) for j in 1:nbin], [std(res[b .== j]) for j in 1:nbin],
                [exp(mean(log.(x[b .== j]))) for j in 1:nbin])
    end
    allg = (gens..., extra...)
    for (blk, (k, dir, _, col, mk)) in enumerate(gens)
        g = fig[blk, 1] = GridLayout()
        axs = [Axis(g[pos(i)...]; title = QLAB[i], tick...) for i in 1:NQ]
        D = gen_scale_data(dir; nbin)
        O, H = online(k), ownh(k)
        cs = Int.(H["cols"])
        for i in 1:NQ
            ax, d = axs[i], D.d[i]
            x = REC["q_star"][i, cs] ./ d.p.qref
            so_, ro_, xh = tenths(x, d.edges, H["own_sd"][i, :], H["own_res"][i, :])
            sr_, rr_, _ = tenths(x, d.edges, H["rec_sd"][i, :], H["rec_res"][i, :])
            # faded: the recorded history, as fig_tb_scale
            lines!(ax, d.xm, norm1(d.spr, d.edges); color = fade(col), linewidth = 1.0)
            lines!(ax, d.xm, norm1(d.res, d.edges); color = fade(col), linewidth = 1.2, linestyle = :dot)
            # online, on its own long runs
            xo_ = O["qstar"][i, :] ./ d.p.qref
            bo = searchsortedfirst.(Ref(d.edges), xo_)
            xo = [exp(mean(log.(xo_[bo .== j]))) for j in 1:nbin]
            son = [sqrt(mean(abs2, O["sd"][i, bo .== j])) for j in 1:nbin]
            lines!(ax, xo, norm1(son, d.edges); color = col, linewidth = 1.0, linestyle = :dash)
            scatter!(ax, xo, norm1(son, d.edges); color = :white, strokecolor = col, strokewidth = 0.7, markersize = 4, marker = mk)
            # the own-noise history
            lines!(ax, xh, norm1(ro_, d.edges); color = col, linewidth = 1.2, linestyle = :dot)
            scatterlines!(ax, xh, norm1(so_, d.edges); color = col, markercolor = col, markersize = 4, marker = mk, linewidth = 1.0)
            @printf("tb-own: %-8s %-8s highest / lowest tenth: own-noise history spread %.2f | residual %.2f || recorded spread %.2f | residual %.2f || online %.2f\n",
                    k, LABELS[i], so_[end] / so_[1], ro_[end] / ro_[1], d.spr[end] / d.spr[1], d.res[end] / d.res[1], son[end] / son[1])
            @printf("tb-own: %-8s %-8s own / recorded residual sd per tenth %s | own-noise residual normalised %s | recorded %s\n",
                    k, LABELS[i], tbfmt(ro_ ./ rr_), tbfmt(norm1(ro_, d.edges)), tbfmt(norm1(d.res, d.edges)))
            @printf("tb-own: %-8s %-8s check, exported closure vs fit on the recorded history (highest / lowest): spread %.2f vs %.2f | residual %.2f vs %.2f\n",
                    k, LABELS[i], sr_[end] / sr_[1], d.spr[end] / d.spr[1], rr_[end] / rr_[1], d.res[end] / d.res[1])
            r, cc = pos(i)
            r == 2 ? (ax.xlabel = L"q^{n*}_i / q_{0,i}") : (ax.xticklabelsvisible = false)
            cc == 1 ? (ax.ylabel = "spread / spread at 1") : (ax.yticklabelsvisible = false)
            xlims!(ax, 0.4, 1.7); ylims!(ax, 0.4, 2.4)
        end
        Label(g[0, 1:3], titles[blk]; fontsize = 8, halign = :left, tellwidth = false)
        rowgap!(g, 3); colgap!(g, 10)
    end
    # the generators outside the figure (G1, G2 under the Gaussian of their own draws): printed only
    for (k, dir, _, _, _) in extra
        D, H = gen_scale_data(dir; nbin), ownh(k)
        cs = Int.(H["cols"])
        for i in 1:NQ
            d = D.d[i]
            x = REC["q_star"][i, cs] ./ d.p.qref
            so_, ro_, _ = tenths(x, d.edges, H["own_sd"][i, :], H["own_res"][i, :])
            sr_, rr_, _ = tenths(x, d.edges, H["rec_sd"][i, :], H["rec_res"][i, :])
            @printf("tb-own: %-8s %-8s highest / lowest tenth: own-noise history spread %.2f | residual %.2f || recorded spread %.2f | residual %.2f (exported closure) || own / recorded residual sd per tenth %s\n",
                    k, LABELS[i], so_[end] / so_[1], ro_[end] / ro_[1], sr_[end] / sr_[1], rr_[end] / rr_[1], tbfmt(ro_ ./ rr_))
        end
    end
    Legend(fig[3, 1], Any[[MarkerElement(color = :gray35, marker = :circle, markersize = 4), LineElement(color = :gray35)],
                          LineElement(color = :gray35, linestyle = :dot, linewidth = 1.2),
                          [MarkerElement(color = :white, strokecolor = :gray35, strokewidth = 0.7, marker = :circle,
                                         markersize = 4), LineElement(color = :gray35, linestyle = :dash)],
                          LineElement(color = fade(to_color(:gray35)), linewidth = 1.0),
                          LineElement(color = fade(to_color(:gray35)), linestyle = :dot, linewidth = 1.2)],
           ["spread, own-noise history", "residual of its mean, own-noise history", "spread online, own long runs",
            "spread, recorded history", "residual of its mean, recorded history"];
           orientation = :horizontal, tellwidth = false, halign = :left, nbanks = 3)
    rowgap!(fig.layout, 3)
    savefig(file, fig)
end

if abspath(PROGRAM_FILE) == @__FILE__
    want = isempty(ARGS) ? ["acf", "scale"] : ARGS
    "acf" in want && (fig_tb_acf(TB_ACF_LIN, (1:2, 3:5), "tieback_dq_acf.pdf");   # the baselines' names fill row 1
                       fig_tb_acf(TB_ACF_NET, (1:2, 3:5), "tieback_dq_acf_net.pdf"))
    "scale" in want && fig_tb_scale()
    "scale_levels" in want && fig_tb_scale_levels()
    "scale_ratio" in want && fig_tb_scale_ratio()
    "scale_own" in want && fig_tb_scale_own(; extra = (TB_GEN[1][1], TB_GEN[2][1]))
end
