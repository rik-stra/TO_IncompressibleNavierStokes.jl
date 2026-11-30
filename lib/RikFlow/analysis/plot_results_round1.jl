# Paper Sec. 7.1 (results, step 1), first closure: S1.1 = LinReg7 + AR(2) (Rik, 2026-10-15). Three figures:
#
#   results_s11_fans.pdf      held-out hindcast fans, 6 QoIs x {LinReg1, LinReg7, S1.1}, the four ICs of Fig. 2
#   results_s11_longrun.pdf   long-run QoI distributions (5 runs x 100 TU pooled) against the reference,
#                             with the pooled KS distance per QoI and closure
#   results_s11_dqacf.pdf     ACF of the correction in the long runs (gated steps and the h after them left
#                             out, as Fig. 6), S1.1, LinReg7 + AR(1) (`LinReg7_ar1ls`, Sec. 7.1.2, added
#                             2026-10-15) and LinReg7 against the tracked record
#
# Usage (from lib/RikFlow): julia --project=analysis analysis/plot_results_round1.jl [--step s2] [fans] [longrun] [dqacf] [traj]
#
# 🔑 `--step <tag>` (2026-10-16) picks the closure in the third column and the file names
# results_<tag>_*.pdf: s11 (default) = LinReg7 + AR(2); s2 = LinReg1 + power-law scale (Sec. 7.2).
# `--step s1` (2026-10-21) draws the three figures of Sec. 7.1 as a whole instead (fig_s1_*); `--step s2all`
# those of Sec. 7.2 (fig_s2_*), `--step s3a` those of Sec. 7.3, the CNN closures (fig_s3a_*, 2026-10-26).

include(joinpath(@__DIR__, "plot_paper_secs45.jl"))

const STEPS = Dict("s11" => ("LinReg7_ar2n", "LinReg7 + AR(2)"),
                   "s1ar1" => ("LinReg7_ar1ls", "LinReg7 + AR(1)"),     # Sec. 7.1.1 since 2026-10-20 (AR(1) first)
                   "s1" => ("Splice1_E0x7_ar2n", "LinReg^E + AR(2)"),   # step 1 as a whole, Figs 13-15 (below)
                   "s2all" => ("Splice1_E0x7_ar2n_pl", "LinReg^E + AR(2) + power-law scale"),   # step 2, Figs 17-18
                   "s3a" => ("CNN_rmse_mvg", "CNN (RMSE) + MVG"),       # step 3a, Sec. 7.3 (below)
                   "s3c" => ("LinReg1_nt", "LinReg1 trained with its noise"),   # step 3c, Fig. res-s3c-spread
                   "s4" => ("LinReg1_nt", "step 4"),                  # step 4: spread (fig_s4_spread), traj (fig_s4_traj)
                   "s2" => ("LinReg1_pl", "LinReg1 + power-law scale"))
const STEP = let i = findfirst(==("--step"), ARGS)
    i === nothing ? "s11" : ARGS[i + 1]
end
haskey(STEPS, STEP) || error("--step $STEP: known steps are $(join(sort(collect(keys(STEPS))), ", "))")
const S11, SLAB = STEPS[STEP]           # (S11 kept as the name: the closure of the third column)
const S11_AR1 = "LinReg7_ar1ls"          # LinReg7 + AR(1) by `ar1_ls` (2026-10-15), on S1.1's ACF figure
# the closures added to the step's correction-ACF figure (PAPER45_DQ_EXTRA)
const DQ_EXTRA = STEP == "s11" ? SLAB * "=TO_LRS/" * S11 * ",LinReg7 + AR(1)=TO_LRS/" * S11_AR1 :
                 SLAB * "=TO_LRS/" * S11
const R1_SETS = (("LinReg1", "TO_LRS/LinReg1", COL["LinReg1"]), ("LinReg7", "TO_LRS/LinReg7", COL["LinReg7"]),
                 (SLAB, "TO_LRS/" * S11, to_color("#009E73")))
# The paper's names (story.md S9; legends re-plotted 2026-11-18) for the legends and column titles of
# results_s1_fans and results_s1_traj; LinReg^E keeps its name, with its λ. The internal labels stay the keys
# (directories, colours, the printed lines). Step 4's names are S4_NAME (below).
const RDISP = Dict{String,Any}("LinReg1" => DISP["LinReg1"], "LinReg7" => DISP["LinReg7"],
                               "LinReg7 + AR(1)" => "regularized baseline + AR(1)",
                               "LinReg7 + AR(2)" => "regularized baseline + AR(2)",
                               "LinReg^E" => L"\mathrm{LinReg}^E,\ \lambda = 1",
                               "LinReg^E + AR(2)" => L"\mathrm{LinReg}^E + \mathrm{AR(2)},\ \lambda = 1")
rdisp(k) = get(RDISP, k, k)

fig_r1_fans(; tics = (10.25, 15.0, 20.0, 24.75)) =
    fans_figure(("LinReg1", "LinReg7", S11), ("LinReg1", "LinReg7", SLAB), [s[3] for s in R1_SETS],
                "results_$(STEP)_fans.pdf"; tics)

"Hindcast fans, one column per closure (`names` = D6 directories), from the four ICs of Fig. 2."
function fans_figure(names, labels, cols, file; tics = (10.25, 15.0, 20.0, 24.75))
    fig = Figure(size = (W, 560), figure_padding = (2, 8, 2, 2))
    q_ref = TRUTH.q
    t0, t1 = first(tics) - 0.4, last(tics) + 3.4
    cr = round(Int, t0 / DT):round(Int, t1 / DT)
    for (c, name) in enumerate(names)
        ens = load_members(joinpath(OUTD, "D6_" * name))
        col = cols[c]
        ks = [k for k in ens.ks if any(t -> isapprox(0.25 * (k - 1), t; atol = 1e-6), tics)]
        for i in 1:NQ
            ax = Axis(fig[i, c]; xticklabelsvisible = i == NQ, yticklabelsvisible = c == 1,
                      xticklabelsize = 7, yticklabelsize = 7, xlabelsize = 9, ylabelsize = 9)
            i == 1 && (ax.title = labels[c]; ax.titlesize = 9)
            c == 1 && (ax.ylabel = QLAB[i])
            i == NQ && (ax.xlabel = "t (TU)")
            for k in ks
                nk = jldopen(f -> f["n_k"], last(first(ens.files[k])))
                nwarm = jldopen(f -> f["nwarm"], last(first(ens.files[k])))
                for (_, p) in ens.files[k]
                    q = jldopen(f -> Float64.(f["q"]), p)
                    tt = ((nk + nwarm):(nk + size(q, 2) - 1)) .* DT
                    lines!(ax, tt, q[i, (nwarm + 1):end]; color = (col, 0.5), linewidth = 0.45)
                end
                vlines!(ax, [(nk + nwarm) * DT]; color = (:gray40, 0.8), linestyle = :dash, linewidth = 0.5)
            end
            lines!(ax, (cr .- 1) .* DT, q_ref[i, cr]; color = C_REF, linewidth = 0.8)
            xlims!(ax, t0, t1)
        end
    end
    for i in 1:NQ
        linkyaxes!(contents(fig[i, :])...)
    end
    rowgap!(fig.layout, 2); colgap!(fig.layout, 4)
    savefig(file, fig)
end

"Long-run distributions, pooled over the 5 runs and every step, against the reference; KS per QoI."
function fig_r1_longrun(; nbin = 60)
    ref = TRUTH.q
    runs = Dict(lab => [Float64.(r.q) for r in longruns(dir)] for (lab, dir, _) in R1_SETS)
    fig = Figure(size = (W, 310), figure_padding = (2, 8, 2, 2))
    axs = qoi_axes(fig; yticklabelsvisible = false, xticklabelsize = 7, yticklabelsize = 7)
    for i in 1:NQ
        ax = axs[i]
        lo, hi = quantile(ref[i, :], 0.0005), quantile(ref[i, :], 0.9995)
        all_x = vcat(ref[i, :], (r[i, :] for (lab, _, _) in R1_SETS for r in runs[lab])...)
        lo = min(lo, quantile(all_x, 0.001)); hi = max(hi, quantile(all_x, 0.999))
        edges = range(lo, hi; length = nbin + 1)
        mids = (edges[1:(end - 1)] .+ edges[2:end]) ./ 2
        dens(x) = [count(v -> a <= v < b, x) for (a, b) in zip(edges[1:(end - 1)], edges[2:end])] ./ (length(x) * step(edges))
        txt = String[]
        for (lab, _, col) in R1_SETS
            x = reduce(vcat, (r[i, :] for r in runs[lab]))
            lines!(ax, mids, dens(x); color = col, linewidth = 1.0)
            ks = ensemble_ks(runs[lab], ref).per_qoi[i]
            push!(txt, @sprintf("%.2f", ks))
        end
        lines!(ax, mids, dens(ref[i, :]); color = C_REF, linewidth = 1.1, linestyle = :dash)
        text!(ax, 0.02, 0.97; text = "KS
" * join(txt, "
"), space = :relative, align = (:left, :top),
              fontsize = 6.5)
        rr, cc = pos(i)
        rr == 2 && (ax.xlabel = "level")
        cc == 1 && (ax.ylabel = "density")
    end
    tot = [@sprintf("%s, KS %.2f", lab, ensemble_ks(runs[lab], ref).total) for (lab, _, _) in R1_SETS]
    Legend(fig[3, 1:3], [[LineElement(color = col) for (_, _, col) in R1_SETS];
                         [LineElement(color = C_REF, linestyle = :dash)]],
           [tot; "reference"]; orientation = :horizontal, labelsize = 8, nbanks = 2)
    rowgap!(fig.layout, 3); colgap!(fig.layout, 10)
    for (lab, _, _) in R1_SETS
        e = ensemble_ks(runs[lab], ref)
        @printf("longrun: %-16s pooled KS per QoI %s, summed %.2f\n", lab,
                join((@sprintf("%.2f", v) for v in e.per_qoi), " "), e.total)
    end
    savefig("results_$(STEP)_longrun.pdf", fig)
end

"""
Long runs as in results.md's `fig8_online_*` (Rik, 2026-10-15): per QoI a wide panel with the five
100 TU trajectories (thin, rasterized) and the reference (black), and beside it, on the same y axis,
the long-term distribution of the pooled runs (filled) against the reference's (black), with the
pooled KS of this closure. `others` overlays further closures' distributions as lines.
"""
function fig_r1_traj(lab; others = (), stride = 20, file = nothing, table = R1_SETS, disp = identity,
                     runs_label = nothing, styles = Dict{String,Symbol}(), nbanks = 1)
    sets = Dict(l => (d, c) for (l, d, c) in table)
    dir, col = sets[lab]
    runs = [Float64.(r.q) for r in longruns(dir)]
    oth = [(l, [Float64.(r.q) for r in longruns(sets[l][1])], sets[l][2]) for l in others]
    ref = TRUTH.q
    t = (0:stride:(size(ref, 2) - 1)) .* DT
    ks = ensemble_ks(runs, ref).per_qoi
    fig = Figure(size = (W, 520), figure_padding = (2, 8, 2, 2))
    for i in 1:NQ
        ax = Axis(fig[i, 1]; ylabel = QLAB[i], xticklabelsvisible = i == NQ, xlabel = i == NQ ? "t (TU)" : "",
                  xticklabelsize = 7, yticklabelsize = 7, ylabelsize = 9, xlabelsize = 9)
        axd = Axis(fig[i, 2]; yticklabelsvisible = false, xticklabelsvisible = false,
                   xlabel = i == NQ ? "density" : "", xlabelsize = 9)
        for q in runs
            lines!(ax, t, q[i, 1:stride:length(t) * stride]; color = (col, 0.5), linewidth = 0.4, rasterize = 3)
        end
        lines!(ax, t, ref[i, 1:stride:end]; color = C_REF, linewidth = 0.6, rasterize = 3)
        x = reduce(vcat, (q[i, :] for q in runs))
        lo = min(minimum(ref[i, :]), minimum(x)); hi = max(maximum(ref[i, :]), maximum(x))
        pad = 0.04 * (hi - lo)
        edges = range(lo, hi; length = 61)
        mids = (edges[1:(end - 1)] .+ edges[2:end]) ./ 2
        dens(v) = [count(z -> a <= z < b, v) for (a, b) in zip(edges[1:(end - 1)], edges[2:end])] ./ (length(v) * step(edges))
        d = dens(x)
        band!(axd, mids, zeros(length(d)), d; color = (col, 0.35), direction = :y)
        lines!(axd, d, mids; color = col, linewidth = 1.0)
        for (l, ro, co) in oth
            lines!(axd, dens(reduce(vcat, (q[i, :] for q in ro))), mids; color = co, linewidth = 0.8,
                   linestyle = get(styles, l, :solid))
        end
        lines!(axd, dens(ref[i, :]), mids; color = C_REF, linewidth = 1.0)
        text!(axd, 0.95, 0.97; text = @sprintf("KS %.2f", ks[i]), space = :relative, align = (:right, :top),
              fontsize = 7)
        for a in (ax, axd)
            ylims!(a, lo - pad, hi + pad)
        end
        xlims!(ax, 0, t[end]); xlims!(axd, 0, nothing)
        colsize!(fig.layout, 2, Relative(0.16))
    end
    el = [[LineElement(color = col, linewidth = 2.5)];
          [LineElement(color = co, linewidth = 2.5, linestyle = get(styles, l, :solid)) for (l, _, co) in oth];
          [LineElement(color = C_REF, linewidth = 2.5)]]
    Legend(fig[NQ + 1, 1:2], el, [something(runs_label, lab * " (5 runs)"); [disp(l) for (l, _, _) in oth]; "reference"];
           orientation = :horizontal, labelsize = 8, nbanks)
    @printf("traj: %-16s pooled KS per QoI %s, summed %.2f\n", lab, join((@sprintf("%.2f", v) for v in ks), " "), sum(ks))
    for (l, ro, _) in oth
        e = ensemble_ks(ro, ref)
        @printf("traj: %-16s pooled KS per QoI %s, summed %.2f\n", l, join((@sprintf("%.2f", v) for v in e.per_qoi), " "), e.total)
    end
    rowgap!(fig.layout, 3); colgap!(fig.layout, 3)
    savefig(something(file, "results_traj_" * replace(lab, " + " => "_", "(" => "", ")" => "") * ".pdf"), fig)
end

# --------------------------------------------------------------------------------------------------
# 🔑 `--step s1` (Rik, 2026-10-21): Sec. 7.1 told feature by feature ("what each additional feature
# adds"), with one subset of closures per figure and one colour per closure in all three (Okabe-Ito
# plus Fig. 6's violet; validate_palette.js, all pairs: CVD and normal-vision floors pass; orange, pink
# and sky blue below 3:1 on white, relieved by the titles and legends). LinReg^E at lambda = 1 (Rik,
# 2026-10-21: "please use linregE with lambda=1", replacing lambda = 10), the closure that passes clause
# S; its violet is Fig. 6's for lambda = 1.
#   results_s1_fans.pdf    hindcast fans: LinReg7 | LinReg7 + AR(1) | LinReg^E | LinReg^E + AR(2)
#   results_s1_dqacf.pdf   correction ACF in the long runs, mean of the five runs per closure
#   results_s1_traj.pdf    long runs of LinReg^E + AR(2), distributions of LinReg1, LinReg7, LinReg7 + AR(2)
# --------------------------------------------------------------------------------------------------
const S1_SETS = (("LinReg1", "TO_LRS/LinReg1", COL["LinReg1"]),
                 ("LinReg7", "TO_LRS/LinReg7", COL["LinReg7"]),
                 ("LinReg7 + AR(1)", "TO_LRS/LinReg7_ar1ls", to_color("#E69F00")),
                 ("LinReg7 + AR(2)", "TO_LRS/LinReg7_ar2n", to_color("#CC79A7")),
                 ("LinReg^E", "TO_LRS/Splice1_E0x7", to_color("#5B3A9E")),
                 ("LinReg^E + AR(2)", "TO_LRS/Splice1_E0x7_ar2n", to_color("#56B4E9")))
const S1_DISP = Dict("LinReg^E" => L"\mathrm{LinReg}^E", "LinReg^E + AR(2)" => L"\mathrm{LinReg}^E + \mathrm{AR(2)}")
s1disp(k) = get(S1_DISP, k, k)
s1col(k) = only(c for (l, _, c) in S1_SETS if l == k)
# The paper's names (story.md S9; Rik, 2026-10-30, on Fig. res-s1-dqacf: "also add the unregularized baseline"),
# for the legends; the fans keep s1disp, whose column titles would not fit the longer names.
const S1_NAME = Dict("LinReg1" => "unregularized baseline", "LinReg7" => "regularized baseline",
                     "LinReg7 + AR(1)" => "regularized baseline + AR(1)",
                     "LinReg7 + AR(2)" => "regularized baseline + AR(2)")
s1name(k) = get(S1_NAME, k, s1disp(k))
# Fig. res-s1-dqacf (Rik, 2026-10-30: "the colors ... cant be differentiated that well"): colour by the mean
# model (the two baselines' blue and vermillion, LinReg^E's violet of Fig. 6; dataviz validator: all checks pass,
# worst CVD dE 9.2), line style by the residual (white solid, AR(1) dotted, AR(2) dashed)
s1family(k) = startswith(k, "LinReg^E") ? to_color("#5B3A9E") : startswith(k, "LinReg7") ? COL["LinReg7"] :
              k == "LinReg1" ? COL["LinReg1"] : nothing
s1style(k) = endswith(k, "AR(1)") ? :dot : endswith(k, "AR(2)") ? :dash : :solid

function fig_s1_fans()
    cl = ("LinReg7", "LinReg7 + AR(1)", "LinReg^E", "LinReg^E + AR(2)")
    # each "+" column adds to the column on its left (as the step-2 fans)
    fans_figure(("LinReg7", "LinReg7_ar1ls", "Splice1_E0x7", "Splice1_E0x7_ar2n"),
                (rdisp("LinReg7"), "+ AR(1)", rdisp("LinReg^E"), "+ AR(2)"), map(s1col, cl), "results_s1_fans.pdf")
end

"""
The correction's ACF in the long runs, as Fig. 6 but the mean of the five runs per closure. `table`,
`disp`, `file` and `tag` default to step 1's (step 3a, 2026-10-26).
"""
function fig_s1_dqacf(; L = 200, cl = ("LinReg1", "LinReg7", "LinReg7 + AR(1)", "LinReg7 + AR(2)", "LinReg^E",
                                          "LinReg^E + AR(2)"),
                      table = S1_SETS, disp = s1name, file = "results_s1_dqacf.pdf", tag = "s1", nbanks = 3,
                      colour = s1family, style = s1style, ref_under = true)
    lags = 1:L
    sets = [(k, dir, something(colour(k), col)) for (k, dir, col) in (s for k in cl for s in table if s[1] == k)]
    # the record: a wide grey line under the closures where line styles carry the residual (step 1), else dashed
    refkw = ref_under ? (color = :gray72, linewidth = 2.6, linestyle = :solid) : (color = C_REF, linewidth = 1.1, linestyle = :dash)
    dqref = REC["q"][:, 2:end] .- REC["q_star"]
    A = Dict{String,Any}()
    for (k, dir, _) in sets
        rs = longruns(dir)
        kp = [gate_keep(dq_of(r), hist_len_of(dir))[101:end] for r in rs]      # as Fig. 6
        A[k] = [reduce(hcat, [autocorr_masked(dq_of(r)[i, 101:end], m, L) for (r, m) in zip(rs, kp)]) for i in 1:NQ]
        @printf("%s dqacf: %-16s steps left out per run (firing + %d after): %s\n", tag, k, hist_len_of(dir),
                join((count(!, m) for m in kp), " "))
    end
    fig = Figure(size = (W, 250), figure_padding = (2, 6, 2, 2))
    axs = qoi_axes(fig; LAGAX...)
    for i in 1:NQ
        ar = autocorr(collect(dqref[i, :]), L)
        ax = axs[i]
        hlines!(ax, [0.0]; color = :gray70, linewidth = 0.5)
        ref_under && lines!(ax, lags, ar[2:end]; refkw...)
        for (k, _, col) in sets
            am = vec(mean(A[k][i]; dims = 2))
            @printf("%s dqacf: %-8s %-16s lag1 %.2f (record %.2f), lag 10 / 50 %.2f / %.2f (record %.2f / %.2f), max |mean - record| %.2f, max |run - mean| %.2f\n",
                    tag, LABELS[i], k, am[2], ar[2], am[11], am[51], ar[11], ar[51], maximum(abs, am[2:end] .- ar[2:end]),
                    maximum(abs, A[k][i][2:end, :] .- am[2:end]))
            lines!(ax, lags, am[2:end]; color = col, linewidth = 1.1, linestyle = style(k))
        end
        ref_under || lines!(ax, lags, ar[2:end]; refkw...)
        r, cc = pos(i)
        r == 2 ? (ax.xlabel = "lag (steps)") : (ax.xticklabelsvisible = false)
        cc == 1 ? (ax.ylabel = "autocorrelation") : (ax.yticklabelsvisible = false)
        xlims!(ax, 1, L); ylims!(ax, -0.3, 1.02)
    end
    Legend(fig[3, 1:3], [[LineElement(; refkw...)]; [LineElement(color = c, linestyle = style(k)) for (k, _, c) in sets]],
           ["tracked record"; [disp(k) for (k, _, _) in sets]]; orientation = :horizontal, nbanks)
    rowgap!(fig.layout, 3); colgap!(fig.layout, 10)
    savefig(file, fig)
end

function fig_s1_traj()
    fig_r1_traj("LinReg^E + AR(2)"; others = ("LinReg1", "LinReg7", "LinReg7 + AR(2)"),
                file = "results_s1_traj.pdf", table = S1_SETS, disp = rdisp,
                runs_label = L"\mathrm{LinReg}^E + \mathrm{AR(2)},\ \lambda = 1\ \mathrm{(5\ runs)}", nbanks = 2)
    # Fig. res-s11-longrun (Sec. 7.1.2) in the colours of the other three
    fig_r1_traj("LinReg7 + AR(2)"; others = ("LinReg1", "LinReg7"), file = "results_s1_traj_l7ar2.pdf",
                table = S1_SETS)
end

# --------------------------------------------------------------------------------------------------
# 🔑 `--step s2all` (Rik, 2026-10-22: "rework the step-2 figures to show the scale on each base, as
# for step 1 (one subset of closures per figure, the same colours)"; Fig. 19, the correction's ACF,
# dropped: the scale leaves the long-run colour within 0.06 of its base's on every base). The step-1
# closures keep their colours; LinReg1 + scale keeps the green of the earlier step-2 figures, LinReg^E +
# AR(2) + scale is wine. A ninth hue distinct from all eight cannot be had (validate_palette.js, all
# pairs), so LinReg7 + scale is LinReg7's vermillion, dashed (it never shares a figure with LinReg7).
#   results_s2all_fans.pdf   hindcast fans: LinReg1 | + scale | LinReg^E + AR(2) | + scale
#   results_s2all_traj.pdf   long runs of LinReg^E + AR(2) + scale; distributions of its base, LinReg1
#                            and LinReg7 + scale
# --------------------------------------------------------------------------------------------------
const S2_SETS = (S1_SETS...,
                 ("LinReg1 + power-law scale", "TO_LRS/LinReg1_pl", to_color("#009E73")),
                 ("LinReg7 + power-law scale", "TO_LRS/LinReg7_pl", COL["LinReg7"]),
                 ("LinReg^E + AR(2) + power-law scale", "TO_LRS/Splice1_E0x7_ar2n_pl", to_color("#882255")))
const S2_STYLE = Dict("LinReg7 + power-law scale" => :dash)
s2disp(k) = k == "LinReg^E + AR(2) + power-law scale" ? rich("LinReg", superscript("E"), " + AR(2) + power-law scale") :
            s1disp(k)
s2col(k) = only(c for (l, _, c) in S2_SETS if l == k)

fig_s2_fans() = fans_figure(("LinReg1", "LinReg1_pl", "Splice1_E0x7_ar2n", "Splice1_E0x7_ar2n_pl"),
                            ("LinReg1", "+ power-law scale", s1disp("LinReg^E + AR(2)"), "+ power-law scale"),
                            map(s2col, ("LinReg1", "LinReg1 + power-law scale", "LinReg^E + AR(2)",
                                        "LinReg^E + AR(2) + power-law scale")), "results_s2all_fans.pdf")

fig_s2_traj() = fig_r1_traj("LinReg^E + AR(2) + power-law scale";
                            others = ("LinReg^E + AR(2)", "LinReg1", "LinReg7 + power-law scale"),
                            file = "results_s2all_traj.pdf", table = S2_SETS, disp = s2disp,
                            runs_label = rich("LinReg", superscript("E"), " + AR(2) + power-law scale (5 runs)"),
                            styles = S2_STYLE, nbanks = 2)

# --------------------------------------------------------------------------------------------------
# 🔑 `--step s3a` (2026-10-26): Sec. 7.3, the CNN mean of step 3a (card analysis/cards/step3a.md). The
# network-path closures keep their hindcasts in D6_<name> and their long runs in
# TO_LSTM/step3/closures/<name>. One colour per closure in all three figures: LinReg1's blue, then
# Okabe-Ito and the violet and wine of Figs res-s1-*/res-s2-* (validate_palette.js --pairs all over
# LinReg1, LinReg7 and the six: every check passes; pink-green at deutan dE 7.6, in the floor band,
# relieved by the titles and legends; orange, pink and sky blue below 3:1 on white, as in step 1).
#   results_s3a_fans.pdf    hindcast fans: LinReg1 | CNN (RMSE) + MVG | CNN (CRPS) + MVG | + learned head
#   results_s3a_traj.pdf    long runs of CNN (RMSE) + MVG; distributions of LinReg1 and the CRPS closures
#   results_s3a_dqacf.pdf   correction ACF in the long runs, mean of the five runs per closure
# --------------------------------------------------------------------------------------------------
const S3_DIR = "TO_LSTM/step3/closures/"
const S3_SETS = (("LinReg1", "TO_LRS/LinReg1", COL["LinReg1"]),
                 ("LinReg7", "TO_LRS/LinReg7", COL["LinReg7"]),
                 ("CNN (RMSE) + MVG", S3_DIR * "CNN_rmse_mvg", to_color("#009E73")),
                 ("CNN (CRPS) + MVG", S3_DIR * "CNN_crps_mvg", to_color("#E69F00")),
                 ("CNN (CRPS) + learned head", S3_DIR * "CNN_crps_head", to_color("#CC79A7")),
                 ("CNN (CRPS) + learned scales", S3_DIR * "CNN_crps_headcorr", to_color("#882255")),
                 ("CNN (RMSE) + AR(2)", S3_DIR * "CNN_rmse_ar2n", to_color("#56B4E9")),
                 ("CNN (RMSE) + power-law scale", S3_DIR * "CNN_rmse_pl", to_color("#5B3A9E")))
s3col(k) = only(c for (l, _, c) in S3_SETS if l == k)
s3d6(k) = basename(only(d for (l, d, _) in S3_SETS if l == k))     # the hindcast is D6_<basename>

function fig_s3a_fans(; cl = ("LinReg1", "CNN (RMSE) + MVG", "CNN (CRPS) + MVG", "CNN (CRPS) + learned head"))
    # column titles: the full names (with "(λ = 0)", "CNN (CRPS), independent draws") overrun the columns
    fans_figure(map(s3d6, cl), ("unregularized baseline", "CNN (RMSE) + MVG", "CNN (CRPS) + MVG", "+ independent draws"),
                map(s3col, cl), "results_s3a_fans.pdf")
end

fig_s3a_traj() = fig_r1_traj("CNN (RMSE) + MVG"; others = ("LinReg1", "CNN (CRPS) + MVG", "CNN (CRPS) + learned head"),
                             file = "results_s3a_traj.pdf", table = S3_SETS, nbanks = 2)

fig_s3a_dqacf() = fig_s1_dqacf(; cl = ("LinReg1", "CNN (RMSE) + MVG", "CNN (CRPS) + MVG", "CNN (CRPS) + learned head",
                                       "CNN (RMSE) + AR(2)"),
                               table = S3_SETS, disp = identity, file = "results_s3a_dqacf.pdf", tag = "s3a",
                               nbanks = 2, colour = k -> nothing, style = k -> :solid, ref_under = false)

"""
The correction's ACF in the long runs, as Fig. 6, for LinReg1, LinReg7 and the step's closure against the
record (s11: also LinReg7 + AR(1)).
"""
function fig_r1_dqacf(; L = 200)
    withenv("PAPER45_DQ_EXTRA" => DQ_EXTRA) do
        fig_dqacf(; L)
    end
    mv(joinpath(FIGDIR, "colour_dq_acf.pdf"), joinpath(FIGDIR, "results_$(STEP)_dqacf.pdf"); force = true)
    fig_dqacf(; L, linrege = true)       # restore Fig. 6 (colour_dq_acf.pdf) as the paper has it
end


# --------------------------------------------------------------------------------------------------
# Step 3c (Rik, 2026-11-02: "Add both"; story.md rule B3, every reading visible): the spread-skill ratio by
# lead of the unregularized baseline and of it trained with its own noise, as Fig. base-spread (Sec. 4.1):
# per (QoI, lead) cell on the held-out hindcast with a 90 % IC-block interval, and the long-run ratio at the
# right. Joint mask: a member that diverged in either closure is left out of both. Sky blue is below 3:1 on
# white (dataviz validator), so the noise-trained closure is also dashed, with diamond markers.
#   results_s3c_spread.pdf
# --------------------------------------------------------------------------------------------------
const S3C_SPREAD = (("LinReg1", "D6_LinReg1", "TO_LRS/LinReg1", COL["LinReg1"], :solid, :circle),
                    ("LinReg1_nt", "D6_LinReg1_nt", "TO_LRS/LinReg1_nt", to_color("#56B4E9"), :dash, :diamond))
const S3C_NAME = Dict("LinReg1" => "unregularized baseline", "LinReg1_nt" => "trained with its noise")

"Long-run spread-skill per QoI of the runs in `dir` (`longrun_ratio`, by directory)."
function longrun_ratio_dir(dir)
    rs = longruns(dir)
    K = min(minimum(size(r.q, 2) for r in rs), size(TRUTH.q, 2))
    arr = Array{Float64}(undef, K, NQ, length(rs))
    for (j, r) in enumerate(rs)
        arr[:, :, j] .= transpose(r.q[:, 1:K])
    end
    return spread_skill(arr, transpose(TRUTH.q[:, 1:K]))
end

"""
    spread_figure(sets, names, file; tag, ylo = 0.3, nbanks = 1)

The spread-skill ratio by lead of the closures `sets` (`(label, D6 dir, long-run dir, colour, line style,
marker)`), per QoI on the held-out hindcast with a 90 % IC-block interval, and the long-run ratio at the
right; joint mask over all of them. `names[label]` is the legend. Shared by Figs res-s2b-spread (`--step s3c`)
and res-s4-spread (`--step s4`).
"""
function spread_figure(sets, names, file; tag, ylo = 0.3, nbanks = 1)
    ens = Dict(s[1] => load_members(joinpath(OUTD, s[2])) for s in sets)
    ks = sort(intersect((e.ks for e in values(ens))...))
    grid = filter(<=(minimum(e.nlead for e in values(ens))), LEADS)
    asm = Dict(c => (restrict(ens[c], ks), assemble(restrict(ens[c], ks), TRUTH, grid)...) for c in keys(ens))
    mask_joint!([asm[s[1]][2] for s in sets])
    t = asm[first(sets)[1]][1].t
    x = grid .* DT
    xl = 6.0
    fig = Figure(size = (W, 250), figure_padding = (2, 6, 2, 2))
    axs = qoi_axes(fig; xscale = log10, yscale = log10,
                   xticks = ([x[[1, 3, 5, 6]]; xl], [[@sprintf("%g", v) for v in x[[1, 3, 5, 6]]]; "long"]),
                   yticks = [0.25, 0.5, 0.8, 1.25, 2], ytickformat = vs -> [@sprintf("%g", v) for v in vs])
    for (c, _, ld, col, ls, mk) in sets
        _, fc, tr = asm[c]
        mom = cell_moments(fc, tr)
        r = cell_ratios(mom)
        lo, hi = ratio_ci(mom, t)
        lr = longrun_ratio_dir(ld)
        @printf("%s spread: %-10s calibrated %2d / 36; r <= 0.5 TU %s; r > 0.5 TU %s; long run %s\n", tag, c,
                calibrated_count(r), join((@sprintf("%.2f", v) for v in vec(r[:, x .<= 0.5])), " "),
                join((@sprintf("%.2f", v) for v in vec(r[:, x .> 0.5])), " "),
                join((@sprintf("%.2f", v) for v in lr.per_qoi), " "))
        for i in 1:NQ
            ax = axs[i]
            band!(ax, x, lo[i, :], hi[i, :]; color = (col, 0.18))
            lines!(ax, x, r[i, :]; color = col, linewidth = 1.1, linestyle = ls)
            scatter!(ax, x, r[i, :]; color = col, marker = mk, markersize = 4)
            scatter!(ax, [xl], [lr.per_qoi[i]]; color = col, marker = mk, markersize = 5)
        end
    end
    for (i, ax) in enumerate(axs)
        hspan!(ax, CAL_BAND...; color = (:gray50, 0.13))
        vlines!(ax, [sqrt(x[end] * xl)]; color = :gray60, linewidth = 0.5, linestyle = :dot)
        xlims!(ax, x[1] / 1.4, xl * 1.4)
        ylims!(ax, ylo, 2.6)
        r, cc = pos(i)
        r == 2 && (ax.xlabel = "lead (TU)")
        r == 1 && (ax.xticklabelsvisible = false)
        cc == 1 ? (ax.ylabel = "spread-skill ratio") : (ax.yticklabelsvisible = false)
    end
    Legend(fig[3, 1:3], [[LineElement(color = col, linestyle = ls), MarkerElement(color = col, marker = mk, markersize = 4)]
                         for (_, _, _, col, ls, mk) in sets], [names[s[1]] for s in sets];
           orientation = :horizontal, nbanks, tellheight = true)
    rowgap!(fig.layout, 3); colgap!(fig.layout, 4)
    savefig(file, fig)
end
fig_s3c_spread() = spread_figure(S3C_SPREAD, S3C_NAME, "results_s3c_spread.pdf"; tag = "s3c")

# --------------------------------------------------------------------------------------------------
# Step 4 (2026-11-06, Rik: "Yes, make it"; card analysis/cards/step4.md): the spread-skill ratio by lead, as
# Fig. res-s2b-spread, of the CNN on a frozen linear mean model against its skip, one pair per skip: step 2b and
# its network with the learned head (k1b: the best long runs), the regularized baseline and its network with the
# learned sds and refitted correlation (k2a: it improves on its skip). Colours: step 2b keeps its sky blue, the
# regularized baseline its vermillion, the networks bluish green / reddish purple; validated (dataviz
# validate_palette.js, all pairs, light: pass; CVD green-purple 7.6 and contrast < 3:1 for sky blue / purple ->
# secondary encoding: skips dashed, networks solid, one marker each, and the legend).
#   results_s4_spread.pdf
# --------------------------------------------------------------------------------------------------
const S4_SPREAD = (("LinReg1_nt", "D6_LinReg1_nt", "TO_LRS/LinReg1_nt", to_color("#56B4E9"), :dash, :diamond),
                   ("LinReg1_nt_CNN_crps_nt_head", "D6_LinReg1_nt_CNN_crps_nt_head",
                    "TO_LSTM/step3/closures/LinReg1_nt_CNN_crps_nt_head", to_color("#009E73"), :solid, :circle),
                   ("LinReg7", "D6_LinReg7", "TO_LRS/LinReg7", COL["LinReg7"], :dash, :rect),
                   ("LinReg7_CNN_crps_nt_headcorr", "D6_LinReg7_CNN_crps_nt_headcorr",
                    "TO_LSTM/step3/closures/LinReg7_CNN_crps_nt_headcorr", to_color("#CC79A7"), :solid, :utriangle))
const S4_NAME = Dict("LinReg1_nt" => "noise-trained mean model, λ = 0",
                     "LinReg1_nt_CNN_crps_nt_head" => "+ nonlinear term, independent draws",
                     "LinReg7" => "regularized baseline, λ = 1",
                     "LinReg7_CNN_crps_nt_headcorr" => "+ nonlinear term, refitted corr.")
# LinReg7 reaches 0.28 at short leads (ylo 0.25); four names in two rows, one per skip (nbanks 2)
fig_s4_spread() = spread_figure(S4_SPREAD, S4_NAME, "results_s4_spread.pdf"; tag = "s4", ylo = 0.25, nbanks = 2)

# --------------------------------------------------------------------------------------------------
# Step 4, long runs (2026-11-11, Rik: "add a plot with long run trajectories and the long term distributions for
# these best performing models"), as Figs res-s1-longrun / res-s3a-longrun: per QoI the five long runs of k1b (step
# 2b + CNN, learned head) and of k2a (the regularized baseline + CNN, learned head, refitted correlation) side by
# side against the reference, and beside them the pooled distributions of the reference, the two baselines, step
# 2b (k1b's skip) and the two networks, with the pooled KS of each network. Colours as Fig. res-s4-spread, the
# unregularized baseline its blue (validate_palette.js --pairs all over the five, light: pass; CVD green-purple
# 7.6 and contrast < 3:1 for sky blue / purple, as Fig. res-s4-spread -> secondary encoding: networks solid, mean
# models without a network dashed, the unregularized baseline dotted to part it from step 2b's sky blue; the
# column titles). The paper's names (Table tab: res s4), grouped by skip as the table is.
#   results_s4_traj.pdf          `--step s4 traj`; `drop=LinReg1_nt` leaves step 2b out of the distributions
# --------------------------------------------------------------------------------------------------
const S4_TRAJ = (("LinReg1", "TO_LRS/LinReg1", COL["LinReg1"], :dot),
                 ("LinReg1_nt", "TO_LRS/LinReg1_nt", to_color("#56B4E9"), :dash),
                 ("LinReg1_nt_CNN_crps_nt_head", S3_DIR * "LinReg1_nt_CNN_crps_nt_head", to_color("#009E73"), :solid),
                 ("LinReg7", "TO_LRS/LinReg7", COL["LinReg7"], :dash),
                 ("LinReg7_CNN_crps_nt_headcorr", S3_DIR * "LinReg7_CNN_crps_nt_headcorr", to_color("#CC79A7"), :solid))
const S4_TRAJ_COLS = ("LinReg1_nt_CNN_crps_nt_head", "LinReg7_CNN_crps_nt_headcorr")
lam(v) = rich(rich("λ"; font = :italic), " = $v")
const S4_TRAJ_GROUP = ((lam(0), ("LinReg1", "LinReg1_nt", "LinReg1_nt_CNN_crps_nt_head")),
                       (lam(1), ("LinReg7", "LinReg7_CNN_crps_nt_headcorr")))
# the names of Fig. res-s4-spread (S4_NAME); in the legend the group title carries the λ
const S4_TRAJ_NAME = Dict("LinReg1" => "unregularized baseline", "LinReg1_nt" => "noise-trained mean model",
                          "LinReg1_nt_CNN_crps_nt_head" => S4_NAME["LinReg1_nt_CNN_crps_nt_head"],
                          "LinReg7" => "regularized baseline",
                          "LinReg7_CNN_crps_nt_headcorr" => S4_NAME["LinReg7_CNN_crps_nt_headcorr"])
const S4_TRAJ_TITLE = Dict("LinReg1_nt_CNN_crps_nt_head" => (rich("noise-trained mean model, ", lam(0)),
                                                             S4_NAME["LinReg1_nt_CNN_crps_nt_head"]),
                           "LinReg7_CNN_crps_nt_headcorr" => (rich("regularized baseline, ", lam(1)),
                                                              S4_NAME["LinReg7_CNN_crps_nt_headcorr"]))

"Mean and sd of the pooled runs `rs` over the reference's, QoI `i`."
pooled_ratios(rs, ref, i) = (x = reduce(vcat, (r[i, :] for r in rs));
                             (mean(x) / mean(ref[i, :]), std(x) / std(ref[i, :])))

function fig_s4_traj(; stride = 20, nbin = 60, drop = ())
    sets = [s for s in S4_TRAJ if !(s[1] in drop)]
    sty = Dict(k => (c, ls) for (k, _, c, ls) in sets)
    runs = Dict(k => [Float64.(r.q) for r in longruns(d)] for (k, d, _, _) in sets)
    ref = TRUTH.q
    t = (0:stride:(size(ref, 2) - 1)) .* DT
    ks = Dict(k => ensemble_ks(runs[k], ref).per_qoi for k in keys(runs))
    fig = Figure(size = (W, 560), figure_padding = (2, 8, 2, 2))
    for i in 1:NQ
        all_x = vcat(ref[i, :], (r[i, :] for k in keys(runs) for r in runs[k])...)
        lo, hi = extrema(all_x)
        pad = 0.04 * (hi - lo)
        for (c, k) in enumerate(S4_TRAJ_COLS)
            col = sty[k][1]
            ax = Axis(fig[i, c]; ylabel = c == 1 ? QLAB[i] : "", yticklabelsvisible = c == 1,
                      xticklabelsvisible = i == NQ, xlabel = i == NQ ? "t (TU)" : "", xticks = 0:50:100,
                      xticklabelsize = 7, yticklabelsize = 7, ylabelsize = 9, xlabelsize = 9)
            for q in runs[k]
                lines!(ax, t, q[i, 1:stride:(length(t) * stride)]; color = (col, 0.5), linewidth = 0.4, rasterize = 3)
            end
            lines!(ax, t, ref[i, 1:stride:end]; color = C_REF, linewidth = 0.6, rasterize = 3)
            xlims!(ax, 0, t[end]); ylims!(ax, lo - pad, hi + pad)
        end
        axd = Axis(fig[i, 3]; yticklabelsvisible = false, xticklabelsvisible = false,
                   xlabel = i == NQ ? "density" : "", xlabelsize = 9)
        edges = range(lo, hi; length = nbin + 1)
        mids = (edges[1:(end - 1)] .+ edges[2:end]) ./ 2
        dens(v) = [count(z -> a <= z < b, v) for (a, b) in zip(edges[1:(end - 1)], edges[2:end])] ./ (length(v) * step(edges))
        for (k, _, col, ls) in sets          # mean models first, networks on top
            lines!(axd, dens(reduce(vcat, (q[i, :] for q in runs[k]))), mids; color = col, linestyle = ls,
                   linewidth = k in S4_TRAJ_COLS ? 1.1 : 0.8)
        end
        lines!(axd, dens(ref[i, :]), mids; color = C_REF, linewidth = 1.0)
        # the networks' KS in ink, each beside a stroke of its colour (text never wears the series colour)
        text!(axd, 0.96, 0.97; text = "KS", space = :relative, align = (:right, :top), fontsize = 6.5)
        for (j, k) in enumerate(S4_TRAJ_COLS)
            y = 0.92 - 0.15j
            text!(axd, 0.96, y; text = @sprintf("%.2f", ks[k][i]), space = :relative, align = (:right, :center),
                  fontsize = 6.5)
            lines!(axd, [0.50, 0.64], [y, y]; space = :relative, color = sty[k][1], linewidth = 1.6)
        end
        ylims!(axd, lo - pad, hi + pad); xlims!(axd, 0, nothing)
    end
    colsize!(fig.layout, 3, Relative(0.2))
    le(k) = LineElement(color = sty[k][1], linestyle = sty[k][2], linewidth = 2.0)
    groups = [(g, filter(in(keys(sty)), ks_)) for (g, ks_) in S4_TRAJ_GROUP]
    # one row per skip (a horizontal Legend puts its groups side by side), the reference after the last
    gl = GridLayout(fig[NQ + 1, 1:3])
    for (r, (g, keys_)) in enumerate(groups)
        el = [[le(k) for k in keys_]]; lab = [[S4_TRAJ_NAME[k] for k in keys_]]; tit = Any[g]
        if r == length(groups)
            push!(el, [LineElement(color = C_REF, linewidth = 2.0)]); push!(lab, ["reference"]); push!(tit, " ")
        end
        # patches 16 pt (were 20): the first row's names would otherwise run past the right edge
        Legend(gl[r, 1], el, lab, tit; orientation = :horizontal, titleposition = :left, labelsize = 8, titlesize = 8,
               titlefont = :regular, patchsize = (16, 6), groupgap = 10, tellwidth = false, halign = :left)
    end
    rowgap!(gl, 1)
    # column titles, two lines as two Labels in a row above (a line break in rich text leaves a blank line
    # between); fig[0, c] prepends that row, so it comes after the legend's fig[NQ + 1, ...]
    for (c, k) in enumerate(S4_TRAJ_COLS)
        tl = GridLayout(fig[0, c])
        for (r, s) in enumerate(S4_TRAJ_TITLE[k])
            Label(tl[r, 1], s; fontsize = 8, tellwidth = false, padding = (0, 0, 0, 0))
        end
        rowgap!(tl, 1)
    end
    rowgap!(fig.layout, 3); colgap!(fig.layout, 3); colgap!(fig.layout, 1, 10)
    for (k, _, _, _) in sets
        rat = [pooled_ratios(runs[k], ref, i) for i in 1:NQ]
        @printf("s4 traj: %-30s KS %s (sum %.2f) | mean/ref %s | sd/ref %s\n", k,
                join((@sprintf("%.3f", v) for v in ks[k]), " "), sum(ks[k]),
                join((@sprintf("%.3f", r[1]) for r in rat), " "), join((@sprintf("%.3f", r[2]) for r in rat), " "))
    end
    savefig(isempty(drop) ? "results_s4_traj.pdf" : "results_s4_traj_drop.pdf", fig)
end

if abspath(PROGRAM_FILE) == @__FILE__
    i = findfirst(==("--step"), ARGS)
    args = i === nothing ? ARGS : ARGS[setdiff(eachindex(ARGS), (i, i + 1))]
    if STEP == "s1"
        want = isempty(args) ? ["fans", "dqacf", "traj"] : args
        "fans" in want && fig_s1_fans()
        "dqacf" in want && fig_s1_dqacf()
        "traj" in want && fig_s1_traj()
        exit()
    end
    if STEP == "s2all"
        want = isempty(args) ? ["fans", "traj"] : args
        "fans" in want && fig_s2_fans()
        "traj" in want && fig_s2_traj()
        exit()
    end
    if STEP == "s3c"
        want = isempty(args) ? ["spread"] : args
        "spread" in want && fig_s3c_spread()
        exit()
    end
    if STEP == "s4"
        want = isempty(args) ? ["spread"] : args
        "spread" in want && fig_s4_spread()
        "traj" in want && fig_s4_traj()
        "drop=LinReg1_nt" in want && fig_s4_traj(; drop = ("LinReg1_nt",))
        exit()
    end
    if STEP == "s3a"
        want = isempty(args) ? ["fans", "traj", "dqacf"] : args
        "fans" in want && fig_s3a_fans()
        "traj" in want && fig_s3a_traj()
        "dqacf" in want && fig_s3a_dqacf()
        exit()
    end
    want = isempty(args) ? ["fans", "longrun", "dqacf"] : args
    "fans" in want && fig_r1_fans()
    "longrun" in want && fig_r1_longrun()
    "dqacf" in want && fig_r1_dqacf()
    if "traj" in want
        fig_r1_traj(SLAB; others = ("LinReg1", "LinReg7"), file = "results_$(STEP)_traj.pdf")
        if STEP == "s11"                 # the baselines' own panels, once
            fig_r1_traj("LinReg1"; file = "results_traj_LinReg1.pdf")
            fig_r1_traj("LinReg7"; file = "results_traj_LinReg7.pdf")
        end
    end
end
