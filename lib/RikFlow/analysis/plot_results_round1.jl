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
    # `figpath`: where savefig put each name (the paper's figs/ only for figures the paper includes, 2026-12-16)
    mv(figpath("colour_dq_acf.pdf"), figpath("results_$(STEP)_dqacf.pdf"); force = true)
    fig_dqacf(; L, linrege = true)       # restore colour_dq_acf.pdf as Fig. colour-dq-acf had it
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
function spread_figure(sets, names, file; tag, ylo = 0.3, nbanks = 1, bands = true, joint = true, rows = nothing)
    ens = Dict(s[1] => load_members(joinpath(OUTD, s[2])) for s in sets)
    ks = sort(intersect((e.ks for e in values(ens))...))
    grid = filter(<=(minimum(e.nlead for e in values(ens))), LEADS)
    asm = Dict(c => (restrict(ens[c], ks), assemble(restrict(ens[c], ks), TRUTH, grid)...) for c in keys(ens))
    # joint = false: each closure on its own members (a diverged member drops out of its own closure only, from its
    # stop on; `cell_moments` skips NaN members cell by cell), the scoring rule of the paper since 2026-12-01
    joint && mask_joint!([asm[s[1]][2] for s in sets])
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
            bands && band!(ax, x, lo[i, :], hi[i, :]; color = (col, 0.18))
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
    el(s) = [LineElement(color = s[4], linestyle = s[5]), MarkerElement(color = s[4], marker = s[6], markersize = 4)]
    if rows === nothing
        Legend(fig[3, 1:3], [el(s) for s in sets], [names[s[1]] for s in sets]; orientation = :horizontal, nbanks,
               tellheight = true)
    else    # one legend row per group of closures (`rows`: vectors of labels), left-aligned
        gl = GridLayout(fig[3, 1:3])
        bylab = Dict(s[1] => s for s in sets)
        for (r, labs) in enumerate(rows)
            Legend(gl[r, 1], [el(bylab[c]) for c in labs], [names[c] for c in labs]; orientation = :horizontal,
                   tellwidth = false, halign = :left, framevisible = false, padding = (0, 0, 0, 0))
        end
        rowgap!(gl, 1)
    end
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
# 2026-12-03 (the read-through session for Rik: "yes go ahead, regenerate the res-s4 figures"; reading point 79): the
# stage-2 closures of Table 6 replace the step-4 networks: nt1_main (LinReg° + CNN term) and nt7_main (λ = 1 + CNN
# term), both deployed with their learned sds and independent draws (card stage1_retrain.md), on their frozen models
# LinReg1_nt and LinReg7; names as in Table 6 / Fig. 8 (LinReg° in figures, the text's noise-trained mean model).
# --------------------------------------------------------------------------------------------------
const S4_N1, S4_N7 = "stage1_nt1_main", "stage1_nt7_main"
const S4_SPREAD = (("LinReg1_nt", "D6_LinReg1_nt", "TO_LRS/LinReg1_nt", to_color("#56B4E9"), :dash, :diamond),
                   (S4_N1, "D6_" * S4_N1, "TO_LSTM/step3/closures/" * S4_N1, to_color("#009E73"), :solid, :circle),
                   ("LinReg7", "D6_LinReg7", "TO_LRS/LinReg7", COL["LinReg7"], :dash, :rect),
                   (S4_N7, "D6_" * S4_N7, "TO_LSTM/step3/closures/" * S4_N7, to_color("#CC79A7"), :solid, :utriangle))
# ○ as in Table 6: trained with its own noise (without it the name is the recorded-history term of Table 6)
const S4_NAME = Dict("LinReg1_nt" => "LinReg° ○", S4_N1 => "LinReg° + CNN term ○",
                     "LinReg7" => "λ = 1 (regularized baseline)", S4_N7 => "λ = 1 + CNN term ○")
# LinReg7 reaches 0.28 at short leads (ylo 0.25); four names in two rows, one per skip (nbanks 2)
fig_s4_spread() = spread_figure(S4_SPREAD, S4_NAME, "results_s4_spread.pdf"; tag = "s4", ylo = 0.25, nbanks = 2)

# --------------------------------------------------------------------------------------------------
# One spread-skill figure for Sec. 7.3 (2026-12-03, the read-through session for Rik: "merge them and drop the bands"):
# Figs res-s2b-spread and res-s4-spread in one, without the interval bands, each closure on its own members (λ = 0
# loses 3 of 900 members). Two colour families, as Fig. res-s4-longrun (the same five colours, validated there):
# λ = 0 -> LinReg° -> LinReg° + CNN term, and λ = 1 -> λ = 1 + CNN term; one legend row per family.
#   results_spread.pdf     `--step s4 merged`
# --------------------------------------------------------------------------------------------------
# (λ = 0's hindcast lives under analysis/output on the laptop, not exp_square_HIT/output)
const SPREAD_MERGED = (("LinReg1", joinpath("..", "..", "analysis", "output", "D6_LinReg1"), "TO_LRS/LinReg1", COL["LinReg1"],
                        :dot, :hexagon), S4_SPREAD[1],
                       S4_SPREAD[2], S4_SPREAD[3], S4_SPREAD[4])
const SPREAD_MERGED_NAME = merge(S4_NAME, Dict("LinReg1" => "λ = 0 (unregularized baseline)"))
fig_spread_merged() = spread_figure(SPREAD_MERGED, SPREAD_MERGED_NAME, "results_spread.pdf"; tag = "merged",
                                    ylo = 0.25, bands = false, joint = false,
                                    rows = (("LinReg1", "LinReg1_nt", S4_N1), ("LinReg7", S4_N7)))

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
# Three columns (2026-12-03, the read-through session for Rik: "Three columns"): the two CNN terms trained with
# their own noise and the λ = 1 term trained on the recorded history (rec7_crps, its five long runs of job
# 29929079); in the distributions the reference, the regularized baseline, LinReg° and the three terms (λ = 0
# left out), the KS of the three terms per panel; Table 6's names. rec7_crps in orange (Machado-CVD OKLab distance
# over the five: no new pair below 8; the λ = 0 blue stays that model's colour in the other figures).
# Two columns again (2026-12-07, the Sec. 7 reading session; Rik: "maybe we drop fig 9 or at least the 'collapsing
# closure'", "Yes, all"): rec7_crps's column, density and KS dropped (Sec. 7.5 cites its table for its long runs).
#   results_s4_traj.pdf          `--step s4 traj`; `drop=LinReg1_nt` leaves LinReg° out of the distributions
# A zoom (2026-12-18, review round: the trajectories over 40-60 TU only, the distributions and KS still of the full
# 100 TU, LinReg° left out): `tw` the trace panels' time window, at a stride that keeps the full figure's points per
# panel width.
#   results_s4_traj_zoom.pdf     `--step s4 zoom`
# The same zoom for the two baselines (2026-12-18, review round): λ = 0 and λ = 1 as the columns, their deployed
# long runs, the densities of the reference and the two baselines, each baseline's KS; λ = 0 in its own colour.
#   results_s4_traj_zoom_baselines.pdf   `--step s4 zoombase`
# The closures' zoom with a third trace column, λ = 1 (2026-12-18, review round), its KS beside the closures'.
#   results_s4_traj_zoom_lam1.pdf        `--step s4 zoomlam1`
#   results_s4_traj_zoom_lam1_80.pdf     `--step s4 zoomlam1_80`, the same on 80-100 TU
# The same with LinReg^E, λ = 1 (Splice1_E0x7) in λ = 1's place, in the trace column and the densities, in its
# colour of the tie-back figures (OKLab distance to the two closures' colours >= 22 for normal, protan, deutan and
# tritan vision).
#   results_s4_traj_zoom_linrege.pdf     `--step s4 zoomlinrege`
# The same with hindcast fans in the trace panels (2026-12-18, review round): each closure's ten members (the deployed
# seed's D6 hindcasts, Table 4's), drawn as Fig. 2 draws them (members from the end of the warm-up, a dashed line at
# the forecast start); the densities and KS still of the long runs. The fans tile the window without overlap (review
# round: "use non-overlapping hindcasts"; `tile_ics`). `fans` maps a column to its D6 directory, `fan_t` the IC times
# or :tile.
#   results_s4_fans_linrege.pdf          `--step s4 fanslinrege`
# --------------------------------------------------------------------------------------------------
# colours: CCOL (plot_paper_secs45.jl), one per closure in every figure
const S4_TRAJ = (("LinReg1_nt", "TO_LRS/LinReg1_nt", CCOL["LinReg1_nt"], :dash),
                 ("LinReg7", "TO_LRS/LinReg7", CCOL["LinReg7"], :dash),
                 (S4_N1, S3_DIR * S4_N1, CCOL["nt1_main"], :solid),
                 (S4_N7, S3_DIR * S4_N7, CCOL["nt7_main"], :solid))
const S4_TRAJ_COLS = (S4_N1, S4_N7)
# Table 6's names; the mean models in the first legend row, the terms in the second
const S4_TRAJ_ROWS = (("LinReg7", "LinReg1_nt"), (S4_N1, S4_N7))
const S4_TRAJ_NAME = Dict("LinReg1_nt" => "LinReg° ○", S4_N1 => S4_NAME[S4_N1],
                          "LinReg7" => DISP["LinReg7"], S4_N7 => rich(lam(1), " + CNN term ○"))
const S4_TRAJ_TITLE = Dict(S4_N1 => (S4_TRAJ_NAME[S4_N1], "trained with its own noise"),
                           S4_N7 => (S4_TRAJ_NAME[S4_N7], "trained with its own noise"))
# the layout of the closures' figure, and with λ = 1 as a third trace column:
# (sets, columns, legend rows, names, column titles)
const S4_CLOS = (S4_TRAJ, S4_TRAJ_COLS, S4_TRAJ_ROWS, S4_TRAJ_NAME, S4_TRAJ_TITLE)
const S4_LAM1 = (S4_TRAJ, (S4_TRAJ_COLS..., "LinReg7"), S4_TRAJ_ROWS, S4_TRAJ_NAME,
                 merge(S4_TRAJ_TITLE, Dict("LinReg7" => (lam(1), "regularized baseline"))))
const LINREGE = rich("LinReg", superscript("E"), ", ", lam(1))
const S4_LINE = ((("E0x7", "TO_LRS/Splice1_E0x7", CCOL["E0x7"], :dash),
                  (S4_N1, S3_DIR * S4_N1, CCOL["nt1_main"], :solid),
                  (S4_N7, S3_DIR * S4_N7, CCOL["nt7_main"], :solid)),
                 (S4_TRAJ_COLS..., "E0x7"), (("E0x7",), S4_TRAJ_COLS), merge(S4_TRAJ_NAME, Dict("E0x7" => LINREGE)),
                 merge(S4_TRAJ_TITLE, Dict("E0x7" => (LINREGE, rich("ridge on ", rich("E"; font = :italic),
                                                                     subscript("[0,6]"), " alone")))))
# the baselines' variant
const S4_BASE = ((("LinReg1", "TO_LRS/LinReg1", CCOL["LinReg1"], :solid),
                  ("LinReg7", "TO_LRS/LinReg7", CCOL["LinReg7"], :solid)),
                 ("LinReg1", "LinReg7"), (("LinReg1", "LinReg7"),), DISP,
                 Dict("LinReg1" => (lam(0), "unregularized baseline"), "LinReg7" => (lam(1), "regularized baseline")))

"Mean and sd of the pooled runs `rs` over the reference's, QoI `i`."
pooled_ratios(rs, ref, i) = (x = reduce(vcat, (r[i, :] for r in rs));
                             (mean(x) / mean(ref[i, :]), std(x) / std(ref[i, :])))

"""
The grid ICs of the hindcasts in `dir` whose fans tile the window `tw` without overlap: the first IC whose forecast
(after the warm-up) starts at or after `tw[1]`, each next one the first whose forecast starts at or after the previous
fan's end, until a fan would run past `tw[2]`.
"""
function tile_ics(dir, tw; tol = 1e-9)
    ens = load_members(dir)
    nwarm, ncol = jldopen(f -> (f["nwarm"], size(f["q"], 2)), last(first(ens.files[first(ens.ks)])))
    out, free = Float64[], tw[1]
    for tk in sort(ens.t)
        t0, t1 = tk + nwarm * DT, tk + (ncol - 1) * DT
        t0 >= free - tol || continue
        t1 <= tw[2] + tol || break
        push!(out, tk); free = t1
    end
    return Tuple(out)
end

function fig_s4_traj(; stride = 20, nbin = 60, drop = (), tw = nothing, file = nothing,
                     layout = S4_CLOS, fans = nothing, fan_t = (40.25, 45.0, 50.0, 54.75))
    table, cols, legrows, names, titles = layout
    sets = [s for s in table if !(s[1] in drop)]
    sty = Dict(k => (c, ls) for (k, _, c, ls) in sets)
    runs = Dict(k => [Float64.(r.q) for r in longruns(d)] for (k, d, _, _) in sets)
    ref = TRUTH.q
    t = (0:stride:(size(ref, 2) - 1)) .* DT
    it = tw === nothing ? eachindex(t) : findall(x -> tw[1] <= x <= tw[2], t)   # the trace panels' samples
    @printf("s4 traj: %d samples of %d steps; t %.4f .. %.4f TU in the panels\n", length(t), size(ref, 2),
            t[first(it)], t[last(it)])
    ks = Dict(k => ensemble_ks(runs[k], ref).per_qoi for k in keys(runs))
    nc = length(cols)
    # the hindcast members per column: (t, q) from the end of the warm-up, and the forecast starts
    fans !== nothing && fan_t === :tile && (fan_t = tile_ics(joinpath(OUTD, fans[first(cols)]), tw))
    fan = fans === nothing ? nothing : Dict(map(cols) do k
        ens = load_members(joinpath(OUTD, fans[k]))
        sel = [ens.ks[j] for j in eachindex(ens.ks) if any(x -> isapprox(ens.t[j], x; atol = 1e-6), fan_t)]
        length(sel) == length(fan_t) || error("$(fans[k]): ICs at $(fan_t) not all on the grid")
        mem, t0s, ndiv = Any[], Float64[], 0
        for kk in sel
            for (_, p) in ens.files[kk]
                d = jldopen(f -> (q = Float64.(f["q"]), n_k = f["n_k"], nwarm = f["nwarm"],
                                  dv = haskey(f, "diverged") && f["diverged"] === true), p)
                ndiv += d.dv
                push!(mem, (t = ((d.n_k + d.nwarm):(d.n_k + size(d.q, 2) - 1)) .* DT, q = d.q[:, (d.nwarm + 1):end]))
            end
            push!(t0s, mem[end].t[1])
        end
        @printf("s4 fans: %-24s ICs %s (t_k %s TU), %d members, forecasts from %s TU, %.2f TU long, diverged %d\n",
                fans[k], join(sel, ","), join((@sprintf("%.2f", ens.t[j]) for j in eachindex(ens.ks) if ens.ks[j] in sel), ", "),
                length(mem), join((@sprintf("%.2f", x) for x in t0s), ", "), mem[1].t[end] - mem[1].t[1], ndiv)
        k => (; mem, t0s)
    end)
    fig = Figure(size = (W, 560), figure_padding = (2, 8, 2, 2))
    axs = Any[]                                          # the first row's panels, for their printed widths
    for i in 1:NQ
        all_x = vcat(ref[i, :], (r[i, :] for k in keys(runs) for r in runs[k])...)
        lo, hi = extrema(all_x)
        if fan !== nothing           # the y range is the long runs'; say if a member leaves it
            flo, fhi = extrema(reduce(vcat, (m.q[i, :] for k in cols for m in fan[k].mem)))
            (flo < lo || fhi > hi) && @printf("s4 fans: QoI %d members %.4g .. %.4g outside the range %.4g .. %.4g\n",
                                              i, flo, fhi, lo, hi)
            lo, hi = min(lo, flo), max(hi, fhi)
        end
        pad = 0.04 * (hi - lo)
        for (c, k) in enumerate(cols)
            col = sty[k][1]
            ax = Axis(fig[i, c]; ylabel = c == 1 ? QLAB[i] : "", yticklabelsvisible = c == 1,
                      xticklabelsvisible = i == NQ, xlabel = i == NQ ? "t (TU)" : "",
                      xticks = tw === nothing ? (0:50:100) : (tw[1]:5:tw[2]),
                      xticklabelsize = 7, yticklabelsize = 7, ylabelsize = 9, xlabelsize = 9)
            # the runs in one plot object, NaN-separated, so one bitmap per panel (2026-12-11, review round: the PDF
            # held one per run); the reference as a vector line on top
            if fan === nothing
                xs = reduce(vcat, ([t[it]; NaN] for _ in runs[k]))
                ys = reduce(vcat, ([q[i, 1:stride:(length(t) * stride)][it]; NaN] for q in runs[k]))
            else
                xs = reduce(vcat, ([m.t; NaN] for m in fan[k].mem))
                ys = reduce(vcat, ([m.q[i, :]; NaN] for m in fan[k].mem))
                vlines!(ax, fan[k].t0s; color = (:gray40, 0.8), linestyle = :dash, linewidth = 0.5)
            end
            lines!(ax, xs, ys; color = (col, 0.5), linewidth = 0.4, rasterize = 3)
            lines!(ax, t[it], ref[i, 1:stride:end][it]; color = C_REF, linewidth = 0.6)
            xlims!(ax, something(tw, (0, t[end]))...); ylims!(ax, lo - pad, hi + pad)
            i == 1 && push!(axs, ax)
        end
        axd = Axis(fig[i, nc + 1]; yticklabelsvisible = false, xticklabelsvisible = false,
                   xlabel = i == NQ ? "density" : "", xlabelsize = 9)
        edges = range(lo, hi; length = nbin + 1)
        mids = (edges[1:(end - 1)] .+ edges[2:end]) ./ 2
        dens(v) = [count(z -> a <= z < b, v) for (a, b) in zip(edges[1:(end - 1)], edges[2:end])] ./ (length(v) * step(edges))
        dmax = 0.0
        for (k, _, col, ls) in sets          # mean models first, networks on top
            d = dens(reduce(vcat, (q[i, :] for q in runs[k])))
            dmax = max(dmax, maximum(d))
            lines!(axd, d, mids; color = col, linestyle = ls, linewidth = ls === :solid ? 1.1 : 0.8)
        end
        dr = dens(ref[i, :])
        lines!(axd, dr, mids; color = C_REF, linewidth = 1.0)
        # the networks' KS in ink, each beside a stroke of its colour (text never wears the series colour), in the
        # upper right, which the densities leave free
        text!(axd, 0.96, 0.98; text = "KS", space = :relative, align = (:right, :top), fontsize = 6)
        for (j, k) in enumerate(cols)
            y = 0.93 - 0.085j
            text!(axd, 0.96, y; text = @sprintf("%.2f", ks[k][i]), space = :relative, align = (:right, :center),
                  fontsize = 6)
            lines!(axd, [0.52, 0.66], [y, y]; space = :relative, color = sty[k][1], linewidth = 1.6)
        end
        ylims!(axd, lo - pad, hi + pad); xlims!(axd, 0, 1.04 * max(dmax, maximum(dr)))
        i == 1 && push!(axs, axd)
    end
    colsize!(fig.layout, nc + 1, Relative(0.18))
    le(k) = LineElement(color = sty[k][1], linestyle = sty[k][2], linewidth = 2.0)
    # two rows: the reference and the mean models, then the terms
    gl = GridLayout(fig[NQ + 1, 1:(nc + 1)])
    for (r, keys_) in enumerate(legrows)
        keys_ = filter(in(keys(sty)), keys_)
        el = Any[le(k) for k in keys_]; lab = Any[names[k] for k in keys_]
        r == 1 && (pushfirst!(el, LineElement(color = C_REF, linewidth = 2.0)); pushfirst!(lab, "reference"))
        r == 1 && fan !== nothing && (push!(el, LineElement(color = (:gray40, 0.8), linestyle = :dash, linewidth = 1.0));
                                      push!(lab, "forecast start"))
        Legend(gl[r, 1], el, lab; orientation = :horizontal, labelsize = 8, patchsize = (16, 6), colgap = 10,
               tellwidth = false, halign = :left, framevisible = false, padding = (0, 0, 0, 0))
    end
    rowgap!(gl, 2)
    # column titles, two lines as two Labels in a row above (a line break in rich text leaves a blank line
    # between); fig[0, c] prepends that row, so it comes after the legend's fig[NQ + 1, ...]
    for (c, k) in enumerate(cols)
        tl = GridLayout(fig[0, c])
        for (r, s) in enumerate(titles[k])
            Label(tl[r, 1], s; fontsize = r == 1 ? 8 : 7, tellwidth = false, padding = (0, 0, 0, 0))
        end
        rowgap!(tl, 1)
    end
    rowgap!(fig.layout, 3); colgap!(fig.layout, 3)
    for c in 1:(nc - 1)                  # between the trace columns; the last trace column sits close to its densities
        colgap!(fig.layout, c, 11)
    end
    @printf("s4 traj: panel widths (pt) %s\n", join((@sprintf("%.0f", widths(a.scene.viewport[])[1]) for a in axs), " "))
    for (k, _, _, _) in sets
        rat = [pooled_ratios(runs[k], ref, i) for i in 1:NQ]
        @printf("s4 traj: %-30s KS %s (sum %.2f) | mean/ref %s | sd/ref %s\n", k,
                join((@sprintf("%.3f", v) for v in ks[k]), " "), sum(ks[k]),
                join((@sprintf("%.3f", r[1]) for r in rat), " "), join((@sprintf("%.3f", r[2]) for r in rat), " "))
    end
    savefig(something(file, isempty(drop) ? "results_s4_traj.pdf" : "results_s4_traj_drop.pdf"), fig)
end

# --------------------------------------------------------------------------------------------------
# Step 4 in Fig. 2's form (2026-12-18, review round): the fans of the three closures of results_s4_fans_linrege.pdf
# drawn as Fig. 2 (fig_fans, plot_paper_secs45.jl) draws the baselines', and their long-run distributions in a figure
# of their own.
#   results_s4_fans_fig2style.pdf   `--step s4 fans2`: every QoI (rows) for the three closures (columns; review round:
#                                   "keep all six QoIs in the fan figure"), each row's y range fitted to its data and
#                                   shared by the row (Z[0,6] too, Rik 2026-12-18: "also make the y axis of the first
#                                   row fit the data"). Fig. 2's four ICs and x window (Rik 2026-12-18, after trying
#                                   fans tiling the window: "go back to the same 4 ic in both plots")
#   results_s4_fans_band.pdf        `--step s4 fansband`: the same with each fan as its median and shaded bands
#                                   between member order statistics (Rik 2026-12-18: "what if you turn this into a
#                                   mean with shaded confidence envelope"; then, the members being skewed, not
#                                   Gaussian, "use quantiles"): the 2nd to (n-1)th member and the lowest to the
#                                   highest, which hold a new realization with probability (n-3)/(n+1) and
#                                   (n-1)/(n+1), whatever the distribution (64 % and 82 % for 10 members)
#   baseline_fans_band.pdf          `--step s4 fig2band`: Fig. 2 itself (the baselines) drawn the same way
#   results_s4_densities.pdf        `--step s4 dens`: the pooled long-run densities per QoI, the closures' KS
#   results_s4_densities_kde.pdf    `--step s4 denskde`: the same as Gaussian KDEs (`kde_bandwidth`) with the two
#                                   baselines added, dotted, without KS (2026-12-18, review round)
#   results_s4_densities_kde015.pdf `--step s4 denskde015`: the same with a bandwidth of 0.15 reference sd
# --------------------------------------------------------------------------------------------------
"The baselines' hindcasts sit in the output folder or in analysis/output, as `hindcast` (plot_paper_secs45.jl) finds them."
d6dir(name) = (p = joinpath(OUTD, "D6_$name"); isdir(p) ? p : joinpath(@__DIR__, "output", "D6_$name"))

"The hindcast members of `name` at the ICs `tics`, from the end of the warm-up: (t, q) each, and the forecast starts."
function fan_members(name, tics)
    e = load_members(d6dir(name))
    ks = [e.ks[j] for j in eachindex(e.ks) if any(x -> isapprox(e.t[j], x; atol = 1e-6), tics)]
    length(ks) == length(tics) || error("$name lacks some of the ICs $(tics)")
    mem, t0s, ncol = Any[], Float64[], 0
    for k in ks, (_, p) in e.files[k]
        d = jldopen(f -> (q = Float64.(f["q"]), n_k = f["n_k"], nwarm = f["nwarm"]), p)
        push!(mem, (t = ((d.n_k + d.nwarm):(d.n_k + size(d.q, 2) - 1)) .* DT, q = d.q[:, (d.nwarm + 1):end]))
        isempty(t0s) || last(t0s) != mem[end].t[1] ? push!(t0s, mem[end].t[1]) : nothing
    end
    length(unique(length(m.t) for m in mem)) == 1 || error("$name: members of unequal length (a divergence?)")
    return (; mem, t0s)
end

const S4_FAN_COLS = ((S4_N1, S4_N1, CCOL["nt1_main"]), (S4_N7, S4_N7, CCOL["nt7_main"]),
                     ("E0x7", "Splice1_E0x7", CCOL["E0x7"]))       # (key, D6 name, colour)

"""
The members of each fan (one IC) of `f` (`fan_members`), QoI `i`, sorted at each time: (t, the median, the lowest and
highest, the 2nd lowest and 2nd highest, the number of members).
"""
fan_stats(f, i) = [(t = g[1].t, med = vec(median(Q; dims = 2)), lo1 = Q[:, 1], hi1 = Q[:, end], lo2 = Q[:, 2],
                    hi2 = Q[:, end - 1], n = size(Q, 2))
                   for g in (filter(m -> m.t[1] == t0, f.mem) for t0 in f.t0s)
                   for Q in (sort(reduce(hcat, (m.q[i, :] for m in g)); dims = 2),)]

"The fans of `f` in `ax`, QoI `i`: per fan the lowest to highest member, the 2nd to (n-1)th, the median (`lw` pt)."
function fan_bands!(ax, f, i, col; lw = 0.8)
    for st in fan_stats(f, i)
        band!(ax, st.t, st.lo1, st.hi1; color = (col, 0.18), rasterize = 3)
        band!(ax, st.t, st.lo2, st.hi2; color = (col, 0.38), rasterize = 3)
        lines!(ax, st.t, st.med; color = col, linewidth = lw)
    end
end

"What the shades of `fan_bands!` mean, in grey (the colours are the closures'), for fans of `n` members."
band_legend!(gp, n) =
    Legend(gp, [LineElement(color = C_REF, linewidth = 2.0), LineElement(color = :gray35, linewidth = 1.2),
                PolyElement(color = (:gray35, 0.38)), PolyElement(color = (:gray35, 0.18)),
                LineElement(color = (:gray40, 0.8), linestyle = :dash, linewidth = 1.0)],
           ["reference", "median", @sprintf("2nd–%dth of %d (%.0f %%)", n - 1, n, 100 * (n - 3) / (n + 1)),
            @sprintf("min–max (%.0f %%)", 100 * (n - 1) / (n + 1)), "forecast start"];
           orientation = :horizontal, labelsize = 8, patchsize = (16, 6), colgap = 10, tellwidth = false,
           halign = :left, framevisible = false, padding = (0, 0, 0, 0))

"""
Fig. 2 (`fig_fans`, plot_paper_secs45.jl) with each fan as its median and order-statistic bands, as
results_s4_fans_band.pdf (Rik 2026-12-18: "also make a fig 2 version like this"): Z[0,6], the baselines' rows,
Fig. 2's ICs, x window, colours, bold names and panel height (`rowh`, pt), the rows' y axes linked; a legend for the
shades below.
"""
function fig_fans_band(; rows = (("LinReg1", COL["LinReg1"], DISP["LinReg1"]), ("LinReg7", COL["LinReg7"], DISP["LinReg7"])),
                       qi = 1, tics = (10.25, 15.0, 20.0, 24.75), rowh = 91.0, file = "baseline_fans_band.pdf")
    q_ref = TRUTH.q
    fans = [fan_members(name, tics) for (name, _, _) in rows]
    t0, t1 = fans[1].t0s[1] - 0.25 - 0.4, fans[1].mem[end].t[end] + 0.4
    cr = max(1, round(Int, t0 / DT)):min(size(q_ref, 2), round(Int, t1 / DT) + 1)
    fig = Figure(size = (W, 215), figure_padding = (2, 6, 2, 2))
    axs = Axis[]
    for (row, (f, (name, col, lab))) in enumerate(zip(fans, rows))
        last_row = row == length(rows)
        ax = Axis(fig[row, 1]; ylabel = QLAB[qi], xlabel = last_row ? "t (TU)" : "", xticklabelsvisible = last_row)
        fan_bands!(ax, f, qi, col)
        vlines!(ax, f.t0s; color = (:gray40, 0.8), linestyle = :dash, linewidth = 0.5)
        lines!(ax, (cr .- 1) .* DT, q_ref[qi, cr]; color = C_REF, linewidth = 0.9)
        text!(ax, 0.995, 0.03; text = lab, space = :relative, align = (:right, :bottom), color = col, font = :bold)
        xlims!(ax, t0, t1)
        rowsize!(fig.layout, row, Fixed(rowh))
        push!(axs, ax)
        @printf("fans band: %-8s members %.1f .. %.1f, %d fans of %s members\n", name,
                extrema(reduce(vcat, (m.q[qi, :] for m in f.mem)))..., length(f.t0s),
                join(unique(st.n for st in fan_stats(f, qi)), ","))
    end
    linkyaxes!(axs...)
    band_legend!(fig[length(rows) + 1, 1], only(unique(st.n for f in fans for st in fan_stats(f, qi))))
    rowgap!(fig.layout, 4)
    resize_to_layout!(fig)
    Makie.update_state_before_display!(fig)
    fl = axs[1].finallimits[]
    @printf("fans band: y %.1f .. %.1f, figure %.0f x %.0f pt\n", fl.origin[2], fl.origin[2] + fl.widths[2],
            fig.scene.viewport[].widths...)
    savefig(file, fig)
end

function fig_s4_fans_fig2(; tics = (10.25, 15.0, 20.0, 24.75), titles = S4_LINE[5], band = false)
    @printf("s4 fans2: ICs at %s TU\n", join(tics, ", "))
    fans = Dict(k => fan_members(name, tics) for (k, name, _) in S4_FAN_COLS)
    f1 = fans[first(S4_FAN_COLS)[1]]
    t0, t1 = f1.t0s[1] - 0.25 - 0.4, f1.mem[end].t[end] + 0.4
    q_ref = TRUTH.q
    cr = max(1, round(Int, t0 / DT)):min(size(q_ref, 2), round(Int, t1 / DT) + 1)
    # thin lines and little white space, for the detail in the narrow panels (Rik 2026-12-18: "needs more detail. Can we
    # make the black line narrower? can we still remove some white space?"): tighter padding, gaps and y margins
    fig = Figure(size = (W, 560), figure_padding = (1, 3, 1, 1))
    axs = Matrix{Axis}(undef, NQ, length(S4_FAN_COLS))
    for i in 1:NQ, (c, (k, _, col)) in enumerate(S4_FAN_COLS)
        ax = Axis(fig[i, c]; ylabel = c == 1 ? QLAB[i] : "", yticklabelsvisible = c == 1,
                  xticklabelsvisible = i == NQ, xlabel = i == NQ ? "t (TU)" : "",
                  xticklabelsize = 7, yticklabelsize = 7, ylabelsize = 9, xlabelsize = 9,
                  yautolimitmargin = (0.02, 0.02))
        if band               # per fan: the lowest to highest member, the 2nd to (n-1)th, the median
            fan_bands!(ax, fans[k], i, col; lw = 0.6)
        else                  # the members in one plot object, NaN-separated and rasterized, as the zoom figures'
            xs = reduce(vcat, ([m.t; NaN] for m in fans[k].mem))
            ys = reduce(vcat, ([m.q[i, :]; NaN] for m in fans[k].mem))
            lines!(ax, xs, ys; color = (col, 0.45), linewidth = 0.5, rasterize = 3)
        end
        vlines!(ax, fans[k].t0s; color = (:gray40, 0.8), linestyle = :dash, linewidth = 0.5)
        lines!(ax, (cr .- 1) .* DT, q_ref[i, cr]; color = C_REF, linewidth = 0.5)
        xlims!(ax, t0, t1)
        axs[i, c] = ax
    end
    for i in 1:NQ
        linkyaxes!(axs[i, :]...)
    end
    for (c, (k, _, _)) in enumerate(S4_FAN_COLS)      # column titles, as the zoom figures'
        tl = GridLayout(fig[0, c])
        for (r, s) in enumerate(titles[k])
            Label(tl[r, 1], s; fontsize = r == 1 ? 8 : 7, tellwidth = false, padding = (0, 0, 0, 0))
        end
        rowgap!(tl, 1)
    end
    band && band_legend!(fig[NQ + 1, 1:length(S4_FAN_COLS)],
                         only(unique(st.n for k in keys(fans) for st in fan_stats(fans[k], 1))))
    rowgap!(fig.layout, 2); colgap!(fig.layout, 4)
    Makie.update_state_before_display!(fig)
    for i in 1:NQ
        ext = [m.q[i, :] for k in keys(fans) for m in fans[k].mem]      # the bands' outer edges are the members'
        lo, hi = minimum(minimum.(ext)), maximum(maximum.(ext))
        fl = axs[i, 1].finallimits[]
        @printf("s4 fans2: %-9s %s %.4g .. %.4g, axis %.4g .. %.4g%s\n", LABELS[i], "members", lo, hi, fl.origin[2],
                fl.origin[2] + fl.widths[2], lo < fl.origin[2] || hi > fl.origin[2] + fl.widths[2] ? "  OUTSIDE" : "")
    end
    @printf("s4 fans2: panel widths (pt) %s, height %.0f\n",
            join((@sprintf("%.0f", axs[1, c].scene.viewport[].widths[1]) for c in axes(axs, 2)), " "),
            axs[1, 1].scene.viewport[].widths[2])
    savefig(band ? "results_s4_fans_band.pdf" : "results_s4_fans_fig2style.pdf", fig)
end

"""
Gaussian kernel density of `x` at `grid`, bandwidth `h`: `x` binned on a grid 50 times finer than `h` first (exact to
well within the line width), then the kernels summed.
"""
function kde_gauss(x, grid, h)
    lo, hi = minimum(x) - 5h, maximum(x) + 5h
    nb = ceil(Int, 50 * (hi - lo) / h)
    w = (hi - lo) / nb
    c = zeros(nb)
    for v in x
        c[clamp(floor(Int, (v - lo) / w) + 1, 1, nb)] += 1
    end
    xc = lo .+ ((1:nb) .- 0.5) .* w
    nz = findall(>(0), c)
    return [sum(c[j] * exp(-0.5 * ((g - xc[j]) / h)^2) for j in nz) for g in grid] ./ (length(x) * h * sqrt(2pi))
end

"""
The KDE bandwidth of QoI `i`, shared by every curve of its panel: Silverman's rule of thumb, 0.9 min(sd, IQR/1.34)
n_eff^(-1/5), on the reference, with the effective sample size n_eff = T / (2 T_int) of its T = 100 TU record
(T_int: `correlation_time`, the ACF integrated to its first zero crossing; the steps are strongly autocorrelated, so
Silverman's rule on all 40 001 steps would undersmooth).
"""
function kde_bandwidth(ref_i)
    c = correlation_time(ref_i, DT; maxlag = 8000)
    c.truncated && error("the reference's ACF does not cross zero within 20 TU")
    neff = (length(ref_i) - 1) * DT / (2 * c.T_int)
    sd, iqr = std(ref_i), (quantile(ref_i, 0.75) - quantile(ref_i, 0.25)) / 1.34
    return (; h = 0.9 * min(sd, iqr) * neff^(-1 / 5), sd, T_int = c.T_int, neff)
end

"""
Six panels, one per QoI (Fig. res-s4-longrun's densities, laid out by `pos`): the reference and the closures of
`layout` (S4_LINE: the two CNN terms, LinReg^E dashed), pooled over the five long runs and every step; their KS.
`extra` adds curves without KS (the baselines), `kde` draws Gaussian KDEs (one bandwidth per panel: `kde_bandwidth`,
or `kde_sd` times the reference's sd) instead of `nbin`-bin histograms.
"""
function fig_s4_densities(; nbin = 60, layout = S4_LINE, extra = (), kde = false, kde_sd = nothing, legrows = layout[3],
                          names = layout[4], file = "results_s4_densities.pdf")
    sets, cols, _, _, _ = layout
    allsets = (extra..., sets...)            # drawn in this order: the baselines, the mean models, the networks
    ref = TRUTH.q
    runs = Dict(k => [Float64.(r.q) for r in longruns(d)] for (k, d, _, _) in allsets)
    ks = Dict(k => ensemble_ks(runs[k], ref).per_qoi for k in cols)
    fig = Figure(size = (W, 300), figure_padding = (2, 8, 2, 2))
    g = GridLayout(fig[1, 1])
    for i in 1:NQ
        r, c = pos(i)
        ax = Axis(g[r, c]; xlabel = QLAB[i], ylabel = c == 1 ? "density" : "", yticklabelsvisible = false,
                  xticklabelsize = 7, xlabelsize = 9, ylabelsize = 9)
        lo, hi = extrema(vcat(ref[i, :], (q[i, :] for k in keys(runs) for q in runs[k])...))
        if kde
            bw = kde_bandwidth(ref[i, :])
            kde_sd === nothing || (bw = merge(bw, (; h = kde_sd * bw.sd)))
            @printf("s4 dens: %-9s KDE bandwidth %.4g = %.3f sd (T_int %.3f TU, n_eff %.1f)\n", LABELS[i], bw.h,
                    bw.h / bw.sd, bw.T_int, bw.neff)
            mids = range(lo, hi; length = 400)
            dens = v -> kde_gauss(v, mids, bw.h)
        else
            edges = range(lo, hi; length = nbin + 1)
            mids = (edges[1:(end - 1)] .+ edges[2:end]) ./ 2
            dens = v -> [count(z -> a <= z < b, v) for (a, b) in zip(edges[1:(end - 1)], edges[2:end])] ./
                        (length(v) * step(edges))
        end
        dmax = 0.0
        for (k, _, col, ls) in allsets
            d = dens(reduce(vcat, (q[i, :] for q in runs[k])))
            dmax = max(dmax, maximum(d))
            lines!(ax, mids, d; color = col, linestyle = ls, linewidth = ls === :solid ? 1.1 : ls === :dot ? 1.2 : 0.8)
            # a rise toward the low end: an interior local maximum of the curve in the lowest 15 % of the x range
            if kde && i in (5, 6)
                low = findall(<(lo + 0.15 * (hi - lo)), mids)
                bumps = [j for j in low[2:(end - 1)] if d[j] > d[j - 1] && d[j] > d[j + 1]]
                @printf("s4 dens: %-9s %-16s low-end local maxima: %s\n", LABELS[i], k,
                        isempty(bumps) ? "none" : join((@sprintf("%.4g", mids[j]) for j in bumps), ", "))
            end
        end
        dr = dens(ref[i, :])
        lines!(ax, mids, dr; color = C_REF, linewidth = 1.0)
        # the KS in ink beside a stroke of the closure's colour, upper right (the densities are skewed to the right)
        text!(ax, 0.97, 0.96; text = "KS", space = :relative, align = (:right, :top), fontsize = 6)
        for (j, k) in enumerate(cols)
            y = 0.92 - 0.085j
            text!(ax, 0.97, y; text = @sprintf("%.2f", ks[k][i]), space = :relative, align = (:right, :center),
                  fontsize = 6)
            lines!(ax, [0.72, 0.82], [y, y]; space = :relative, color = Dict(s[1] => s[3] for s in sets)[k],
                   linewidth = 1.6)
        end
        xlims!(ax, lo, hi); ylims!(ax, 0, 1.08 * max(dmax, maximum(dr)))
    end
    colgap!(g, 6); rowgap!(g, 4)
    sty = Dict(k => (c, ls) for (k, _, c, ls) in allsets)
    le(k) = LineElement(color = sty[k][1], linestyle = sty[k][2], linewidth = 2.0)
    gl = GridLayout(fig[2, 1])
    for (r, keys_) in enumerate(legrows)
        el = Any[le(k) for k in keys_]; lab = Any[names[k] for k in keys_]
        r == 1 && (pushfirst!(el, LineElement(color = C_REF, linewidth = 2.0)); pushfirst!(lab, "reference"))
        Legend(gl[r, 1], el, lab; orientation = :horizontal, labelsize = 8, patchsize = (16, 6), colgap = 10,
               tellwidth = false, halign = :left, framevisible = false, padding = (0, 0, 0, 0))
    end
    rowgap!(gl, 2); rowgap!(fig.layout, 3)
    for k in cols
        @printf("s4 dens: %-18s KS %s (sum %.2f)\n", k, join((@sprintf("%.3f", v) for v in ks[k]), " "), sum(ks[k]))
    end
    savefig(file, fig)
end

# the baselines as extra curves (2026-12-18, review round): dotted, in their paper colours, no KS
const S4_DENS_BASE = (("LinReg1", "TO_LRS/LinReg1", CCOL["LinReg1"], :dot), ("LinReg7", "TO_LRS/LinReg7", CCOL["LinReg7"], :dot))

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
        "merged" in want && fig_spread_merged()
        "traj" in want && fig_s4_traj()
        "drop=LinReg1_nt" in want && fig_s4_traj(; drop = ("LinReg1_nt",))
        "zoom" in want && fig_s4_traj(; drop = ("LinReg1_nt",), tw = (40, 60), stride = 4,
                                      file = "results_s4_traj_zoom.pdf")
        "zoombase" in want && fig_s4_traj(; layout = S4_BASE, tw = (40, 60), stride = 4,
                                          file = "results_s4_traj_zoom_baselines.pdf")
        "zoomlam1" in want && fig_s4_traj(; layout = S4_LAM1, drop = ("LinReg1_nt",), tw = (40, 60), stride = 4,
                                          file = "results_s4_traj_zoom_lam1.pdf")
        "zoomlam1_80" in want && fig_s4_traj(; layout = S4_LAM1, drop = ("LinReg1_nt",), tw = (80, 100), stride = 4,
                                             file = "results_s4_traj_zoom_lam1_80.pdf")
        "zoomlinrege" in want && fig_s4_traj(; layout = S4_LINE, tw = (40, 60), stride = 4,
                                             file = "results_s4_traj_zoom_linrege.pdf")
        "fanslinrege" in want && fig_s4_traj(; layout = S4_LINE, tw = (40, 60), stride = 4,
                                             fans = Dict(S4_N1 => "D6_" * S4_N1, S4_N7 => "D6_" * S4_N7,
                                                         "E0x7" => "D6_Splice1_E0x7"), fan_t = :tile,
                                             file = "results_s4_fans_linrege.pdf")
        "fans2" in want && fig_s4_fans_fig2()
        "fansband" in want && fig_s4_fans_fig2(; band = true)
        "fig2band" in want && fig_fans_band()
        "dens" in want && fig_s4_densities()
        "denskde" in want && fig_s4_densities(; extra = S4_DENS_BASE, kde = true,
                                              legrows = (("LinReg1", "LinReg7"), ("E0x7", S4_N1, S4_N7)),
                                              names = merge(S4_LINE[4], Dict("LinReg1" => DISP["LinReg1"])),
                                              file = "results_s4_densities_kde.pdf")
        # Rik 2026-12-18, after the Silverman version (0.31-0.36 sd): "Try 0.15 sd"
        "denskde015" in want && fig_s4_densities(; extra = S4_DENS_BASE, kde = true, kde_sd = 0.15,
                                                 legrows = (("LinReg1", "LinReg7"), ("E0x7", S4_N1, S4_N7)),
                                                 names = merge(S4_LINE[4], Dict("LinReg1" => DISP["LinReg1"])),
                                                 file = "results_s4_densities_kde015.pdf")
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
