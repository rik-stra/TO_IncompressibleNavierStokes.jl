# Fig. res-s2b-acf (App. B.3, figs/nt_residual_acf_linear_{rec,noisy}.pdf) with both baselines and their versions trained with their
# own noise (2026-12-03, the read-through session for Rik: "add both lines"): the autocorrelation of the one-step error
# on 10-100 TU, per QoI, on the recorded history (top) and on the noisy history, which carries the closure's own draws
# (bottom), with dQ's dashed, as net_noise_residual.jl's `fig_acf`. The linear means only, so no CNN run's path is
# needed: one path of standard normals of seed 1 (the path of the rho1 values given for Table 5 the same day); the
# deployed residual from `load_lrs` (exact for a linear mean). Colours: the λ = 0 pair in its blues (Okabe-Ito blue,
# sky blue, as the figure had), the λ = 1 pair vermillion / reddish purple as Fig. results_spread; one legend row each.
#     PAPER_FIG_DIR=<paper>/figs julia --startup-file=no --project=lib/RikFlow/analysis lib/RikFlow/analysis/acf_linear_fig.jl
include(joinpath(@__DIR__, "net_noise_residual.jl"))       # load_lrs, acf_rows, the record and the plot helpers
using Random

# legend names (2026-12-04, the reviewers via the read-through session, Rik: "do both"): each with its λ, so the two
# models trained with their noise are told apart by name, not by colour alone; the baselines' names and "its own
# noise" since 2026-12-11 (review round). Colours: CCOL (plot_paper_secs45.jl).
const AL_MODELS = (("LinReg1", DISP["LinReg1"], CCOL["LinReg1"]),
                   ("LinReg1_nt", rich(lam(0), ", trained with its own noise"), CCOL["LinReg1_nt"]),
                   ("LinReg7", DISP["LinReg7"], CCOL["LinReg7"]),
                   ("LinReg7_nt", rich(lam(1), ", trained with its own noise"), CCOL["LinReg7_nt"]))

function fig_acf_linear(; seed = 1)
    nrec = size(REC["q"], 2)
    n = collect(101:(nrec - 1))
    E = randn(Xoshiro(seed), NQ, nrec)
    models = [(load_lrs(l, l, n, E, 1), nm, c) for (l, nm, c) in AL_MODELS]
    dqr = (; R = permutedims(REC["q"][:, 2:end] .- REC["q_star"]), ho = findall(k -> 10 < k * DT <= 100, 1:size(REC["q_star"], 2)))
    lags = 1:KMAX
    blocks = ((:R, "on the recorded history"), (:Rn, "on the noisy history"))
    # block b: its 2 x 3 panels in the grid g, its title above them unless `title = false`; `prn` prints the lag-one
    # values (once, for the combined figure)
    function block!(g, b; title = true, prn = false)
        f, ttl = blocks[b]
        title && Label(g[0, 1:3], "residual " * ttl; fontsize = 8, halign = :left, tellwidth = false)
        axs = [Axis(g[pos(i)...]; title = QLAB[i], LAGAX...) for i in 1:NQ]
        for i in 1:NQ
            ax = axs[i]
            hlines!(ax, [0.0]; color = :gray70, linewidth = 0.5)
            lines!(ax, lags, acf_ho(dqr, i)[2:end]; color = C_REF, linestyle = :dash, linewidth = 1.0)
            for (m, _, c) in models
                a = acf_rows(getfield(m.seeds[1], f), rows_ho(m), i)
                lines!(ax, lags, a[2:end]; color = c, linewidth = 1.1)
                prn && i == 1 && @printf("acf %-8s %-11s rho1 %s\n", string(f), m.label,
                                         join((@sprintf("%.2f", acf_rows(getfield(m.seeds[1], f), rows_ho(m), q)[2]) for q in 1:NQ), " "))
            end
            r, cc = pos(i)
            r == 2 ? (ax.xlabel = "lag (steps)") : (ax.xticklabelsvisible = false)
            cc == 1 ? (ax.ylabel = "autocorrelation") : (ax.yticklabelsvisible = false)
            xlims!(ax, 1, KMAX); ylims!(ax, -0.55, 1.02)
        end
        rowgap!(g, 3); colgap!(g, 10)
        return axs
    end
    # the legend, two rows: dQ and the λ = 0 pair, then the λ = 1 pair
    function legend!(pos_)
        gl = GridLayout(pos_)
        le(c) = LineElement(color = c, linewidth = 1.1)
        Legend(gl[1, 1], Any[LineElement(color = C_REF, linestyle = :dash); [le(c) for (_, _, c) in models[1:2]]],
               [L"dQ"; [nm for (_, nm, _) in models[1:2]]]; orientation = :horizontal, tellwidth = false, halign = :left,
               framevisible = false, padding = (0, 0, 0, 0))
        Legend(gl[2, 1], [le(c) for (_, _, c) in models[3:4]], [nm for (_, nm, _) in models[3:4]]; orientation = :horizontal,
               tellwidth = false, halign = :left, framevisible = false, padding = (0, 0, 0, 0))
        rowgap!(gl, 1)
    end
    fig = Figure(size = (W, 480), figure_padding = (2, 6, 2, 2))
    axss = [block!(GridLayout(fig[b, 1]), b; prn = true) for b in eachindex(blocks)]
    legend!(fig[3, 1])
    rowgap!(fig.layout, 4)
    # each block on its own, for subfigures (2026-12-14, review round): no title (the subcaption), the legend under
    # each, the panels at their size in the combined figure, which is laid out but not saved
    for (b, tag) in zip(eachindex(blocks), ("rec", "noisy"))
        fb = Figure(size = (W, 300), figure_padding = (2, 6, 2, 2))
        g = GridLayout(fb[1, 1])
        block!(g, b; title = false)
        legend!(fb[2, 1])
        rowgap!(fb.layout, 4)
        match_panels!(fb, g, axss[b])
        savefig("nt_residual_acf_linear_$tag.pdf", fb)
    end
end

(abspath(PROGRAM_FILE) == @__FILE__) && fig_acf_linear()
