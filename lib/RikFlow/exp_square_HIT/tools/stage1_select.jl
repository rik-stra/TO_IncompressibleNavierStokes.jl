# Stage 1's choices (card analysis/cards/stage1_retrain.md; `batch_scripts/run_stage1.sh`), from the fits under
# output/TO_LSTM/step3/stage1/<recipe>/wd<w>_s<s> (a chain's last round: wd<w>_s<s>_r<k>, by the stop rule) and their rescoring under
# stage1/rescore/<recipe>.jld2. Every rule was fixed before any score was seen (the run plan of 2026-11-27, D1-D11).
#
#     julia --startup-file=no --project=training exp_square_HIT/tools/stage1_select.jl wd      (from lib/RikFlow)
#     julia --startup-file=no --project=training exp_square_HIT/tools/stage1_select.jl rules
#
# wd:    per recipe the seed mean of the stage-1 validation loss (the fit's own loss) at each weight decay; the best of
#        {0.3, 1, 3}; where that is 0.3 or 3, one step further out (0.1 or 10), once -> stage1/extend.txt "<recipe> <wd>";
#        the best over every complete wd -> stage1/chosen_wd.txt "<recipe> <wd>". The 1-80 TU fits choose over their own
#        grid {0, .01, .03, .1, .3, 1}, without extension; the no-weight-decay fits have no choice.
# rules: from the rescoring at the chosen wd (8.2-10 TU, the stage-1 networks, shared draws, under each closure's own
#        deployed noise; nothing from 10-100 TU):
#   seed      the best of three by the score in the fit's own loss (RMSE, CRPS, energy score)            (D2)
#   loss      pairs (default, alternative): cnn_rmse/cnn_crps, cnn_rmse_nt/cnn_crps_nt, nt<b>_crps/nt<b>_rmse; the
#             alternative replaces the default only if better on the RMSE of the mean AND the CRPS, each by a paired
#             seed gain with mean > sd (per pair, per base); it picks a closure, not a loss                   (D1)
#   tie       pairs (default, other): nt<b>_es/nt<b>_esdn, g3_full/g3_diag, g4_full/g4_diag; both run coupled if the
#             energy score, the CRPS or the variogram score differs (|paired difference| mean > sd), else the default (D6)
#   no-L      no-L works if, on g1 and on g4, it learns (gate 1 in at least two seeds) and its coupling error is no worse
#             than with L (paired excess mean <= sd), and it is not clearly worse on the energy score, the CRPS or the
#             variogram score (paired excess mean <= sd each); then every generator is refitted without L before any
#             coupled run, otherwise every generator keeps L                                              (Rik; D7)
#             The refits are the recipes g2_nol, g3_nol (g3_full without L), g3_diag_nol and g4_diag_nol, on the wd grid
#             (Rik, 2026-11-28: "Yes, full grid"); with g1_nol and g4_nol they are the six. Until all four are rescored,
#             decisions.txt lists the generators with L and the line "# NO-L WORKS" (STAGE=export refuses); once they
#             are, the generators' seeds and the tie rule are taken on the no-L versions and decisions.txt lists those.
#   gates     gate 1 and the coupling error of every generator, reported (they do not change the scope)    (D7)
# -> stage1/decisions.txt: one line per coupled closure "<name> <recipe> <wd> <seed> <export noise> [skip=<LinReg>]".
using JLD2, Lux, Printf, Statistics, LinearAlgebra

# STAGE1_DIR (relative to TO_LSTM; default step3/stage1_own, the second pass) reads another tree, e.g. the first pass's
# step3/stage1 or the smoke's step3/stage1_smoke
const SUB = get(ENV, "STAGE1_DIR", "step3/stage1_own")
const D = normpath(joinpath(@__DIR__, "..", "output", "TO_LSTM", SUB))
const MODE = only(ARGS)
MODE in ("wd", "rules") || error("stage1_select.jl wd | rules")
const WDGRID = ("0.3", "1", "3")
const EDGE = Dict("0.3" => "0.1", "3" => "10")              # one wd further out, once
const WDALL = ("0.1", "0.3", "1", "3", "10")
const TENDGRID = ("0", "0.01", "0.03", "0.1", "0.3", "1")
# STAGE1_NOEXT (comma list): recipes that do not train at the grid's weight decays get no extension and keep the grid's
# best. The first pass (step3/stage1, dQ scaling) used nt1_rmse,rec1_rmse,rec1_crps (Rik, 2026-11-27, after its grid:
# "Drop those three"; best update 0 at wd 0.3 and 1 in most seeds, the network at its LinReg start). Default: none -- the
# second pass (own target scaling) decides again from its own grid.
const NOEXT = Tuple(filter(!isempty, strip.(split(get(ENV, "STAGE1_NOEXT", ""), ","))))
# Σ fixed by iteration: a chain stops at the first round whose refit changes the deployed sds by less than 3 %, or at round
# NCAP (Rik, 2026-11-27: "use the stop rule with a cap of 6"); its last round counts
const CHAINS = ("nt1_rmse", "nt7_rmse", "cnn_rmse_nt")
const NCAP = parse(Int, get(ENV, "STAGE1_NCAP", "6"))
const WD_RECIPES = ("nt1_crps", "nt7_crps", "nt1_es", "nt7_es", "nt1_esdn", "nt7_esdn", "nt1_rmse", "nt7_rmse",
                    "rec1_crps", "rec7_crps", "rec1_rmse", "rec7_rmse", "rec7_es", "rec1nt_crps", "rec1nt_es", "rec1nt_rmse",
                    "g1", "g2", "g3_full", "g3_diag", "g4_full", "g4_diag", "g1_nol", "g4_nol", "g2_nol", "g3_nol", "g3_diag_nol",
                    "g4_diag_nol", "cnn_rmse", "cnn_crps", "cnn_rmse_nt", "cnn_crps_nt")
const TEND_RECIPES = ("tend80_rmse", "tend80_crps")
# step3/stage1_g5 (run_stage1.sh G5TREE; Rik, 2026-12-08): the own-noise generators on lambda = 0, g5_nol (full) and
# g5_diag_nol (diag), alone in their tree: the wd choice of the two, then their seeds, tie rule and gates
const G5 = SUB == "step3/stage1_g5"
const G5PAIR = ("g5_nol", "g5_diag_nol")

"""
A chain's last round: its highest round present, if that round met the stop rule -- the largest |S_deploy sd / injected sd
- 1| of its refit below 0.03, at the 3 decimals its log prints (run_stage1.sh stops on the same numbers) -- or is NCAP;
`nothing` while the chain still runs.
"""
function chain_final(rc, w, s)
    k = findlast(k -> isfile(joinpath(D, "$rc/wd$(w)_s$(s)_r$k", "pred.jld2")), 1:NCAP)
    k === nothing && return nothing
    k == NCAP && return k
    P = load(joinpath(D, "$rc/wd$(w)_s$(s)_r$k", "pred.jld2"))
    r = round.(sqrt.(diag(only(values(P["S_deploy"]))) ./ diag(only(values(P["Sigma_inj"])))); digits = 3)
    return maximum(abs.(r .- 1)) < 0.03 ? k : nothing
end
function rundir(rc, w, s)
    rc in CHAINS || return "$rc/wd$(w)_s$s"
    k = chain_final(rc, w, s)
    return "$rc/wd$(w)_s$(s)_r" * (k === nothing ? "running" : string(k))   # "running": no fits.jld2, the wd incomplete
end
fitfile(rc, w, s) = joinpath(D, rundir(rc, w, s), "fits.jld2")
# STAGE1_SKIP ("<recipe>:<wd>:<seed> ..."): fits left out on purpose, the wd counted with its other seeds and the log saying
# so. step3/stage1_paired: g4_full wd 3 seed 1, killed at the 1-hour limit; it cannot change the choice (wd 3 would need it
# at 0.655 to beat wd 0.3's mean 0.9910; every G4 fit there is >= 0.937, at wd 3 >= 1.06; Rik, 2026-11-29: "Yes, skip it")
const SKIP = Set(filter(!isempty, split(get(ENV, "STAGE1_SKIP", ""))))
need(rc, w) = [s for s in 1:3 if "$rc:$w:$s" ∉ SKIP]
"the seeds' stage-1 results at (recipe, wd) (all three, less any STAGE1_SKIP), or nothing if any is missing"
function seeds(rc, w)
    ss = need(rc, w)
    all(isfile(fitfile(rc, w, s)) for s in ss) || return nothing
    return [only(values(load(fitfile(rc, w, s), "res"))) for s in ss]
end
smean(rs) = mean(r.val_loss for r in rs)
have(rc, wds) = [(w, rs) for w in wds for rs in (seeds(rc, w),) if rs !== nothing]

if MODE == "wd"
    ext, chosen = String[], String[]
    for rc in (G5 ? G5PAIR : (WD_RECIPES..., TEND_RECIPES...))
        tend = rc in TEND_RECIPES
        grid = tend ? TENDGRID : WDGRID
        h = have(rc, grid)
        if length(h) < length(grid)
            println("$rc: grid incomplete ($(length(h)) of $(length(grid)) wd with all three seeds)")
            continue
        end
        println("== $rc: wd | val per seed | seed mean | best update per seed")
        for (w, rs) in have(rc, tend ? TENDGRID : WDALL)
            @printf("   %-5s | %s | %.5f | %s%s\n", w, join((@sprintf("%.5f", r.val_loss) for r in rs), " "), smean(rs),
                    join((string(r.best_update) for r in rs), " "),
                    length(rs) < 3 ? "  (seed $(join(setdiff(1:3, need(rc, w)), ", ")) skipped: STAGE1_SKIP)" : "")
        end
        bg = h[argmin([smean(rs) for (_, rs) in h])][1]
        if !tend && haskey(EDGE, bg) && seeds(rc, EDGE[bg]) === nothing && rc in NOEXT
            println("   best of the grid at the edge ($bg): not extended (NOEXT; the reason in run_stage1.sh)")
        elseif !tend && haskey(EDGE, bg) && seeds(rc, EDGE[bg]) === nothing
            push!(ext, "$rc $(EDGE[bg])")
            println("   best of the grid at the edge ($bg): extend to $(EDGE[bg])")
            continue
        end
        ha = have(rc, tend ? TENDGRID : WDALL)
        wbest = ha[argmin([smean(rs) for (_, rs) in ha])][1]
        push!(chosen, "$rc $wbest")
        println("   chosen wd $wbest" * (!tend && wbest in values(EDGE) ? " (still at the edge after one step: reported, not extended)" : ""))
    end
    write(joinpath(D, "extend.txt"), join(ext, "\n") * (isempty(ext) ? "" : "\n"))
    write(joinpath(D, "chosen_wd.txt"), join(chosen, "\n") * "\n")
    println("extend.txt: $(length(ext)) recipes; chosen_wd.txt: $(length(chosen)) recipes")
    exit()
end

# ---- rules ----------------------------------------------------------------------------------------------------------
const WD = Dict(first(split(l)) => split(l)[2] for l in eachline(joinpath(D, "chosen_wd.txt")) if !isempty(strip(l)))
"rescoring of `rc` at its chosen wd: the three seeds' entries (seed order), or an error"
function rescored(rc)
    f = joinpath(D, "rescore", "$rc.jld2")
    isfile(f) || error("no rescoring of $rc ($f)")
    out = load(f, "out")
    return [out["$SUB/$(rundir(rc, WD[rc], s))|$s"] for s in 1:3]
end
"the score in the fit's own loss under its own noise (lower is better)"
ownscore(e) = haskey(e, :loss) ? (e.loss === :rmse ? e.own.rmse : e.loss === :crps ? e.own.crps : e.own.es) : e.own.es
"paired seed differences x_alt - x_def of score `f` (negative: the alternative is better)"
pdiff(a, b, f) = [f(b[s]) - f(a[s]) for s in 1:3]
gain(d) = (m = -mean(d); (; m, sd = std(d), pass = m > std(d)))          # the alternative better: mean gain > sd
differ(d) = abs(mean(d)) > std(d)
fmt(d) = join((@sprintf("%+.4f", x) for x in d), " ")

# step3/stage1_g5: the seed rule, the tie rule (reported: both versions run coupled, as asked) and the gates of the pair;
# decisions.txt "G5_full ..." and "G5_diag ..." (export gen, skip LinReg1, as G1)
if G5
    g5lines, g5best = String[], Dict{String,Int}()
    println("== seeds: the best of three by the own-loss score under own noise (8.2-10 TU, stage 1)")
    for rc in G5PAIR
        v = ownscore.(rescored(rc))
        g5best[rc] = argmin(v)
        @printf("   %-12s wd %-4s | %s | seed %d\n", rc, WD[rc], join((@sprintf("%.5f", x) for x in v), " "), g5best[rc])
    end
    a, b = rescored.(G5PAIR)
    ds = [pdiff(a, b, e -> e.own.es), pdiff(a, b, e -> e.own.crps), pdiff(a, b, e -> e.own.vs)]
    println("== the tie rule (D6), reported (both versions run coupled: Rik, 2026-12-08)")
    @printf("   %-11s vs %-11s | ES %s | CRPS %s | VS %s -> %s\n", G5PAIR..., fmt(ds[1]), fmt(ds[2]), fmt(ds[3]),
            any(differ, ds) ? "both" : "g5_nol")
    println("== the generators' gates (D7: reported): gate 1 per seed | coupling error under own noise per seed")
    for rc in G5PAIR
        e = rescored(rc)
        @printf("   %-12s | gate 1 %s | coupling %s\n", rc, join((x.gate1 ? "pass" : "FAIL" for x in e), " "),
                join((@sprintf("%.3f", x.own.coupling) for x in e), " "))
    end
    for (name, rc) in (("G5_full", "g5_nol"), ("G5_diag", "g5_diag_nol"))
        push!(g5lines, "$name $rc $(WD[rc]) $(g5best[rc]) gen skip=LinReg1")
    end
    write(joinpath(D, "decisions.txt"), join(g5lines, "\n") * "\n")
    println("== $SUB/decisions.txt:")
    foreach(println, g5lines)
    exit()
end

# the no-L refits beyond the rule's two arms (g1_nol, g4_nol), and the closure name of each no-L generator
const NOLX = ("g2_nol", "g3_nol", "g3_diag_nol", "g4_diag_nol")
const NOLNAME = Dict("g1_nol" => "G1", "g2_nol" => "G2", "g3_nol" => "G3_full", "g3_diag_nol" => "G3_diag",
                     "g4_nol" => "G4_full", "g4_diag_nol" => "G4_diag")
hasres(rc) = haskey(WD, rc) && isfile(joinpath(D, "rescore", "$rc.jld2"))
const NOLHAVE = filter(hasres, collect(NOLX))

lines = String[]
best = Dict{String,Int}()
println("== seeds: the best of three by the own-loss score under own noise (8.2-10 TU, stage 1)")
# rec7_crps, rec7_es (the nonlinear term on the recorded history, coupled by Rik's choice, not by these rules): their seeds
# too, when rescored
for rc in ("nt1_crps", "nt7_crps", "nt1_es", "nt7_es", "nt1_esdn", "nt7_esdn", "nt1_rmse", "nt7_rmse",
           filter(hasres, ["rec7_crps", "rec7_es", "rec1nt_crps", "rec1nt_es"])..., "g1", "g2", "g3_full",
           "g3_diag", "g4_full", "g4_diag", "g1_nol", "g4_nol", NOLHAVE..., "cnn_rmse", "cnn_crps", "cnn_rmse_nt", "cnn_crps_nt")
    e = rescored(rc)
    v = ownscore.(e)
    best[rc] = argmin(v)
    @printf("   %-12s wd %-4s | %s | seed %d\n", rc, WD[rc], join((@sprintf("%.5f", x) for x in v), " "), best[rc])
end

println("== the loss rule (D1): the alternative replaces the default only if better on the RMSE and the CRPS (mean gain > sd)")
pick = Dict{String,String}()
for (def, alt) in (("cnn_rmse", "cnn_crps"), ("cnn_rmse_nt", "cnn_crps_nt"), ("nt1_crps", "nt1_rmse"), ("nt7_crps", "nt7_rmse"))
    a, b = rescored(def), rescored(alt)
    gr, gc = gain(pdiff(a, b, e -> e.own.rmse)), gain(pdiff(a, b, e -> e.own.crps))
    pick[def] = gr.pass && gc.pass ? alt : def
    @printf("   %-11s vs %-11s | RMSE gain %+.4f (sd %.4f) | CRPS gain %+.4f (sd %.4f) | NLL diff %s -> %s\n", def, alt,
            gr.m, gr.sd, gc.m, gc.sd, fmt(pdiff(a, b, e -> e.own.nll)), pick[def])
end

println("== the tie rule (D6): both run if the energy score, the CRPS or the variogram score differs (|mean| > sd)")
tie = Dict{String,Vector{String}}()
function tierule!(def, oth)
    a, b = rescored(def), rescored(oth)
    ds = [pdiff(a, b, e -> e.own.es), pdiff(a, b, e -> e.own.crps), pdiff(a, b, e -> e.own.vs)]
    both = any(differ, ds)
    tie[def] = both ? [def, oth] : [def]
    @printf("   %-11s vs %-11s | ES %s | CRPS %s | VS %s -> %s\n", def, oth, fmt(ds[1]), fmt(ds[2]), fmt(ds[3]),
            both ? "both" : def)
end
for (def, oth) in (("nt1_es", "nt1_esdn"), ("nt7_es", "nt7_esdn"), ("g3_full", "g3_diag"), ("g4_full", "g4_diag"))
    tierule!(def, oth)
end

println("== the generators' gates (D7: reported): gate 1 per seed | coupling error under own noise per seed")
for rc in ("g1", "g2", "g3_full", "g3_diag", "g4_full", "g4_diag", "g1_nol", "g4_nol", NOLHAVE...)
    e = rescored(rc)
    @printf("   %-8s | gate 1 %s | coupling %s\n", rc, join((x.gate1 ? "pass" : "FAIL" for x in e), " "),
            join((@sprintf("%.3f", x.own.coupling) for x in e), " "))
end

println("== no-L (default; Rik): works if on g1 and g4 it learns, its coupling is no worse, and ES, CRPS, VS are not clearly worse")
works = true
for (wl, nl) in (("g1", "g1_nol"), ("g4_full", "g4_nol"))
    a, b = rescored(wl), rescored(nl)
    learns = count(x -> x.gate1, b) >= 2
    ok(d) = mean(d) <= std(d)                                    # the excess of no-L over L
    dc, de, dcr, dv = pdiff(a, b, e -> e.own.coupling), pdiff(a, b, e -> e.own.es), pdiff(a, b, e -> e.own.crps),
                      pdiff(a, b, e -> e.own.vs)
    w = learns && ok(dc) && ok(de) && ok(dcr) && ok(dv)
    global works &= w
    @printf("   %-8s vs %-7s | learns %s | coupling excess %s | ES %s | CRPS %s | VS %s -> %s\n", wl, nl, learns, fmt(dc),
            fmt(de), fmt(dcr), fmt(dv), w ? "works" : "does not work")
end
const NOLREADY = works && length(NOLHAVE) == length(NOLX)
println(!works ? "   no-L does not work: every generator keeps L" :
        NOLREADY ? "   NO-L WORKS: every generator runs without L (its refit); seeds above, the tie rule below, on the no-L versions" :
        "   NO-L WORKS: every generator is refitted without L before the coupled runs (decisions below are with L, pending; " *
        "rescored so far: $(isempty(NOLHAVE) ? "none" : join(NOLHAVE, ", ")))")
if NOLREADY
    println("== the tie rule (D6) on the no-L generators")
    tierule!("g3_nol", "g3_diag_nol")
    tierule!("g4_nol", "g4_diag_nol")
end

# the coupled closures: name, recipe, wd, seed, export noise mode, skip
exportof(rc) = rc in ("cnn_rmse", "cnn_crps") ? "mvg" : startswith(rc, "g") ? "gen" :
               rc in ("nt1_es", "nt7_es", "nt1_esdn", "nt7_esdn") ? "headcorrnt" : "mvgnt"
skipof(rc) = startswith(rc, "nt1") || startswith(rc, "g3") ? "LinReg1_nt" : startswith(rc, "nt7") || startswith(rc, "g2") ||
             startswith(rc, "g4") ? "LinReg7" : startswith(rc, "g1") ? "LinReg1" : ""
add(name, rc) = push!(lines, "$name $rc $(WD[rc]) $(best[rc]) $(exportof(rc))" * (isempty(skipof(rc)) ? "" : " skip=$(skipof(rc))"))
add("a1", pick["cnn_rmse"]); add("n2", pick["cnn_rmse_nt"])
add("nt1_main", pick["nt1_crps"]); add("nt7_main", pick["nt7_crps"])
for b in ("nt1_es", "nt7_es"), rc in tie[b]
    add(endswith(rc, "_esdn") ? replace(rc, "_esdn" => "_corr_ii") : replace(rc, "_es" => "_corr_i"), rc)
end
if NOLREADY
    add("G1", "g1_nol"); add("G2", "g2_nol")
    for b in ("g3_nol", "g4_nol"), rc in tie[b]
        add(NOLNAME[rc], rc)
    end
    push!(lines, "# no-L works (D7): every generator is its refit without L, seed and tie rule on the no-L versions")
else
    add("G1", "g1"); add("G2", "g2")
    for b in ("g3_full", "g4_full"), rc in tie[b]
        add(uppercase(rc[1:2]) * rc[3:end], rc)
    end
    works && push!(lines, "# NO-L WORKS: refit every generator without L (g*_nol recipes) before the generators run coupled")
end
write(joinpath(D, "decisions.txt"), join(lines, "\n") * "\n")
println("== stage1/decisions.txt:")
foreach(println, lines)
