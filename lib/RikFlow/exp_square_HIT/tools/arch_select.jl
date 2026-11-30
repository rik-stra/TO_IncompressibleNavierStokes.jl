# The architecture search (run list item 5; card analysis/cards/arch_search.md; `batch_scripts/run_arch_search.sh`):
# its choices, from the fits under output/TO_LSTM/step3/arch/<model>/<arch>_wd<w>_s<s>. Score = the stage-1 validation
# loss of the model's own objective (RMSE; CRPS on noisy validation histories), its mean over seeds 1-3.
#
#     julia --startup-file=no --project=training exp_square_HIT/tools/arch_select.jl grid     (from lib/RikFlow)
#     julia --startup-file=no --project=training exp_square_HIT/tools/arch_select.jl choose
#     julia --startup-file=no --project=training exp_square_HIT/tools/arch_select.jl check
#     julia --startup-file=no --project=training exp_square_HIT/tools/arch_select.jl grid2
#     julia --startup-file=no --project=training exp_square_HIT/tools/arch_select.jl common
#
# grid:   per model and architecture its best wd of {0.3, 1, 3}; where that is 0.3 or 3, one wd further out (0.1 or
#         10) for that architecture -> arch/arch_extend.txt, lines "<model> <arch> <wd>" (Rik, 2026-11-27: "do B").
# choose: per model and architecture its best wd over all it has; then the rule fixed before the search: an
#         architecture replaces the current one (h5_k2_c16_d64) only if, both at their best wd, its improvement paired
#         by seed has mean > sd over the three seeds; among those that pass, the lowest seed mean; if none passes, the
#         current one stays -> arch/arch_chosen.txt, lines "<model> <arch> <wd>".
# Models: rmse and nt7; the nonlinear term is searched on LinReg7 only and its choice serves both bases (Rik,
# 2026-11-27: "drop LinReg1_nt and add the check").
# check:  on LinReg1_nt (nt1), nt7's choice against the current network, each at its best wd of {0.3, 1, 3}: the
#         choice does not hurt there if its paired excess over the current one has mean <= sd over the seeds.
# One architecture for all (Rik, 2026-11-27: "I do want to keep 1 architecture for all networks", the generator at
# width 128 and with an extra dense layer; then "yes, run it like that"). Models rmse, nt7 and gen (G4_es_full:
# LinReg7, own total noise, energy score); candidates width 128, a third hidden dense layer (_l3), and both.
# grid2:  the dense stage's new fits (gen at all four networks; rmse and nt7 at the two _l3 ones): per model and
#         architecture its best wd of {0.3, 1, 3}; edges as in grid -> arch/arch_extend2.txt.
# common: per model and network its best wd over all it has. A candidate replaces the current network only if
#         (1) its paired gain has mean > sd for at least one model, (2) no model is clearly worse (paired excess
#         mean > sd), and (3) among those that meet (1) and (2), it has the lowest mean over the models of its
#         seed-mean score over the current network's -> arch/arch_common.txt "<arch> <wd rmse> <wd nt7> <wd gen>".
# Also printed, not used to choose: weights, the device, best update per seed, the 10-100 TU one-step rms over least
# squares' (mean over the QoIs).
using JLD2, Lux, Printf, Statistics

# ARCH_TREE (default arch): the tree under TO_LSTM/step3; the redo (TARGET_SCALE = own, 2026-11-28) is arch_own. The model
# lists: ARCH_GRID_MODELS (grid, choose; default rmse,nt7), ARCH_GEN_MODELS (grid2: at all four networks; default gen),
# ARCH_L3_MODELS (grid2: at the two third-layer networks; default rmse,nt7), ARCH_COMMON_MODELS (common; default
# rmse,nt7,gen). The redo: rmse,nt7,nt1 / gen,gen1 / nt7,nt1 / rmse,nt7,nt1,gen,gen1 (gen1: G3_full on LinReg1_nt).
const D = normpath(joinpath(@__DIR__, "..", "output", "TO_LSTM", "step3", get(ENV, "ARCH_TREE", "arch")))
envlist(k, d) = Tuple(String.(strip.(split(get(ENV, k, d), ","))))
const MODE = only(ARGS)
MODE in ("grid", "choose", "check", "grid2", "common") || error("arch_select.jl grid | choose | check | grid2 | common")
const MODELS = envlist("ARCH_GRID_MODELS", "rmse,nt7")
const CUR = "h5_k2_c16_d64"
const CANDS = ("h5_k2_c16_d128", "h5_k2_c16_d64_l3", "h5_k2_c16_d128_l3")   # one architecture for all
const COMMON_MODELS = envlist("ARCH_COMMON_MODELS", "rmse,nt7,gen")
const WDGRID = ("0.3", "1", "3")
const WDALL = ("0.1", "0.3", "1", "3", "10")
const EDGE = Dict("0.3" => "0.1", "3" => "10")              # one wd further out, once
# design 1 (Rik, 2026-11-27: "go with design 1"): one axis at a time from the current network, plus one corner
const ARCHS = ["h5_k2_c16_d64", "h10_k2_c16_d64", "h15_k2_c16_d64", "h5_k3_c16_d64", "h5_k2_c32_d64", "h5_k2_c16_d128",
               "h15_k3_c32_d128"]

fitfile(m, a, w, s) = joinpath(D, m, "$(a)_wd$(w)_s$s", "fits.jld2")
"the three seeds' results at (m, a, w), or nothing if any is missing"
function seeds(m, a, w)
    all(isfile(fitfile(m, a, w, s)) for s in 1:3) || return nothing
    return [only(values(load(fitfile(m, a, w, s), "res"))) for s in 1:3]
end
smean(rs) = mean(r.val_loss for r in rs)
ho(r) = hasproperty(r, :ho_ratio) ? mean(Float64.(r.ho_ratio)) : NaN
dev(r) = hasproperty(r, :device) ? r.device : :cpu                  # the generator's results carry neither
npar(r) = hasproperty(r, :nparams) ? r.nparams : -1
"best wd of `wds` at (m, a): (; w, rs, v), or nothing if no wd is complete"
function bestof(m, a, wds)
    h = have(m, a, wds)
    isempty(h) && return nothing
    i = argmin([smean(rs) for (_, rs) in h])
    return (; w = h[i][1], rs = h[i][2], v = [r.val_loss for r in h[i][2]], ws = first.(h))
end
"(wd, results) for every wd of `wds` with all three seeds"
have(m, a, wds) = [(w, rs) for w in wds for rs in (seeds(m, a, w),) if rs !== nothing]
function row(a, rs)
    @sprintf("%-17s %-3s %6d | %s | %.5f | %s | %.3f", a, dev(rs[1]), npar(rs[1]),
             join((@sprintf("%.5f", r.val_loss) for r in rs), " "), smean(rs),
             join((string(r.best_update) for r in rs), " "), mean(ho.(rs)))
end
const HDR = "arch device weights | val per seed | seed mean | best update per seed | 10-100 TU rms / LS"

if MODE == "grid"
    ext = String[]
    for m in MODELS
        println("== $m, wd {0.3, 1, 3}: per architecture its best wd ($HDR)")
        local best = []
        for a in ARCHS
            h = have(m, a, WDGRID)
            length(h) < length(WDGRID) && (println("  ⚠️ $a: only wd ", join(first.(h), ", ")); isempty(h) && continue)
            i = argmin([smean(rs) for (_, rs) in h])
            push!(best, (a, h[i]...))
            haskey(EDGE, h[i][1]) && push!(ext, "$m $a $(EDGE[h[i][1]])")
        end
        sort!(best; by = x -> smean(x[3]))
        for (a, w, rs) in best
            println("  wd ", rpad(w, 4), row(a, rs), haskey(EDGE, w) ? "  -> + wd $(EDGE[w])" : "", a == CUR ? "  <- current" : "")
        end
    end
    open(io -> foreach(l -> println(io, l), ext), joinpath(D, "arch_extend.txt"), "w")
    println("extension: $(length(ext)) architecture-model pairs, $(3length(ext)) fits")
elseif MODE == "grid2"
    ext = String[]
    for (m, as) in ([(g, (CUR, CANDS...)) for g in envlist("ARCH_GEN_MODELS", "gen")]...,
                    [(x, CANDS[2:3]) for x in envlist("ARCH_L3_MODELS", "rmse,nt7")]...)
        println("== $m, wd {0.3, 1, 3}: per architecture its best wd ($HDR)")
        for a in as
            local b = bestof(m, a, WDGRID)
            b === nothing && (println("  ⚠️ $a: no complete wd"); continue)
            length(b.ws) < length(WDGRID) && println("  ⚠️ $a: only wd ", join(b.ws, ", "))
            haskey(EDGE, b.w) && push!(ext, "$m $a $(EDGE[b.w])")
            println("  wd ", rpad(b.w, 4), row(a, b.rs), haskey(EDGE, b.w) ? "  -> + wd $(EDGE[b.w])" : "", a == CUR ? "  <- current" : "")
        end
    end
    open(io -> foreach(l -> println(io, l), ext), joinpath(D, "arch_extend2.txt"), "w")
    println("extension: $(length(ext)) architecture-model pairs, $(3length(ext)) fits")
elseif MODE == "common"
    println("== one architecture for all: each network at its best wd ($HDR)")
    B = Dict{Tuple{String,String},Any}()
    for m in COMMON_MODELS, a in (CUR, CANDS...)
        local b = bestof(m, a, WDALL)
        b === nothing && error("$m $a: no complete wd")
        B[(m, a)] = b
        edge = b.w in ("0.1", "10") && b.w in (first(b.ws), last(b.ws))
        println("  $m wd ", rpad(b.w, 4), row(a, b.rs), edge ? "  ⚠️ still at the edge" : "", a == CUR ? "  <- current" : "")
    end
    ok, rel = String[], Dict{String,Float64}()
    for a in CANDS
        local gain, worse = false, false
        for m in COMMON_MODELS
            d = B[(m, CUR)].v .- B[(m, a)].v                       # paired gain over the current, per seed
            g, w = mean(d) > std(d), -mean(d) > std(d)
            gain |= g; worse |= w
            @printf("  %-17s %-4s gain per seed %s, mean %+.5f, sd %.5f%s\n", a, m, join((@sprintf("%+.5f", x) for x in d), " "),
                    mean(d), std(d), g ? "  GAIN" : w ? "  WORSE" : "")
        end
        rel[a] = mean(mean(B[(m, a)].v) / mean(B[(m, CUR)].v) for m in COMMON_MODELS)
        @printf("  -> %s: mean relative score %.4f; %s\n", a, rel[a],
                worse ? "a model is clearly worse: out" : gain ? "qualifies" : "no gain for any model: out")
        gain && !worse && push!(ok, a)
    end
    a = isempty(ok) ? CUR : ok[argmin([rel[x] for x in ok])]
    println("=> one architecture for all: $a", a == CUR ? " (no candidate qualifies: the current network stays)" : "",
            "; wd ", join(("$m $(B[(m, a)].w)" for m in COMMON_MODELS), ", "))
    open(joinpath(D, "arch_common.txt"), "w") do io           # "<arch> <wd per model, in COMMON_MODELS' order>"
        println(io, a, " ", join((B[(m, a)].w for m in COMMON_MODELS), " "))
    end
elseif MODE == "check"
    a = only(l[2] for l in split.(readlines(joinpath(D, "arch_chosen.txt"))) if l[1] == "nt7")
    a == CUR && error("nt7 keeps the current network: nothing to check")
    println("== check on LinReg1_nt (nt1): nt7's choice $a against the current $CUR, wd {0.3, 1, 3} ($HDR)")
    best = Dict{String,Any}()
    for x in (CUR, a)
        h = have("nt1", x, WDGRID)
        length(h) == length(WDGRID) || error("nt1 $x: only wd $(join(first.(h), ", "))")
        for (w, rs) in h
            println("  wd ", rpad(w, 4), row(x, rs))
        end
        i = argmin([smean(rs) for (_, rs) in h])
        best[x] = (; w = h[i][1], v = [r.val_loss for r in h[i][2]])
        println("  -> $x: best wd $(best[x].w)", haskey(EDGE, best[x].w) ? "  ⚠️ at the edge of {0.3, 1, 3}" : "")
    end
    d = best[a].v .- best[CUR].v                                   # paired excess of the choice, per seed
    ok = mean(d) <= std(d)
    @printf("  => %s on LinReg1_nt: excess per seed %s, mean %.5f, sd %.5f -> %s\n", a,
            join((@sprintf("%.5f", x) for x in d), " "), mean(d), std(d),
            ok ? "does not hurt (mean <= sd)" : "WORSE than the current network (mean > sd): for Rik")
else
    chosen = String[]
    for m in MODELS
        println("== $m: per architecture its best wd over all it has ($HDR)")
        local best = Dict{String,Any}()
        for a in ARCHS
            h = have(m, a, WDALL)
            isempty(h) && (println("  ⚠️ $a: no complete wd"); continue)
            i = argmin([smean(rs) for (_, rs) in h])
            w, rs = h[i]
            best[a] = (; w, rs, v = [r.val_loss for r in rs], edge = w in ("0.1", "10") && w in (first(first.(h)), last(first.(h))))
        end
        for a in sort(collect(keys(best)); by = a -> mean(best[a].v))
            b = best[a]
            println("  wd ", rpad(b.w, 4), row(a, b.rs), b.edge ? "  ⚠️ still at the edge" : "", a == CUR ? "  <- current" : "")
        end
        haskey(best, CUR) || error("$m: the current architecture has no complete wd")
        vc = best[CUR].v
        pass = String[]
        for a in sort(collect(keys(best)); by = a -> mean(best[a].v))
            a == CUR && continue
            local d = vc .- best[a].v                                   # paired improvement over the current, per seed
            local ok = mean(d) > std(d)
            ok && push!(pass, a)
            ok && @printf("  %s (wd %s) passes: improvement per seed %s, mean %.5f > sd %.5f\n", a, best[a].w,
                          join((@sprintf("%.5f", x) for x in d), " "), mean(d), std(d))
        end
        local a = isempty(pass) ? CUR : pass[argmin([mean(best[p].v) for p in pass])]
        println("  => $m: $a at wd $(best[a].w)", a == CUR ? " (no architecture passes: the current one stays)" : "")
        push!(chosen, "$m $a $(best[a].w)")
    end
    open(io -> foreach(l -> println(io, l), chosen), joinpath(D, "arch_chosen.txt"), "w")
    println("chosen:\n", join(chosen, "\n"))
end
