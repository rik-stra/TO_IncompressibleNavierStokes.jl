# Table nc-val (App. C) on Table net-loss's scale (2026-12-17, review round: "Table C.2's values comparable to those of
# Table C.1"). Every row from the stage-1 rescoring (`RIKFLOW_CNN_RESCORE`, run_stage1.sh STAGE = rescore) of the paired
# tree: each seed's stage-1 network at its best validation update, on 8.2-10 TU, seed means at the chosen weight decay.
#
#     julia --startup-file=no --project=analysis analysis/ncval_table.jl
#
# Two column groups (2026-12-17, review round). (a) Table net-loss's units, on the recorded history: the
# residual of the correction dQ over the CNN mean model's target sd (`out_scaling.sigma` of the search fits: dQ's sd
# over 1-10 TU, within 0.2 %), per QoI; RMSE = the per-QoI RMSE summed over the QoIs, CRPS = the per-QoI mean CRPS of the deployed
# Gaussian summed the same way. A nonlinear term's prediction of dQ is the frozen model refitted on the fit rows (with its
# MVG mean) plus the term; the rescoring scores it in the term's own target units (the frozen model's residual sd per
# QoI, `so` in the rescore file), and the CRPS of a Gaussian is linear in that scale, so each per-QoI score is multiplied
# by so / so_dQ. CRPS sd: the learned sds for the CRPS-trained networks, else S_fit (the second moment of the residual on
# the fit rows under the history noise the network was trained with). (b) The network's own loss: its own target units,
# with the history noise it was trained with (`own` for the rows trained with their own noise, o; `clean` for those
# trained on the recorded history), as the old Table nc-val. The frozen models alone (group a only)
# (`skip_alone`, written by the rescoring since 2026-12-17): their residual on the recorded history, the CRPS with the sd
# of their residual on the fit rows, as Table net-loss's LinReg rows.
using JLD2, Printf, Statistics
const S3 = joinpath(@__DIR__, "..", "exp_square_HIT", "output", "TO_LSTM", "step3")
const TREE = joinpath(S3, "stage1_paired_snellius")                  # the paired tree's rescore files and chosen wd
# the networks on the recorded history (rec*), refitted at their chosen wd in step3/stage1_ncval after the scratch purge
# took the paired tree's (2026-12-18; they reproduce the stored validation losses), and rec1nt_rmse's grid
const TREE_REC = joinpath(S3, "stage1_ncval_snellius")
treeof(rc) = startswith(rc, "rec") ? TREE_REC : TREE
const SOD = vec(load(joinpath(TREE, "netloss_fetch", "cnn_rmse", "wd0.3_s1", "pred.jld2"), "scaling").out_scaling.sigma)
readwd(t) = Dict(first(split(l)) => parse(Float64, split(l)[2]) for l in eachline(joinpath(t, "chosen_wd.txt"))
                 if length(split(l)) == 2)
const WDT = Dict(TREE => readwd(TREE), TREE_REC => readwd(TREE_REC))
wdof(rc) = WDT[treeof(rc)][rc]

# (network, loss as the table labels it, recipe, trained with its own noise)
const ROWS = (("CNN mean", "RMSE o", "cnn_rmse_nt", true), ("CNN mean", "CRPS o", "cnn_crps_nt", true),
              ("lambda = 0 + CNN term", "RMSE", "rec1_rmse", false), ("lambda = 0 + CNN term", "CRPS", "rec1_crps", false),
              ("LinReg-o + CNN term", "RMSE", "rec1nt_rmse", false), ("LinReg-o + CNN term", "CRPS", "rec1nt_crps", false),
              ("LinReg-o + CNN term", "RMSE o", "nt1_rmse", true), ("LinReg-o + CNN term", "CRPS o", "nt1_crps", true),
              ("lambda = 1 + CNN term", "RMSE", "rec7_rmse", false), ("lambda = 1 + CNN term", "CRPS", "rec7_crps", false),
              ("lambda = 1 + CNN term", "RMSE o", "nt7_rmse", true), ("lambda = 1 + CNN term", "CRPS o", "nt7_crps", true))

fmt3(x) = @sprintf("%.3f", x)
alone = Dict{String,Any}()
println("Table nc-val on Table net-loss's scale; so_dQ = ", join((@sprintf("%.5g", x) for x in SOD), " "))
@printf("%-22s | %-6s | %-11s | wd   | best update     | (a) net-loss scale RMSE | CRPS  | (b) own loss RMSE | CRPS\n",
        "network", "loss", "recipe")
for (net, lab, rc, nt) in ROWS
    f = joinpath(treeof(rc), "rescore", "$rc.jld2")
    if !isfile(f)
        @printf("%-22s | %-6s | %-11s | not rescored on this machine (%s)\n", net, lab, rc, f)
        continue
    end
    D = load(f)
    o = sort(collect(values(D["out"])); by = x -> x.seed)
    length(o) == 3 && [x.seed for x in o] == 1:3 || error("$rc: seeds $([x.seed for x in o])")
    all(x -> x.wd == wdof(rc), o) || error("$rc: rescored at wd $(unique(x.wd for x in o)), chosen $(wdof(rc))")
    c = vec(D["so"]) ./ SOD
    startswith(rc, "cnn_") && maximum(abs, c .- 1) > 1e-12 && error("$rc: the CNN mean's target scale is not Table net-loss's")
    sc(lab_) = (mean(sum(c .* getfield(x, lab_).rmse_q) for x in o), mean(sum(c .* getfield(x, lab_).crps_q) for x in o))
    rc_, cc_ = sc(:clean)
    own_units = nt ? (mean(x.own.rmse for x in o), mean(x.own.crps for x in o)) : (mean(x.clean.rmse for x in o), mean(x.clean.crps for x in o))
    bu = [x.best_update for x in o]
    @printf("%-22s | %-6s | %-11s | %-4g | %-15s | %23s | %5s | %17s | %s\n", net, lab, rc, wdof(rc),
            minimum(bu) == maximum(bu) ? string(bu[1]) : "$(minimum(bu))-$(maximum(bu))", fmt3(rc_), fmt3(cc_),
            fmt3(own_units[1]), fmt3(own_units[2]))
    sa = get(D, "skip_alone", nothing)
    sa === nothing || (alone[D["skip"]] = (; rmse = sum(c .* sa.rmse_q), crps = sum(c .* sa.crps_q), rc))
end
println("\nthe frozen models alone, refitted on the fit rows, recorded history (Table net-loss: LinReg lambda = 0 1.099 | 0.617, lambda = 1 2.947 | 1.658)")
for k in ("LinReg1", "LinReg1_nt", "LinReg7")
    haskey(alone, k) ? @printf("  %-10s | RMSE %.3f | CRPS %.3f   (from the rescoring of %s)\n", k, alone[k].rmse, alone[k].crps, alone[k].rc) :
                       println("  $k: no rescoring with skip_alone on this machine")
end
