#!/bin/bash
#SBATCH -J stage1
# Stage 1, the offline retrains on the chosen architecture (card analysis/cards/stage1_retrain.md; the run plan of
# 2026-11-27, Rik: "Yes, build them"). Every network at h 5, kernel 2, 16 channels, three hidden dense layers of 64, on
# the CPU (13 350 weights: below the size where a GPU fit pays; the energy-score losses are CPU-only), one seed per run
# directory, refitted. One array task = one GPU share (18 cores), a 1-hour job (Rik, 2026-11-27: "can you split the tasks
# into 1 hour jobs"): NPER (18) fits at a time, packed by an estimate of each fit's time to end within about TMIN (50) min.
# A CHAIN (Σ fixed by iteration, only for the networks trained on their own noise with a fixed Σ: round k injects round
# k-1's Σ, every round held out on 1-8.2 TU in stage 1) stops at the first round whose refit changes the deployed sds by
# less than 3 %, or at round 6 (Rik, 2026-11-27: "use the stop rule with a cap of 6"; the rule of results_LSTMS.md 36a). A
# chain runs longer than an hour, so each of its rounds is a job of its own stage. Done fits (pred.jld2) are skipped, so a task
# out of time is resubmitted as it is.
#
#   STAGE=prep    (array 1)  TO_LRS/LinReg1_s1 if missing; links the architecture search's fits that are reused (D5)
#   STAGE=grid    (array)    every recipe at wd {0.3, 1, 3}, seeds 1-3, chains their round 1 (the 1-80 TU fits on their own
#                            grid, the no-wd fits at wd 0)
#   STAGE=round   (array 1)  ROUND=k (2-6): round k of every chain whose round k-1 is done and did not meet the stop rule
#                            (BASE=grid or ext: the stage it completes, default grid); submit k = 2..6 each after the one
#                            before (afterany); a round with nothing to do ends at once
#   the task that finds its base stage done (every chain stopped) runs stage1_select.jl wd -> extend.txt, chosen_wd.txt
#   STAGE=ext     (array)    the extension wd of extend.txt (chains: round 1; then STAGE=round BASE=ext)
#   STAGE=rescore (array 1)  every recipe the rules read, at its chosen wd: RESCORE / GEN_RESCORE (8.2-10 TU, stage 1, shared
#                            draws); then stage1_select.jl rules -> decisions.txt
#   STAGE=export  (array 1)  every closure of decisions.txt exported and translation-checked (step3/closures/stage1_<name>)
#   STAGE=smoke   (array 1)  GATE 1: one recipe of each kind, 300 updates, seeds 1-3, wd 0.3 (chains: 2 rounds in one job),
#                            then the rescoring of each, under step3/stage1_smoke
#
# Usage, from lib/RikFlow (output/TO_LSTM/step3/stage1 and stage1_smoke symlinks to scratch, as step3/arch):
#     STAGE=grid PLAN=1 bash exp_square_HIT/batch_scripts/run_stage1.sh          # prints the tasks (bash only)
#     STAGE=grid sbatch --array=1-<n> exp_square_HIT/batch_scripts/run_stage1.sh
#     STAGE=round ROUND=2 sbatch --array=1-<n> --dependency=afterany:<grid job> exp_square_HIT/batch_scripts/run_stage1.sh
#SBATCH -t 01:00:00
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --export=ALL

set -u
STAGE=${STAGE:?set STAGE=prep, grid, round, ext, rescore, export or smoke}
PLAN=${PLAN:-0}
NPER=${NPER:-18}
TMIN=${TMIN:-50}
if [ ! -f exp_square_HIT/3_track_ref.jl ]; then
    echo "run_stage1.sh: run from lib/RikFlow" >&2
    exit 1
fi
# The tree. step3/stage1 holds the first pass, with every network on a frozen model trained on the dQ target scaling;
# step3/stage1_own (the default since 2026-11-28) the second, those networks on the frozen LinReg's own residual sd per
# QoI (Rik: "go with A"; RIKFLOW_MLP_TARGET_SCALE=own, the fit tool's default and every pre-November fit's scaling, on
# 1-10 TU as the input map). The CNN mean models have no frozen model (their target is dQ, so the two scalings coincide):
# prep links them, their logs and chains from the first pass.
SUB=${STAGE1_SUB:-step3/stage1_own}
[ "$STAGE" = smoke ] && SUB=step3/stage1_smoke
# rec1_crps and rec1_rmse do not train at the grid's weight decays (best update 0) and are not extended in the second
# pass either (Rik, 2026-11-28: "Yes, drop and submit"); nor are g3_nol and g3_diag_nol (best update 100, one validation
# step after their random start, in 16 of 18 grid fits; Rik, 2026-11-28: "Extend g2/g4 only"); every wd choice in this
# tree keeps that (stage1_select.jl NOEXT)
[ "$SUB" = step3/stage1_own ] && export STAGE1_NOEXT=${STAGE1_NOEXT-rec1_crps,rec1_rmse,g3_nol,g3_diag_nol}
# step3/stage1_paired (STAGE1_SUB; Rik, 2026-11-29): the recipes whose training noise is the model's own, refitted with
# paired early stopping (RIKFLOW_CNN_VAL_PAIRED=1: at each validation the best-so-far iterate is rescored under the
# current iterate's noise; memory #85) and, for the owntot generators, the injected total factor refreshed every epoch
# (RIKFLOW_CNN_GEN_TOT_REFRESH=epoch; Rik: "refit them with trainin gnoise resampled every epoch"). PREFIT: the INNOISE =
# head recipes (nt*_crps, nt*_es, nt*_esdn, cnn_crps_nt) and the owntot generators (g3_*, g4_*, with and without L).
# prep links every other recipe from step3/stage1_own (a fixed or no training noise: the two criteria coincide), and the
# rules rerun on the whole tree. rec1_* keep their NOEXT; g3_nol / g3_diag_nol are decided again from their new grid.
PAIREDTREE=step3/stage1_paired
PREFIT=" nt1_crps nt7_crps nt1_es nt7_es nt1_esdn nt7_esdn cnn_crps_nt g3_full g3_diag g4_full g4_diag g3_nol g3_diag_nol g4_nol g4_diag_nol rec7_es rec1nt_crps rec1nt_es rec1nt_rmse g5_nol g5_diag_nol "
# Extensions in the paired tree (Rik, 2026-11-29: "run only the two G3 extensions"): g3_diag (to 0.1) and g3_nol (to 10)
# only; the other seven at an edge are not extended -- their wd-0.1 fits in step3/stage1_own lost by 5-11 % and the
# LinReg7 / CNN fits barely change with paired early stopping (no extension has won in the second pass)
# rec7_es is not extended either (Rik, 2026-11-30: "Yes, skip and rescore"; rec7_crps's own wd-0.1 fits lost by 19 %)
[ "$SUB" = $PAIREDTREE ] && export STAGE1_NOEXT=${STAGE1_NOEXT-rec1_crps,rec1_rmse,nt7_crps,nt7_esdn,cnn_crps_nt,g4_full,g4_diag,g4_nol,g4_diag_nol,rec7_es}
# STAGE1_SKIP ("<recipe>:<wd>:<seed> ..."): fits left out on purpose -- dropped from every stage's job list, and the wd
# choice counts that wd with its other seeds (stage1_select.jl). In the paired tree g4_full wd 3 seed 1 (killed at the
# 1-hour limit; wd 3 would need it at 0.655 against wd 0.3's mean 0.9910, every G4 fit >= 0.937; Rik, 2026-11-29: "Yes,
# skip it")
[ "$SUB" = $PAIREDTREE ] && export STAGE1_SKIP=${STAGE1_SKIP-g4_full:3:1}
# step3/stage1_g5 (STAGE1_SUB; Rik, 2026-12-08, via the paper's read-through: "the generator on the plain lambda = 0 mean
# model ... trained with its own noise, in two versions like G3/G4"): g5_nol and g5_diag_nol only, G3's no-L recipes with
# SKIP = LinReg1 instead of LinReg1_nt, fitted as the paired tree's PREFIT (paired early stopping, the epoch refresh); the
# same grid, extension rule, rescoring and seed rule, on their own (the rules: seeds, tie rule and gates of the pair)
G5TREE=step3/stage1_g5
# not extended (Rik, 2026-12-08: "Yes, no extension"): the grid's best wd is kept, even at an edge
[ "$SUB" = $G5TREE ] && export STAGE1_NOEXT=${STAGE1_NOEXT-g5_nol,g5_diag_nol}
# step3/stage1_ncval (STAGE1_SUB; 2026-12-18, review round): Table nc-val's networks on the recorded history refitted in
# home, the scratch purge having taken the paired tree's (same recipes and code, checked against their stored validation
# losses), and rec1nt_rmse's grid; fitted as the paired tree's PREFIT; STAGE1_ONLY lists the fits
NCVTREE=step3/stage1_ncval
# rec1nt_rmse is not extended (2026-12-18, review round: "we do not extend the weightdecay grid for rec1nt_rmse"): the
# grid's best wd is kept, even at an edge
[ "$SUB" = $NCVTREE ] && export STAGE1_NOEXT=${STAGE1_NOEXT-rec1nt_rmse}
FIRST=step3/stage1
OUT=exp_square_HIT/output/TO_LSTM/$SUB
NCAP=6                                   # a chain's last possible round (the stop rule ends most before)
[ "$STAGE" = smoke ] && NCAP=2
ARCH="RIKFLOW_MLP_H=5 RIKFLOW_CNN_K=2 RIKFLOW_CNN_CHS=16 RIKFLOW_CNN_D=64 RIKFLOW_CNN_NDENSE=3"

# the recipes (card table); a chain's round-dependent INNOISE_SIGMA is set by run_job
recipe_env0() {
    local ts="RIKFLOW_MLP_TARGET_SCALE=${TSCALE:-own}"     # the first pass: TSCALE=dq
    local nt="$ts RIKFLOW_CNN_STAGE1=heldout_skip RIKFLOW_CNN_INNOISE=head RIKFLOW_CNN_HEAD=inj"
    local gen="RIKFLOW_CNN_LOSS=crps_gen RIKFLOW_MLP_SKIP_CENTER=mvg $ts RIKFLOW_CNN_GEN_STAGE1=heldout_skip RIKFLOW_CNN_GEN_SCORE=energy"
    local rec="$ts RIKFLOW_CNN_STAGE1=heldout_skip"
    case $1 in
        nt1_crps)   echo "RIKFLOW_CNN_LOSS=crps $nt RIKFLOW_MLP_SKIP=LinReg1_nt RIKFLOW_CNN_INNOISE_SIGMA=lrs:LinReg1_nt" ;;
        nt7_crps)   echo "RIKFLOW_CNN_LOSS=crps $nt RIKFLOW_MLP_SKIP=LinReg7 RIKFLOW_CNN_INNOISE_SIGMA=lrs:LinReg7" ;;
        nt1_es)     echo "RIKFLOW_CNN_LOSS=es $nt RIKFLOW_MLP_SKIP=LinReg1_nt RIKFLOW_CNN_INNOISE_SIGMA=lrs:LinReg1_nt" ;;
        nt7_es)     echo "RIKFLOW_CNN_LOSS=es $nt RIKFLOW_MLP_SKIP=LinReg7 RIKFLOW_CNN_INNOISE_SIGMA=lrs:LinReg7" ;;
        nt1_esdn)   echo "RIKFLOW_CNN_LOSS=es RIKFLOW_CNN_INNOISE_DIAG=1 $nt RIKFLOW_MLP_SKIP=LinReg1_nt RIKFLOW_CNN_INNOISE_SIGMA=lrs:LinReg1_nt" ;;
        nt7_esdn)   echo "RIKFLOW_CNN_LOSS=es RIKFLOW_CNN_INNOISE_DIAG=1 $nt RIKFLOW_MLP_SKIP=LinReg7 RIKFLOW_CNN_INNOISE_SIGMA=lrs:LinReg7" ;;
        nt1_rmse)   echo "RIKFLOW_CNN_LOSS=rmse $rec RIKFLOW_CNN_INNOISE=fixed RIKFLOW_MLP_SKIP=LinReg1_nt" ;;
        nt7_rmse)   echo "RIKFLOW_CNN_LOSS=rmse $rec RIKFLOW_CNN_INNOISE=fixed RIKFLOW_MLP_SKIP=LinReg7" ;;
        rec1_crps)  echo "RIKFLOW_CNN_LOSS=crps $rec RIKFLOW_CNN_HEAD=inj RIKFLOW_CNN_INNOISE_SIGMA=lrs:LinReg1 RIKFLOW_MLP_SKIP=LinReg1" ;;
        rec7_crps)  echo "RIKFLOW_CNN_LOSS=crps $rec RIKFLOW_CNN_HEAD=inj RIKFLOW_CNN_INNOISE_SIGMA=lrs:LinReg7 RIKFLOW_MLP_SKIP=LinReg7" ;;
        # the energy-score twin on the recorded history (Rik, 2026-11-30: "train and deploy rec7_crps and rec7_es"): a
        # full head, no history noise; coupled with the learned sds and the correlation of its residual (headcorr)
        rec7_es)    echo "RIKFLOW_CNN_LOSS=es $rec RIKFLOW_CNN_HEAD=inj RIKFLOW_CNN_INNOISE_SIGMA=lrs:LinReg7 RIKFLOW_MLP_SKIP=LinReg7" ;;
        # the same pair on the noise-trained lambda = 0 model (Rik, 2026-11-30: "also do this for the noise trained linreg1")
        rec1nt_crps) echo "RIKFLOW_CNN_LOSS=crps $rec RIKFLOW_CNN_HEAD=inj RIKFLOW_CNN_INNOISE_SIGMA=lrs:LinReg1_nt RIKFLOW_MLP_SKIP=LinReg1_nt" ;;
        rec1nt_es)  echo "RIKFLOW_CNN_LOSS=es $rec RIKFLOW_CNN_HEAD=inj RIKFLOW_CNN_INNOISE_SIGMA=lrs:LinReg1_nt RIKFLOW_MLP_SKIP=LinReg1_nt" ;;
        rec1_rmse)  echo "RIKFLOW_CNN_LOSS=rmse $rec RIKFLOW_MLP_SKIP=LinReg1" ;;
        rec7_rmse)  echo "RIKFLOW_CNN_LOSS=rmse $rec RIKFLOW_MLP_SKIP=LinReg7" ;;
        # rec1nt_crps's RMSE twin, offline only (2026-12-17, review round: the validation table's four versions per frozen model)
        rec1nt_rmse) echo "RIKFLOW_CNN_LOSS=rmse $rec RIKFLOW_MLP_SKIP=LinReg1_nt" ;;
        g1)        echo "$gen RIKFLOW_MLP_SKIP=LinReg1 RIKFLOW_CNN_GEN_HIST=recorded" ;;
        g2)         echo "$gen RIKFLOW_MLP_SKIP=LinReg7 RIKFLOW_CNN_GEN_HIST=recorded" ;;
        g3_full)    echo "$gen RIKFLOW_MLP_SKIP=LinReg1_nt RIKFLOW_CNN_GEN_HIST=owntot" ;;
        g3_diag)    echo "$gen RIKFLOW_MLP_SKIP=LinReg1_nt RIKFLOW_CNN_GEN_HIST=owntot RIKFLOW_CNN_GEN_HIST_DIAG=1" ;;
        g4_full)    echo "$gen RIKFLOW_MLP_SKIP=LinReg7 RIKFLOW_CNN_GEN_HIST=owntot" ;;
        g4_diag)    echo "$gen RIKFLOW_MLP_SKIP=LinReg7 RIKFLOW_CNN_GEN_HIST=owntot RIKFLOW_CNN_GEN_HIST_DIAG=1" ;;
        g1_nol)     echo "$gen RIKFLOW_MLP_SKIP=LinReg1 RIKFLOW_CNN_GEN_HIST=recorded RIKFLOW_CNN_GEN_NOL=1 RIKFLOW_CNN_GEN_OUTINIT=random" ;;
        g4_nol)     echo "$gen RIKFLOW_MLP_SKIP=LinReg7 RIKFLOW_CNN_GEN_HIST=owntot RIKFLOW_CNN_GEN_NOL=1 RIKFLOW_CNN_GEN_OUTINIT=random" ;;
        # the no-L refits of the other four generators (D7: no-L worked on G1 and G4 in the second pass, so every
        # generator runs coupled without L; Rik, 2026-11-28: "Yes, full grid"): g3_nol is g3_full without L, as g4_nol
        # is g4_full's
        g2_nol)     echo "$gen RIKFLOW_MLP_SKIP=LinReg7 RIKFLOW_CNN_GEN_HIST=recorded RIKFLOW_CNN_GEN_NOL=1 RIKFLOW_CNN_GEN_OUTINIT=random" ;;
        g3_nol)     echo "$gen RIKFLOW_MLP_SKIP=LinReg1_nt RIKFLOW_CNN_GEN_HIST=owntot RIKFLOW_CNN_GEN_NOL=1 RIKFLOW_CNN_GEN_OUTINIT=random" ;;
        g3_diag_nol) echo "$gen RIKFLOW_MLP_SKIP=LinReg1_nt RIKFLOW_CNN_GEN_HIST=owntot RIKFLOW_CNN_GEN_HIST_DIAG=1 RIKFLOW_CNN_GEN_NOL=1 RIKFLOW_CNN_GEN_OUTINIT=random" ;;
        g4_diag_nol) echo "$gen RIKFLOW_MLP_SKIP=LinReg7 RIKFLOW_CNN_GEN_HIST=owntot RIKFLOW_CNN_GEN_HIST_DIAG=1 RIKFLOW_CNN_GEN_NOL=1 RIKFLOW_CNN_GEN_OUTINIT=random" ;;
        # the own-noise generators on lambda = 0 (step3/stage1_g5): g3_nol / g3_diag_nol on LinReg1
        g5_nol)     echo "$gen RIKFLOW_MLP_SKIP=LinReg1 RIKFLOW_CNN_GEN_HIST=owntot RIKFLOW_CNN_GEN_NOL=1 RIKFLOW_CNN_GEN_OUTINIT=random" ;;
        g5_diag_nol) echo "$gen RIKFLOW_MLP_SKIP=LinReg1 RIKFLOW_CNN_GEN_HIST=owntot RIKFLOW_CNN_GEN_HIST_DIAG=1 RIKFLOW_CNN_GEN_NOL=1 RIKFLOW_CNN_GEN_OUTINIT=random" ;;
        cnn_rmse)   echo "RIKFLOW_CNN_LOSS=rmse" ;;
        cnn_crps)   echo "RIKFLOW_CNN_LOSS=crps" ;;
        cnn_rmse_nt) echo "RIKFLOW_CNN_LOSS=rmse RIKFLOW_CNN_INNOISE=fixed RIKFLOW_CNN_INNOISE_S1=heldout" ;;
        cnn_crps_nt) echo "RIKFLOW_CNN_LOSS=crps RIKFLOW_CNN_INNOISE=head RIKFLOW_CNN_HEAD=inj RIKFLOW_CNN_INNOISE_SIGMA=ls" ;;
        cnn_rmse_wd0) echo "RIKFLOW_CNN_LOSS=rmse RIKFLOW_CNN_NOSTOP=1 RIKFLOW_CNN_REFIT_UPD=last RIKFLOW_CNN_MAXUPD=100000" ;;
        cnn_crps_wd0) echo "RIKFLOW_CNN_LOSS=crps RIKFLOW_CNN_NOSTOP=1 RIKFLOW_CNN_REFIT_UPD=last RIKFLOW_CNN_MAXUPD=100000" ;;
        tend80_rmse) echo "RIKFLOW_CNN_LOSS=rmse RIKFLOW_MLP_TEND=80" ;;
        tend80_crps) echo "RIKFLOW_CNN_LOSS=crps RIKFLOW_MLP_TEND=80" ;;
        *) echo "run_stage1.sh: unknown recipe $1" >&2; return 1 ;;
    esac
}
recipe_env() {   # the recipe; a PREFIT recipe in the paired tree with paired early stopping (owntot: the epoch refresh)
    local e
    e=$(recipe_env0 "$1") || return 1
    if { [ "$SUB" = $PAIREDTREE ] || [ "$SUB" = $G5TREE ] || [ "$SUB" = $NCVTREE ]; } && [[ "$PREFIT" == *" $1 "* ]]; then
        e="$e RIKFLOW_CNN_VAL_PAIRED=1"
        [[ "$e" == *GEN_HIST=owntot* ]] && e="$e RIKFLOW_CNN_GEN_TOT_REFRESH=epoch"
    fi
    echo "$e"
}
CHAINS=" nt1_rmse nt7_rmse cnn_rmse_nt "
WDR="nt1_crps nt7_crps nt1_es nt7_es nt1_esdn nt7_esdn nt1_rmse nt7_rmse rec1_crps rec7_crps rec1_rmse rec7_rmse rec7_es rec1nt_crps rec1nt_es rec1nt_rmse g1 g2 g3_full g3_diag g4_full g4_diag g1_nol g4_nol g2_nol g3_nol g3_diag_nol g4_diag_nol cnn_rmse cnn_crps cnn_rmse_nt cnn_crps_nt"
A1WD=0.3       # the chains of cnn_rmse_nt start from cnn_rmse at its search-chosen wd (arch_search.md), same seed
# the recipes the rules read, rescored at their chosen wd (RESCORE_DEPLOY by recipe in rescore1; generators GEN_RESCORE)
RESCORED="nt1_crps nt7_crps nt1_es nt7_es nt1_esdn nt7_esdn nt1_rmse nt7_rmse rec7_crps rec7_es rec1nt_crps rec1nt_es g1 g2 g3_full g3_diag g4_full g4_diag g1_nol g4_nol g2_nol g3_nol g3_diag_nol g4_diag_nol cnn_rmse cnn_crps cnn_rmse_nt cnn_crps_nt"
[ "$SUB" = $G5TREE ] && WDR="g5_nol g5_diag_nol" && RESCORED=$WDR

# the stage's jobs, "<recipe> <wd> <seed> <round>": round 0 for a single fit; k for round k of a chain -- a whole chain runs
# longer than an hour (Rik, 2026-11-27: "can you split the tasks into 1 hour jobs"), so grid / ext run round 1 and STAGE=round
# ROUND=k runs round k of every chain whose round k-1 is done; "all" for a whole chain in one job (the smoke only)
ischain() { [[ "$CHAINS" == *" $1 "* ]]; }
rnd1() { ischain $1 && echo 1 || echo 0; }
jobs() {   # the stage's jobs less STAGE1_SKIP
    local out
    out=$(jobs0) || return 1
    echo "$out" | while read rc w s k; do
        [ -n "$rc" ] && [[ " ${STAGE1_SKIP:-} " != *" $rc:$w:$s "* ]] && echo "$rc $w $s $k"
    done
    return 0
}
jobs0() {
    local rc w s d
    case $STAGE in
        grid)
            for rc in $WDR; do for w in 0.3 1 3; do for s in 1 2 3; do echo "$rc $w $s $(rnd1 $rc)"; done; done; done
            [ "$SUB" = $G5TREE ] && return 0
            for rc in tend80_rmse tend80_crps; do for w in 0 0.01 0.03 0.1 0.3 1; do for s in 1 2 3; do echo "$rc $w $s 0"; done; done; done
            for rc in cnn_rmse_wd0 cnn_crps_wd0; do for s in 1 2 3; do echo "$rc 0 $s 0"; done; done ;;
        ext)
            [ -f $OUT/extend.txt ] || { echo "run_stage1.sh: no $OUT/extend.txt (stage1_select.jl wd)" >&2; return 1; }
            while read rc w; do [ -n "$rc" ] && for s in 1 2 3; do echo "$rc $w $s $(rnd1 $rc)"; done; done < $OUT/extend.txt ;;
        round)
            for rc in $CHAINS; do for d in $OUT/$rc/wd*_s*_r$((ROUND - 1)); do
                [ -f $d/pred.jld2 ] || continue
                d=${d##*/}; w=${d#wd}; w=${w%%_s*}; s=${d#*_s}; s=${s%%_r*}
                converged $rc $w $s $((ROUND - 1)) || echo "$rc $w $s $ROUND"
            done; done ;;
        smoke)
            for rc in nt7_crps nt1_esdn nt7_rmse rec1_crps g3_diag g1_nol cnn_crps cnn_rmse_nt cnn_crps_nt cnn_rmse_wd0 tend80_rmse; do
                for s in 1 2 3; do echo "$rc $([[ $rc == *_wd0 ]] && echo 0 || echo 0.3) $s $(ischain $rc && echo all || echo 0)"; done
            done ;;
    esac
}
target() {   # recipe wd seed round -> the run dir whose pred.jld2 marks the job done
    case $4 in 0) echo $1/wd${2}_s$3 ;; all) echo $1/wd${2}_s${3}_r$NCAP ;; *) echo $1/wd${2}_s${3}_r$4 ;; esac
}
# the stop rule: a round of a chain is its last if its refit changed the deployed sds by less than 3 % -- the largest
# |S_deploy sd / injected sd - 1| as its log prints it (3 decimals; stage1_select.jl reads the same numbers) -- or it is NCAP
converged() {   # recipe wd seed round
    grep -h "refit: S_deploy sd / injected sd" $OUT/logs/${1}_wd${2}_s${3}_r$4.log 2>/dev/null | tail -1 |
        sed 's/.*injected sd //; s/ (1 = .*//' |
        awk '{ m = 0; for (i = 1; i <= NF; i++) { d = $i - 1; if (d < 0) d = -d; if (d > m) m = d }; c = (m < 0.03) } END { exit !(NR > 0 && c) }'
}
chain_last() { local k; for k in $(seq $NCAP -1 1); do [ -f $OUT/$1/wd${2}_s${3}_r$k/pred.jld2 ] && { echo $k; return; }; done; echo 0; }
chain_done() { local k=$(chain_last $1 $2 $3); [ $k -ge 1 ] && { [ $k -ge $NCAP ] || converged $1 $2 $3 $k; }; }
# the jobs not done, longest first by an estimate per recipe (minutes on one core at up to 200 000 updates, from the
# architecture search and the energy-score check: generators 30, energy-score heads 25, the 1-80 TU fits 40, the no-wd fits
# 35, the rest 15), packed first-fit into tasks of NPER fits at a time that end within about TMIN (50) minutes
est_sort() { awk '{ e = $1 ~ /^g/ ? 30 : $1 ~ /^(nt|rec)[17](nt)?_es/ ? 25 : $1 ~ /^tend80/ ? 40 : $1 ~ /_wd0$/ ? 35 : 15; print e, $0 }' | sort -s -k1,1nr; }
pack() {
    awk -v P=$NPER -v L=$TMIN '{
        e = $1; $1 = ""; sub(/^ /, ""); best = 0
        for (t = 1; t <= nt && !best; t++) {
            m = 1; for (i = 2; i <= P; i++) if (f[t, i] < f[t, m]) m = i
            if (f[t, m] + e <= L) { best = t; slot = m }
        }
        if (!best) { nt++; for (i = 1; i <= P; i++) f[nt, i] = 0; best = nt; slot = 1 }
        f[best, slot] += e; print best, $0 }'
}
if [ "$STAGE" = grid ] || [ "$STAGE" = ext ] || [ "$STAGE" = round ] || [ "$STAGE" = smoke ]; then
    if [ "$STAGE" = round ]; then
        [ "${ROUND:-0}" -ge 2 ] && [ "$ROUND" -le $NCAP ] || { echo "STAGE=round needs ROUND=2..$NCAP" >&2; exit 1; }
    fi
    ALL=$(jobs) || exit 1
    # STAGE1_ONLY="<recipe>:<wd>:<seed> ..." (a test before the full stage): only those of the stage's jobs; the task that
    # finds the stage done still counts every job, so no wd choice runs after such a test
    [ -n "${STAGE1_ONLY:-}" ] && ALL=$(echo "$ALL" | while read rc w s k; do
        [[ " $STAGE1_ONLY " == *" $rc:$w:$s "* ]] && echo "$rc $w $s $k"; done)
    TODO=$(echo "$ALL" | while read rc w s k; do [ -n "$rc" ] && [ ! -f $OUT/$(target $rc $w $s $k)/pred.jld2 ] && echo "$rc $w $s $k"; done)
    if [ "$STAGE" = smoke ]; then
        TASKS=$(echo "$TODO" | grep . | sed 's/^/1 /')
    else
        TASKS=$(echo "$TODO" | grep . | est_sort | pack)
    fi
    NT=$(echo "$TASKS" | awk 'NF {print $1}' | sort -n | tail -1); NT=${NT:-0}
    if [ "$PLAN" = 1 ]; then
        echo "STAGE=$STAGE${ROUND:+ ROUND=$ROUND}: $(echo -n "$ALL" | grep -c .) jobs, $(echo -n "$TODO" | grep -c .) not done -> $NT tasks (--array=1-$NT), $NPER fits at a time, ~$TMIN min each"
        for t in $(seq 1 $NT); do
            echo "task $t: $(echo "$TASKS" | awk -v t=$t '$1 == t {print $2"/wd"$3"/s"$4($5 == "0" ? "" : "/r"$5)}' | tr '\n' ' ')"
        done
        exit 0
    fi
    # the packing is frozen by the stage's first task to start: a task starting later could find fits done meanwhile and
    # pack differently (a fit run twice, another never); a hard link is created atomically, so one task's list wins
    if [ -n "${SLURM_ARRAY_JOB_ID:-}" ]; then
        mkdir -p $OUT/logs
        TF=$OUT/logs/tasks_${STAGE}_$SLURM_ARRAY_JOB_ID.txt
        echo "$TASKS" > $TF.$SLURM_ARRAY_TASK_ID
        ln $TF.$SLURM_ARRAY_TASK_ID $TF 2> /dev/null
        rm -f $TF.$SLURM_ARRAY_TASK_ID
        TASKS=$(cat $TF)
        NT=$(echo "$TASKS" | awk 'NF {print $1}' | sort -n | tail -1); NT=${NT:-0}
    fi
    [ "$NT" = 0 ] && echo "STAGE=$STAGE: nothing to do"
fi
[ "$PLAN" = 1 ] && { echo "STAGE=$STAGE runs as one task (--array=1)"; exit 0; }
T=${SLURM_ARRAY_TASK_ID:?submit as an array job}
mkdir -p $OUT/logs

export JULIA_DEPOT_PATH=$HOME/julia/julia_h100:
export JULIA_CPU_TARGET="generic;znver2,clone_all;znver4,clone_all;icelake-server,clone_all"
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1
J="julia --startup-file=no --project=training"
echo "== STAGE=$STAGE task $T: $(nproc) cores $(date)"

if [ "$STAGE" = prep ]; then
    for s in LinReg1 LinReg1_nt LinReg7; do
        [ -d exp_square_HIT/output/TO_LRS/${s}_s1 ] && { echo "${s}_s1 exists"; continue; }
        julia --startup-file=no --project=. exp_square_HIT/tools/skip_heldout.jl $s 405 3280 > $OUT/logs/heldout_$s.log 2>&1 \
            && echo "${s}_s1 written" || { echo "skip_heldout $s FAILED"; exit 1; }
    done
    if [ "$SUB" = $G5TREE ]; then
        :                                # nothing to link: both recipes are fitted here
    elif [ "$SUB" = $PAIREDTREE ]; then
        # every recipe outside PREFIT from the second pass (every wd, seed and chain round, extensions included), with
        # its logs (the chains' stop rule reads them); PREFIT is refitted here
        SO=exp_square_HIT/output/TO_LSTM/step3/stage1_own
        for rc in $WDR tend80_rmse tend80_crps cnn_rmse_wd0 cnn_crps_wd0; do
            [[ "$PREFIT" == *" $rc "* ]] && continue
            [ -d $SO/$rc ] || { echo "run_stage1.sh: $SO/$rc missing" >&2; exit 1; }
            mkdir -p $OUT/$rc
            n=0
            for d in $SO/$rc/wd*; do
                [ -e $OUT/$rc/${d##*/} ] || { ln -s $(readlink -f $d) $OUT/$rc/${d##*/}; n=$((n + 1)); }
            done
            cp -n $SO/logs/${rc}_wd*.log $OUT/logs/ 2>/dev/null
            echo "linked $n run dirs of $rc from step3/stage1_own (and their logs)"
        done
    elif [ "$SUB" = "$FIRST" ]; then
        # D5: the search's fits at the chosen network are these recipes (same settings, same code); linked, not refitted
        AR=$(readlink -f exp_square_HIT/output/TO_LSTM/step3/arch)
        for p in cnn_rmse:rmse nt7_crps:nt7 g4_full:gen; do
            rc=${p%%:*}; m=${p##*:}
            mkdir -p $OUT/$rc
            for w in 0.1 0.3 1 3 10; do for s in 1 2 3; do
                src=$AR/$m/h5_k2_c16_d64_l3_wd${w}_s$s
                [ -f $src/pred.jld2 ] || continue
                [ -e $OUT/$rc/wd${w}_s$s ] || ln -s $src $OUT/$rc/wd${w}_s$s
                echo "linked $rc/wd${w}_s$s -> arch/$m"
            done; done
        done
    else
        # the second pass: the CNN mean models (no frozen model, so the target scaling does not change them) from the
        # first pass, every wd, seed and chain round, with their logs (the chains' stop rule reads them); the nonlinear
        # term and the generators from the architecture search's redo (below), the rest refitted here
        FO=exp_square_HIT/output/TO_LSTM/$FIRST
        for rc in cnn_rmse cnn_crps cnn_rmse_nt cnn_crps_nt cnn_rmse_wd0 cnn_crps_wd0 tend80_rmse tend80_crps; do
            [ -d $FO/$rc ] || { echo "run_stage1.sh: $FO/$rc missing" >&2; exit 1; }
            mkdir -p $OUT/$rc
            n=0
            for d in $FO/$rc/wd*; do
                [ -e $OUT/$rc/${d##*/} ] || { ln -s $(readlink -f $d) $OUT/$rc/${d##*/}; n=$((n + 1)); }
            done
            cp -n $FO/logs/${rc}_wd*.log $OUT/logs/ 2>/dev/null
            echo "linked $n run dirs of $rc from the first pass (and their logs)"
        done
        # the architecture search's redo (step3/arch_own: own scaling, the same held-out stage 1, chose this network) fitted
        # these recipes with the same settings and code at wd {0.3, 1, 3} (and its edge step), seeds 1-3 (Rik, 2026-11-28:
        # "Yes, set it up"): linked, not refitted, with their logs under stage 1's names
        AO=$(readlink -f exp_square_HIT/output/TO_LSTM/step3/arch_own)
        for p in nt1_crps:nt1 nt7_crps:nt7 g3_full:gen1 g4_full:gen; do
            rc=${p%%:*}; m=${p##*:}
            mkdir -p $OUT/$rc
            n=0
            for w in 0.1 0.3 1 3 10; do for s in 1 2 3; do
                src=$AO/$m/h5_k2_c16_d64_l3_wd${w}_s$s
                [ -f $src/pred.jld2 ] || continue
                [ -e $OUT/$rc/wd${w}_s$s ] || { ln -s $src $OUT/$rc/wd${w}_s$s; n=$((n + 1)); }
                cp -n $AO/logs/${m}_h5_k2_c16_d64_l3_wd${w}_s$s.log $OUT/logs/${rc}_wd${w}_s$s.log 2>/dev/null
            done; done
            echo "linked $n run dirs of $rc from step3/arch_own/$m (and their logs)"
        done
    fi
    exit 0
fi

export OUT SUB ARCH NCAP CHAINS A1WD J PAIREDTREE G5TREE NCVTREE PREFIT
export -f recipe_env0 recipe_env ischain converged chain_last chain_done
run_job() {   # recipe wd seed round
    local rc=$1 w=$2 s=$3 r=$4 k mx=200000
    [ "$STAGE" = smoke ] && mx=300
    fit1() {   # dir, extra env
        local d=$1; shift
        [ -f $OUT/$d/pred.jld2 ] && { echo "SKIP $d (done)"; return 0; }
        local t0=$(date +%s)
        env RIKFLOW_CNN_MAXUPD=$mx $ARCH $(recipe_env $rc) "$@" RIKFLOW_CNN_WDS=$w RIKFLOW_CNN_SEEDS=$s \
            RIKFLOW_CNN_DEVICE=cpu RIKFLOW_CNN_REFIT=1 RIKFLOW_CNN_OUT=$SUB/$d $( [ "$STAGE" = smoke ] && echo RIKFLOW_CNN_MAXUPD=$mx ) \
            $J exp_square_HIT/tools/cnn_mean_fit.jl > $OUT/logs/${d//\//_}.log 2>&1 \
            && echo "done $d $(( ($(date +%s) - t0) / 60 )) min $(date +%H:%M)" || { echo "FAILED $d"; return 1; }
    }
    srcof() {   # the noise source of round $1 of the chain: round 1 from the skip's Σ or cnn_rmse, round k from round k-1
        if [ $1 -gt 1 ]; then echo "RIKFLOW_CNN_INNOISE_SIGMA=$SUB/$rc/wd${w}_s${s}_r$(( $1 - 1 )) RIKFLOW_CNN_INNOISE_S1=heldout"
        elif [ $rc = cnn_rmse_nt ]; then echo "RIKFLOW_CNN_INNOISE_SIGMA=step3/stage1/cnn_rmse/wd${A1WD}_s$s RIKFLOW_CNN_INNOISE_S1=heldout"
        else echo "RIKFLOW_CNN_INNOISE_SIGMA=lrs:$([ $rc = nt1_rmse ] && echo LinReg1_nt || echo LinReg7)"; fi
    }
    case $r in
        0) fit1 $rc/wd${w}_s$s ;;
        all) for k in $(seq 1 $NCAP); do fit1 $rc/wd${w}_s${s}_r$k $(srcof $k) || return 1; done ;;
        *) [ $r = 1 ] || [ -f $OUT/$rc/wd${w}_s${s}_r$((r - 1))/pred.jld2 ] || { echo "FAILED $rc/wd${w}_s${s}_r$r: no round $((r - 1))"; return 1; }
           fit1 $rc/wd${w}_s${s}_r$r $(srcof $r) ;;
    esac
}
export -f run_job
export STAGE

# the export: every closure of decisions.txt through cnn_closure_export.jl (its translation check included), as
# step3/closures/stage1_<name>; the run dir is the selected fit (a chain: its last round)
if [ "$STAGE" = export ]; then
    [ -s $OUT/decisions.txt ] || { echo "run_stage1.sh: no $OUT/decisions.txt (STAGE=rescore)" >&2; exit 1; }
    grep -q "NO-L WORKS" $OUT/decisions.txt && { echo "run_stage1.sh: decisions.txt asks for the no-L refits first" >&2; exit 1; }
    export1() {   # name recipe wd seed noise [skip=<LinReg>]
        local name=$1 rc=$2 w=$3 s=$4 noise=$5 opt=${6:-} d
        d=$SUB/$rc/wd${w}_s$s
        ischain $rc && d=${d}_r$(chain_last $rc $w $s)
        $J exp_square_HIT/tools/cnn_closure_export.jl $d $noise stage1_$name $opt > $OUT/logs/export_$name.log 2>&1 \
            && echo "exported stage1_$name ($rc wd $w seed $s, $noise $opt)" || echo "EXPORT FAILED stage1_$name"
    }
    export -f export1
    grep -v "^#" $OUT/decisions.txt | grep . | xargs -r -P $NPER -L 1 bash -c 'export1 "$@"' _
    grep -H "translation check\|ERROR" $OUT/logs/export_*.log | sed "s#$OUT/logs/##"
    echo "== STAGE=export finished $(date)"
    exit 0
fi

if [ "$STAGE" = grid ] || [ "$STAGE" = ext ] || [ "$STAGE" = round ] || [ "$STAGE" = smoke ]; then
    echo "$TASKS" | awk -v t=$T '$1 == t {print $2, $3, $4, $5}' | xargs -r -P $NPER -L 1 bash -c 'run_job $0 $1 $2 $3'
    echo "== task $T finished $(date)"
    if [ "$STAGE" != smoke ]; then
        # the wd choice once every fit of the base stage (grid or ext; STAGE=round carries it as BASE, default grid) is done
        # and every chain has stopped (the stop rule, or round NCAP)
        B=$([ "$STAGE" = round ] && echo ${BASE:-grid} || echo $STAGE)
        left=$(STAGE=$B jobs | while read rc w s k; do
                   [ -n "$rc" ] || continue
                   if [ "$k" = 0 ]; then [ -f $OUT/$(target $rc $w $s 0)/pred.jld2 ] || echo x; else chain_done $rc $w $s || echo x; fi
               done | grep -c x)
        if [ "$left" = 0 ]; then
            echo "== every fit of STAGE=$B done, every chain stopped: stage1_select.jl wd $(date)"
            STAGE1_DIR=$SUB $J exp_square_HIT/tools/stage1_select.jl wd > $OUT/select_wd_$B.log 2>&1 || echo "stage1_select.jl wd FAILED"
            grep -vE "^\s*(Precompiling|✓)" $OUT/select_wd_$B.log
        else
            echo "== $left jobs of STAGE=$B not done yet (a chain counts until it stops)"
        fi
        exit 0
    fi
fi

# rescoring: one call per recipe at its chosen wd (smoke: wd 0.3), in parallel
if [ "$STAGE" = rescore ]; then
    [ -s $OUT/chosen_wd.txt ] || { echo "run_stage1.sh: no $OUT/chosen_wd.txt" >&2; exit 1; }
    [ -s $OUT/extend.txt ] && { echo "run_stage1.sh: extend.txt is not empty: run STAGE=ext first" >&2; exit 1; }
fi
LIST=$RESCORED
[ "$STAGE" = smoke ] && LIST="nt7_crps nt1_esdn nt7_rmse g3_diag g1_nol cnn_crps cnn_rmse_nt cnn_crps_nt"
rescore1() {   # recipe
    local rc=$1 w dep runs d s
    if [ "$STAGE" = smoke ]; then w=0.3; else w=$(awk -v r=$rc '$1 == r {print $2}' $OUT/chosen_wd.txt); fi
    [ -n "$w" ] || { echo "no chosen wd for $rc"; return 1; }
    runs=""
    for s in 1 2 3; do
        d=$SUB/$rc/wd${w}_s$s
        if ischain $rc; then
            chain_done $rc $w $s || { echo "RESCORE FAILED $rc: the chain of wd $w seed $s has not stopped"; return 1; }
            d=${d}_r$(chain_last $rc $w $s)
        fi
        runs="$runs${runs:+,}$d"
    done
    dep=$(case $rc in nt?_crps|cnn_crps_nt|rec*_crps) echo head ;; nt?_es|nt?_esdn|rec*_es) echo headcorr ;; g*) echo gen ;; *) echo sfit ;; esac)
    # a chain's rounds were run with a noise source, which the tool's setup checks (RESCORE itself reads each fit's own
    # injected Σ): the call carries the chain's round-1 source
    local extra=""
    case $rc in
        nt1_rmse) extra="RIKFLOW_CNN_INNOISE_SIGMA=lrs:LinReg1_nt" ;;
        nt7_rmse) extra="RIKFLOW_CNN_INNOISE_SIGMA=lrs:LinReg7" ;;
        cnn_rmse_nt) extra="RIKFLOW_CNN_INNOISE_SIGMA=step3/stage1/cnn_rmse/wd${A1WD}_s1" ;;
    esac
    if [ $dep = gen ]; then
        env $ARCH $(recipe_env $rc) RIKFLOW_CNN_GEN_RESCORE=$runs RIKFLOW_CNN_GEN_RESCORE_OUT=$SUB/rescore/$rc \
            $J exp_square_HIT/tools/cnn_mean_fit.jl > $OUT/logs/rescore_$rc.log 2>&1
    else
        env $ARCH $(recipe_env $rc) $extra RIKFLOW_CNN_RESCORE=$runs RIKFLOW_CNN_RESCORE_DEPLOY=$dep RIKFLOW_CNN_RESCORE_OUT=$SUB/rescore/$rc \
            $J exp_square_HIT/tools/cnn_mean_fit.jl > $OUT/logs/rescore_$rc.log 2>&1
    fi && echo "rescored $rc (wd $w, $dep)" || echo "RESCORE FAILED $rc"
}
export -f rescore1
# STAGE1_RESCORE_ONLY="<recipe> ..." (2026-12-17, review round): only these recipes, at their chosen wd, and no rules
# (decisions.txt untouched): the validation scores of networks the rules do not read
[ "$STAGE" = rescore ] && [ -n "${STAGE1_RESCORE_ONLY:-}" ] && LIST=$STAGE1_RESCORE_ONLY
mkdir -p $OUT/rescore
echo $LIST | tr ' ' '\n' | xargs -r -P $NPER -L 1 bash -c 'rescore1 $0'
for rc in $LIST; do cat $OUT/logs/rescore_$rc.log 2> /dev/null; done | grep -h "^rescore\|^genrescore\|gate 1\|V10[67]\|ERROR" | head -200
if [ "$STAGE" = rescore ] && [ -z "${STAGE1_RESCORE_ONLY:-}" ]; then
    STAGE1_DIR=$SUB $J exp_square_HIT/tools/stage1_select.jl rules > $OUT/select_rules.log 2>&1 || echo "stage1_select.jl rules FAILED"
    grep -vE "^\s*(Precompiling|✓)" $OUT/select_rules.log
fi
echo "== STAGE=$STAGE finished $(date)"
