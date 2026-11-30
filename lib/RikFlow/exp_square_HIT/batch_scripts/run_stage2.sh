#!/bin/bash
# Stage 2 of the run plan of 2026-11-27 (card analysis/cards/stage1_retrain.md): the closures of stage 1's decisions.txt
# coupled, in two phases (Rik, 2026-11-30: "drop them, only keep the smoke test. what could save a lot of budget is to
# first run the longruns and only the full hindcasts if the longruns are not too bad"):
#   STAGE2_PHASE=longrun (default)  per closure a long-run smoke (0.5 TU, its own job) and, chained on it (afterok), five
#                                   100 TU long runs; a failed smoke holds that closure only
#   STAGE2_PHASE=hindcast           the full packed hindcast (90 ICs x 10 members, 10 tasks) of the closures named in
#                                   STAGE2_ONLY (required), each only once its five long runs are there
# No training hindcast (dropped by Rik, 2026-11-30: the paper's scores come from the full hindcast and the long runs).
#
#     PLAN=1 bash batch_scripts/run_stage2.sh                                    # what it would submit, nothing submitted
#     bash batch_scripts/run_stage2.sh                                           # the long-run phase of every closure
#     STAGE2_PHASE=hindcast STAGE2_ONLY="G4_full a1" bash batch_scripts/run_stage2.sh
#     STAGE2_ONLY="G1 a1" bash batch_scripts/run_stage2.sh                       # the long-run phase of a subset
#
# A submitter (sbatch calls only, no Julia): run it with bash on the login node, not with sbatch; it changes to
# exp_square_HIT itself. STAGE1_SUB (relative to output/TO_LSTM, default step3/stage1_paired) is the tree holding
# decisions.txt. Closures: output/TO_LSTM/step3/closures/stage1_<name> (run_stage1.sh STAGE=export). Outputs:
#   output/smoke_online/stage1_<name>/                               the smoke (smoke_online_lstm.sh)
#   output/TO_LSTM/step3/closures/stage1_<name>/data_online_tsim100.0_replica<r>.jld2   the long runs (run_online.sh lstm 2 <r>)
#   output/D6_stage1_<name>/                                         the full hindcast (run_d6_packed.sh, lstm)
#   output/TO_LSTM/step3/stage2/                                     the job logs and jobs.txt
# The long runs write into the closure's directory (with velocity snapshots, ~1.3 GiB per closure): the long-run phase
# requires that directory to be a symlink (to scratch, made by hand: home has no room for 14; STAGE2_HOME_OK=1 lifts it).
# Each closure deploys its stage-1 seed s (decisions.txt's fourth field; STAGE=export wrote StochLSTM_seed<s>.jld2, which
# must be the directory's only StochLSTM_seed file): the hindcast as that file (D6_MODEL), the long runs with
# RIKFLOW_DEPLOY_SEED = s, the smoke by its own rule (seed 1, else the only file). The random numbers do not depend on s.
# Wall times, 1 h at most (Rik, 2026-11-27: "can you split the tasks into 1 hour jobs"): smoke 30 min; long runs 30 min
# (~11 min in step 5); packed hindcast tasks 1 h (9 ICs x 10 members, ~30-35 min; a rerun of a task skips the members
# already written).
set -u
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
[ -f 12_online_StochLSTM.jl ] || { echo "run_stage2.sh: cannot find exp_square_HIT" >&2; exit 1; }
# settings come from here, never from the submitting environment (claude_memory.md #78): every job inherits it
unset $(env | grep -oE '^(RIKFLOW_[A-Z0-9_]+|D6_[A-Z0-9_]+)=' | tr -d '=') 2>/dev/null

PHASE=${STAGE2_PHASE:-longrun}
[ "$PHASE" = longrun ] || [ "$PHASE" = hindcast ] || { echo "run_stage2.sh: STAGE2_PHASE must be longrun or hindcast" >&2; exit 1; }
[ "$PHASE" = hindcast ] && [ -z "${STAGE2_ONLY:-}" ] && { echo "run_stage2.sh: the hindcast phase needs STAGE2_ONLY" >&2; exit 1; }
DEC=output/TO_LSTM/${STAGE1_SUB:-step3/stage1_paired}/decisions.txt
CL=output/TO_LSTM/step3/closures
LOG=output/TO_LSTM/step3/stage2
[ -s "$DEC" ] || { echo "run_stage2.sh: no $DEC (run_stage1.sh STAGE=rescore)" >&2; exit 1; }
grep -q "NO-L WORKS" "$DEC" && { echo "run_stage2.sh: $DEC asks for the no-L refits first" >&2; exit 1; }
ALL=$(grep -v "^#" "$DEC" | awk 'NF {print $1}')
NAMES=$(echo $ALL)
if [ -n "${STAGE2_ONLY:-}" ]; then
    for n in $STAGE2_ONLY; do
        echo "$ALL" | grep -qx "$n" || { echo "run_stage2.sh: $n is not a closure of $DEC" >&2; exit 1; }
    done
    NAMES=$(echo $STAGE2_ONLY)
fi
seedof() { awk -v n="$1" '!/^#/ && $1 == n {print $4}' "$DEC"; }
nlong() { ls $CL/$1/data_online_tsim100.0_replica[1-5].jld2 2> /dev/null | wc -l; }
bad=0
for n in $NAMES; do
    c=stage1_$n
    s=$(seedof $n)
    [ -f $CL/$c/StochLSTM_seed$s.jld2 ] || { echo "run_stage2.sh: no $CL/$c/StochLSTM_seed$s.jld2 (STAGE=export)"; bad=1; }
    [ "$(ls $CL/$c 2> /dev/null | grep -cE '^StochLSTM_seed[0-9]+[.]jld2$')" = 1 ] ||
        { echo "run_stage2.sh: $CL/$c must hold exactly one StochLSTM_seed<s>.jld2"; bad=1; }
    if [ "$PHASE" = longrun ]; then
        [ -e output/smoke_online/$c ] && { echo "run_stage2.sh: output/smoke_online/$c exists"; bad=1; }
        [ "$(nlong $c)" = 0 ] || { echo "run_stage2.sh: $CL/$c holds long runs"; bad=1; }
        [ -L $CL/$c ] || [ "${STAGE2_HOME_OK:-0}" = 1 ] ||
            { echo "run_stage2.sh: $CL/$c is not a symlink (to scratch); STAGE2_HOME_OK=1 writes the long runs to home"; bad=1; }
    else
        [ -e output/D6_$c ] && { echo "run_stage2.sh: output/D6_$c exists"; bad=1; }
        [ "$(nlong $c)" = 5 ] || { echo "run_stage2.sh: $CL/$c has $(nlong $c) of 5 long runs (the long-run phase first)"; bad=1; }
    fi
done
[ $bad = 0 ] || exit 1
N=$(echo $NAMES | wc -w)

submit() {   # [VAR=value ...] sbatch --parsable <args> -> the job id; PLAN=1: the command on stderr, id "P"
    if [ "${PLAN:-0}" = 1 ]; then echo "  $*" >&2; echo P; return 0; fi
    local id
    id=$(env "$@" | tail -1 | cut -d';' -f1)
    [[ "$id" =~ ^[0-9]+$ ]] || { echo "run_stage2.sh: submission failed: $*" >&2; return 1; }
    echo "$id"
}

echo "== stage 2, $PHASE phase: $N closures ($NAMES) from $DEC"
if [ "$PHASE" = longrun ]; then
    echo "== jobs: $N smokes, $((5 * N)) long runs (each closure's chained on its own smoke)"
else
    echo "== jobs: $N packed hindcasts, $((10 * N)) tasks"
fi
[ "${PLAN:-0}" = 1 ] || mkdir -p $LOG
for n in $NAMES; do
    c=stage1_$n
    s=$(seedof $n)
    if [ "$PHASE" = longrun ]; then
        S=$(submit sbatch --parsable -t 00:30:00 -o $LOG/smoke_${n}_%j.out batch_scripts/smoke_online_lstm.sh step3/closures/$c) || exit 1
        R=""
        for r in 1 2 3 4 5; do
            id=$(submit RIKFLOW_DEPLOY_SEED=$s RIKFLOW_M4_MODEL_DIR=$PWD/$CL/$c sbatch --parsable -t 00:30:00 \
                     --dependency=afterok:$S -o $LOG/long_${n}_r${r}_%j.out batch_scripts/run_online.sh lstm 2 $r) || exit 1
            R="$R $id"
        done
        echo "   $n (seed $s): smoke $S, long runs$R"
        [ "${PLAN:-0}" = 1 ] || echo "$(date '+%F %T') $n seed $s smoke $S long$R" >> $LOG/jobs.txt
    else
        H=$(submit D6_OUT=$PWD/output/D6_$c D6_CLOSURE=lstm D6_MODEL=$PWD/$CL/$c/StochLSTM_seed$s.jld2 \
                sbatch --parsable -t 01:00:00 -o $LOG/d6_${n}_%A_%a.out batch_scripts/run_d6_packed.sh) || exit 1
        echo "   $n (seed $s): hindcast $H (array 1-10)"
        [ "${PLAN:-0}" = 1 ] || echo "$(date '+%F %T') $n seed $s d6 $H" >> $LOG/jobs.txt
    fi
done
[ "${PLAN:-0}" = 1 ] && echo "== PLAN: nothing submitted" || echo "== submitted; job ids in $LOG/jobs.txt"
