#!/bin/bash
#SBATCH -J arch-search
# The architecture search (run list item 5; card analysis/cards/arch_search.md). Rik, 2026-11-27: "do B" (wd {0.3, 1, 3},
# one wd further out where an architecture's best sits at the edge), "go with design 1 and split it over multiple
# jobscripts such that each takes around 20 min".
#   Models: rmse (RMSE CNN mean model, clean history) and nt7 (CRPS nonlinear term on LinReg7, own independent noise,
#     held-out stage 1, dQ scaling). LinReg1_nt's residual leaves little to learn, so the nonlinear term is searched on
#     LinReg7 only and its choice serves both bases (Rik: "drop LinReg1_nt and add the check"); STAGE=check then fits
#     the nonlinear term on LinReg1_nt (nt1) with that choice and with the current network, wd {0.3, 1, 3}, if the
#     choice is not the current network.
#   Design 1, one axis at a time from the current network plus one corner (7): h5_k2_c16_d64 (current), h10, h15,
#     kernel 3, 32 channels, width 128, h15_k3_c32_d128.
#   Device by size (timing jobs 29721257, 29722375, 29723607): above ~15k weights a fit is faster on the A100 (5-7 ms
#     per update with 8 sharing it) than on a core (4 ms at 9k weights, 15 ms at 68k); 8 per GPU (12 or 18 are slower).
# One array task = one A100 share (18 cores): 16 GPU fits (2 waves of 8) and 20 CPU fits (2 waves of 10), ~20 min.
# Fits already done (pred.jld2) are skipped, so a task that runs out of time is resubmitted as it is. The task that
# finds a stage complete runs its choice (tools/arch_select.jl): grid -> arch/arch_extend.txt, ext -> arch/arch_chosen.txt,
# check -> the comparison on LinReg1_nt (arch/select_check.log).
#SBATCH -t 00:45:00
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --export=ALL
#
# Usage, from lib/RikFlow (output/TO_LSTM/step3/arch a symlink to scratch):
#     STAGE=grid PLAN=1 bash exp_square_HIT/batch_scripts/run_arch_search.sh     # prints the tasks (bash only)
#     STAGE=grid sbatch --array=1-<n> exp_square_HIT/batch_scripts/run_arch_search.sh
#     STAGE=ext  PLAN=1 bash ...; STAGE=ext sbatch --array=1-<n> ...            # after the grid's choice
#     STAGE=check PLAN=1 bash ...; STAGE=check sbatch --array=1 ...             # after the choice, if nt7 changed
# The dense stages (Rik, 2026-11-27: "I do want to keep 1 architecture for all networks ... can we also test the
# generator with this architecture and even with an extra dense layer", then "yes, run it like that"): the generator
# G4_es_full (gen: LinReg7, own total noise, energy score; CPU only) at the current network, width 128, and both with a
# third hidden dense layer (tag suffix _l3, RIKFLOW_CNN_NDENSE = 3); the RMSE CNN and the nonlinear term on LinReg7 at
# the two _l3 networks (their others are in the grid). One wave per task (5 GPU + 14 CPU fits; generator fits run
# 3-4x longer than the others, so give these tasks -t 01:30:00):
#     STAGE=dense sbatch -t 01:30:00 --array=1-<n> ...; then STAGE=dense_ext (arch_extend2.txt); the last task runs
#     arch_select.jl common (one architecture for all three models).
# Fits under exp_square_HIT/output/TO_LSTM/step3/arch/<model>/<arch>_wd<w>_s<s>, logs under arch/logs/.
# THE REDO (Rik, 2026-11-28: "redo the search with LinReg7 and LinReg1_nt"), after the networks on a frozen model moved to
# their frozen LinReg's own residual scale (TARGET_SCALE = own; card analysis/cards/stage1_retrain.md): the same design and
# rules in a separate tree, ARCH_TREE=arch_own TSCALE=own GRID_MODELS="nt7 nt1" DENSE_GEN="gen gen1" DENSE_L3="nt7 nt1",
# with the nonlinear term on both LinReg7 (nt7) and LinReg1_nt (nt1) and the generator on both (gen: G4_es_full on
# LinReg7; gen1: G3_full on LinReg1_nt). The RMSE CNN has no frozen model, so its target and its fits are unchanged: every
# task links them from step3/arch into the tree (and its logs). The selection runs with the matching ARCH_* models.

set -u
STAGE=${STAGE:?set STAGE=grid, ext, check, dense or dense_ext}
PLAN=${PLAN:-0}
case $STAGE in      # fits per GPU at a time; GPU and CPU fits per task; CPU fits at a time
    dense|dense_ext) GPER=5; NGF=5; NCF=14; PC=14 ;;    # one wave (19 processes on 18 cores)
    *) GPER=8; NGF=16; NCF=20; PC=10 ;;                 # two waves
esac
if [ ! -f exp_square_HIT/3_track_ref.jl ]; then
    echo "run_arch_search.sh: run from lib/RikFlow" >&2
    exit 1
fi
TREE=${ARCH_TREE:-arch}
OUT=exp_square_HIT/output/TO_LSTM/step3/$TREE
TSCALE=${TSCALE:-dq}                    # the networks on a frozen model: dq (the first search) | own (the redo)
GRIDM=${GRID_MODELS:-rmse nt7}          # the grid's models
DGEN=${DENSE_GEN:-gen}                  # the dense stage: generators at all four networks
DL3=${DENSE_L3:-rmse nt7}               #                  and these at the two third-layer networks

# architecture:device (weights)
ARCHS="h5_k2_c16_d64:cpu h10_k2_c16_d64:cpu h15_k2_c16_d64:gpu h5_k3_c16_d64:cpu h5_k2_c32_d64:cpu h5_k2_c16_d128:gpu h15_k3_c32_d128:gpu"
#      9 190              14 310             19 430             7 686             14 406            25 446              68 102
ARCHS3="h5_k2_c16_d64_l3:cpu h5_k2_c16_d128_l3:gpu"    # a third hidden dense layer
#       13 350                41 958
devof() { for x in $ARCHS $ARCHS3; do [ "${x%%:*}" = "$1" ] && { echo "${x##*:}"; return; }; done; echo "unknown arch $1" >&2; exit 1; }
devfit() { case $1 in gen|gen1) echo cpu ;; *) devof $2 ;; esac; }   # model arch -> device (the generator's loss is CPU-only)

# the stage's fits, "<model> <arch> <wd> <seed> <device>", in a fixed order
fits() {
    if [ "$STAGE" = grid ]; then
        for m in $GRIDM; do for x in $ARCHS; do for w in 0.3 1 3; do for s in 1 2 3; do
            echo "$m ${x%%:*} $w $s ${x##*:}"
        done; done; done; done
    elif [ "$STAGE" = ext ] || [ "$STAGE" = dense_ext ]; then
        local f=$OUT/arch_extend.txt; [ "$STAGE" = dense_ext ] && f=$OUT/arch_extend2.txt
        [ -s $f ] || { echo "run_arch_search.sh: no $f (the stage's choice)" >&2; exit 1; }
        while read m a w; do for s in 1 2 3; do echo "$m $a $w $s $(devfit $m $a)"; done; done < $f
    elif [ "$STAGE" = dense ]; then
        for m in $DGEN; do for a in h5_k2_c16_d64 h5_k2_c16_d128 h5_k2_c16_d64_l3 h5_k2_c16_d128_l3; do for w in 0.3 1 3; do for s in 1 2 3; do
            echo "$m $a $w $s cpu"
        done; done; done; done
        for m in $DL3; do for x in $ARCHS3; do for w in 0.3 1 3; do for s in 1 2 3; do
            echo "$m ${x%%:*} $w $s ${x##*:}"
        done; done; done; done
    else
        [ -s $OUT/arch_chosen.txt ] || { echo "run_arch_search.sh: no $OUT/arch_chosen.txt (the choice)" >&2; exit 1; }
        local a; a=$(awk '$1 == "nt7" {print $2}' $OUT/arch_chosen.txt)
        [ "$a" = h5_k2_c16_d64 ] && { echo "run_arch_search.sh: nt7 keeps the current network; no check needed" >&2; exit 1; }
        for x in h5_k2_c16_d64 $a; do for w in 0.3 1 3; do for s in 1 2 3; do echo "nt1 $x $w $s $(devof $x)"; done; done; done
    fi
}
ALL=$(fits) || exit 1
G=$(echo "$ALL" | awk '$5 == "gpu"'); C=$(echo "$ALL" | awk '$5 == "cpu"')
ng=$(echo -n "$G" | grep -c .); nc=$(echo -n "$C" | grep -c .)
NT=$(( ( (ng + NGF - 1) / NGF > (nc + NCF - 1) / NCF ) ? (ng + NGF - 1) / NGF : (nc + NCF - 1) / NCF ))
if [ "$PLAN" = 1 ]; then
    echo "STAGE=$STAGE: $ng GPU fits, $nc CPU fits -> $NT tasks (--array=1-$NT)"
    for t in $(seq 1 $NT); do
        echo "task $t: GPU $(echo "$G" | sed -n "$(( (t - 1) * NGF + 1 )),$(( t * NGF ))p" | awk '{print $1"/"$2"/wd"$3"/s"$4}' | tr '\n' ' ')"
        echo "        CPU $(echo "$C" | sed -n "$(( (t - 1) * NCF + 1 )),$(( t * NCF ))p" | awk '{print $1"/"$2"/wd"$3"/s"$4}' | tr '\n' ' ')"
    done
    exit 0
fi
T=${SLURM_ARRAY_TASK_ID:?submit as an array job (--array=1-$NT)}
mkdir -p $OUT/logs

export JULIA_DEPOT_PATH=$HOME/julia/julia_h100:
export JULIA_CPU_TARGET="generic;znver2,clone_all;znver4,clone_all;icelake-server,clone_all"
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1
export JULIA_CUDA_SOFT_MEMORY_LIMIT=4GiB  # 8 processes on one 40 GB card
for s in LinReg1_nt_s1 LinReg7_s1; do
    [ -d exp_square_HIT/output/TO_LRS/$s ] || { echo "run_arch_search.sh: $s missing (run_arch_smoke.sh writes it)" >&2; exit 1; }
done

model_env() {
    local nt="RIKFLOW_CNN_LOSS=crps RIKFLOW_MLP_TARGET_SCALE=$TSCALE RIKFLOW_CNN_STAGE1=heldout_skip RIKFLOW_CNN_INNOISE=head RIKFLOW_CNN_HEAD=inj"
    local gen="RIKFLOW_CNN_LOSS=crps_gen RIKFLOW_MLP_SKIP_CENTER=mvg RIKFLOW_MLP_TARGET_SCALE=$TSCALE RIKFLOW_CNN_GEN_STAGE1=heldout_skip RIKFLOW_CNN_GEN_HIST=owntot RIKFLOW_CNN_GEN_SCORE=energy"
    case $1 in
        rmse) echo "RIKFLOW_CNN_LOSS=rmse" ;;
        nt1)  echo "$nt RIKFLOW_MLP_SKIP=LinReg1_nt RIKFLOW_CNN_INNOISE_SIGMA=lrs:LinReg1_nt" ;;
        nt7)  echo "$nt RIKFLOW_MLP_SKIP=LinReg7 RIKFLOW_CNN_INNOISE_SIGMA=lrs:LinReg7" ;;
        gen)  echo "$gen RIKFLOW_MLP_SKIP=LinReg7" ;;      # G4_es_full
        gen1) echo "$gen RIKFLOW_MLP_SKIP=LinReg1_nt" ;;   # G3_full
    esac
}
arch_env() {   # h5_k2_c16_d64[_l3] -> env
    local a=$1 h k c d l=2
    case $a in *_l3) l=3; a=${a%_l3} ;; esac
    h=${a#h}; h=${h%%_*}; k=${a#*_k}; k=${k%%_*}; c=${a#*_c}; c=${c%%_*}; d=${a#*_d}
    echo "RIKFLOW_MLP_H=$h RIKFLOW_CNN_K=$k RIKFLOW_CNN_CHS=$c RIKFLOW_CNN_D=$d RIKFLOW_CNN_NDENSE=$l"
}
export -f model_env arch_env
export OUT TSCALE TREE
run_pool() {   # $1 = parallel fits; stdin: fit lines
    xargs -r -P $1 -L 1 bash -c 'm=$0 a=$1 w=$2 s=$3 dev=$4; tag=$m/${a}_wd${w}_s$s
        [ -f $OUT/$tag/pred.jld2 ] && { echo "SKIP $tag (done)"; exit 0; }
        t0=$(date +%s)
        env $(model_env $m) $(arch_env $a) RIKFLOW_CNN_WDS=$w RIKFLOW_CNN_SEEDS=$s RIKFLOW_CNN_DEVICE=$dev \
            RIKFLOW_CNN_MAXUPD=200000 RIKFLOW_CNN_REFIT=1 RIKFLOW_CNN_OUT=step3/$TREE/$tag \
            julia --startup-file=no --project=training exp_square_HIT/tools/cnn_mean_fit.jl > $OUT/logs/${m}_${a}_wd${w}_s$s.log 2>&1 \
            && echo "done $tag ($dev) $(( ($(date +%s) - t0) / 60 )) min $(date +%H:%M)" || echo "FAILED $tag ($dev)"'
}
echo "== STAGE=$STAGE task $T of $NT: $(nproc) cores, $(nvidia-smi -L | head -1) $(date)"
if [ "$TREE" != arch ]; then           # the RMSE CNN (no frozen model): its fits and logs from the first search
    AR=$(readlink -f exp_square_HIT/output/TO_LSTM/step3/arch)
    mkdir -p $OUT/rmse
    for d in $AR/rmse/*_wd*_s*; do [ -e $OUT/rmse/${d##*/} ] || ln -s $d $OUT/rmse/${d##*/} 2>/dev/null; done
    cp -n $AR/logs/rmse_*.log $OUT/logs/ 2>/dev/null
    echo "rmse: $(ls -d $OUT/rmse/*_wd*_s* | wc -l) fits linked from step3/arch"
fi
echo "$G" | sed -n "$(( (T - 1) * NGF + 1 )),$(( T * NGF ))p" | grep . | run_pool $GPER &
echo "$C" | sed -n "$(( (T - 1) * NCF + 1 )),$(( T * NCF ))p" | grep . | run_pool $PC &
wait
echo "== task $T finished $(date)"

# the stage's choice, by the task that finds every fit of the stage done
left=$(echo "$ALL" | while read m a w s d; do [ -f $OUT/$m/${a}_wd${w}_s$s/pred.jld2 ] || echo x; done | grep -c x)
if [ "$left" = 0 ]; then
    case $STAGE in grid) sel=grid ;; ext) sel=choose ;; check) sel=check ;; dense) sel=grid2 ;; dense_ext) sel=common ;; esac
    echo "== every fit of STAGE=$STAGE done: arch_select.jl $sel $(date)"
    ARCH_TREE=$TREE julia --startup-file=no --project=training exp_square_HIT/tools/arch_select.jl $sel > $OUT/select_$sel.log 2>&1 \
        || echo "arch_select.jl $sel FAILED"
    grep -vE "^\s*(Precompiling|✓)" $OUT/select_$sel.log
    nxt=""                                                                 # no wd at an edge: nothing to extend
    [ "$STAGE" = grid ] && [ ! -s $OUT/arch_extend.txt ] && nxt=choose
    [ "$STAGE" = dense ] && [ ! -s $OUT/arch_extend2.txt ] && nxt=common
    if [ -n "$nxt" ]; then
        ARCH_TREE=$TREE julia --startup-file=no --project=training exp_square_HIT/tools/arch_select.jl $nxt > $OUT/select_$nxt.log 2>&1             || echo "arch_select.jl $nxt FAILED"
        grep -vE "^\s*(Precompiling|✓)" $OUT/select_$nxt.log
    fi
else
    echo "== $left fits of STAGE=$STAGE not done yet (other tasks, or rerun)"
fi
