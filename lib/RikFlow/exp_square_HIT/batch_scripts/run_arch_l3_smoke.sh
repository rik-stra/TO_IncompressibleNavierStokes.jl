#!/bin/bash
#SBATCH -J arch-l3-smoke
# The architecture search's choice (card analysis/cards/arch_search.md, 2026-11-27): one network for all, h 5, kernel 2,
# 16 channels and THREE hidden dense layers of width 64 (RIKFLOW_CNN_NDENSE = 3). Before any retrain, every path that
# deploys it is fitted briefly (500 updates, refitted), exported (RF.cnn_weights with spec.n_layers = 3) and
# translation-checked, as run_arch_smoke.sh did for h > 5:
#   rmse  the RMSE CNN mean model                                  -> export mvg
#   nt7   the CRPS nonlinear term on LinReg7, own noise             -> export mvgnt skip=LinReg7
#   nt1   the same on LinReg1_nt                                    -> export mvgnt skip=LinReg1_nt
#   gen   the energy-score generator on LinReg7, own total noise    -> export gen skip=LinReg7
# All on CPU cores (the generator's loss is CPU-only; the others are small at this size). About 10 min.
#SBATCH -t 00:30:00
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --export=ALL
#
# Usage, from lib/RikFlow:
#     sbatch exp_square_HIT/batch_scripts/run_arch_l3_smoke.sh
# Fits under exp_square_HIT/output/TO_LSTM/step3/arch_smoke/l3_<tag>, closures step3/closures/arch_smoke_l3_<tag>.

set -u
export JULIA_DEPOT_PATH=$HOME/julia/julia_h100:
export JULIA_CPU_TARGET="generic;znver2,clone_all;znver4,clone_all;icelake-server,clone_all"
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1
if [ ! -f exp_square_HIT/3_track_ref.jl ]; then
    echo "run_arch_l3_smoke.sh: run from lib/RikFlow" >&2
    exit 1
fi
D=step3/arch_smoke
LOG=exp_square_HIT/output/TO_LSTM/$D
mkdir -p $LOG
echo "== node: $(nproc) cores $(date)"
A="RIKFLOW_MLP_H=5 RIKFLOW_CNN_K=2 RIKFLOW_CNN_CHS=16 RIKFLOW_CNN_D=64 RIKFLOW_CNN_NDENSE=3 RIKFLOW_CNN_MAXUPD=500 RIKFLOW_CNN_REFIT=1 RIKFLOW_CNN_SEEDS=1"
NT="RIKFLOW_CNN_LOSS=crps RIKFLOW_MLP_TARGET_SCALE=dq RIKFLOW_CNN_STAGE1=heldout_skip RIKFLOW_CNN_INNOISE=head RIKFLOW_CNN_HEAD=inj RIKFLOW_CNN_WDS=0.3"
fit() {   # $1 = tag, rest = env
    local tag=$1; shift
    env "$@" RIKFLOW_CNN_OUT=$D/l3_$tag julia --startup-file=no --project=training exp_square_HIT/tools/cnn_mean_fit.jl \
        > $LOG/l3_$tag.log 2>&1 && echo "fit done $tag $(date +%H:%M)" || echo "FIT FAILED $tag"
}
fit rmse RIKFLOW_CNN_LOSS=rmse RIKFLOW_CNN_WDS=0.3 $A &
fit nt7 $NT RIKFLOW_MLP_SKIP=LinReg7 RIKFLOW_CNN_INNOISE_SIGMA=lrs:LinReg7 $A &
fit nt1 $NT RIKFLOW_MLP_SKIP=LinReg1_nt RIKFLOW_CNN_INNOISE_SIGMA=lrs:LinReg1_nt $A &
fit gen RIKFLOW_CNN_LOSS=crps_gen RIKFLOW_MLP_SKIP=LinReg7 RIKFLOW_MLP_SKIP_CENTER=mvg RIKFLOW_MLP_TARGET_SCALE=dq \
    RIKFLOW_CNN_GEN_STAGE1=heldout_skip RIKFLOW_CNN_GEN_HIST=owntot RIKFLOW_CNN_GEN_SCORE=energy RIKFLOW_CNN_WDS=1 $A &
wait
ex() {    # $1 = tag, $2 = noise, rest = options
    local tag=$1 noise=$2; shift 2
    julia --startup-file=no --project=training exp_square_HIT/tools/cnn_closure_export.jl $D/l3_$tag $noise arch_smoke_l3_$tag "$@" \
        > $LOG/export_l3_$tag.log 2>&1 && echo "export done $tag" || { echo "EXPORT FAILED $tag"; grep -m3 -A3 ERROR $LOG/export_l3_$tag.log; }
    grep -E "translation check|max rel" $LOG/export_l3_$tag.log
}
ex rmse mvg &
ex nt7 mvgnt skip=LinReg7 &
ex nt1 mvgnt skip=LinReg1_nt &
ex gen gen skip=LinReg7 &
wait
echo "arch l3 smoke done $(date)"
