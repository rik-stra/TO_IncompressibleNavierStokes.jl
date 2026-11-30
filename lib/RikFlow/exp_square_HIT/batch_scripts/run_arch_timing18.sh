#!/bin/bash
#SBATCH -J arch-timing-gpu
# The architecture search (card analysis/cards/arch_search.md): does one A100 hold 18 fits at once, one per core of its
# share (Rik, 2026-11-27: "run one timing smoke on one gpu with 18 fits")? run_arch_timing.sh measured 5-7 ms per update
# with 8 sharing it. Two rounds of the same 18 GPU fits, 500 and then 5000 updates without early stopping or decay, so
# that each round shares the GPU 18 ways throughout; the cost per update is the difference of the mean walls over 4500,
# per configuration. The 18: CRPS nonlinear term on LinReg7, largest architecture x 6 and smallest x 4; RMSE CNN,
# largest x 4 and smallest x 4 (seeds 1-6 / 1-4). About 6 min. NPER=<k> (Rik: "try 12 still?") runs instead k of each
# of the four configurations (4k fits; NPER=3: 12), tags g<4k>_...
#SBATCH -t 00:20:00
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --export=ALL
#
# Usage, from lib/RikFlow:
#     sbatch exp_square_HIT/batch_scripts/run_arch_timing18.sh
# Fits under exp_square_HIT/output/TO_LSTM/step3/arch_timing/g18_<tag> (a .log beside each).

set -u
export JULIA_DEPOT_PATH=$HOME/julia/julia_h100:
export JULIA_CPU_TARGET="generic;znver2,clone_all;znver4,clone_all;icelake-server,clone_all"
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1
# 18 processes on one 40 GB card: each frees its pool beyond 1.5 GiB (its data are ~50 MB)
export JULIA_CUDA_SOFT_MEMORY_LIMIT=1.5GiB

if [ ! -f exp_square_HIT/3_track_ref.jl ]; then
    echo "run_arch_timing18.sh: run from lib/RikFlow" >&2
    exit 1
fi
[ -d exp_square_HIT/output/TO_LRS/LinReg7_s1 ] || { echo "run_arch_timing18.sh: LinReg7_s1 missing" >&2; exit 1; }
echo "== node: $(nproc) cores; $(nvidia-smi -L | head -1) $(date)"
D=step3/arch_timing
LOG=exp_square_HIT/output/TO_LSTM/$D
mkdir -p $LOG

NS="RIKFLOW_CNN_NOSTOP=1 RIKFLOW_CNN_NODECAY=1 RIKFLOW_CNN_DEVICE=gpu"
RM="RIKFLOW_CNN_LOSS=rmse RIKFLOW_CNN_WDS=0.3"
NT7="RIKFLOW_CNN_LOSS=crps RIKFLOW_MLP_TARGET_SCALE=dq RIKFLOW_CNN_STAGE1=heldout_skip RIKFLOW_CNN_INNOISE=head RIKFLOW_CNN_HEAD=inj RIKFLOW_CNN_WDS=1 RIKFLOW_MLP_SKIP=LinReg7 RIKFLOW_CNN_INNOISE_SIGMA=lrs:LinReg7"
SMALL="RIKFLOW_MLP_H=5 RIKFLOW_CNN_K=2 RIKFLOW_CNN_CHS=16 RIKFLOW_CNN_D=64"
LARGE="RIKFLOW_MLP_H=15 RIKFLOW_CNN_K=3 RIKFLOW_CNN_CHS=32 RIKFLOW_CNN_D=128"
fit() {   # $1 = tag, rest = env
    local tag=$1; shift
    env "$@" RIKFLOW_CNN_OUT=$D/$tag julia --startup-file=no --project=training exp_square_HIT/tools/cnn_mean_fit.jl \
        > $LOG/$tag.log 2>&1 && echo "done $tag $(date +%H:%M:%S)" || echo "FAILED $tag"
}
NPER=${NPER:-}
if [ -n "$NPER" ]; then G=g$((4 * NPER)); NL=$NPER; NO=$NPER; else G=g18; NL=6; NO=4; fi
export G NL NO
for u in 500 5000; do
    echo "== round: $((NL + 3 * NO)) fits on the GPU, $u updates $(date)"
    for s in $(seq 1 $NL); do fit ${G}_nt7_large_u${u}_s$s $NT7 $LARGE $NS RIKFLOW_CNN_MAXUPD=$u RIKFLOW_CNN_SEEDS=$s & done
    for s in $(seq 1 $NO); do
        fit ${G}_nt7_small_u${u}_s$s $NT7 $SMALL $NS RIKFLOW_CNN_MAXUPD=$u RIKFLOW_CNN_SEEDS=$s &
        fit ${G}_rmse_large_u${u}_s$s $RM $LARGE $NS RIKFLOW_CNN_MAXUPD=$u RIKFLOW_CNN_SEEDS=$s &
        fit ${G}_rmse_small_u${u}_s$s $RM $SMALL $NS RIKFLOW_CNN_MAXUPD=$u RIKFLOW_CNN_SEEDS=$s &
    done
    (sleep 100; echo "GPU at 100 s: $(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader)") &
    wait
done

echo "== cost per update with $((NL + 3 * NO)) sharing the GPU: (mean wall at 5000 - at 500) / 4500 $(date)"
julia --startup-file=no --project=training -e '
    using JLD2, Lux, Printf, Statistics
    D = "exp_square_HIT/output/TO_LSTM/step3/arch_timing"
    w(t) = (f = joinpath(D, t, "fits.jld2"); isfile(f) ? only(values(load(f, "res"))).wall : NaN)
    G, NL, NO = ENV["G"], parse(Int, ENV["NL"]), parse(Int, ENV["NO"])
    for (c, n) in (("nt7_large", NL), ("nt7_small", NO), ("rmse_large", NO), ("rmse_small", NO))
        a = [w("$(G)_$(c)_u500_s$s") for s in 1:n]
        b = [w("$(G)_$(c)_u5000_s$s") for s in 1:n]
        @printf("gpu %-4s %-11s %6.1f s at 500, %6.1f s at 5000 (means of %d) -> %6.2f ms per update, %5.1f s fixed\n",
                G, c, mean(a), mean(b), n, 1000(mean(b) - mean(a)) / 4500, mean(a) - 500(mean(b) - mean(a)) / 4500)
    end'
echo "arch timing18 done $(date)"
