#!/bin/bash
#SBATCH -J arch-timing
# The architecture search (card analysis/cards/arch_search.md): the cost per update of a fit on a CPU core and on the
# A100, which decides how the search splits its fits between the two. The smoke (run_arch_smoke.sh) timed 2000 updates
# whole, mostly first-call compilation and fixed work; here every fit runs twice, 500 and 5000 updates without early
# stopping or decay, and the difference of `fit_cnn`'s wall over 4500 is the cost per update (validation every 100
# updates included, as in the search). One round, every fit at once, as the search would load the share (Rik:
# "must that take so long?"): {RMSE CNN, CRPS nonlinear term on LinReg7} x {smallest, largest architecture} x {500, 5000
# updates}, 8 fits on CPU cores and the same 8 on the GPU, side by side (17 of the 18 cores busy); and Φ on the GPU
# against the CPU (the smoke's check failed on a missing `using`). About 6-8 min.
#SBATCH -t 00:20:00
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --export=ALL
#
# Usage, from lib/RikFlow (after run_arch_smoke.sh, which writes the held-out skips):
#     sbatch exp_square_HIT/batch_scripts/run_arch_timing.sh
# Fits under exp_square_HIT/output/TO_LSTM/step3/arch_timing/<tag> (a .log beside each).

set -u
export JULIA_DEPOT_PATH=$HOME/julia/julia_h100:
export JULIA_CPU_TARGET="generic;znver2,clone_all;znver4,clone_all;icelake-server,clone_all"
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1

if [ ! -f exp_square_HIT/3_track_ref.jl ]; then
    echo "run_arch_timing.sh: run from lib/RikFlow" >&2
    exit 1
fi
for s in LinReg7_s1; do
    [ -d exp_square_HIT/output/TO_LRS/$s ] || { echo "run_arch_timing.sh: $s missing (run run_arch_smoke.sh first)" >&2; exit 1; }
done
echo "== node: $(nproc) cores; $(nvidia-smi -L | head -1) $(date)"
D=step3/arch_timing
LOG=exp_square_HIT/output/TO_LSTM/$D
mkdir -p $LOG

echo "== Φ on the GPU, beside the fits $(date)"
julia --startup-file=no --project=training -e '
    using Lux, Optimisers, Zygote, RikFlow, SpecialFunctions
    z = Float32.(range(-9, 9; length = 20001))
    a = 0.5f0 .* erfc.(-z ./ sqrt(2f0))
    g = Array(0.5f0 .* erfc.(-RikFlow.m4_device("cuda")(z) ./ sqrt(2f0)))
    println("Φ on [-9, 9], Float32: max |GPU - CPU| ", maximum(abs, g .- a))' || echo "Φ check FAILED" &

NS="RIKFLOW_CNN_NOSTOP=1 RIKFLOW_CNN_NODECAY=1"
RM="RIKFLOW_CNN_LOSS=rmse RIKFLOW_CNN_WDS=0.3"
NT7="RIKFLOW_CNN_LOSS=crps RIKFLOW_MLP_TARGET_SCALE=dq RIKFLOW_CNN_STAGE1=heldout_skip RIKFLOW_CNN_INNOISE=head RIKFLOW_CNN_HEAD=inj RIKFLOW_CNN_WDS=1 RIKFLOW_MLP_SKIP=LinReg7 RIKFLOW_CNN_INNOISE_SIGMA=lrs:LinReg7"
SMALL="RIKFLOW_MLP_H=5 RIKFLOW_CNN_K=2 RIKFLOW_CNN_CHS=16 RIKFLOW_CNN_D=64"
LARGE="RIKFLOW_MLP_H=15 RIKFLOW_CNN_K=3 RIKFLOW_CNN_CHS=32 RIKFLOW_CNN_D=128"
fit() {   # $1 = tag, rest = env
    local tag=$1; shift
    env "$@" RIKFLOW_CNN_OUT=$D/$tag julia --startup-file=no --project=training exp_square_HIT/tools/cnn_mean_fit.jl \
        > $LOG/$tag.log 2>&1 && echo "done $tag $(date +%H:%M:%S)" || echo "FAILED $tag"
}
envof() {   # model_arch -> env
    case $1 in rmse_*) echo -n "$RM " ;; *) echo -n "$NT7 " ;; esac
    case $1 in *_small) echo "$SMALL" ;; *) echo "$LARGE" ;; esac
}

echo "== one round: 8 fits on CPU cores, 8 on the GPU $(date)"
for c in rmse_small rmse_large nt7_small nt7_large; do
    for u in 500 5000; do
        fit cpu_${c}_u$u $(envof $c) $NS RIKFLOW_CNN_MAXUPD=$u RIKFLOW_CNN_SEEDS=1 &
        fit gpu_${c}_u$u $(envof $c) $NS RIKFLOW_CNN_MAXUPD=$u RIKFLOW_CNN_SEEDS=1 RIKFLOW_CNN_DEVICE=gpu &
    done
done
wait

echo "== cost per update: (wall at 5000 - wall at 500) / 4500 $(date)"
julia --startup-file=no --project=training -e '
    using JLD2, Lux, Printf, Statistics
    D = "exp_square_HIT/output/TO_LSTM/step3/arch_timing"
    w(t) = (f = joinpath(D, t, "fits.jld2"); isfile(f) ? only(values(load(f, "res"))).wall : NaN)
    for dev in ("cpu", "gpu"), c in ("rmse_small", "rmse_large", "nt7_small", "nt7_large")
        a, b = w("$(dev)_$(c)_u500"), w("$(dev)_$(c)_u5000")
        @printf("%-4s %-11s %6.1f s at 500, %6.1f s at 5000 -> %6.2f ms per update, %5.1f s fixed\n",
                dev, c, a, b, 1000(b - a) / 4500, a - 500(b - a) / 4500)
    end'
echo "arch timing done $(date)"
