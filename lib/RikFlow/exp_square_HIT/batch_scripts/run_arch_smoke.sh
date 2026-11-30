#!/bin/bash
#SBATCH -J arch-smoke
# The architecture search (run list item 5; card analysis/cards/arch_search.md), smoke on one A100 share (1 GPU, its
# CPU cores): before the search runs on GPU nodes, measure where a fit runs fastest and check every path end to end.
#   0. the environment (SpecialFunctions is now a direct dependency of training/), the held-out skips LinReg1_nt_s1 and
#      LinReg7_s1 (skip_heldout.jl on the stage-1 rows 405-3280 of h = 5), if missing;
#   1. Φ: SpecialFunctions' erfc (the CRPS loss on either device) against RikFlow's norm_cdf, and the GPU's against the CPU's;
#   2. time per update, each fit alone: {RMSE CNN, CRPS nonlinear term on LinReg7} x {smallest, largest architecture} x
#      {CPU, GPU}, 2000 updates without early stopping or decay (the CPU fits side by side, the GPU fits one at a time);
#   3. under load: the largest CRPS fit, 4 and then 8 at a time on the one GPU, and 16 at a time on the CPU cores;
#      the largest RMSE fit 8 at a time on the GPU;
#   4. end to end (500 updates, refitted, exported, translation-checked): the RMSE CNN and the CRPS nonlinear term on
#      LinReg7 at h 10 trained on the GPU; the CRPS nonlinear term on LinReg1_nt at h 15 and the energy-score generator
#      on LinReg7 at h 10 on the CPU (the padded 5-lag skip).
# Then the table of ms per update (fits.jld2: wall / updates). Earlier measurement (run_cnn_skip.sh, 2026-11-03, the
# small CNN): 3.5 ms per update on a CPU core, 4.9-6.5 ms on the A100.
#SBATCH -t 01:30:00
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --export=ALL
#
# Usage, from lib/RikFlow:
#     sbatch exp_square_HIT/batch_scripts/run_arch_smoke.sh
# Fits under exp_square_HIT/output/TO_LSTM/step3/arch_smoke/<tag> (a .log beside each), closures
# step3/closures/arch_smoke_<tag>.

set -u
export JULIA_DEPOT_PATH=$HOME/julia/julia_h100:
export JULIA_CPU_TARGET="generic;znver2,clone_all;znver4,clone_all;icelake-server,clone_all"
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1

if [ ! -f exp_square_HIT/3_track_ref.jl ]; then
    echo "run_arch_smoke.sh: run from lib/RikFlow" >&2
    exit 1
fi
echo "== node: $(nproc) cores; $(nvidia-smi -L | head -1) $(date)"
D=step3/arch_smoke
LOG=exp_square_HIT/output/TO_LSTM/$D
mkdir -p $LOG

echo "== 0. environment and held-out skips $(date)"
julia --project=training -e 'using Pkg; Pkg.resolve(); Pkg.instantiate(); Pkg.precompile()' || { echo "environment FAILED"; exit 1; }
for s in LinReg1_nt LinReg7; do
    [ -d exp_square_HIT/output/TO_LRS/${s}_s1 ] && { echo "${s}_s1 exists"; continue; }
    julia --startup-file=no --project=. exp_square_HIT/tools/skip_heldout.jl $s 405 3280 > $LOG/heldout_$s.log 2>&1 \
        && echo "${s}_s1 written" || { echo "skip_heldout $s FAILED"; exit 1; }
done

echo "== 1. Φ $(date)"
julia --startup-file=no --project=training -e '
    using Lux, RikFlow, SpecialFunctions
    z = Float32.(range(-9, 9; length = 20001))
    a = 0.5f0 .* erfc.(-z ./ sqrt(2f0))
    b = Float32.(RikFlow.norm_cdf.(Float64.(z)))
    t = min.(b, 1 .- b)
    g = Array(0.5f0 .* erfc.(-RikFlow.m4_device("cuda")(z) ./ sqrt(2f0)))
    println("Φ on [-9, 9]: max |erfc - norm_cdf| ", maximum(abs, a .- b), ", max relative in the smaller tail ",
            maximum(abs.(a .- b)[t .> 0] ./ t[t .> 0]), "; max |GPU - CPU| ", maximum(abs, g .- a))' || echo "Φ check FAILED"

T2="RIKFLOW_CNN_MAXUPD=2000 RIKFLOW_CNN_NOSTOP=1 RIKFLOW_CNN_NODECAY=1"
RM="RIKFLOW_CNN_LOSS=rmse RIKFLOW_CNN_WDS=0.3"
NT="RIKFLOW_CNN_LOSS=crps RIKFLOW_MLP_TARGET_SCALE=dq RIKFLOW_CNN_STAGE1=heldout_skip RIKFLOW_CNN_INNOISE=head RIKFLOW_CNN_HEAD=inj RIKFLOW_CNN_WDS=1"
NT7="$NT RIKFLOW_MLP_SKIP=LinReg7 RIKFLOW_CNN_INNOISE_SIGMA=lrs:LinReg7"
NT1="$NT RIKFLOW_MLP_SKIP=LinReg1_nt RIKFLOW_CNN_INNOISE_SIGMA=lrs:LinReg1_nt"
SMALL="RIKFLOW_MLP_H=5 RIKFLOW_CNN_K=2 RIKFLOW_CNN_CHS=16 RIKFLOW_CNN_D=64"
LARGE="RIKFLOW_MLP_H=15 RIKFLOW_CNN_K=3 RIKFLOW_CNN_CHS=32 RIKFLOW_CNN_D=128"
fit() {   # $1 = tag, rest = env
    local tag=$1 t0=$(date +%s); shift
    env "$@" RIKFLOW_CNN_OUT=$D/$tag julia --startup-file=no --project=training exp_square_HIT/tools/cnn_mean_fit.jl \
        > $LOG/$tag.log 2>&1 && echo "done $tag, $(( $(date +%s) - t0 )) s in all" || echo "FAILED $tag"
}

echo "== 2. alone $(date)"
fit cpu_rmse_small $RM $SMALL $T2 RIKFLOW_CNN_SEEDS=1 &
fit cpu_rmse_large $RM $LARGE $T2 RIKFLOW_CNN_SEEDS=1 &
fit cpu_nt7_small $NT7 $SMALL $T2 RIKFLOW_CNN_SEEDS=1 &
fit cpu_nt7_large $NT7 $LARGE $T2 RIKFLOW_CNN_SEEDS=1 &
for c in rmse_small rmse_large nt7_small nt7_large; do
    case $c in rmse_*) M=$RM ;; *) M=$NT7 ;; esac
    case $c in *_small) A=$SMALL ;; *) A=$LARGE ;; esac
    fit gpu_$c $M $A $T2 RIKFLOW_CNN_SEEDS=1 RIKFLOW_CNN_DEVICE=gpu
done
wait

echo "== 3. under load $(date)"
for k in 4 8; do
    for s in $(seq 1 $k); do fit gpu${k}_nt7_large_s$s $NT7 $LARGE $T2 RIKFLOW_CNN_SEEDS=$s RIKFLOW_CNN_DEVICE=gpu & done
    wait
done
for s in $(seq 1 8); do fit gpu8_rmse_large_s$s $RM $LARGE $T2 RIKFLOW_CNN_SEEDS=$s RIKFLOW_CNN_DEVICE=gpu & done
wait
for s in $(seq 1 16); do fit cpu16_nt7_large_s$s $NT7 $LARGE $T2 RIKFLOW_CNN_SEEDS=$s & done
wait

echo "== 4. end to end $(date)"
H10="RIKFLOW_MLP_H=10 RIKFLOW_CNN_K=3 RIKFLOW_CNN_CHS=32 RIKFLOW_CNN_D=128 RIKFLOW_CNN_MAXUPD=500 RIKFLOW_CNN_REFIT=1 RIKFLOW_CNN_SEEDS=1"
fit e2e_gpu_rmse_h10 $RM $H10 RIKFLOW_CNN_DEVICE=gpu &
fit e2e_gpu_nt7_h10 $NT7 $H10 RIKFLOW_CNN_DEVICE=gpu &
fit e2e_cpu_nt1_h15 $NT1 RIKFLOW_MLP_H=15 RIKFLOW_CNN_K=2 RIKFLOW_CNN_CHS=16 RIKFLOW_CNN_D=64 RIKFLOW_CNN_MAXUPD=500 RIKFLOW_CNN_REFIT=1 RIKFLOW_CNN_SEEDS=1 &
fit e2e_cpu_gen7_h10 RIKFLOW_CNN_LOSS=crps_gen RIKFLOW_MLP_SKIP=LinReg7 RIKFLOW_MLP_SKIP_CENTER=mvg RIKFLOW_MLP_TARGET_SCALE=dq \
    RIKFLOW_CNN_GEN_STAGE1=heldout_skip RIKFLOW_CNN_GEN_HIST=owntot RIKFLOW_CNN_GEN_SCORE=energy RIKFLOW_CNN_WDS=1 $H10 &
wait
ex() {    # $1 = tag, $2 = noise, rest = options
    local tag=$1 noise=$2; shift 2
    julia --startup-file=no --project=training exp_square_HIT/tools/cnn_closure_export.jl $D/$tag $noise arch_smoke_$tag "$@" \
        > $LOG/export_$tag.log 2>&1 && echo "export done $tag" || echo "EXPORT FAILED $tag"
    grep -E "translation check|max rel" $LOG/export_$tag.log
}
ex e2e_gpu_rmse_h10 mvg
ex e2e_gpu_nt7_h10 mvgnt skip=LinReg7
ex e2e_cpu_nt1_h15 mvgnt skip=LinReg1_nt
ex e2e_cpu_gen7_h10 gen skip=LinReg7

echo "== time per update (fit_cnn's wall over its updates; validation every 100 updates included) $(date)"
julia --startup-file=no --project=training -e '
    using JLD2, Lux, Printf
    D = "exp_square_HIT/output/TO_LSTM/step3/arch_smoke"
    for t in sort(filter(t -> isfile(joinpath(D, t, "fits.jld2")) && !startswith(t, "e2e"), readdir(D)))
        r = only(values(load(joinpath(D, t, "fits.jld2"), "res")))
        @printf("%-26s %-3s %6d weights %5d updates %7.1f s %7.2f ms/update\n", t, r.device, r.nparams, r.updates,
                r.wall, 1000r.wall / r.updates)
    end'
echo "arch smoke done $(date)"
