#!/bin/bash
# The training hindcast of LinReg1_nt with noise on the initial history (Rik, 2026-11-11; card
# analysis/cards/histnoise.md): does the clean start explain its too-narrow short-lead spread?
#
#     sbatch batch_scripts/run_d6_train_hn.sh            # from exp_square_HIT/
#
# Two stages in one job, against the clean training hindcast output/D6train_LinReg1_nt (same ICs, same
# member seeds; D6_PAIR_WITH checks the seeds and records where each member first leaves its partner):
#
#   1. D6_HIST_NOISE=zero on two members (k 5 m 1, k 28 m 10) -> output/D6train_LinReg1_nt_hn0: the
#      perturbation path with Σ = 0 must reproduce the clean members bit for bit (pair_first_diff = 0
#      over the whole run). If it does not, the job stops here.
#   2. D6_HIST_NOISE=on, 5 training ICs x 10 members -> output/D6train_LinReg1_nt_hn; each member is
#      expected to leave its partner at the first forecast step (pair_expected = nwarm + 1).
#
# 🔴 Settings are set HERE, never from the submitting environment (claude_memory.md #78).
# Cost: 52 members x ~20 s + 2 start-ups ~ 25 min on gpu_a100.

#SBATCH -J d6-train-hn
#SBATCH -t 01:00:00
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --export=ALL
set -u
export JULIA_DEPOT_PATH=$HOME/julia/julia_h100:
export JULIA_CPU_TARGET="generic;znver2,clone_all;znver4,clone_all;icelake-server,clone_all"

MODEL=$PWD/output/TO_LRS/LinReg1_nt/LinReg.jld2
PAIR=$PWD/output/D6train_LinReg1_nt
[ -f "$MODEL" ] || { echo "run_d6_train_hn.sh: no model at $MODEL" >&2; exit 1; }
[ -d "$PAIR" ] || { echo "run_d6_train_hn.sh: no clean partner at $PAIR" >&2; exit 1; }

export D6_IC_DIR=$PWD/output/d6_ics_train
export D6_CLOSURE=lrs
export D6_MODEL=$MODEL
export D6_MEMBERS=10
export D6_PAIR_WITH=$PAIR
unset D6_NLEAD D6_BLOCK D6_T_MIN D6_T_MAX D6_STRIDE RIKFLOW_GATE

# --- stage 1: Σ = 0 must reproduce the clean run
export D6_HIST_NOISE=zero
export D6_ONLY=5:1,28:10
export D6_OUT=$PWD/output/D6train_LinReg1_nt_hn0
mkdir -p "$D6_OUT"
echo "run_d6_train_hn.sh: stage 1, D6_HIST_NOISE=$D6_HIST_NOISE members $D6_ONLY out $D6_OUT paired with $D6_PAIR_WITH"
julia --project tools/run_d6.jl --only || { echo "stage 1 failed" >&2; exit 1; }
julia --project -e '
    using JLD2
    d = ENV["D6_OUT"]
    fs = filter(f -> occursin(r"^d6_online_ic\d+_m\d+\.jld2$", f), readdir(d))
    length(fs) == 2 || error("stage 1: expected 2 members, found $(length(fs))")
    for f in fs
        x = load(joinpath(d, f))
        p = load(joinpath(ENV["D6_PAIR_WITH"], f))
        ok = x["pair_first_diff"] == 0 && x["hist_noise"] == "zero" && all(iszero, x["hist_eta"]) &&
             isequal(x["q"], p["q"]) && isequal(x["dQ"], p["dQ"])
        println("stage 1 ", f, ": pair_first_diff ", x["pair_first_diff"], ", q and dQ identical to the clean run: ", ok)
        ok || error("stage 1: Σ = 0 does not reproduce the clean member $f")
    end
    println("stage 1 PASS: Σ = 0 reproduces the clean run bit for bit")' || exit 1

# --- stage 2: the noisy start
export D6_HIST_NOISE=on
unset D6_ONLY
export D6_OUT=$PWD/output/D6train_LinReg1_nt_hn
mkdir -p "$D6_OUT"
echo "run_d6_train_hn.sh: stage 2, D6_HIST_NOISE=$D6_HIST_NOISE out $D6_OUT paired with $D6_PAIR_WITH members $D6_MEMBERS"
julia --project tools/run_d6.jl 1,2,3,4,5
