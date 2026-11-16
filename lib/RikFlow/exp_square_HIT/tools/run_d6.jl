# D6: one initial condition, M members, on Snellius.
#
# One array task = one IC = M members run sequentially. `ARGS[1]` is the **ordinal** (1..K) of the
# initial condition, not the field index `k`; the map from one to the other is `select_ics`'s and is
# deterministic, so scaling `--array=1-5` to `--array=1-180` renumbers nothing and the pilot's five
# ICs are the first five of the same set the full run uses.
#
# Usage (from exp_square_HIT/, i.e. `--project` = lib/RikFlow -- for EVERY closure, M4 included):
#   julia --project tools/run_d6.jl <ordinal>     # one IC (an array task); 0 = the validation IC
#   julia --project tools/run_d6.jl 1,3,5         # several ICs, one process (run_d6_packed.sh)
#   julia --project tools/run_d6.jl --all         # every IC the filter below selects, one process
#   julia --project tools/run_d6.jl --list        # print the selected ordinals and stop
#   julia --project tools/run_d6.jl --only        # the ICs named in D6_ONLY (a member subset)
#
# Environment overrides, all optional:
#   D6_IC_DIR    where the `d6_ic_<k>.jld2` packages live
#   D6_CLOSURE   lrs (default) | ddn | lstm  (`stochlstm`/`m4` = lstm)
#   D6_MODEL     lrs: the fitted `LinReg.jld2` (default: LinReg1 under this experiment's output tree)
#                lstm: an M4 fit DIRECTORY (absolute, or relative to output/TO_LSTM, e.g.
#                `diag/r3_lin_sd_h2`; the median seed is deployed as `12_online_StochLSTM.jl`
#                does) or one `StochLSTM_seed<s>.jld2` file. Required for lstm.
#   D6_OUT       where to write `d6_online_ic<k>_m<member>.jld2`. ONE directory per closure, model,
#                block and N_LEAD -- the driver refuses to write into a directory holding another
#   D6_MEMBERS   M, default 10
#   D6_NLEAD     forecast steps after the warm-up, default the package's 1200. The mini-D6 uses 400;
#                the scorer truncates its lead grid to <= this. At most the package's own nlead.
#   D6_BLOCK     selection | confirmation -- plan §7's partition, IC time t in [52,74] / [76,97] TU
#                (`D6_BLOCKS` in analysis/build_d6_ics.jl, the one definition)
#   D6_T_MIN, D6_T_MAX   an explicit IC-time window in TU instead (exclusive with D6_BLOCK)
#   D6_STRIDE    take every n-th IC of the window (default 1)
#     An ordinal outside the filter is SKIPPED (exit 0), so `--array=1-180` with D6_BLOCK set runs
#     the block and idles the rest. Ordinal 0 (validation) ignores the filter.
#   RIKFLOW_GATE on (default) | off -- the LinReg turbulence gate (`RikFlow.gate_from_env`). `off`
#                writes only into a D6_OUT ending in `_nogate` (and `on` never into one); lrs only.
#   D6_ONLY      run only these members, `k:member` pairs, e.g. `42:3,42:10,46:2` (field index k,
#                not ordinal). With `--only` as the argument, the ordinals are those of the listed k.
#   D6_PAIR_WITH a directory of the same closure's earlier members (same k, member): each member's
#                seed must equal the earlier file's, and the output records the first `dQ` column
#                where the two runs differ (`pair_first_diff`, 0 = identical) -- the gate-off
#                rerun's check that it reproduces the gated original up to the first firing.
#   D6_HIST_NOISE off (default) | on | zero -- lrs only, white residual (2026-11-11, card
#                analysis/cards/histnoise.md): at the end of the replay each member's history window
#                gets independent draws N(0, Σ) as in training (`hist_noise_eta`, LinReg's `hist_eta`),
#                from `hist_noise_seed(seed)`, a stream apart from the member's; the LES state is not
#                touched. `zero` runs the same path with Σ = 0 and must reproduce the clean run. A
#                directory never mixes settings (checked here); every file records `hist_noise`.
#
# 🔑 Gate-off rerun of the members that fired (handoff_gate_off_2026-10-13, Step 3):
#   RIKFLOW_GATE=off D6_ONLY=<pairs> D6_PAIR_WITH=output/D6_LinReg1 \
#     D6_OUT=output/D6_LinReg1_nogate julia --project tools/run_d6.jl --only
#   The 865 members that never fired are their own gate-off run; they are copied in afterwards.
#
# 🔑 Mini-D6 (plan §7 stage 3), on the desktop, one process so the solver compiles once:
#   D6_CLOSURE=lstm D6_MODEL=diag/r3_lin_sd_h2 D6_BLOCK=selection D6_MEMBERS=5 D6_NLEAD=400 \
#     D6_OUT=output/D6_mini_r3_lin_sd_h2 julia --project tools/run_d6.jl --all
#
# 🔴 Three things in here are load-bearing and none of them is obvious.
#
#  1. **`ou_advance = n_k`.** The initial condition is the reference's field at step `n_k`, and the
#     OU forcing that produced it is `n_k` steps into its own chain. `Setup` starts every chain at
#     zero, so without the replay every member's forcing is out of phase with its own initial
#     condition -- which inflates skill without inflating spread and biases the spread-skill ratio
#     downward, toward a false "over-confident" verdict. Verified by measurement in
#     `analysis/ou_replay.jl`; see `claude_memory.md` gotcha #33.
#  2. **`savefreq > nt`, so at most the single `t = 0` field is held.** `params_track` carries
#     `savefreq = 100`; at 1308 steps that is ~13 snapshots x 3.3 MB per run, i.e. **80 GB** over
#     1800 runs against **160 MB** of QoIs.
#
#     🔴 **`savefreq > nt` does NOT give zero fields, and an earlier version of this comment said
#     it did.** `fieldsaver` appends when `state.n % nupdate == 0` (`processors.jl:306-316`), and
#     `qoisaver`'s initializer does `state[] = state[]` -- *"invokes all processors on initial
#     state!"*, `RikFlow.jl:332` -- which is what gives `q` its `nstep+1` columns and therefore the
#     offset the whole index alignment rests on. `fieldsaver` is registered **before** `qoisaver`
#     (`LFsims.jl:61,159`, deliberately), so it is already listening at that notification and
#     `0 % anything == 0`. Measured 2026-09-10: exactly **1** field, always.
#
#     That is 3.3 MB of transient memory per run and **nothing on disk**: `jldsave` below writes
#     `q`, `dQ` and `tau` and no `fields` key at all, which is what actually prevents the 80 GB.
#     The assertion therefore allows the one initial field and refuses any more.
#  3. **The IC and the forcing are shared across the M members; only the model seed varies.** That
#     is what makes the rank histogram measure the surrogate's own dispersion and nothing else.
#
# ⚠️ Julia buffers stdout when redirected, so an empty `.out` file says nothing about progress --
# two healthy jobs have already been killed on that misreading. Every progress line here is
# followed by `flush(stdout)`.

if false                                                        #src
    include("../../src/RikFlow.jl")                             #src
    include("../../../../src/IncompressibleNavierStokes.jl")    #src
end                                                             #src

using Random
using JLD2
using Printf
using Dates
using RikFlow
using IncompressibleNavierStokes
using CUDA

# `select_ics`, `ic_path`, `manifest_path`, `N_WARM`, `N_LEAD` -- the one definition of D6's IC set.
include(normpath(joinpath(@__DIR__, "..", "..", "analysis", "build_d6_ics.jl")))
# `parse_closure`, `resolve_lstm_model`, `make_lstm_sampler`, `gate_census`, `check_out_dir`,
# `only_members`, `first_diff_col` -- the
# M4 path, in a file the offline suite loads too (`test/test_d6_lstm.jl`).
include(joinpath(@__DIR__, "d6_lib.jl"))

const EXP_DIR = normpath(joinpath(@__DIR__, ".."))

"""
    ic_dir()

Where the IC packages are. `D6_IC_DIR` wins; otherwise this experiment's own output tree (where a
Snellius copy lands) and then the local build directory, so the same script runs on both machines
without editing.
"""
function ic_dir()
    haskey(ENV, "D6_IC_DIR") && return ENV["D6_IC_DIR"]
    for d in (joinpath(EXP_DIR, "output", "d6_ics"), DEFAULT_IC_DIR)
        isfile(manifest_path(d)) && return d
    end
    error("no IC packages found: set D6_IC_DIR, or run analysis/build_d6_ics.jl first")
end

model_file() = get(ENV, "D6_MODEL", joinpath(EXP_DIR, "output", "TO_LRS", "LinReg1", "LinReg.jld2"))

"Where `D6_MODEL` is resolved for `D6_CLOSURE=lstm` when it is not a path of its own."
const LSTM_ROOT = joinpath(EXP_DIR, "output", "TO_LSTM")

"""
    closure()

Which closure to forecast with: `:lrs` (default), `:ddn` or `:lstm` (M4, `StochLSTM`), from
`D6_CLOSURE`.

🔴 **The DDN needs this to enter D6 at all**, and until 2026-09-16 it could not: `MVG_sampler` took
no `spinnup_data`, so a DDN forecast would have started sampling immediately while the LRS was being
advanced through `nwarm` recorded steps. The two closures would then forecast from **different
physical states** and every lead-resolved difference would carry that offset (memory #55).
"""
closure() = parse_closure(get(ENV, "D6_CLOSURE", "lrs"))

"The DDN's training slice, written once beside the IC packages by `analysis/build_d6_ics.jl`."
ddn_file() = get(ENV, "D6_DDN_DATA", joinpath(ic_dir(), "d6_ddn_traindata.jld2"))
out_dir() = get(ENV, "D6_OUT", joinpath(EXP_DIR, "output", "D6"))
n_members() = parse(Int, get(ENV, "D6_MEMBERS", "10"))

"`D6_NLEAD`, or `nothing` for the package's own forecast length."
n_lead_env() = (s = strip(get(ENV, "D6_NLEAD", "")); isempty(s) ? nothing : parse(Int, s))

"`D6_PAIR_WITH`, or `nothing`."
pair_dir() = (s = strip(get(ENV, "D6_PAIR_WITH", "")); isempty(s) ? nothing : String(s))

"""
    member_seed(k, member)

The model seed for one member. Shared IC, shared forcing, distinct seed -- so the ensemble's spread
is the surrogate's own and nothing else's.

The value is written into the output file, which is what makes a run reproducible: `hash` is not
promised to be stable across Julia versions, so the recorded seed, not this expression, is the
record of what was drawn.
"""
member_seed(k::Integer, member::Integer) = hash((:d6, Int(k), Int(member)))

"""
    validation_seed(member)

The **archived** driver's seed for replica `member`: `Xoshiro(seeds.to + i + 2)` with
`seeds.to = 234` (`6_online_TO_LRS.jl:37-41,83`), i.e. `Xoshiro(236 + member)`.

Used only by ordinal 0. Reusing the archive's stream is what makes the validation run comparable
to the archived trajectory column by column instead of merely in distribution; every *scored*
member goes through `member_seed` and therefore shares a stream with nothing archived.
"""
validation_seed(member::Integer) = UInt64(DRIVER_SEED_BASE + Int(member))

"""
    check_ic_alignment(q0, q_window, offsets; qois, median_tol = 1e-4, margin = 10.0)

Verify on the compute node that the field the driver was handed really is at the step its package
claims, by asking which reference column it best matches.

🔴 **Why this is a comparison and not a threshold.** The first version of this check asserted
`maximum(abs.(q0 - q_at_ic) ./ abs.(q_at_ic)) < 1e-3` against a single stored column. That cannot
work, and it failed the first validation run at 1.06e-3. Two discrepancies live in that range and
they mean opposite things:

  * **a one-step misalignment** moves these QoIs by 2.1e-4 to 3.2e-3 relative — the thing to catch;
  * **`Z[16,32]`** disagrees by **1.06e-3** between the current code and the archived code on the
    *same* velocity field, reproducibly and on CPU as well as GPU (`claude_memory.md` gotcha #45).
    The other five QoIs recompute to 6e-8 to 2.2e-7, i.e. Float32 round-off.

So an absolute bound on the max over QoIs cannot separate "wrong step" from "known code
difference". Two changes fix that:

 1. **Compare across columns, not against a tolerance.** The claimed column must be the *best*
    match in its window. Any discrepancy that is constant across neighbouring columns — which a
    per-QoI code difference is — cancels out of that comparison entirely.
 2. **Aggregate with the median over QoIs, not the maximum.** The median ignores one bad band by
    construction. Measured: **1.2e-7** at the right column against **~9e-4** one column away, a
    margin of roughly 7000x, where the max-based statistic had no margin at all.

Returns `(; ok, message, report, best_offset, median_rel, per_qoi)`. `report` is printed by the
driver for member 1 so the per-QoI numbers are in the log whether or not the check passes — that is
what turns the next failure into one line instead of an investigation.
"""
function check_ic_alignment(q0::AbstractVector, q_window::AbstractMatrix,
                            offsets::AbstractVector; qois = nothing,
                            median_tol::Real = 1e-4, margin::Real = 10.0)
    labels = qois === nothing ? ["q$i" for i in eachindex(q0)] :
             ["$(q[1])[$(q[2]),$(q[3])]" for q in qois]
    relof(c) = abs.(Float64.(q0) .- Float64.(view(q_window, :, c))) ./
               max.(abs.(Float64.(view(q_window, :, c))), floatmin(Float64))
    med(v) = (s = sort(v); n = length(s);
              isodd(n) ? s[(n + 1) ÷ 2] : (s[n ÷ 2] + s[n ÷ 2 + 1]) / 2)

    meds = [med(relof(c)) for c in axes(q_window, 2)]
    icentre = findfirst(==(0), offsets)
    icentre === nothing && return (; ok = false,
        message = "IC package's q_window_offsets $(collect(offsets)) contains no 0, so the IC's " *
                  "own column is not in the window; rebuild with analysis/build_d6_ics.jl",
        report = "", best_offset = nothing, median_rel = NaN, per_qoi = Float64[])

    ibest = argmin(meds)
    per = relof(icentre)

    io = IOBuffer()
    println(io, "  IC alignment (recomputed q[:,1] against the record's own column):")
    @printf(io, "    %-10s %15s %15s %12s\n", "QoI", "run q[:,1]", "record", "rel")
    for i in eachindex(q0)
        flag = per[i] > 1e-3 ? "  <- see gotcha #45" : ""
        @printf(io, "    %-10s %15.7e %15.7e %12.3e%s\n", labels[i], Float64(q0[i]),
                Float64(q_window[i, icentre]), per[i], flag)
    end
    @printf(io, "    median rel at offset 0: %.3e   (tolerance %.0e)\n", meds[icentre], median_tol)
    @printf(io, "    neighbours:")
    for (j, off) in pairs(offsets)
        j == icentre && continue
        @printf(io, "  %+d: %.2e", off, meds[j])
    end
    println(io)
    report = String(take!(io))

    if offsets[ibest] != 0
        return (; ok = false, report,
            message = "IC MISALIGNED: the run's q[:,1] matches the record at offset " *
                      "$(offsets[ibest]) (median rel $(meds[ibest])), not at the package's own " *
                      "column (offset 0, median rel $(meds[icentre])). The field is not at step " *
                      "the package claims.\n" * report,
            best_offset = offsets[ibest], median_rel = meds[icentre], per_qoi = per)
    end
    runner = minimum(meds[j] for j in eachindex(meds) if j != icentre)
    if !(meds[icentre] <= median_tol && runner >= margin * meds[icentre])
        return (; ok = false, report,
            message = "IC alignment is not convincing: median rel at offset 0 is " *
                      "$(meds[icentre]) (tolerance $median_tol) and the nearest neighbour is " *
                      "$runner, a margin of $(runner / meds[icentre])x against the required " *
                      "$(margin)x.\n" * report,
            best_offset = 0, median_rel = meds[icentre], per_qoi = per)
    end
    return (; ok = true, message = "", report, best_offset = 0, median_rel = meds[icentre],
            per_qoi = per)
end

"""
    load_ic(ordinal; dir = ic_dir())

The IC package for array-task `ordinal`, with the manifest cross-checked against `select_ics`.

The manifest is `select_ics`'s recorded output, so comparing the two is not circular bookkeeping: it
catches an IC set built with a different `K`, `nlead` or record from the one this driver assumes,
which would otherwise show up only as a silently misaligned truth at scoring time.
"""
function load_ic(ordinal::Integer; dir = ic_dir())
    # 🔑 Ordinal 0 is the validation IC -- `fields[1]` of R1, the initial condition R2's own
    # initial condition. It is not in the manifest and must not be: it sits inside M0's fit window
    # and V28 needs D6's scored set disjoint from it. See `build_validation_ic`.
    if ordinal == 0
        p = validation_path(dir)
        isfile(p) || error("no validation IC at $p; run " *
                           "`julia --project=analysis analysis/build_d6_ics.jl validation`")
        pkg = load(p)
        get(pkg, "validation", false) || error("$p is not marked as a validation package")
        pkg["n_k"] == 0 || error("validation IC is at step $(pkg["n_k"]), expected 0")

        # 🔴 **Ordinal 0 used to check NOTHING but those two lines, and it is the one run whose whole
        # job is catching mistakes.** Scored ordinals cross-check the manifest against `select_ics`
        # below and fail loudly on a stale IC set; the validation package is not in the manifest, so
        # it had no equivalent. Measured 2026-09-16: `ic_dir()` prefers
        # `exp_square_HIT/output/d6_ics`, which still held the **2026-09-10 archive-built** packages
        # (`data_track_trackingnoise_..._tsim10.0`, Float32, `nwarm = 100, nlead = 1208`). A
        # validation run picked them up silently, returned Float32 everywhere, and could not have
        # passed its own `dQ` bit-identity gate -- with nothing in the output saying why.
        prov = pkg["provenance"]
        prov.nlead == N_LEAD || error(
            "validation IC at $p was built with nlead = $(prov.nlead), but this driver is at " *
            "N_LEAD = $N_LEAD. The IC set is stale -- rebuild with analysis/build_d6_ics.jl, or " *
            "point D6_IC_DIR at the current one.")
        prov.nwarm == N_WARM_DRIVER || error(
            "validation IC at $p was built with nwarm = $(prov.nwarm), expected " *
            "N_WARM_DRIVER = $N_WARM_DRIVER (what the online drivers replay).")
        eltype(pkg["u"]) === eltype(pkg["dQ_warm"]) || error(
            "validation IC mixes precisions: u is $(eltype(pkg["u"])), dQ_warm is " *
            "$(eltype(pkg["dQ_warm"]))")
        return pkg
    end
    man = load(manifest_path(dir))
    K = man["K"]
    1 <= ordinal <= K || error("ordinal $ordinal is outside 1..$K")
    # 🔑 The training hindcast's set (Rik, 2026-10-13) is checked against its own rule,
    # `select_train_ics`; a manifest without `set` is the held-out set of `select_ics`.
    set = get(man, "set", "scored")
    sel = set == "training" ? select_train_ics(; K) : select_ics(; K)
    man["k"] == sel.k || error("manifest disagrees with the $(set) IC rule (K = $K); the IC packages " *
                               "were built from a different configuration than this driver assumes")
    k = man["k"][ordinal]
    pkg = load(ic_path(k, dir))
    pkg["ordinal"] == ordinal || error("package $(ic_path(k, dir)) says ordinal $(pkg["ordinal"])")
    pkg["n_k"] == man["n"][ordinal] || error("package and manifest disagree on n_k for k = $k")
    return pkg
end

"""
    run_ic(ordinal; M = n_members(), force = false, nlead = nothing, od = out_dir())

Run all `M` members for one initial condition and write one file per member.

`nlead` shortens the forecast (default `D6_NLEAD`, else the package's 1200) and `od` redirects the
output. 🔑 Since 2026-09-28 a shortened forecast is a legitimate measurement -- the mini-D6 runs at
400 steps (plan §7 stage 3) and `score_d6.jl` truncates its lead grid to the run's own `nlead` --
but it must be the same for every member of an experiment, which `check_out_dir` enforces.

`filt` is the IC restriction (`ic_filter_from_env()`, `D6_BLOCK` & co.). It is recorded in every
output file; an ordinal whose IC falls outside it is an error here (the entry point skips such
ordinals before calling this).
"""
function run_ic(ordinal::Integer; M::Integer = n_members(), force::Bool = false,
                nlead = n_lead_env(), od = out_dir(), filt = ic_filter_from_env())
    # 🔴 **Float64, changed 2026-09-16 (Rik).** It was `Float32`, and that was wrong in three ways at
    # once on the rebaselined pipeline:
    #
    #  1. **It did not set the solver's precision.** `online_sgs` takes `T = typeof(Re)`, and the IC
    #     package carries R1's `Re = 2000.0` as a **Float64**. So the solver already ran Float64
    #     while this `T` cast `Δt`, `tsim` and the warm-up down to Float32 around it.
    #  2. **It broke D6's own acceptance gate.** The gate is `dQ` bit-identity over the replayed
    #     window (memory #48). `ArrayType{Float32}(dQ_warm)` on a Float64 package is not
    #     bit-identical to the record -- measured, `Array{Float32}(dQ_warm) == dQ_warm` is `false` --
    #     so the validation could never have passed.
    #  3. **It made the two closures replay different warm-ups.** The LRS went through
    #     `ArrayType{T}(...)` and the DDN through `Array(...)`, so at `T = Float32` they entered the
    #     forecast from different states -- defeating the whole point of giving `MVG_sampler` a
    #     warm-up (memory #55, #66).
    #
    # Everything the package carries is already Float64: `Re`, `Δt`, `u`, `ou_bodyforce`. This makes
    # the driver agree with them instead of casting around them.
    T = Float64
    gpu = CUDA.functional()
    ArrayType = gpu ? CuArray : Array
    backend = gpu ? CUDABackend() : IncompressibleNavierStokes.CPU()

    pkg = load_ic(ordinal)
    validation = get(pkg, "validation", false)
    k, n_k, t_k = pkg["k"], pkg["n_k"], pkg["t_k"]
    params_ic = pkg["params"]
    dQ_warm = pkg["dQ_warm"]
    q_at_ic = pkg["q_at_ic"]
    haskey(pkg, "q_window") || error("IC package has no q_window: it predates the alignment " *
        "check (2026-09-11). Rebuild with analysis/build_d6_ics.jl and re-copy.")
    q_window = pkg["q_window"]
    q_window_offsets = pkg["q_window_offsets"]
    nwarm = pkg["provenance"].nwarm
    nlead = nlead === nothing ? pkg["provenance"].nlead : Int(nlead)
    1 <= nlead <= pkg["provenance"].nlead || error(
        "D6_NLEAD = $nlead is outside 1..$(pkg["provenance"].nlead), the package's own forecast " *
        "length; the IC pool was capped for that length, so a longer run overruns the truth")
    nlead == pkg["provenance"].nlead ||
        @info "forecast shortened to $nlead steps from $(pkg["provenance"].nlead); the scorer " *
              "truncates its lead grid to leads <= $nlead"
    # 🔴 The package's own IC time decides the block, not the manifest's copy of it -- they are
    # checked against each other in `load_ic`, but this is the value the output file records.
    validation || (filt.tmin <= t_k <= filt.tmax) || error(
        "IC k = $k is at t = $t_k TU, outside the requested window [$(filt.tmin), $(filt.tmax)]")
    validation || filt.block === nothing || ic_block(t_k) === filt.block ||
        error("IC k = $k at t = $t_k TU is not in block $(filt.block)")

    Δt = T(params_ic.Δt)
    nt = nwarm + nlead
    tsim = T(Δt * nt)
    # `online_sgs` asserts this too, before it replays anything; asserting it here as well means the
    # job fails in the first second rather than after Julia has compiled the solver.
    round(Int, tsim / Δt) == nt || error("tsim/Δt is not $nt")
    T(tsim) / nt === Δt || error("tsim/nt = $(T(tsim)/nt) is not Δt = $Δt; the OU replay and the " *
                                 "reference would step the chain differently")

    cl = closure()
    lstm_fit = nothing
    lstm_meta = (;)
    ar_meta = (; ar_order = 0, ar_phi = zeros(0, 0))
    if cl === :lrs
        mdl = model_file()
        isfile(mdl) || error("no model at $mdl (set D6_MODEL)")
        hist_len, hist_var = load(mdl, "hist_len", "hist_var")
        dQ_train = nothing
        model_name = basename(dirname(abspath(mdl)))
        # 🔑 AR(p) residual (M0ᶜ-ridge, results_LSTMS §12): recorded per member file. The run's
        # identity already separates LinReg7 from LinReg7_ar2 (`model_name` is the model dir).
        ar_meta = lrs_ar_record(mdl)
    elseif cl === :lstm
        # 🔑 M4 through D6 (plan Start here, 0(a)). Stdlib closure, so no Lux: this driver still
        # runs under `--project=lib/RikFlow`. The fit is resolved exactly as
        # `12_online_StochLSTM.jl` resolves it (median seed from `seed_summary.jld2`).
        res = resolve_lstm_model(get(ENV, "D6_MODEL", ""); root = LSTM_ROOT)
        mdl = res.file
        lstm_fit = load_stochlstm(mdl)
        model_name = res.name
        hist_len, hist_var = lstm_fit.spec.hist.h, lstm_fit.spec.hist.hist_var
        dQ_train = nothing
        lstm_meta = (; lstm_record(lstm_fit)..., deploy_seed = res.deploy_seed)
        # The window-mode constructor check, raised here rather than inside member 1's solve.
        W = lstm_fit.spec.window
        nwarm >= max(W - 1, lstm_fit.spec.hist.h) || error(
            "the M4 fit needs a warm-up of >= $(max(W - 1, lstm_fit.spec.hist.h)) steps " *
            "(window $W, h = $(lstm_fit.spec.hist.h)); the IC package replays $nwarm")
    else
        mdl = ddn_file()
        isfile(mdl) || error("no DDN training data at $mdl; run analysis/build_d6_ics.jl " *
                             "(or set D6_DDN_DATA)")
        dQ_train = load(mdl, "dQ_train")
        # The DDN has no history at all -- that is what makes its warm-up "pseudo". Reported as 0
        # rather than left undefined, so the output file says which closure produced it.
        hist_len, hist_var = 0, :none
        model_name = "ddn"
    end
    nq = size(params_ic.qois, 1)

    # 🔑 The turbulence gate (2026-10-13): switchable for the LinReg path only. The M4 path keeps
    # the constant (out of scope, handoff_gate_off_2026-10-13) and the DDN has no gate to switch.
    gate = RikFlow.gate_from_env()
    if cl === :lrs
        RikFlow.check_gate_dir(od, gate)
    elseif gate != RikFlow.TURBULENCE_GATE
        error("RIKFLOW_GATE=off is implemented for D6_CLOSURE=lrs only, not $cl")
    end
    subset = only_members()
    pdir = pair_dir()
    pdir === nothing || isdir(pdir) || error("D6_PAIR_WITH = $pdir is not a directory")
    pdir !== nothing && abspath(pdir) == abspath(od) && error("D6_PAIR_WITH must differ from D6_OUT")

    block = filt.block === nothing ? "" : string(filt.block)
    run_id = (; closure = string(cl), model_name, block, nlead, ic_set = string(get(pkg, "set", "scored")))
    # Validation files are `d6_valid_*`, which neither this check nor the scorer's glob sees.
    validation || check_out_dir(od, run_id)

    # 🔑 Noise on the initial history (D6_HIST_NOISE, header). Σ and D from the model file; LinReg itself
    # refuses an AR or scaled residual. A directory holds one setting only (the identity does not carry it).
    hn = hist_noise_mode()
    hn_sigma, hn_osg = nothing, nothing
    if hn != "off"
        cl === :lrs || error("D6_HIST_NOISE=$hn is implemented for D6_CLOSURE=lrs only, not $cl")
        validation && error("D6_HIST_NOISE=$hn is not for the validation IC")
        hist_var == :q_star_q || error("D6_HIST_NOISE needs hist_var = :q_star_q, the model has $hist_var")
        sd, scl = load(mdl, "stoch_distr", "scaling")
        hn_sigma, hn_osg = Matrix{Float64}(RikFlow.Distributions.cov(sd)), vec(Float64.(Array(scl.out_scaling.sigma)))
    end
    if isdir(od)
        for f in readdir(od)
            occursin(r"^d6_online_ic\d+_m\d+\.jld2$", f) || continue
            other = jldopen(g -> haskey(g, "hist_noise") ? string(g["hist_noise"]) : "off", joinpath(od, f))
            other == hn || error("D6_OUT = $od holds $f with D6_HIST_NOISE = $other; this run is $hn")
            break
        end
    end
    mkpath(od)

    @printf("D6 ordinal %d -> field k = %d, n_k = %d, t_k = %.2f TU\n", ordinal, k, n_k, t_k)
    @printf("  %s, %d members, %d steps (%d warm-up + %d forecast) = %.4f TU, Δt = %g\n",
            gpu ? "GPU (CuArray)" : "CPU (Array)", M, nt, nwarm, nlead, tsim, Δt)
    @printf("  closure %s, model %s (%s): hist_len = %d, hist_var = %s\n", cl,
            model_name, basename(mdl), hist_len, hist_var)
    ar_meta.ar_order > 0 && println("  AR(", ar_meta.ar_order, ") residual, phi = ",
                                    round.(ar_meta.ar_phi; digits = 4))
    # step 2's power-law scale (2026-10-16): printed so the log says which residual ran (WORKFLOW GATE 3)
    cl === :lrs && jldopen(f -> haskey(f, "scale_beta"), mdl) &&
        println("  power-law scale of the residual, beta = ", round.(load(mdl, "scale_beta"); digits = 3),
                ar_meta.ar_order > 0 ? " (on the AR process)" : "")
    cl === :lstm && @printf("  M4: arch %s, emission %s, window %d, target %s, knobs [%s], deploy seed %d\n",
                            lstm_meta.lstm_arch, lstm_meta.lstm_emission, lstm_meta.lstm_window,
                            lstm_meta.lstm_target, lstm_meta.lstm_knobs, lstm_meta.deploy_seed)
    # the emission noise shared with LinReg (step 3a, 2026-10-23): printed so the log says which residual ran
    cl === :lstm && println("  M4 noise: ", lstm_meta.lstm_noise,
                            isempty(lstm_meta.lstm_ar_phi) ? "" : ", ar_phi = $(round.(lstm_meta.lstm_ar_phi; digits = 4))",
                            isempty(lstm_meta.lstm_scale_beta) ? "" : ", beta = $(round.(lstm_meta.lstm_scale_beta; digits = 3))")
    filt.active && @printf("  IC filter %s: t in [%g, %g] TU, stride %d; this IC t = %.2f (block %s)\n",
                           filt.label, filt.tmin, filt.tmax, filt.stride, t_k, ic_block(t_k))
    @printf("  ou_advance = %d, savefreq = %d (> nt, so no fields)\n", n_k, nt + 1)
    cl === :ddn || @printf("  turbulence gate: threshold %g%s\n", gate, gate == 0 ? " (OFF)" : "")
    subset === nothing || @printf("  D6_ONLY: members %s of this IC\n",
                                join(sort(collect(get(subset, k, Set{Int}()))), ","))
    pdir === nothing || println("  paired with ", pdir)
    hn == "off" || @printf("  🔑 D6_HIST_NOISE = %s: %s on the %d-step history at the end of the replay (sd of the raw draws %s)\n",
                           hn, hn == "on" ? "draws N(0, Σ)" : "zeros (Σ = 0)", hist_len,
                           join((@sprintf("%.3g", hn_osg[i] * sqrt(hn_sigma[i, i])) for i in eachindex(hn_osg)), " "))
    if validation
        println("  🔑 VALIDATION run, not a scored one. This is R2's own online initial")
        println("     condition, so ou_advance = 0 -- the identity point of the replay -- and the")
        @printf("     model seeds are the driver's, Xoshiro(%d + member). The oracle is R2's\n",
                DRIVER_SEED_BASE)
        println("     LinReg1 replica 1, not paper 2's archive. Output goes to")
        println("     d6_valid_ic1_m*.jld2, which the scorer's glob cannot see. Compare it with")
        println("     `compare_validation` in analysis/score_d6.jl.")
    end
    flush(stdout)

    ustart = ArrayType(pkg["u"])
    params = (; params_ic..., tsim, Δt, ArrayType, backend, savefreq = nt + 1)

    t_all = time()
    walls = Float64[]                  # per-member wall time; member 1 carries the compilation
    diverged_members = Int[]           # metric #16's raw material; see the short-`q` branch
    for member in 1:M
        subset === nothing || member in get(subset, k, Set{Int}()) || continue
        out = joinpath(od, validation ? "d6_valid_ic$(k)_m$(member).jld2" :
                                        "d6_online_ic$(k)_m$(member).jld2")
        if isfile(out) && !force
            @printf("  member %2d/%d: exists, skipping\n", member, M)
            flush(stdout)
            continue
        end

        seed = validation ? validation_seed(member) : member_seed(k, member)
        # 🔑 The pairing check, BEFORE the GPU time: `member_seed` is a `hash`, which Julia does not
        # promise to keep stable across versions, so the earlier file's recorded seed decides.
        pair_dQ = nothing
        if pdir !== nothing
            pf = joinpath(pdir, basename(out))
            isfile(pf) || error("D6_PAIR_WITH: no $pf to pair member $member of IC $k with")
            pd = load(pf)
            pd["seed"] == seed || error("D6_PAIR_WITH: $pf has seed $(pd["seed"]), this run " *
                                        "$seed -- member_seed's hash changed; no common random numbers")
            (pd["k"], pd["member"], pd["nwarm"], pd["nlead"]) == (k, member, nwarm, nlead) ||
                error("D6_PAIR_WITH: $pf is not the same (k, member, nwarm, nlead)")
            pair_dQ = pd["dQ"]
        end
        sampler = if cl === :lstm
            # 🔑 Same `dQ_warm`, same member seed, same IC, and the SAME gate constant `LinReg`
            # reads (`make_lstm_sampler`'s docstring). `Array{T}`, not `ArrayType{T}`: `StochLSTM`
            # is CPU-side, and at `T = Float64` these are the package's own bits.
            s = make_lstm_sampler(lstm_fit, Array{T}(dQ_warm), seed;
                                  gate = RikFlow.TURBULENCE_GATE)
            s.gate == RikFlow.TURBULENCE_GATE || error("StochLSTM gate $(s.gate) is not " *
                                                       "TURBULENCE_GATE = $(RikFlow.TURBULENCE_GATE)")
            s
        elseif cl === :lrs
            q_hist = ArrayType{T}(zeros(T, nq, hist_len))
            hist_var == :q_star_q && (q_hist = cat(q_hist, q_hist, dims = 1))
            # noise on the initial history (D6_HIST_NOISE): its own stream, so Xoshiro(seed) is untouched
            hist_eta = hn == "on" ? hist_noise_eta(hn_sigma, hn_osg, hist_len, Xoshiro(hist_noise_seed(seed))) :
                       hn == "zero" ? zeros(nq, hist_len) : nothing
            RikFlow.LinReg(mdl, Xoshiro(seed), ArrayType; hist_eta,
                           q_hist, spinnup_data = ArrayType{T}(dQ_warm), gate)
        else
            # 🔑 Same `dQ_warm`, same member seed, same IC. The DDN replays the identical warm-up
            # the LRS does, so both enter the forecast from the same physical state -- and the
            # replay does not consume the rng, so this member's first *sampled* dQ is what
            # `Xoshiro(seed)` would have given with no warm-up at all.
            # `Array`, not `ArrayType{T}`: `MVG_sampler` is CPU-side (it samples from a
            # Distributions object and `to_sgs_term` calls `Array(dQ)` anyway). At `T = Float64`
            # this is the same numbers the LRS replays, which is what the comment above requires.
            RikFlow.MVG_sampler(dQ_train, Xoshiro(seed); spinnup_data = Array{T}(dQ_warm))
        end

        t0 = time()
        data = online_sgs(; params..., ustart, time_series_method = sampler, ou_advance = n_k)
        wall = time() - t0

        # 🔴 The 80 GB guard. If this ever fires, stop -- do not "clean up afterwards".
        #
        # One field is expected and unavoidable: the `t = 0` snapshot that `qoisaver`'s
        # `state[] = state[]` forces through the already-registered `fieldsaver` (see item 2 in the
        # header). More than one means `savefreq` is not doing its job. None of them reaches disk --
        # `jldsave` below writes no `fields` key -- so this bounds transient memory, and
        # `smoke_d6.jl` separately asserts the written file carries no fields.
        nfields = length(data.fields)
        nfields <= 1 ||
            error("member $member wrote $nfields velocity fields; savefreq = $(nt + 1) should " *
                  "have written at most the one t = 0 snapshot. 1800 runs of ~13 is 80 GB.")
        all(f -> f.n == 0, data.fields) ||
            error("member $member saved a field at step(s) $([f.n for f in data.fields]); only " *
                  "the t = 0 snapshot is expected at savefreq = $(nt + 1)")
        # 🔴 A SHORT `q` IS A DIVERGED MEMBER, AND IT IS A RESULT -- NOT AN ERROR.
        #
        # Until 2026-09-16 this raised, which aborted the whole task: `run_ic` runs members
        # sequentially, so one blow-up destroyed every member after it. That cost 14 unattempted
        # runs from 3 divergences in the LinReg1 production run and made the per-IC stability
        # fraction a bound rather than a measurement -- on the very metric (#16) the failure is
        # evidence for. Now the partial trajectory is written, marked, and the loop continues.
        #
        # The divergence itself is upstream: `qoisaver` sets `nans_detected` when any QoI exceeds
        # `nan_limit` (`RikFlow.jl:576`) and `solve_unsteady` then stops. `qoi_hist` is `push!`-based
        # so `q` is exactly as long as the run got.
        nstep_run = size(data.q, 2) - 1          # `q` carries the t = 0 state in column 1
        diverged = nstep_run < nt
        nstep_run <= nt ||
            error("q has $(size(data.q, 2)) columns, MORE than nt + 1 = $(nt + 1); " *
                  "that is not divergence, it is a bookkeeping bug")
        if diverged
            @printf("  member %2d/%d: 🔴 DIVERGED after %d of %d steps (lead %d, %.3f TU past warm-up)\n",
                    member, M, nstep_run, nt, nstep_run - nwarm, (nstep_run - nwarm) * Δt)
            println("               writing the partial trajectory and continuing to the next member")
            flush(stdout)
        end

        # The run's first `q` column is the QoIs of `ustart`, so it must be the reference column the
        # package was cut from. This is the non-circular half of "the package and the record agree
        # on what step the IC is at" -- the package carries the record's value, this compares it
        # against QoIs recomputed here from the field itself.
        q0 = Array(data.q)[:, 1]
        chk = check_ic_alignment(q0, q_window, q_window_offsets; qois = params_ic.qois)
        chk.ok || error(chk.message)
        member == 1 && print(chk.report)

        # 🔴 The replayed warm-up must come back bit-identical (#48) -- for every closure, and
        # checked on the node rather than only by the validation scorer: it is the one exact check
        # the D6 path has, and a Lux/M4 closure is the newest code on it.
        dQ_run = Array(data.dQ)
        nchk = min(nwarm, nstep_run)
        warm_identical = view(dQ_run, :, 1:nchk) == view(dQ_warm, :, 1:nchk)
        warm_identical || error("member $member: dQ[:, 1:$nchk] is NOT bit-identical to the " *
                                "package's dQ_warm -- the warm-up replay is broken")
        gc = gate_census(view(dQ_run, :, 1:nstep_run), nwarm)
        # 🔑 D6_PAIR_WITH: where does this run first leave the earlier one? For a gate-off rerun of a
        # gated member the answer must be the original's first firing (`pair_expected`, a column);
        # anything earlier means the rerun does not reproduce the original (software or hardware
        # drift), and the pair is not common-random-numbers. Recorded, not raised: it is a result.
        pair_meta = (;)
        if pair_dQ !== nothing
            pfd = first_diff_col(view(dQ_run, :, 1:nstep_run), pair_dQ)
            pgc = gate_census(pair_dQ, nwarm)
            # a rerun at the original's own setting (gate on, the fallback pair) must be identical
            pexp = (gate == RikFlow.TURBULENCE_GATE || pgc.first_lead == 0) ? 0 : nwarm + pgc.first_lead
            # with noise on the initial history the runs part at the first forecast step, and not before
            hn == "on" && (pexp = nwarm + 1)
            pair_meta = (; paired_with = abspath(pdir), pair_first_diff = pfd, pair_expected = pexp,
                         pair_ok = pfd == pexp)
        end

        # 🔴 TRUNCATE `dQ` AND `tau`. `allocate_arrays_outputs` builds them as
        # `Array{T}(undef, N_qois, nstep)` -- **uninitialised**, not zeros -- so on a short run the
        # tail past `nstep_run` is whatever was in that memory. Writing it would hand every consumer
        # garbage that looks like data: a clamp census would read it as firings, a spectrum as
        # content. `q` needs no truncation (`push!`-based) but is sliced too, so the three arrays
        # cannot drift apart.
        jldsave(out; q = Array(data.q)[:, 1:(nstep_run + 1)],
                dQ = Array(data.dQ)[:, 1:nstep_run], tau = Array(data.tau)[:, 1:nstep_run],
                k, n_k, t_k, ordinal, member, seed, ou_advance = n_k, validation,
                nwarm, nlead, M, model = abspath(mdl), closure = string(cl), hist_len,
                hist_var, model_name,
                # 🔑 The partition (plan §7) and the IC filter, recorded per file: the scorer
                # refuses a directory whose members disagree on `block` (`d6_run_identity`).
                block, ic_block = string(ic_block(t_k)), ic_set = string(get(pkg, "set", "scored")),
                ic_filter_label = filt.label,
                ic_tmin = filt.tmin, ic_tmax = filt.tmax, ic_stride = filt.stride,
                # 🔴 The turbulence-gate census, the same statistic for every closure (#59/#65):
                # identically-zero forecast `dQ` columns. `gate_threshold` is NaN for the DDN,
                # which has no gate by decision (#65).
                gate_threshold = cl === :ddn ? NaN : cl === :lrs ? gate : RikFlow.TURBULENCE_GATE,
                gate_nfired = gc.nfired, gate_first_lead = gc.first_lead,
                warm_identical, lstm_meta..., ar_meta..., pair_meta...,
                # noise on the initial history (D6_HIST_NOISE; "off" for every run before 2026-11-11)
                hist_noise = hn, hist_noise_seed = (cl === :lrs && hn == "on") ? hist_noise_seed(seed) : UInt64(0),
                hist_eta = (cl === :lrs && hn != "off") ? sampler.hist_eta : zeros(0, 0),
                # 🔑 `diverged` is the flag every consumer must branch on; `nstep` says where it
                # stopped. A complete member carries `diverged = false` and `nstep = nt`, so the
                # keys exist unconditionally and no reader needs a `haskey` fallback.
                diverged, nstep = nstep_run,
                tsim, Δt, wall_seconds = wall,
                julia = string(VERSION), device = gpu ? "cuda" : "cpu", written = string(now()))

        push!(walls, wall)
        diverged && push!(diverged_members, member)
        @printf("  member %2d/%d: %.1f s, q0 median rel %.1e, warm-up dQ bit-identical, gate %d/%d, %.0f kB%s\n",
                member, M, wall, chk.median_rel, gc.nfired, gc.nsteps, filesize(out) / 1024,
                diverged ? @sprintf("  🔴 partial, %d/%d steps", nstep_run, nt) : "")
        isempty(pair_meta) || @printf("               paired: first differing dQ column %d, expected %d -- %s\n",
                                      pair_meta.pair_first_diff, pair_meta.pair_expected,
                                      pair_meta.pair_ok ? "OK" : "🔴 MISMATCH (not a CRN pair)")
        flush(stdout)
    end

    total = time() - t_all
    @printf("done: ordinal %d (k = %d), %d members in %.1f s (%.1f s/member)\n",
            ordinal, k, M, total, total / M)

    # 🔴 Metric #16, per IC, printed where the operator will see it. A run that says nothing about
    # divergence is indistinguishable from one that had none, which is how the LinReg1 failures
    # went unnoticed until the SLURM logs were read.
    if isempty(diverged_members)
        println("  stability: all $M members completed $nt steps")
    else
        @printf("  🔴 stability: %d of %d members DIVERGED (members %s)\n",
                length(diverged_members), M, join(diverged_members, ", "))
        println("     their files carry `diverged = true` and a truncated trajectory; the scorer ",
                "drops them from the ensemble and counts them as metric #16")
    end

    # 🔴 Cost reporting, and why it is not `total / (M * tsim)`.
    #
    # Member 1 pays the whole solver + TO compilation, once per Julia process. Measured on Snellius
    # 2026-09-10 (gpu_a100, 400 steps, M = 1): wall 62.6 s of which only ~3.6 s was stepping --
    # `itertime` fell 0.013 -> 0.29 -> 0.057 -> 0.009 -> **0.0089** s/step as it warmed up. So the
    # naive `wall / tsim` read **62.55 s/TU** against a true steady rate of **3.56 s/TU**: a factor
    # 18 on the one number the handoff asks you to record, and worst exactly on the short runs
    # people do first. plan P2's own 5.8 s/TU smoke figure has the same defect.
    #
    # So: quote the **median over members 2..M** as the rate, because those pay no compilation, and
    # report member 1 separately as the per-task constant. With M = 1 there is no such member and
    # the script says so rather than printing a number that would be wrong.
    if length(walls) > 1
        steady = sort(walls[2:end])[cld(length(walls) - 1, 2)]
        @printf("  compile+first member %.1f s (per array task, once) · steady %.1f s/member = %.3f s/TU\n",
               walls[1], steady, steady / tsim)
        @printf("  ⚠️  write the STEADY %.3f s/TU into handoff_p2c_d6.md section 2, not the\n",
                steady / tsim)
        @printf("      first-member figure. plan's two SBU figures differ by 10x; the SBU rate for\n")
        @printf("      this partition has to come from Snellius accounting, not from either of them.\n")
    elseif !isempty(walls)
        @printf("  ⚠️  M = 1, so this run is all compilation: %.1f s wall is NOT a rate. Re-run\n",
                walls[1])
        @printf("      with M > 1, or read the steady `itertime` off the solver's own log.\n")
    end
    flush(stdout)
    return nothing
end

"""
    lrs_ar_record(mdl)

`(; ar_order, ar_phi)` of a `LinReg` file: `ar_order = 0` and an empty `ar_phi` for a white
residual (no `"ar_phi"` key, every pre-2026-09-28 file), else the file's AR coefficients
(`p × n_qoi`, see `RikFlow.LinReg`).
"""
function lrs_ar_record(mdl)
    phi = jldopen(mdl, "r") do f
        haskey(f, "ar_phi") ? Matrix{Float64}(f["ar_phi"]) : zeros(0, 0)
    end
    return (; ar_order = size(phi, 1), ar_phi = phi)
end

"""
    selected_ordinals(filt = ic_filter_from_env(); dir = ic_dir())

The scored ordinals the IC filter keeps, read off the manifest's own IC times (which `load_ic`
cross-checks against each package). Every ordinal when the filter is inactive.
"""
function selected_ordinals(filt = ic_filter_from_env(); dir = ic_dir())
    man = load(manifest_path(dir))
    return ic_subset(man["t"], filt), man
end

"""
    main(args = ARGS)

`<ordinal>` runs one IC (skipping it, with a message, when the IC filter excludes it); `--all` runs
every selected ordinal in this process, so the solver compiles once (the desktop mini-D6);
`--list` prints the selection and stops.
"""
function main(args = ARGS)
    isempty(args) && error("usage: run_d6.jl <ordinal>[,<ordinal>...] | --all | --list | --only   (ordinal 1..K is the " *
                           "array task id; 0 = the validation IC, fields[1] of the record)")
    filt = ic_filter_from_env()
    if args[1] in ("--all", "--list")
        ords, man = selected_ordinals(filt)
        @printf("IC filter %s: %d of %d ordinals, t in [%g, %g] TU, stride %d\n",
                filt.active ? filt.label : "(none)", length(ords), man["K"], filt.tmin,
                filt.tmax, filt.stride)
        isempty(ords) || @printf("  ordinals %s\n  k        %s\n  t [TU]   %s\n",
                                 join(ords, ","), join(man["k"][ords], ","),
                                 join(man["t"][ords], ","))
        flush(stdout)
        args[1] == "--list" && return ords
        isempty(ords) && error("the IC filter selects no ordinal")
        for o in ords
            run_ic(o; filt)
        end
        return ords
    end
    # 🔑 `<o1>,<o2>,...` (2026-10-06, Rik: several ICs per Snellius task): the listed ordinals in
    # this process, one after another, each exactly as its own single-ordinal task would run it --
    # same filter check, seeds, warm-up check and skip of existing members -- so the solver compiles
    # once per task instead of once per IC (~1-2 min of start-up each, billed at 192 SBU per
    # job-hour on gpu_h100). `batch_scripts/run_d6_packed.sh` hands each array task its slice. A
    # single ordinal is the one-element list, so the old call is unchanged.
    done = Int[]
    ordinals = if args[1] == "--only"
        # 🔑 The ordinals of the ICs named in D6_ONLY (2026-10-13), in manifest order.
        subset = only_members()
        subset === nothing && error("--only needs D6_ONLY")
        man = load(manifest_path(ic_dir()))
        missing_k = setdiff(keys(subset), man["k"])
        isempty(missing_k) || error("D6_ONLY names k = $(sort(collect(missing_k))), not in the manifest")
        o = findall(in(keys(subset)), man["k"])
        @printf("--only: %d ICs, %d members; ordinals %s\n", length(o), sum(length, values(subset)),
                join(o, ","))
        o
    else
        parse.(Int, split(args[1], ","))
    end
    for ordinal in ordinals
        if ordinal != 0 && filt.active
            ords, man = selected_ordinals(filt)
            if !(ordinal in ords)
                @printf("ordinal %d (k = %d, t = %.2f TU) is outside the IC filter %s -- skipped\n",
                        ordinal, man["k"][ordinal], man["t"][ordinal], filt.label)
                flush(stdout)
                continue
            end
        end
        run_ic(ordinal; filt)
        push!(done, ordinal)
    end
    return done
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
