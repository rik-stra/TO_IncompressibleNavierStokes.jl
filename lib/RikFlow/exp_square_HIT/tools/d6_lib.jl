# D6's closure layer -- what `tools/run_d6.jl` deploys for `D6_CLOSURE=lstm`, in a file the offline
# suite can load.
#
# 🔑 Why a separate file: `run_d6.jl` loads CUDA and IncompressibleNavierStokes, which the offline
# suite (`test/Project.toml`) deliberately cannot, so nothing inside the driver is ever exercised
# locally (gotcha #47). Everything here is stdlib + JLD2 and refers to `StochLSTM`,
# `load_stochlstm` and `get_next_item_timeseries` by their bare names: in the driver they come from
# `using RikFlow`, in `test/test_d6_lstm.jl` from the bare `ts_*.jl` includes. The same code runs in
# both, which is the point.
#
# ⚠️ The deployed M4 closure is stdlib (`src/ts_lstm_online.jl`); **Lux is not needed to forecast**,
# only to train. So the driver runs under `--project=lib/RikFlow` for every closure, LSTM included --
# see RUNBOOK.md, "Running a StochLSTM (M4) fit".

using Random
using JLD2
using LinearAlgebra: cholesky, Symmetric     # hist_noise_eta

"The closures `run_d6.jl` can deploy."
const D6_CLOSURES = (:lrs, :ddn, :lstm)

"""
    parse_closure(s) -> Symbol

`D6_CLOSURE`'s value as one of `D6_CLOSURES`. `stochlstm` and `m4` are accepted for `lstm`.
"""
function parse_closure(s::AbstractString)
    c = lowercase(strip(s))
    c in ("stochlstm", "m4") && (c = "lstm")
    Symbol(c) in D6_CLOSURES ||
        error("D6_CLOSURE must be one of $(join(D6_CLOSURES, ", ")) (or stochlstm/m4); got $(repr(s))")
    return Symbol(c)
end

"""
    deploy_seed_for(dir; spec = get(ENV, "RIKFLOW_DEPLOY_SEED", "1")) -> Int

Which fitted seed of the M4 fit directory `dir` goes online. **Seed 1 by default**: the paper fixes
"the coupled runs use the first seed" in advance (Rik, 2026-10-06; paper review D). `spec` may name
another seed, or be `median` for the old S6 rule (`seed_summary.jld2`'s `median_seed`, which must
then exist). `12_online_StochLSTM.jl` and `analysis/postrun_lstm.jl` apply the same rule.
"""
function deploy_seed_for(dir::AbstractString; spec::AbstractString = get(ENV, "RIKFLOW_DEPLOY_SEED", "1"))
    s = lowercase(strip(spec))
    if s == "median"
        summary = joinpath(dir, "seed_summary.jld2")
        isfile(summary) || error("RIKFLOW_DEPLOY_SEED=median, but $dir has no seed_summary.jld2")
        return Int(load(summary, "median_seed"))
    end
    seed = tryparse(Int, s)
    (seed === nothing || seed < 1) && error("RIKFLOW_DEPLOY_SEED must be a seed >= 1 or `median`; got $(repr(spec))")
    return seed
end

"""
    resolve_lstm_model(spec; root) -> (; file, dir, deploy_seed, name)

Where the M4 fit named by `spec` (`D6_MODEL`) lives, resolved the way `12_online_StochLSTM.jl`
does it:

  * a **directory** (absolute, relative to the working directory, or relative to `root` =
    `exp_square_HIT/output/TO_LSTM`, e.g. `diag/r3_lin_sd_h2`): the fit is
    `StochLSTM_seed<s>.jld2` with `s = deploy_seed_for(dir)`: **seed 1** by default, the paper's
    rule fixed in advance (2026-10-06; it was the `seed_summary.jld2` `median_seed`, S6), another
    seed with `RIKFLOW_DEPLOY_SEED=<s>`, or the median with `RIKFLOW_DEPLOY_SEED=median`;
  * a **file**: deployed as is; the seed is read off a `StochLSTM_seed<s>.jld2` name, else 0.

`name` is the directory relative to `root` when it is under it (`diag/r3_lin_sd_h2`), else its
basename. It is what the output files record as `model_name` and what `d6_run_identity` compares.
"""
function resolve_lstm_model(spec::AbstractString; root::AbstractString)
    s = strip(spec)
    isempty(s) && error("D6_CLOSURE=lstm needs D6_MODEL: a fit directory under $root " *
                        "(e.g. diag/r3_lin_sd_h2) or a StochLSTM_seed<s>.jld2 file")
    # `normpath`: on Windows `joinpath(root, "diag/fitA")` keeps the '/', so without it `file`
    # and `dir` carry mixed separators and compare unequal to the same path built by `joinpath`
    p = normpath(ispath(s) ? abspath(s) : joinpath(root, s))
    ispath(p) || error("D6_MODEL = $(repr(s)) is neither a path nor a directory under $root")
    if isdir(p)
        dir = rstrip(p, ['/', '\\'])
        deploy_seed = deploy_seed_for(dir)
        file = joinpath(dir, "StochLSTM_seed$(deploy_seed).jld2")
        isfile(file) || error("no fitted model at $file; $dir holds " *
                              join(filter(f -> endswith(f, ".jld2"), readdir(dir)), ", "))
    else
        file = p
        dir = dirname(p)
        m = match(r"StochLSTM_seed(\d+)\.jld2$", basename(p))
        deploy_seed = m === nothing ? 0 : parse(Int, m[1])
    end
    # `name` is written into D6 output, so it uses '/' on every platform
    rroot = rstrip(normpath(abspath(root)), ['/', '\\'])
    name = startswith(dir, rroot * Base.Filesystem.path_separator) ?
           replace(relpath(dir, rroot), '\\' => '/') : basename(dir)
    return (; file, dir, deploy_seed, name)
end

"""
    lstm_record(fit) -> NamedTuple

What the output file records about a deployed M4 fit, beside `model`/`model_name`: the
architecture, the target, and which of the deploy-time scaling knobs (`noise_scale`, `dq_offset`,
`offset_ref`, `eta_ar`, `emission_scale`, `input_map`) the fit carries. The knobs live in the fit's
`scaling` and are applied by `StochLSTM` itself, so D6 deploys a calibrated or coloured fit exactly
as `12_online_StochLSTM.jl` does, with no environment variable in between.

Also the emission noise model shared with `LinReg` (2026-10-23, step 3a; `ts_noise.jl`): `lstm_noise`
("white", "ar(p = <p>)", "powerlaw", or both joined by " + "), `lstm_ar_phi` (`p × N_Q`, empty without
an AR) and `lstm_scale_beta` (`N_Q`, empty without a power-law scale), so a run's file says which
residual it drew (WORKFLOW GATE 3).
"""
function lstm_record(fit)
    sc = fit.scaling
    knobs = [string(k) for k in (:noise_scale, :dq_offset, :offset_ref, :eta_ar, :emission_scale,
                                 :input_map) if hasproperty(sc, k)]
    noise = String[]
    hasproperty(sc, :ar_phi) && push!(noise, "ar(p = $(size(sc.ar_phi, 1)))")
    hasproperty(sc, :scale_beta) && push!(noise, "powerlaw")
    return (; lstm_arch = string(fit.spec.arch), lstm_emission = string(fit.spec.emission),
            lstm_window = fit.spec.window, lstm_skip = fit.spec.skip,
            lstm_target = string(hasproperty(sc, :target) ? sc.target : :q),
            lstm_knobs = join(knobs, ","),
            lstm_noise = isempty(noise) ? "white" : join(noise, " + "),
            lstm_ar_phi = hasproperty(sc, :ar_phi) ? Matrix{Float64}(sc.ar_phi) : zeros(0, 0),
            lstm_scale_beta = hasproperty(sc, :scale_beta) ? Vector{Float64}(vec(sc.scale_beta)) : Float64[])
end

"""
    make_lstm_sampler(fit, dQ_warm, seed; gate)

The M4 closure for one D6 member, under the same contract as `LinReg` in `run_d6.jl`:

  * **the same `dQ_warm`**, replayed verbatim for `size(dQ_warm, 2)` steps and returned
    **unconverted** -- the validation gate is `dQ[:, 1:nwarm]` bit-identity (#48). `StochLSTM` is
    CPU-side, so it is handed a host `Array` of the package's own element type, not `ArrayType{T}`;
  * **the member seed** `Xoshiro(seed)`, and the replay draws nothing from it (V38/V42), so a member
    seed means the same thing as for `LinReg` and `MVG_sampler`;
  * 🔴 **the turbulence gate, passed explicitly.** `gate` must be `RikFlow.TURBULENCE_GATE`, the
    constant `LinReg`'s four gate sites read. `StochLSTM` applies it at the same point `LinReg`
    does -- on the final correction, after the output map, before the step is pushed into the
    history -- and not during the replay, again as `LinReg`. Passing it rather than relying on the
    constructor's `1e-2` default keeps one number in one place (gotchas #59/#65: the DDN lacked
    the gate and that confounded `results.md` §4c).

Returns the `StochLSTM`. `tie_noise` stays at its default `true`; the untied variant is a
diagnostic ablation and is not deployable through D6.
"""
function make_lstm_sampler(fit, dQ_warm::AbstractMatrix, seed::Integer; gate::Real)
    fit.spec.hist.n_qoi == size(dQ_warm, 1) ||
        error("the M4 fit has N_Q = $(fit.spec.hist.n_qoi) but the IC package's warm-up has " *
              "$(size(dQ_warm, 1)) rows")
    return StochLSTM(fit.spec, fit.weights, fit.scaling; spinnup_data = Array(dQ_warm),
                     rng = Xoshiro(seed), gate)
end

"""
    gate_census(dQ, nwarm) -> (; nfired, nsteps, first_lead)

How often the turbulence gate fired over the forecast, counted exactly as `score_d6.jl`'s
`clamp_report` and `m4_screen.jl` count it: a forecast column of `dQ` that is **identically zero**.
Both `LinReg` and `StochLSTM` gate by `dQ .= 0` on the whole vector, so the census means the same
thing for either closure. The replayed warm-up (`1:nwarm`) is excluded. `first_lead` is the lead
(steps past the warm-up) of the first firing, `0` if none.
"""
function gate_census(dQ::AbstractMatrix, nwarm::Integer)
    nfired, first_lead = 0, 0
    for c in (nwarm + 1):size(dQ, 2)
        if all(iszero, view(dQ, :, c))
            nfired += 1
            first_lead == 0 && (first_lead = c - nwarm)
        end
    end
    return (; nfired, nsteps = max(size(dQ, 2) - nwarm, 0), first_lead)
end

"""
    only_members(s = get(ENV, "D6_ONLY", "")) -> Union{Nothing, Dict{Int,Set{Int}}}

`D6_ONLY` (`k:member` pairs, comma-separated; `k` the field index) parsed as `k => members`;
`nothing` when unset, i.e. run every member (2026-10-13, the gate-off rerun of the members that
fired).
"""
function only_members(s::AbstractString = get(ENV, "D6_ONLY", ""))
    s = strip(s)
    isempty(s) && return nothing
    d = Dict{Int,Set{Int}}()
    for tok in split(s, ',')
        m = match(r"^\s*(\d+):(\d+)\s*$", tok)
        m === nothing && error("D6_ONLY token $(repr(tok)): expected `k:member`")
        push!(get!(d, parse(Int, m[1]), Set{Int}()), parse(Int, m[2]))
    end
    return d
end

"""
    first_diff_col(a, b) -> Int

First column where `a` and `b` differ, bitwise and NaN-safe (`isequal`), over their common width;
`0` if none, `1` if the row counts differ. `run_d6.jl`'s `D6_PAIR_WITH` check: a gate-off rerun of a
gated member must first differ at the original's first firing.
"""
function first_diff_col(a::AbstractMatrix, b::AbstractMatrix)
    size(a, 1) == size(b, 1) || return 1
    for c in 1:min(size(a, 2), size(b, 2))
        isequal(view(a, :, c), view(b, :, c)) || return c
    end
    return 0
end

"""
    check_out_dir(od, identity)

Refuse to write into `od` if it already holds D6 members of a different experiment (closure, model,
block or forecast length; see `d6_run_identity`). The scorer refuses such a directory too, but only
after the GPU time is spent.
"""
function check_out_dir(od::AbstractString, identity)
    isdir(od) || return nothing
    pat = r"^d6_online_ic\d+_m\d+\.jld2$"
    for f in readdir(od)
        occursin(pat, f) || continue
        other = d6_run_identity(load(joinpath(od, f)))
        other == identity || error(
            "D6_OUT = $od already holds members of a different experiment: $f is $other, this " *
            "run is $identity. One directory per closure, model, block and N_LEAD -- the " *
            "scorer's glob would pool them.")
        return nothing               # one file suffices: the directory was checked when it was written
    end
    return nothing
end

# --------------------------------------------------------------------------------------------
# Noise on the initial history (2026-11-11, card analysis/cards/histnoise.md): at the end of the
# replay each LinReg member's history window gets independent draws N(0, Σ), as in training
# (paper Eq. window noise); `LinReg`'s `hist_eta` puts them there, never on the LES state.
# --------------------------------------------------------------------------------------------

"""
    hist_noise_mode() -> "off" | "on" | "zero"

`D6_HIST_NOISE`: `off` (default, the clean start), `on` (draws N(0, Σ) on the initial history) or
`zero` (the same code path with Σ = 0, which must reproduce the clean run bit for bit).
"""
function hist_noise_mode()
    s = lowercase(strip(get(ENV, "D6_HIST_NOISE", "off")))
    s in ("off", "on", "zero") || error("D6_HIST_NOISE must be off, on or zero; got $(repr(s))")
    return String(s)
end

"""
    hist_noise_seed(seed) -> UInt64

The seed of a member's history draws, from its own model seed: a separate stream, so the closure's
`Xoshiro(seed)` is not consumed and the member keeps its clean partner's draws step for step.
"""
hist_noise_seed(seed::Integer) = hash((:d6_hist_noise, UInt64(seed)))

"""
    hist_noise_eta(Sigma, osg, h, rng) -> nq × h

Raw window draws η^{n-j} (column j, the newest first), η ~ N(0, D Σ D): `Sigma` the residual
covariance in the scaled output units (the closure's `stoch_distr`, which is also its training Σ for
the noise-trained closures), `osg` the output sds (D), exactly as training's `eta_from`
(`tools/step3_innoise.jl`) with one window.
"""
function hist_noise_eta(Sigma::AbstractMatrix, osg::AbstractVector, h::Integer, rng)
    nq = length(osg)
    size(Sigma) == (nq, nq) || error("hist_noise_eta: Sigma is $(size(Sigma)), osg has $nq entries")
    S = Matrix{Float64}(Sigma)
    L = Matrix(cholesky(Symmetric((S + S') / 2)).L)
    return Float64.(osg) .* (L * randn(rng, nq, h))
end
