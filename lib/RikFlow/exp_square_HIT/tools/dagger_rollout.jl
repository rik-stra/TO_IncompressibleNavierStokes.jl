# DAgger rollouts for k1 (step-4 card, "DAgger on k1"; Rik, 2026-11-16: "Yes, use rollouts"): short coupled runs of a
# deployed StochLSTM closure from the tracked record's saved fields inside the training window, each step labelled by
# TO tracking, the expert.
#
# Per member: the field at step n_k (`data_track.fields[k]`, k = 4 t_k + 1), the reference's OU forcing advanced n_k
# steps (`ou_advance`, as D6), `nwarm` recorded corrections replayed (as D6: the closure's `spinnup_data`), then `hmax`
# free steps on the closure. After EVERY solver step (warm-up included), before the closure's correction:
#   1. the expert on a COPY of the field: TO's tracking correction for the reference, `dQ_req = q_ref − q*` (TRACK_REF,
#      `to_sgs_term`, the reference read from column n_k + n + 1 at step n), applied to the copy; its QoIs `q_trk`;
#   2. the closure's own correction on the field, exactly as `TOMethod` (`to_sgs_term` in ONLINE mode).
# The training target of a rollout step is the REALIZED tracking correction `q_trk − q*`, the record's own target
# convention (`q[:, c+1] − q_star[:, c]`, step3_data.jl); the request `dQ_req` is kept as a diagnostic. On the record
# the two differ by +0.52 / +0.32 ‰ of the level per step in Z/E[16,32] (the tracking error), so they are not mixed.
#
# Checks, per member, over the replayed warm-up (the run follows the record there):
#   * the applied correction is bit-identical to the record's dQ (as D6's gate);
#   * the expert's request equals the record's dQ, and `q_trk` the record's q, to the LES's reproducibility (printed;
#     an error above 1e-6 relative, median over the QoIs);
#   * the run's q at t = 0 is the record's column n_k + 1.
#
# Usage (from exp_square_HIT/, `--project` = lib/RikFlow; the GPU if CUDA works, else the host):
#   julia --project tools/dagger_rollout.jl <closure: StochLSTM_seed<s>.jld2 or its dir> <out dir> [key=value ...]
#     iter=1           the DAgger iteration (enters the member seeds)
#     tmin=1.0 tmax=9.25 tstep=0.25   start times t_k (TU; saved fields every 0.25 TU)
#     members=4  nwarm=20  hmax=200
#     only=<k,...>     run only these field indices (e.g. a smoke)
# One file per start: `<out>/dagger_k<k>.jld2` (all members); existing files are skipped.

using Random, JLD2, Printf, Dates, Statistics, SHA
using RikFlow, IncompressibleNavierStokes, CUDA
const RF = RikFlow
const INS = IncompressibleNavierStokes

const EXP_DIR = normpath(joinpath(@__DIR__, ".."))
const TRACK_FILE = get(ENV, "RIKFLOW_TRACK_FILE",
                       joinpath(EXP_DIR, "output", "data_track_dns512_les64_Re2000.0_tsim100.0_f64_lmwray3.jld2"))
const REF_QOIS = get(ENV, "RIKFLOW_REF_QOIS", normpath(joinpath(EXP_DIR, "..", "analysis", "data",
                                                                 "hf_reference_new_tsim100.0_f64_lmwray3_qois.jld2")))
const FIELD_STRIDE = 100
const FIELD_DT = 0.25

# --- the method: the closure's TO step, with the expert evaluated on a copy first ---------------------------------
struct DaggerTO{T,R,S,U} <: INS.AbstractODEMethod{T}
    rk_method::R
    to_setup::S          # the closure, ONLINE
    trk_setup::U         # TO tracking on the reference, TRACK_REF (own outputs: q_star, dQ = request, tau)
    q_trk::Matrix{Float64}
    DaggerTO(; rk_method, to_setup, trk_setup, nstep) =
        new{RF._method_eltype(rk_method),typeof(rk_method),typeof(to_setup),typeof(trk_setup)}(
            rk_method, to_setup, trk_setup, fill(NaN, trk_setup.N_qois, nstep))
end
INS.create_stepper(m::DaggerTO; setup, psolver, state, t, n = 0) =
    INS.create_stepper(m.rk_method; setup, psolver, state, t, n)
INS.get_cache(m::DaggerTO, state, setup) = INS.get_cache(m.rk_method, state, setup)

function add_sgs!(u, sgs, setup, t)
    for a in 1:setup.dimension()
        u[RF.select_physical_fourier_points(a, setup), a] .+= sgs[:, :, :, a]
    end
    INS.apply_bc_u!(u, t, setup)
    return u
end

function INS.timestep!(m::DaggerTO, force!, stepper, Δt; params = nothing, ode_cache, force_cache)
    (; setup) = stepper
    stepper = INS.timestep!(m.rk_method, force!, stepper, Δt; params, ode_cache, force_cache)
    u = stepper.state.u
    # 1. the expert, on a copy
    ut = copy(u)
    add_sgs!(ut, RF.to_sgs_term(ut, setup, m.trk_setup, stepper), setup, stepper.t)
    uh = RF.get_u_hat(ut, setup, m.trk_setup)
    m.q_trk[:, stepper.n] = Array(RF.compute_QoI(uh, RF.get_w_hat_from_u_hat(uh, m.trk_setup), m.trk_setup, setup))
    # 2. the closure, as TOMethod
    add_sgs!(u, RF.to_sgs_term(u, setup, m.to_setup, stepper), setup, stepper.t)
    return stepper
end

# --- one member: `online_sgs` with the method above -----------------------------------------------------------------
function run_member(; ustart, sampler, qref_slice, n_k, nt, p, ArrayType, backend)
    T = typeof(p.Re)
    Δt = T(p.Δt)
    tsim = nt * Δt
    setup = rf_setup(; x = ntuple(α -> LinRange(p.lims[α]..., p.nles[1][α] + 1), p.D), p.Re, ArrayType, backend)
    force_cache = ou_force_cache(setup; p.ou_bodyforce...)
    p.ou_bodyforce.freeze == 1 || error("ou_advance needs freeze = 1")
    OU_advance!(; force_cache.ou_setup, Δt, n = n_k)
    to_setup = RF.TO_Setup(; p.qois, to_mode = :ONLINE, time_series_method = sampler, ArrayType, setup, nstep = nt)
    trk_setup = RF.TO_Setup(; p.qois, to_mode = :TRACK_REF, time_series_method = Reference_reader(qref_slice),
                            ArrayType, setup, nstep = nt)
    method = DaggerTO(; rk_method = LMWray3(; T), to_setup, trk_setup, nstep = nt)
    (; u, t), outputs = solve_unsteady(; setup, start = (; u = ustart), force! = ou_navierstokes!, force_cache,
        params = rf_params(setup), method, tlims = (T(0), tsim), Δt, psolver = psolver_spectral(setup),
        processors = (; qoihist = RF.qoisaver(; setup, to_setup, nupdate = 1, nans_detected = force_cache.nans_detected)))
    q = stack(outputs.qoihist)
    return (; q, dQ = copy(to_setup.outputs.dQ), q_star = copy(trk_setup.outputs.q_star),
            dQ_req = copy(trk_setup.outputs.dQ), q_trk = copy(method.q_trk))
end

medrel(a, b) = median(abs.(a .- b) ./ max.(abs.(b), floatmin(Float64)); dims = 1)

function main(args = ARGS)
    length(args) >= 2 || error("usage: dagger_rollout.jl <closure file or dir> <out dir> [key=value ...]")
    cf = args[1]; isdir(cf) && (cf = joinpath(cf, "StochLSTM_seed1.jld2"))
    isfile(cf) || error("no closure at $cf")
    od = args[2]
    kv = Dict(split(a, "=")[1] => split(a, "=")[2] for a in args[3:end])
    iter = parse(Int, get(kv, "iter", "1"))
    tmin, tmax, tstep = (parse(Float64, get(kv, k, d)) for (k, d) in (("tmin", "1.0"), ("tmax", "9.25"), ("tstep", "0.25")))
    M, nwarm, hmax = (parse(Int, get(kv, k, d)) for (k, d) in (("members", "4"), ("nwarm", "20"), ("hmax", "200")))
    nt = nwarm + hmax
    ks = haskey(kv, "only") ? parse.(Int, split(kv["only"], ",")) :
         [round(Int, t / FIELD_DT) + 1 for t in tmin:tstep:tmax]
    gpu = CUDA.functional()
    ArrayType, backend = gpu ? (CuArray, CUDABackend()) : (Array, IncompressibleNavierStokes.CPU())
    fit = load_stochlstm(cf)
    W = fit.spec.window
    nwarm >= max(W - 1, fit.spec.hist.h) || error("nwarm = $nwarm is shorter than the closure's window")
    csha = bytes2hex(open(sha256, cf))
    @printf("DAgger rollouts, iteration %d: closure %s (sha256 %s…), %s\n", iter, cf, csha[1:12], gpu ? "GPU" : "CPU")
    @printf("  %d starts (k %d … %d), %d members, nwarm %d + hmax %d steps\n", length(ks), ks[1], ks[end], M, nwarm, hmax)
    flush(stdout)
    qref = Float64.(load(REF_QOIS, "q_ref"))
    @printf("reading %s …\n", basename(TRACK_FILE)); flush(stdout)
    d, ptrack = jldopen(io -> (io["data_track"], io["params_track"]), TRACK_FILE, "r")
    p = (; ptrack.D, ptrack.Re, ptrack.lims, ptrack.qois, ptrack.nles, ptrack.Δt, ptrack.ou_bodyforce)
    maximum(abs, d.dQ .- (qref[:, 2:end] .- d.q_star)) == 0 ||
        error("the record's dQ is not q_ref[:, c+1] − q*[:, c]: the reference file is not the tracked one")
    mkpath(od)
    for k in ks
        out = joinpath(od, "dagger_k$(k).jld2")
        isfile(out) && (println("  k $k: exists, skipping"); continue)
        f = d.fields[k]
        n_k = f.n
        n_k == FIELD_STRIDE * (k - 1) || error("field k = $k is at step $n_k")
        n_k + nt + 1 <= size(qref, 2) || error("k = $k runs past the reference")
        dQ_warm = Float64.(d.dQ[:, n_k .+ (1:nwarm)])
        qslice = qref[:, (n_k + 1):(n_k + nt + 1)]           # Reference_reader starts at its column 2 = step n_k + 1
        res = Vector{Any}(undef, M)
        seeds = [hash((:dagger, iter, k, m)) for m in 1:M]
        t0 = time()
        for m in 1:M
            sampler = StochLSTM(fit.spec, fit.weights, fit.scaling; spinnup_data = dQ_warm,
                                rng = Xoshiro(seeds[m]), gate = RF.TURBULENCE_GATE)
            r = run_member(; ustart = ArrayType(Float64.(f.u)), sampler, qref_slice = qslice, n_k, nt, p, ArrayType, backend)
            ns = size(r.q, 2) - 1
            # the checks over the replayed warm-up
            w = 1:min(nwarm, ns)
            r.dQ[:, w] == dQ_warm[:, w] || error("k $k member $m: the warm-up correction is not the record's")
            e0 = maximum(medrel(r.q[:, 1:1], d.q[:, n_k + 1:n_k + 1]))
            ereq = maximum(medrel(r.dQ_req[:, w], d.dQ[:, n_k .+ w]))   # median over QoIs, max over steps
            etrk = maximum(medrel(r.q_trk[:, w], d.q[:, n_k .+ w .+ 1]))
            (e0 < 1e-6 && etrk < 1e-6) || error(@sprintf("k %d member %d: off the record in the warm-up: q0 %.1e, q_trk %.1e", k, m, e0, etrk))
            m == 1 && @printf("  k %d (t %.2f): warm-up vs record, median-over-QoI rel. diff: q0 %.1e, q_trk %.1e, request/dQ %.1e\n",
                              k, n_k * p.Δt, e0, etrk, ereq)
            res[m] = (; r..., nstep = ns, diverged = ns < nt)
        end
        jldsave(out; q = [x.q for x in res], dQ = [x.dQ for x in res], q_star = [x.q_star for x in res],
                dQ_req = [x.dQ_req for x in res], q_trk = [x.q_trk for x in res], nstep = [x.nstep for x in res],
                diverged = [x.diverged for x in res], seeds, k, n_k, t_k = n_k * p.Δt, nwarm, hmax, iter,
                closure = abspath(cf), closure_sha256 = csha, device = gpu ? "cuda" : "cpu",
                julia = string(VERSION), written = string(now()))
        @printf("  k %d: %d members in %.1f s%s\n", k, M, time() - t0,
                any(x -> x.diverged, res) ? "  🔴 diverged: $(findall(x -> x.diverged, res))" : "")
        flush(stdout)
    end
    println("done ", now())
end

main()
