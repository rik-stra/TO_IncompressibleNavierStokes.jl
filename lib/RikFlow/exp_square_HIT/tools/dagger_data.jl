# DAgger rollout rows for `cnn_mean_fit.jl` (step-4 card, "DAgger on k1"; included by it when RIKFLOW_CNN_DAGGER is set,
# after the record's rows, the input map P and the skip are defined).
#
# RIKFLOW_CNN_DAGGER = <dir>[,<dir>...]: rollout directories (absolute, or under TO_LSTM) of `tools/dagger_rollout.jl`,
# every `dagger_k<k>.jld2` in them, aggregated. RIKFLOW_CNN_DAGGER_H (default 200): the free steps used per rollout
# (leads 1..H). RIKFLOW_CNN_DAGGER_RHO (default 1): the rollout term's weight against the record's, each a mean over its
# batch. RIKFLOW_CNN_DAGGER_Q (default 0.999): the deviation rule's quantile.
#
# A rollout row is built exactly as a record row, from what the deployed closure saw: its history holds q^m = q*^m + dQ^m
# (the correction it applied) and q*^m, so the pseudo-record `q[:, m+1] = q*[:, m] + dQ[:, m]`, `q_star[:, m] = q*[:, m]`
# goes through the record's own `build_history`, input map P and the skip LinReg's regressor. The target is the REALIZED
# tracking correction `q_trk − q*` (the record's convention), minus the skip's prediction on that row, standardised as
# the record's. Rows at leads 1..H (free steps); none from the replayed warm-up.
#
# Deviation rule (the card): a row is dropped when max over QoIs |dQ_req − m| / s > K, dQ_req the expert's request at that
# step, m and s the record's request (`rec.dQ`) mean and sd over the 1-10 TU rows, K the statistic's DAGGER_Q quantile on
# those rows.
#
# Stage 1: fit rows = rollouts whose last used step is at or before the last fit row's record step; validation rows =
# rollouts whose first free step is at or after the first validation row's; the rest (straddling) only in the refit.

const CDAG = envc("DAGGER", "")
const DAG = !isempty(CDAG)
const CDAG_H = parse(Int, envc("DAGGER_H", "200"))
const CDAG_RHO = parse(Float64, envc("DAGGER_RHO", "1"))
const CDAG_Q = parse(Float64, envc("DAGGER_Q", "0.999"))
const CDAG_CHECK = envc("DAGGER_CHECK", "")
# RIKFLOW_CNN_DAGGER_TARGET (2026-11-16, after the smoke; the card's amendment decides which are used):
#   trk   (default, as carded) the realized one-step tracking correction q_trk − q*: the request q_ref^{n+1} − q*^n pulls
#         the whole accumulated deviation dev = q_ref^n − q_run^n back in one step (the smoke: 1-3 sd(dQ) by lead 5);
#   tend  the tendency-matching part, T_tend = (q_ref^{n+1} − q_ref^n) − (q*^n − q_run^n) = request − dev: the correction
#         that makes this step's increment the reference's; on the record it is the record's realized target (rms 0.002
#         sd(dQ), mean 0); off it, it is the reference's increment, not the increment at the closure's own state;
#   relax T_tend + dev / τ, τ per QoI the reference level's integral time on 1-10 TU (`correlation_time`): tracking
#         relaxed over the dynamics' own memory, the first-order (quasi-Gaussian linear-response) restoring at the
#         deviated state.
# The deviation rule reads the request (trk) or the target itself (tend, relax), with the record's request statistics.
const CDAG_TGT = Symbol(envc("DAGGER_TARGET", "trk"))
# 2026-11-17 (after the overnight fits all stopped at update 0-600; Rik: "find 1 hyperparameter setting that trains"):
# RIKFLOW_CNN_DAGGER_STOP = combined (default, the card: early stopping and the wd choice on record CRPS + rho x rollout
#   CRPS) | record (on the record's validation CRPS alone, k1's protocol; the rollout term only in training);
# RIKFLOW_CNN_DAGGER_SCALE = head (default, the card: the rollout CRPS under the record head's sds, stop-gradient) | own
#   (its own per-QoI sds `droll`, trained by the rollout term alone, no weight decay, never deployed; started at the rms of
#   the rollout fit rows' standardised target minus the skip). Under the record head the rollout residuals (3-5 sd) sit
#   where the CRPS gradient is ±1, a full-weight sign pull; with its own sds the pull is ≈ r / s_roll.
const CDAG_STOP = Symbol(envc("DAGGER_STOP", "combined"))
const CDAG_SCALE = Symbol(envc("DAGGER_SCALE", "head"))
CDAG_STOP in (:combined, :record) || error("RIKFLOW_CNN_DAGGER_STOP must be combined or record")
CDAG_SCALE in (:head, :own) || error("RIKFLOW_CNN_DAGGER_SCALE must be head or own")
CDAG_TGT in (:trk, :tend, :relax) || error("RIKFLOW_CNN_DAGGER_TARGET must be trk, tend or relax; got $CDAG_TGT")

const DAGD = if !DAG
    nothing
else
    (CLOSS === :crps && CINN === :head && !isempty(SKIP) && CSEQ === :lags && FEAT === :dqinc) ||
        error("DAGGER is built for k1's recipe: LOSS crps, INNOISE head, a SKIP, SEQ lags, FEAT dqinc")
    let
        # the deviation rule's statistic on the record's 1-10 TU rows
        req_rec = rec.dQ[:, cols_tr]
        dm, ds = vec(mean(req_rec; dims = 2)), vec(std(req_rec; dims = 2))
        devstat(r) = vec(maximum(abs.(r .- dm) ./ ds; dims = 1))
        Kdev = quantile(devstat(req_rec), CDAG_Q)
        # the skip LinReg's regressor uses its own input scaling
        cL, scL = load(joinpath(TO_folder, "..", "TO_LRS", SKIP, "LinReg.jld2"), "c", "scaling")
        sL = scL.in_scaling
        Cm, sgL = permutedims(Matrix{Float64}(cL)), vec(sL.sigma)
        maximum(abs, Cm .- SKIPQ.C) == 0 || error("DAGGER: the skip's coefficients differ from SKIPQ's")
        sin_ = dat.scaling.in_scaling
        lev = vec(mean(rec.q; dims = 2))
        # the reference's QoIs (same times as the record: column c + 1 is step c) and its levels' integral times
        qref = Float64.(load(normpath(joinpath(@__DIR__, "..", "..", "analysis", "data",
                                               "hf_reference_new_tsim100.0_f64_lmwray3_qois.jld2")), "q_ref"))
        maximum(abs, rec.dQ .- (qref[:, 2:end] .- rec.q_star)) == 0 || error("DAGGER: the reference is not the tracked one")
        tau = [RF.correlation_time(qref[i, 401:4001], DT).T_int / DT for i in 1:nq]
        Zs, Ys, meta = Matrix{Float64}[], Matrix{Float64}[], NamedTuple[]
        last_fit, first_val = cols_tr[ntr], cols_tr[ntr + 1]
        files = String[]
        for d in split(CDAG, ",")
            dd = isabspath(d) ? d : joinpath(TO_folder, d)
            isdir(dd) || error("DAGGER: no directory $dd")
            fs = filter(f -> occursin(r"^dagger_k\d+\.jld2$", f), readdir(dd))
            append!(files, [joinpath(dd, f) for f in sort(fs; by = f -> parse(Int, match(r"\d+", f).match))])
        end
        isempty(files) && error("DAGGER: no dagger_k*.jld2 in $CDAG")
        for f in files
            R = load(f)
            nw, hm, n_k = R["nwarm"], R["hmax"], R["n_k"]
            CDAG_H <= hm || error("DAGGER_H = $CDAG_H but $f has hmax = $hm")
            for m in eachindex(R["q_star"])
                qs, dqa, qtrk, req, ns = R["q_star"][m], R["dQ"][m], R["q_trk"][m], R["dQ_req"][m], R["nstep"][m]
                nuse = min(ns, nw + CDAG_H)
                nuse > nw || continue
                qlev = hcat(R["q"][m][:, 1], qs[:, 1:nuse] .+ dqa[:, 1:nuse])       # q^m = q*^m + dQ^m, column m + 1
                X, _, st = RF.build_history(hist, RF.scale_input(qs[:, 1:nuse], sin_), RF.scale_input(qlev, sin_))
                XL, _, stL = RF.build_history(hist, RF.scale_input(qs[:, 1:nuse], sL), RF.scale_input(qlev, sL))
                st == stL || error("DAGGER: the two regressors' steps differ")
                keep = findall(n -> nw < n <= nuse, st)                              # free steps, leads 1..H
                isempty(keep) && continue
                n = st[keep]
                X64, XL64 = permutedims(Float64.(X[keep, :])), Float64.(XL[keep, :])
                skip_raw = permutedims((XL64 * Cm .- XL64[:, 1:nq]) .* sgL')        # the skip's correction, raw
                qr = R["q"][m]
                tgt, src = if CDAG_TGT === :trk
                    qtrk[:, n] .- qs[:, n], req[:, n]                                # realized tracking target
                else
                    dv = qref[:, n_k .+ n] .- qr[:, n]                               # the accumulated deviation
                    tt = (qref[:, n_k .+ n .+ 1] .- qref[:, n_k .+ n]) .- (qs[:, n] .- qr[:, n])
                    t_ = CDAG_TGT === :tend ? tt : tt .+ dv ./ tau
                    t_, t_
                end
                y = (tgt .- skip_raw .- mo) ./ so                                    # standardised
                dev = devstat(src)
                ok = dev .<= Kdev
                lead = n .- nw
                rstep = n_k .+ n                                                     # record step of each row
                set = n_k + nuse <= last_fit ? :fit : n_k + nw + 1 >= first_val ? :val : :refit
                push!(Zs, P * X64); push!(Ys, y)
                push!(meta, (; file = basename(f), k = R["k"], member = m, lead, rstep, ok, dev, set, iter = R["iter"],
                              qs = qs[:, n], qtrk = qtrk[:, n], req = req[:, n], skip_raw))
            end
        end
        Z, Y = reduce(hcat, Zs), reduce(hcat, Ys)
        ok = reduce(vcat, [x.ok for x in meta])
        set = reduce(vcat, [fill(x.set, length(x.lead)) for x in meta])
        lead = reduce(vcat, [x.lead for x in meta])
        rstep = reduce(vcat, [x.rstep for x in meta])
        # a check: the realized target's request part against the record's convention, on the rows' own data
        (; Z, Y, ok, set, lead, rstep, Kdev, dm, ds, lev, files, meta, tau,
         qs = reduce(hcat, [x.qs for x in meta]), qtrk = reduce(hcat, [x.qtrk for x in meta]),
         req = reduce(hcat, [x.req for x in meta]))
    end
end

"Rollout rows of a set (:fit, :val, :all), kept by the deviation rule, as device tensors."
function dag_rows(which)
    sel = findall(i -> DAGD.ok[i] && (which === :all || DAGD.set[i] === which), eachindex(DAGD.ok))
    A, Q = lagtensor(DAGD.Z[:, sel])
    return (; sel, n = length(sel), A_d = DEVF(A), Q_d = DEVF(Q), Y_d = DEVF(T.(DAGD.Y[:, sel])), Y = DAGD.Y[:, sel])
end
const DAGTR, DAGVA, DAGALL = DAG ? (dag_rows(:fit), dag_rows(:val), dag_rows(:all)) : (nothing, nothing, nothing)

fmt3(v) = join((@sprintf("%7.3f", x) for x in v), " ")
if DAG
    let n = length(DAGD.ok)
        @info "DAGGER rollout rows" target = CDAG_TGT tau_steps = round.(DAGD.tau; digits = 1) files = length(DAGD.files) H = CDAG_H rho = CDAG_RHO K = DAGD.Kdev rows = n kept = sum(DAGD.ok) fit = DAGTR.n val = DAGVA.n all = DAGALL.n
        (DAGTR.n >= CST.batch && DAGVA.n > 0) || !isempty(CDAG_CHECK) || error("DAGGER: too few rollout rows (fit $(DAGTR.n), val $(DAGVA.n))")
        println("DAGGER kept fraction by lead (deviation rule, K = $(round(DAGD.Kdev; digits = 2))):")
        for (a, b) in ((1, 25), (26, 50), (51, 100), (101, 150), (151, 200))
            s = findall(l -> a <= l <= b, DAGD.lead)
            isempty(s) || @printf("  leads %3d-%3d: %5.1f %% of %d\n", a, b, 100 * mean(DAGD.ok[s]), length(s))
        end
        # the target's mean by lead, raw ‰ of the level per step, with the skip alone (network 0) as predictor
        println("DAGGER rollout target minus the skip, mean ‰ of the level per step (kept rows), QoI Z06 E06 Z715 E715 Z1632 E1632:")
        for (a, b) in ((1, 50), (51, 100), (101, 200))
            s = findall(i -> DAGD.ok[i] && a <= DAGD.lead[i] <= b, eachindex(DAGD.ok))
            isempty(s) || println(@sprintf("  leads %3d-%3d ", a, b), fmt3(1e3 .* vec(mean(DAGD.Y[:, s] .* so .+ mo; dims = 2)) ./ DAGD.lev))
        end
        s = findall(i -> DAGD.ok[i], eachindex(DAGD.ok))
        println("  realized - requested (tracking error), mean ‰/step ", fmt3(1e3 .* vec(mean(DAGD.qtrk[:, s] .- DAGD.qs[:, s] .- DAGD.req[:, s]; dims = 2)) ./ DAGD.lev))
    end
end

# RIKFLOW_CNN_DAGGER_CHECK = <fit dir>,<closure file> (both under TO_LSTM; the closure exported from that fit's seed-1
# refit, e.g. k1a): the rows are what the deployed closure saw. On the first rollout file's member 1, the deployed
# closure is stepped by hand along the rollout's own history (the replayed warm-up, then at each free step its MEAN on
# the history, after which the correction it actually applied enters the history, as online), and that mean is compared
# with the fit's network + the skip on the rows built here. Also: the applied correction minus that mean, sd per QoI in
# target units (the drawn noise; ≈ the head's sds). Then stops.
if DAG && !isempty(CDAG_CHECK)
    let fc = split(CDAG_CHECK, ",")
        fdir, cfile = fc[1], fc[2]
        F = load(joinpath(TO_folder, fdir, "fits.jld2"))
        key = only(k for k in keys(F["res"]) if k[4] == 1)
        r1, model = F["res"][key], mkmodel(key[1])
        fit = load_stochlstm(joinpath(TO_folder, cfile))
        RF._lstm_target(fit.scaling) === :dQ || error("DAGGER_CHECK: the closure's target is not :dQ")
        R = load(DAGD.files[1])
        qs, dqa, nw = R["q_star"][1], R["dQ"][1], R["nwarm"]
        ns = min(R["nstep"][1], nw + CDAG_H)
        s = StochLSTM(fit.spec, fit.weights, fit.scaling; spinnup_data = dqa[:, 1:nw], rng = Xoshiro(1), gate = 0.0,
                      stochastic = false)
        Tm = eltype(s.scratch)
        mu = zeros(nq, ns - nw)
        for n in 1:ns
            q = qs[:, n]
            if n <= nw
                RF.get_next_item_timeseries(s, q) == dqa[:, n] || error("DAGGER_CHECK: the warm-up replay differs")
            else
                x = RF._apply_input_map(RF.inputvec(s.buf, Tm.(vec(RF.scale_input(q, s.scaling.in_scaling)))), s.scaling)
                RF._push_window!(s, x, nothing)
                RF._replay_window!(s)
                mu[:, n - nw] = Float64.(vec(RF.scale_output(s.state.y, s.scaling.out_scaling)))
                RF._push_scaled!(s, q .+ dqa[:, n], q)
            end
        end
        # the rows built here for the same member (the first meta entry), all leads 1..H
        e = DAGD.meta[1]
        (e.file == basename(DAGD.files[1]) && e.member == 1) || error("DAGGER_CHECK: meta order")
        nr = length(e.lead)
        e.lead == 1:(ns - nw) || error("DAGGER_CHECK: leads $(extrema(e.lead)), expected 1:$(ns - nw)")
        Zr, Yr = DAGD.Z[:, 1:nr], DAGD.Y[:, 1:nr]
        skip_raw = e.skip_raw
        yn = Float64.(first(model(modelin(lagtensor(Zr)...), r1.refit.ps.net, r1.refit.st)))
        d = (yn .* so .+ mo .+ skip_raw .- mu) ./ so
        noise = (dqa[:, (nw + 1):ns] .- mu) ./ so
        @printf("DAGGER_CHECK (%s, member 1, %d free steps): |fit network + skip on these rows - deployed mean| max %.2e target sd (rms %.2e)\n",
                basename(DAGD.files[1]), nr, maximum(abs, d), sqrt(mean(abs2, d)))
        println("  applied - deployed mean, sd per QoI (target units): ", fmt3(vec(std(noise; dims = 2))),
                " | mean: ", fmt3(vec(mean(noise; dims = 2))))
        maximum(abs, d) < 1e-3 || error("DAGGER_CHECK failed: the rollout rows are not what the closure saw")
        println("DAGGER_CHECK passed")
        exit()
    end
end

# RIKFLOW_CNN_DAGGER_DIAG = <fit dir under TO_LSTM, k1's recipe, its stage-1 seed-1 network> (2026-11-17; Rik: "Diagnose
# Z/E[7,15] conflict"): do the rollout targets follow another relation to the inputs than the record's, from which lead,
# and through which inputs? Rows: the record's 1-10 TU rows, clean and with one draw of the network's own head noise
# (the record term's view); every rollout row (the deviation rule ignored). Per QoI: the target's rms; the network's
# residual rms; least squares on the record's noisy rows (`LS_rec`) applied to the rollouts by lead (rms and mean of its
# residual); least squares fitted on the rollouts themselves (`LS_roll`, in-sample); and, of the rollout residual after
# LS_rec, the share each input group explains on its own (R², with an intercept). Then stops.
const CDAG_DIAG = envc("DAGGER_DIAG", "")
if DAG && !isempty(CDAG_DIAG)
    let F = load(joinpath(TO_folder, CDAG_DIAG, "fits.jld2"))
        key = only(k for k in keys(F["res"]) if k[4] == 1)
        r1, model = F["res"][key], mkmodel(key[1])
        net(Z) = Float64.(first(model(modelin(lagtensor(Z)...), r1.ps.net, r1.st)))
        rmsq_(A) = vec(sqrt.(mean(abs2, A; dims = 2)))
        f(v) = join((@sprintf("%7.3f", x) for x in v), " ")
        ls(Z, Y) = (pinv(Z * Z') * (Z * Y'))'                      # nq x nin, minimum norm (the extra rows are dependent)
        Zr, Yr = Float64.(Xc), Float64.(dat.Yc)
        eta = draw_window_eta(Xoshiro(20261117), head_factor(r1.ps.head), size(Zr, 2))
        Zrn, Yrn = Zr .+ P * window_noise(eta), Yr .- skip_dy(window_noise(eta))
        Zo, Yo, ld = DAGD.Z, DAGD.Y, DAGD.lead
        Crec, Croll = ls(Zrn, Yrn), ls(Zo, Yo)
        println("\nDAGGER_DIAG target $(CDAG_TGT), H $(CDAG_H); network $(CDAG_DIAG) (stage 1, seed 1); standardised target units")
        println("QoI                               Z06     E06    Z715    E715   Z1632   E1632")
        println("record, target rms clean        ", f(rmsq_(Yr)))
        println("record, target rms noisy input  ", f(rmsq_(Yrn)))
        println("record, network residual noisy  ", f(rmsq_(Yrn .- net(Zrn))))
        println("record, LS_rec residual noisy   ", f(rmsq_(Yrn .- Crec * Zrn)))
        println("rollouts, LS_roll residual (in-sample, all leads) ", f(rmsq_(Yo .- Croll * Zo)))
        bins = ((1, 1), (2, 2), (3, 5), (6, 25), (26, 50), (51, 100), (101, 200))
        Ro = Yo .- Crec * Zo
        Rn = Yo .- net(Zo)
        for (a, b) in bins
            s = findall(l -> a <= l <= b, ld)
            isempty(s) && continue
            @printf("leads %3d-%3d (%5d rows)\n", a, b, length(s))
            println("  target rms                    ", f(rmsq_(Yo[:, s])))
            println("  network residual rms          ", f(rmsq_(Rn[:, s])))
            println("  LS_rec residual rms           ", f(rmsq_(Ro[:, s])))
            println("  LS_rec residual mean          ", f(vec(mean(Ro[:, s]; dims = 2))))
        end
        # which inputs carry the rollout residual after LS_rec (all leads)
        groups = [("q*^n", collect(1:nq))]
        for k in 1:cfg.h
            push!(groups, ("dQ lag $k", collect(lagrows(k).q)))
            push!(groups, ("q* lag $k", collect(lagrows(k).s)))
        end
        nin > nreg && push!(groups, ("Dq* increments", collect((nreg + 1):nin)))
        println("share of the rollout residual after LS_rec explained by each input group alone (R², with intercept):")
        for (nm, rows) in groups
            Zg = vcat(Zo[rows, :], ones(1, size(Zo, 2)))
            Rg = Ro .- ls(Zg, Ro) * Zg
            @printf("  %-16s %s\n", nm, f(1 .- vec(var(Rg; dims = 2)) ./ vec(var(Ro; dims = 2))))
        end
        # the lag-1 correction's coefficient, record against rollouts (target per unit of the standardised dQ^{n-1})
        r1q = collect(lagrows(1).q)
        println("coefficient on own-QoI dQ lag 1: LS_rec ", f([Crec[i, r1q[i]] for i in 1:nq]), " | LS_roll ", f([Croll[i, r1q[i]] for i in 1:nq]))
        exit()
    end
end

"What the fit files record about the rollout rows (`nothing` without DAGGER)."
dagger_meta() = DAG ? (; dirs = CDAG, target = CDAG_TGT, stop = CDAG_STOP, scale = CDAG_SCALE, tau = DAGD.tau, H = CDAG_H, rho = CDAG_RHO, q = CDAG_Q, K = DAGD.Kdev, nfit = DAGTR.n, nval = DAGVA.n,
                        nall = DAGALL.n, nrows = length(DAGD.ok), nkept = sum(DAGD.ok), files = DAGD.files) : nothing

"The rollout term's own sds' start (SCALE = own): log rms of the fit rows' standardised target minus the skip."
const DROLL0 = DAG ? T.(log.(vec(sqrt.(mean(abs2, DAGTR.Y; dims = 2))))) : T[]
"Extra parameters of the fit (SCALE = own: the rollout term's sds)."
dag_extra() = DAG && CDAG_SCALE === :own ? (; droll = (; bd = copy(DROLL0))) : (;)
"The sds the rollout term is scored with: its own (trained by it), or the record head's (stop-gradient)."
dag_bd(p) = CDAG_SCALE === :own ? p.droll.bd : Zygote.dropgrad(p.head.bd)
"The rollout term's validation CRPS (clean rows, its sds at `p`), Float64; 0 without DAGGER."
dag_vloss(p, out) = DAG ? CDAG_RHO * Float64(head_crps(CDAG_SCALE === :own ? p.droll.bd : p.head.bd,
                                                      out(p, DAGVA.A_d, DAGVA.Q_d) .- DAGVA.Y_d)) : 0.0
"The validation term early stopping adds (STOP = combined), else 0."
dag_vstop(p, out) = DAG && CDAG_STOP === :combined ? dag_vloss(p, out) : 0.0
"Print the rollout residual's mean by lead (‰ of the level per step) for standardised predictions `yr` on DAGALL's rows."
function dag_resid_print(label, yr)
    ld = DAGD.lead[DAGALL.sel]
    for (a, b) in ((1, 50), (51, 100), (101, 200))
        s = findall(l -> a <= l <= b, ld)
        isempty(s) && continue
        @printf("     DAGGER rollout residual (%s), leads %3d-%3d, mean ‰ of level/step: %s | skip alone %s
", label, a, b,
                join((@sprintf("%+.3f", x) for x in 1e3 .* vec(mean((DAGALL.Y[:, s] .- yr[:, s]) .* so; dims = 2)) ./ DAGD.lev), " "),
                join((@sprintf("%+.3f", x) for x in 1e3 .* vec(mean(DAGALL.Y[:, s] .* so .+ mo; dims = 2)) ./ DAGD.lev), " "))
    end
end
