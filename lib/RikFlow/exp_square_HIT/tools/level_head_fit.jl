# A learned, level-dependent Gaussian noise head on k1's FROZEN mean (card analysis/cards/k1_level_head.md; Rik, 2026-11-13:
# "Learned head on k1"). The deployed closure is k1a's file with emission = :state_dependent: its sample is
# y + exp(Wd h + bd) ⊙ (LR ε), y and h = k1a's mean and last hidden layer on the window (`cnn_window!`), LR k1a's refitted
# correlation. Only Wd (6 x 64) and bd (6) are fitted; Wd = 0, bd = k1a's log sds is k1a exactly.
#
# Loss: the closed-form Gaussian CRPS per QoI, summed, of the recorded correction against N(y, σ²), σ = exp(Wd h + bd), y and h
# on the NOISY window: own noise in the history, head mode (stop-gradient) — the lag at step n−j draws with the CURRENT head's
# sd at that past state (h of the recorded window at n−j) times LR ε, injected as Eq. window noise (`window_noise`); the
# frozen mean (skip included) reads the noisy window. log σ is linear in h, so d CRPS / d log σ = σ (2φ(z) − 1/√π) and the
# gradient is closed form (no AD). Adam, lr 1e-3, plateau decay; L2 weight decay λ |Wd|² on Wd only. Stage 1 on 1–8.2 TU,
# early stop on 8.2–10 TU (one fixed set of normals for the validation's lag noise; the criterion: RIKFLOW_HEAD_VALINJ below),
# refit on 1–10 TU for the best update count (the learning rate replayed). Prints the offline gate on 10–100 TU (every 10th
# step): the one-step CRPS of the head's σ and k1a's σ on the same noised windows (paired: the spread's skill alone), on the
# head's and on k1a's noise, and each under its own; per tenth of the level the drawn sd, the residual sd and their ratio.
#
#   RIKFLOW_MLP_SKIP=LinReg1_nt RIKFLOW_MLP_SKIP_CENTER=data julia --project=. exp_square_HIT/tools/level_head_fit.jl <wd> <seed> [tag]
# (from lib/RikFlow) -> output/TO_LSTM/step5/head_<tag>_wd<wd>_s<seed>.jld2 (Wd, bd of stage 1's best and the refit; history).
using RikFlow
using JLD2, Printf, Statistics, LinearAlgebra, Random
const RF = RikFlow
include(joinpath(@__DIR__, "step3_data.jl"))
include(joinpath(@__DIR__, "step3_innoise.jl"))
const N01 = RF.Distributions.Normal()
Φ(z) = RF.Distributions.cdf(N01, z)
φ(z) = exp(-z^2 / 2) / sqrt(2pi)

length(ARGS) >= 2 || error("usage: level_head_fit.jl <wd> <seed> [tag]")
const WD, SEED = parse(Float64, ARGS[1]), parse(Int, ARGS[2])
const TAG = length(ARGS) >= 3 ? ARGS[3] : "k1"
const BATCH, LR0, MINLR, DECAY, PAT, STOPPAT, VALEVERY, MAXUPD = 256, 1e-3, 1e-5, 0.3, 5, 10, 200, 40_000

# --- k1a, deployed (the frozen mean and hidden layer; its noise as the start)
const KDIR = joinpath(TO_folder, "step3", "closures", "LinReg1_nt_CNN_crps_nt_headcorr")
const K = RF.load_stochlstm(joinpath(KDIR, "StochLSTM_seed1.jld2"))
maximum(abs, Float64.(K.scaling.input_map) .- P) < 1e-10 * maximum(abs, P) || error("k1a input map")
maximum(abs, vec(K.scaling.out_scaling.sigma) .- so) < 1e-10 * maximum(so) || error("k1a target scaling (SKIP_CENTER = data?)")
K.spec.emission === :constant && all(iszero, K.weights.Wd) || error("k1a: a constant emission is expected")
const STK = RF.LSTMState(K.spec, Float64)
const LRK = LowerTriangular(Float64.(K.weights.LR))
const BD0 = Float64.(K.weights.bd)
const NH = K.spec.n_hidden
"k1a's mean (target units, skip included) and last hidden layer on the mapped window z."
kstep(z) = (RF.cnn_window!(STK, K.weights, K.spec, reshape(z, :, 1)); (copy(STK.y), copy(STK.h)))

# --- the record: clean hidden layers on every column, and the target (the full correction, target units)
const NC = size(Xf, 2)
const H = zeros(NH, NC)
const TQ = zeros(nq, NC)
for b in 1:NC
    H[:, b] = last(kstep(Xf[:, b]))
    TQ[:, b] = (rec.q[:, cols[b] + 1] .- rec.q_star[:, cols[b]] .- mo) ./ so
end
atcol(c) = c - cols[1] + 1
const FIT = atcol.(cols_tr[1:ntr]); const VAL = atcol.(cols_tr[(ntr + 1):end]); const ALL = atcol.(cols_tr)
# log σ = bd + Wd (h − h̄): h̄ = the fit rows' clean mean (fixed), so bd keeps the overall level and Wd only shapes it (with
# raw h, Adam's per-weight steps act coherently through 64 features and log σ jumps by units in a few hundred updates).
# Wd learns at RIKFLOW_HEAD_LRW (default 1e-3), bd at RIKFLOW_HEAD_LRB (default 1e-3).
const HBAR = vec(mean(H[:, FIT]; dims = 2))
# Whitened features (RIKFLOW_HEAD_WHITEN = 1, default): log σ = bd + V z, z = T (h − h̄), T = the fit rows' principal
# directions with variance > 1e-4 of the largest, scaled to unit variance. k1's features have sd ≈ 0.05 and are strongly
# correlated, so on raw h Adam's per-weight steps move log σ by only ~0.03 before the early stop (2026-11-16 grid: drawn sd
# flat in level although log q* is linear in h with R² 0.86–0.91). Deployed: Wd = V T, bd − V T h̄ (the same affine map).
const WHITEN = get(ENV, "RIKFLOW_HEAD_WHITEN", "1") == "1"
const TW = if WHITEN
    let E = eigen(Symmetric(cov(H[:, FIT]; dims = 2))), keep = E.values .> 1e-4 * maximum(E.values)
        Diagonal(1 ./ sqrt.(E.values[keep])) * E.vectors[:, keep]'
    end
else
    Matrix{Float64}(I, NH, NH)
end
# RIKFLOW_HEAD_FEAT = h (default: the features above) | logq: step 2's power law on k1's frozen mean, log σ_q = bd_q +
# β_q log(clamp(q*ⁿ_q) / q_ref,q) (V diagonal = β; q_ref the fit rows' geometric mean, the clip their range). k1's hidden
# layer carries the level only in near-null directions (cov eigenvalues < 2e-6 of the largest beyond the 6th), where a
# head on h overfits (held-out sd ratio up to 10, CRPS +0.6 %), while log q* matches the held-out spread (2026-11-16,
# hdiag3). Deployed with no src change: k1a's file with bd replaced and scaling.scale_beta / scale_qref / scale_qclip
# (`ts_lstm_online.jl`: the emission noise × powerlaw_factor(q*ⁿ)).
const FEAT_HEAD = get(ENV, "RIKFLOW_HEAD_FEAT", "h")
FEAT_HEAD in ("h", "logq") || error("RIKFLOW_HEAD_FEAT = h | logq")
const QREF = [exp(mean(log.(rec.q_star[i, cols[FIT]]))) for i in 1:nq]
const QCLIP = hcat([minimum(rec.q_star[i, cols[FIT]]) for i in 1:nq], [maximum(rec.q_star[i, cols[FIT]]) for i in 1:nq])
const ZQ = log.(clamp.(rec.q_star[:, cols], QCLIP[:, 1], QCLIP[:, 2]) ./ QREF)
const ZH = FEAT_HEAD == "logq" ? ZQ : TW * (H .- HBAR)
const NF = size(ZH, 1)
const MASK = FEAT_HEAD == "logq" ? Matrix{Float64}(I, nq, nq) : ones(nq, NF)
"The head's features of row b (h: k1's hidden layer on the row's, possibly noisy, window; logq: the row's own level)."
featc(b, h) = FEAT_HEAD == "logq" ? ZQ[:, b] : TW * (h .- HBAR)
@info "head features" FEAT_HEAD WHITEN NF
const LRW = parse(Float64, get(ENV, "RIKFLOW_HEAD_LRW", "1e-3"))
# RIKFLOW_HEAD_LRB: bd's learning rate (0 = bd frozen at k1a's log sds: only the shape is learned).
# RIKFLOW_HEAD_VALINJ = paired (default): on the validation windows noised by the CURRENT head, the head's CRPS minus k1a's
# constant σ's CRPS on the same windows (the same mean: the spread's skill alone) | own: the head's CRPS on its own noised
# windows (rewards shrinking the noise: smaller history noise improves the frozen mean; the sweep, 2026-11-13) | k1a: the
# head's CRPS on windows noised by k1a.
const LRB = parse(Float64, get(ENV, "RIKFLOW_HEAD_LRB", "1e-3"))
const VALINJ = get(ENV, "RIKFLOW_HEAD_VALINJ", "paired")
VALINJ in ("own", "k1a", "paired") || error("RIKFLOW_HEAD_VALINJ = paired | own | k1a")
const HOR = HO[HO .> cfg.h][1:10:end]

"The noisy window of row b: lag j draws η = so ⊙ σ(h_{b−j}) ⊙ (LR E[:, j]); returns k1a's mean and hidden layer on it."
function noisy(b, Wd, bd, E)
    eta = zeros(nq, cfg.h, 1)
    for j in 1:cfg.h
        bj = max(b - j, 1)
        eta[:, j, 1] = so .* (exp.(Wd * ZH[:, bj] .+ bd) .* (LRK * E[:, j]))
    end
    return kstep(Xf[:, b] .+ P * window_noise(eta)[:, 1])
end
f3(v) = join((@sprintf("%6.3f", x) for x in v), " ")
crps_g(r, s) = (z = r / s; s * (z * (2Φ(z) - 1) + 2φ(z) - 1 / sqrt(pi)))

"Mean CRPS (summed over QoIs) on rows R with fixed lag normals Es; with grad=true also the gradients wrt Wd, bd.
The history noise is drawn with `inj` = (Wd, bd) (default: the scored head itself)."
function lossgrad(R, Wd, bd, Es; grad = true, inj = (Wd, bd))
    L = 0.0; gW = zeros(nq, NF); gb = zeros(nq)
    for (i, b) in enumerate(R)
        y, h = noisy(b, inj[1], inj[2], Es[i])
        hc = featc(b, h)
        ls = Wd * hc .+ bd; s = exp.(ls); r = TQ[:, b] .- y
        for q in 1:nq
            L += crps_g(r[q], s[q])
            if grad
                g = s[q] * (2φ(r[q] / s[q]) - 1 / sqrt(pi))
                gW[q, :] .+= g .* hc; gb[q] += g
            end
        end
    end
    n = length(R)
    return L / n, (gW ./ n) .* MASK, gb ./ n
end

"Adam on (Wd, bd); L2 λ |Wd|² on Wd. Stage 1 with early stop (refit = false) or the refit replaying `lrs` for `nupd` updates."
function train(rows; refit = false, nupd = MAXUPD, lrs = nothing)
    rng = Xoshiro(SEED); nrng = Xoshiro(SEED + 7919)
    Wd, bd = zeros(nq, NF), copy(BD0)
    mW, vW, mb, vb = zeros(nq, NF), zeros(nq, NF), zeros(nq), zeros(nq)
    Ev = [randn(Xoshiro(SEED + 104729 + i), nq, cfg.h) for i in eachindex(VAL)]
    function vloss()
        VALINJ == "k1a" && return first(lossgrad(VAL, Wd, bd, Ev; grad = false, inj = (zeros(nq, NF), BD0)))
        v = first(lossgrad(VAL, Wd, bd, Ev; grad = false))
        VALINJ == "own" && return v
        return v - first(lossgrad(VAL, zeros(nq, NF), BD0, Ev; grad = false, inj = (Wd, bd)))
    end
    best = (; val = refit ? NaN : vloss(), Wd = copy(Wd), bd = copy(bd), upd = 0)
    hist = (; upd = Int[], val = Float64[], lr = Float64[], train = Float64[])
    trl = 0.0
    lr, sb, sd, upd, t = LR0, 0, 0, 0, 0
    while upd < nupd
        idx = shuffle(rng, rows)
        for k in 1:fld(length(idx), BATCH)
            upd >= nupd && break
            refit && (lr = lrs.lr[min(searchsortedfirst(lrs.upd, upd + 1), length(lrs.upd))])
            c = idx[((k - 1) * BATCH + 1):(k * BATCH)]
            _lg = lossgrad(c, Wd, bd, [randn(nrng, nq, cfg.h) for _ in c]); gW, gb = _lg[2], _lg[3]
            gW .+= 2WD .* Wd
            t += 1
            trl += first(_lg)
            for (p, g, m, v, f) in ((Wd, gW, mW, vW, LRW / LR0), (bd, gb, mb, vb, LRB / LR0))
                m .= 0.9 .* m .+ 0.1 .* g; v .= 0.999 .* v .+ 0.001 .* g .^ 2
                p .-= f * lr .* (m ./ (1 - 0.9^t)) ./ (sqrt.(v ./ (1 - 0.999^t)) .+ 1e-8)
            end
            upd += 1
            (refit || upd % VALEVERY != 0) && continue
            v = vloss()
            push!(hist.upd, upd); push!(hist.val, v); push!(hist.lr, lr); push!(hist.train, trl / VALEVERY); trl = 0.0
            @printf("    upd %6d | train %.5f | val %.5f | lr %.1e | sd mult %s\n", upd, hist.train[end], v, lr,
                    f3(exp.(bd .- BD0))); flush(stdout)
            if v < best.val
                best = (; val = v, Wd = copy(Wd), bd = copy(bd), upd); sb = 0; sd = 0
            else
                sb += 1; sd += 1
            end
            if sd >= PAT && lr > MINLR
                lr = max(MINLR, lr * DECAY); sd = 0
            end
            (lr <= MINLR && sb >= STOPPAT) && (nupd = upd; break)
        end
    end
    refit && return (; Wd, bd, upd)
    return (; best..., hist, updates = upd)
end

# --- the offline gate, ND draws per window (the same normals for every call). The windows are noised by `inj` (the head's
# own noise, or k1a's); on the SAME windows (the same mean) both the head's σ(h) and k1a's constant σ are scored, so
# crps_h − crps_k is the spread's skill alone. drawn / resid per tenth: the injecting closure's σ and residual.
const ND = 8
const EDGES = [quantile(rec.q_star[i, cols[ALL]], range(0, 1; length = 11)[2:(end - 1)]) for i in 1:nq]
function gate(R, Wd, bd; inj = (Wd, bd))
    rng = Xoshiro(20261113)
    ch, ck = zeros(nq), zeros(nq)
    rr = [Float64[] for _ in 1:nq, _ in 1:10]; ss = [Float64[] for _ in 1:nq, _ in 1:10]
    sk = exp.(BD0)
    for b in R, _ in 1:ND
        y, h = noisy(b, inj[1], inj[2], randn(rng, nq, cfg.h))
        zc = featc(b, h); sh = exp.(Wd * zc .+ bd); si = exp.(inj[1] * zc .+ inj[2]); r = TQ[:, b] .- y
        for q in 1:nq
            tq = searchsortedfirst(EDGES[q], rec.q_star[q, cols[b]])
            push!(rr[q, tq], r[q]); push!(ss[q, tq], si[q])
            ch[q] += crps_g(r[q], sh[q]); ck[q] += crps_g(r[q], sk[q])
        end
    end
    drawn = [sqrt(mean(abs2, ss[q, t])) for q in 1:nq, t in 1:10]
    resid = [std(rr[q, t]) for q in 1:nq, t in 1:10]
    n = length(R) * ND
    return (; drawn, resid, crps_h = ch ./ n, crps_k = ck ./ n)
end

# --- RIKFLOW_HEAD_MODE = fixedpoint: the same objective (CRPS under the head's own noise, stop-gradient) fitted by
# fixed-point iteration instead of SGD: outer step k noises the rows with the CURRENT head (NDFP fixed draws per row) and
# fits (V, bd) to those fixed windows by full-batch Adam (NINNER iterations, lr 1e-2, from the current head); the outer
# count is selected on the paired validation (stage 1, FIT) and replayed on ALL (refit). No batch noise, no lr schedule.
const MODE = get(ENV, "RIKFLOW_HEAD_MODE", "sgd")
MODE in ("sgd", "fixedpoint") || error("RIKFLOW_HEAD_MODE = sgd | fixedpoint")
const NDFP, NINNER = 4, 2000
const KFP = parse(Int, get(ENV, "RIKFLOW_HEAD_KFP", "6"))
"Full-batch Adam on the mean CRPS (+ λ |V|²) of residuals Rr under σ = exp(V Z + b); V or b frozen when its lr is 0."
function fbfit(Z, Rr, V0, b0; iters = NINNER, lr = 1e-2)
    V, b = copy(V0), copy(b0); mV, vV, mb, vb = zero(V), zero(V), zero(b), zero(b)
    N = size(Z, 2); fV, fb = LRW > 0 ? 1.0 : 0.0, LRB > 0 ? 1.0 : 0.0
    for t in 1:iters
        S = exp.(V * Z .+ b)
        G = S .* (2 .* φ.(Rr ./ S) .- 1 / sqrt(pi))
        gV = (G * Z' ./ N .+ 2WD .* V) .* MASK; gb = vec(sum(G; dims = 2)) ./ N
        for (p, g, m, v, f) in ((V, gV, mV, vV, fV), (b, gb, mb, vb, fb))
            m .= 0.9 .* m .+ 0.1 .* g; v .= 0.999 .* v .+ 0.001 .* g .^ 2
            p .-= f * lr .* (m ./ (1 - 0.9^t)) ./ (sqrt.(v ./ (1 - 0.999^t)) .+ 1e-8)
        end
    end
    return V, b
end
"The rows R noised by the head (V, b), NDFP fixed draws each (E[i][d]): whitened features Z, residuals, row index."
function noisyrows(R, V, b, E)
    n = length(R) * NDFP; Z = zeros(NF, n); Rr = zeros(nq, n); ix = zeros(Int, n); k = 0
    for (i, row) in enumerate(R), d in 1:NDFP
        k += 1
        y, h = noisy(row, V, b, E[i][d])
        Z[:, k] = featc(row, h); Rr[:, k] = TQ[:, row] .- y; ix[k] = row
    end
    return Z, Rr, ix
end
"Top/bottom tenth ratio (rms sd) of σ = exp(V Z + b) on noisy rows."
function sdratio(Z, ix, V, b)
    S = exp.(V * Z .+ b)
    [let t = [searchsortedfirst(EDGES[q], rec.q_star[q, cols[r]]) for r in ix]
         sqrt(mean(abs2, S[q, t .== 10])) / sqrt(mean(abs2, S[q, t .== 1]))
     end for q in 1:nq]
end
function fptrain(rows; kmax = KFP, select = true)
    E = [[randn(Xoshiro(SEED + 31 * i + d), nq, cfg.h) for d in 1:NDFP] for i in eachindex(rows)]
    Ev = [randn(Xoshiro(SEED + 104729 + i), nq, cfg.h) for i in eachindex(VAL)]
    vpaired(V, b) = first(lossgrad(VAL, V, b, Ev; grad = false)) -
                    first(lossgrad(VAL, zeros(nq, NF), BD0, Ev; grad = false, inj = (V, b)))
    V, b = zeros(nq, NF), copy(BD0)
    best = (; val = select ? vpaired(V, b) : NaN, Wd = copy(V), bd = copy(b), upd = 0)
    hist = (; upd = Int[], val = Float64[], lr = Float64[], train = Float64[])
    for k in 1:kmax
        Z, Rr, ix = noisyrows(rows, V, b, E)
        V, b = fbfit(Z, Rr, V, b)
        tr = mean(crps_g.(Rr, exp.(V * Z .+ b))) * nq
        v = select ? vpaired(V, b) : NaN
        push!(hist.upd, k); push!(hist.val, v); push!(hist.lr, 1e-2); push!(hist.train, tr)
        @printf("    outer %d | train %.5f | val %.5f | sd mult %s | sd top/bottom %s\n", k, tr, v, f3(exp.(b .- BD0)),
                f3(sdratio(Z, ix, V, b))); flush(stdout)
        select && v < best.val && (best = (; val = v, Wd = copy(V), bd = copy(b), upd = k))
    end
    select || return (; Wd = V, bd = b, upd = kmax)
    return (; best..., hist, updates = kmax)
end

t0 = time()
if get(ENV, "RIKFLOW_HEAD_SWEEP", "0") == "1"
    # diagnostic: a uniform sd multiplier m on k1a (Wd = 0), CRPS on FIT and VAL, the history noise following m ("own")
    # or fixed at k1a's ("k1a"); one fixed set of lag normals per row
    for (nm, R) in (("FIT", FIT), ("VAL", VAL))
        Es = [randn(Xoshiro(SEED + 104729 + i), nq, cfg.h) for i in eachindex(R)]
        for m in (0.8, 0.9, 1.0, 1.1, 1.2, 1.3)
            bm = BD0 .+ log(m); Z = zeros(nq, NF)
            lo = first(lossgrad(R, Z, bm, Es; grad = false))
            lk = first(lossgrad(R, Z, bm, Es; grad = false, inj = (Z, BD0)))
            li = first(lossgrad(R, Z, BD0, Es; grad = false, inj = (Z, bm)))
            @printf("SWEEP %s m %.1f | own %.5f | scored m, history k1a %.5f | scored k1a, history m %.5f\n", nm, m, lo, lk, li)
            flush(stdout)
        end
    end
    exit(0)
end
s1 = MODE == "fixedpoint" ? fptrain(FIT) : train(FIT)
vk = first(lossgrad(VAL, zeros(nq, NF), BD0, [randn(Xoshiro(SEED + 104729 + i), nq, cfg.h) for i in eachindex(VAL)]; grad = false))
vrel = VALINJ == "paired" ? 100 * s1.val / vk : 100 * (s1.val / vk - 1)
@printf("HEAD %s wd %g seed %d lrw %g lrb %g val %s | stage 1: best @ %d of %d updates | val %.5f (k1a's CRPS %.5f; %+.3f %%) | %.1f min\n",
        MODE, WD, SEED, LRW, LRB, VALINJ, s1.upd, s1.updates, s1.val, vk, vrel, (time() - t0) / 60)
flush(stdout)
lrs = (; upd = isempty(s1.hist.upd) ? [1] : s1.hist.upd, lr = isempty(s1.hist.lr) ? [LR0] : s1.hist.lr)
r3 = s1.upd == 0 ? (; Wd = zeros(nq, NF), bd = copy(BD0), upd = 0) :
     MODE == "fixedpoint" ? fptrain(ALL; kmax = s1.upd, select = false) : train(ALL; refit = true, nupd = s1.upd, lrs)
gh, gk = gate(HOR, r3.Wd, r3.bd), gate(HOR, r3.Wd, r3.bd; inj = (zeros(nq, NF), BD0))
pc(a, b) = 100 * (sum(a) / sum(b) - 1)
@printf("  refit %d updates | GATE 10-100 TU (%d draws x %d windows), one-step CRPS change head vs k1a:\n", r3.upd, ND, length(HOR))
@printf("    (ii-a) paired, on the head's own noised windows  %+.3f %% | per QoI %s\n", pc(gh.crps_h, gh.crps_k), f3(100 .* (gh.crps_h ./ gh.crps_k .- 1)))
@printf("    (ii-b) paired, on k1a's noised windows           %+.3f %% | per QoI %s\n", pc(gk.crps_h, gk.crps_k), f3(100 .* (gk.crps_h ./ gk.crps_k .- 1)))
@printf("    (ii-c) each under its own noise (rewards less noise) %+.3f %% (head %.5f, k1a %.5f)\n", pc(gh.crps_h, gk.crps_k),
        sum(gh.crps_h), sum(gk.crps_k))
for (lab, g) in (("head", gh), ("k1a", gk))
    @printf("  %-4s drawn sd top/bottom tenth %s | residual sd top/bottom %s\n", lab, f3(g.drawn[:, 10] ./ g.drawn[:, 1]), f3(g.resid[:, 10] ./ g.resid[:, 1]))
    for q in 1:nq
        @printf("       QoI %d drawn %s | resid %s | resid/drawn %s\n", q, f3(g.drawn[q, :]), f3(g.resid[q, :]), f3(g.resid[q, :] ./ g.drawn[q, :]))
    end
end
out = joinpath(TO_folder, "step5", "head_$(TAG)_wd$(WD)_s$(SEED).jld2")
mkpath(dirname(out))
jldsave(out; mode = MODE, wd = WD, seed = SEED, s1_Wd = s1.Wd, s1_bd = s1.bd, s1_upd = s1.upd, s1_val = s1.val, hist = s1.hist,
        Wd = r3.Wd, bd = r3.bd, refit_upd = r3.upd, gate_head = gh, gate_k1a = gk, k1a_bd = BD0, hbar = HBAR, tw = TW,
        feat_head = FEAT_HEAD, lrw = LRW, lrb = LRB, valinj = VALINJ, whiten = WHITEN,
        # deployment: h -> emission :state_dependent with (Wd_deploy, bd_deploy); logq -> bd_deploy + scaling.scale_*
        Wd_deploy = FEAT_HEAD == "logq" ? zeros(nq, NH) : r3.Wd * TW,
        bd_deploy = FEAT_HEAD == "logq" ? r3.bd : r3.bd .- r3.Wd * (TW * HBAR),
        scale_beta = FEAT_HEAD == "logq" ? diag(r3.Wd) : nothing, scale_qref = QREF, scale_qclip = QCLIP)
@printf("  head %s: bd mult %s | beta %s\n", FEAT_HEAD, f3(exp.(r3.bd .- BD0)), FEAT_HEAD == "logq" ? f3(diag(r3.Wd)) : "-")
@printf("  wrote %s (%.1f min)\n", out, (time() - t0) / 60)
