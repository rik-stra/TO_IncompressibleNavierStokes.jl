# Export the learned level-dependent noise head on k1 (card analysis/cards/k1_level_head.md; Rik, 2026-11-13: "Learned head
# on k1"): a copy of k1a's deployed file with emission = :state_dependent and the head's (Wd, bd) — the affine map fitted by
# `level_head_fit.jl` on (whitened) hidden features, folded back onto k1's last hidden layer (`Wd_deploy`, `bd_deploy`).
# `cnn_window!` computes logd = Wd h + bd for every emission with noise, so no src change. Every other weight, the spec
# (but emission), and the scaling are k1a's, copied unchanged.
#
# Usage, from lib/RikFlow:  julia --project=. exp_square_HIT/tools/level_head_export.jl <head file under TO_LSTM> <dst dir under TO_LSTM>
#   e.g. step5/head_whbd_wd0.0_s1.jld2 step3/closures/k1_head_sd
# Checks after writing: load_stochlstm on both; weights identical element for element but Wd, bd; spec identical but emission;
# scaling identical. Gate (iii): the deployed closures (stochastic = false, the same warm-up and predictors) on 20 record
# windows give the SAME dQ bit for bit (the mean is k1a's). logd against the fit's own formula on 200 record windows; the
# share of rows the spec's uclip would clamp.
using JLD2, LinearAlgebra, Printf, Random, SHA, Statistics
using RikFlow
const RF = RikFlow

length(ARGS) == 2 || error("usage: level_head_export.jl <head file under TO_LSTM> <dst dir under TO_LSTM>")
const TO = joinpath(@__DIR__, "..", "output", "TO_LSTM")
const K1A = "step3/closures/LinReg1_nt_CNN_crps_nt_headcorr"
hf, dst = joinpath(TO, ARGS[1]), joinpath(TO, ARGS[2])
fs = joinpath(TO, K1A, "StochLSTM_seed1.jld2")
fd = joinpath(dst, "StochLSTM_seed1.jld2")
ispath(fd) && error("$fd exists; not overwriting")
d = load(fs)
d["spec"].emission === :constant || error("k1a: emission :constant expected, got $(d["spec"].emission)")
TE = eltype(d["weights"].Wx)
hd = load(hf)
const LOGQ = get(hd, "feat_head", "h") == "logq"
Wdep = haskey(hd, "Wd_deploy") ? hd["Wd_deploy"] : hd["Wd"]          # pre-whitening head files: Wd acts on h − h̄ directly
bdep = hd["bd_deploy"]
size(Wdep) == size(d["weights"].Wd) && length(bdep) == length(d["weights"].bd) || error("head shapes")
all(d["weights"].bd .== TE.(hd["k1a_bd"])) || error("the head was not started from this k1a file (bd)")
# logq (step 2's power law on k1's mean): emission stays :constant, Wd stays 0, bd replaced, scaling gains scale_* (physical
# q*, `ts_lstm_online.jl`); h: emission :state_dependent with (Wd, bd)
const NEWKEYS = LOGQ ? (:scale_beta, :scale_qref, :scale_qclip) : ()
any(k -> hasproperty(d["scaling"], k), (:scale_beta, :scale_qref, :scale_qclip)) && error("k1a already carries a power-law scale")
spec2 = LOGQ ? d["spec"] : merge(d["spec"], (; emission = :state_dependent))
w2 = merge(d["weights"], (; Wd = LOGQ ? d["weights"].Wd : TE.(Wdep), bd = TE.(bdep)))
sc2 = LOGQ ? merge(d["scaling"], (; scale_beta = Vector{Float64}(hd["scale_beta"]), scale_qref = Vector{Float64}(hd["scale_qref"]),
                                   scale_qclip = Matrix{Float64}(hd["scale_qclip"]))) : d["scaling"]
ex = merge(d["extras"], (; head_source = ARGS[1], head_sha256 = bytes2hex(open(sha256, hf)), head_wd = hd["wd"],
                          head_seed = hd["seed"], head_feat = LOGQ ? "logq" : "h", head_source_k1a = K1A,
                          head_source_k1a_sha256 = bytes2hex(open(sha256, fs)),
                          head_note = LOGQ ? "k1a with a learned power-law emission scale exp(bd) (clamp(q*)/q_ref)^beta (scaling.scale_*); every weight but bd unchanged" :
                                             "k1a with a learned level-dependent emission scale logd = Wd h + bd (h = k1's last hidden layer); every other weight unchanged"))
mkpath(dst)
jldsave(fd; spec = spec2, weights = w2, scaling = sc2, version = d["version"], extras = ex)

# --- checks -------------------------------------------------------------------------------------------------------
a, b = RF.load_stochlstm(fs), RF.load_stochlstm(fd)
for k in fieldnames(typeof(a.weights))
    k in (:Wd, :bd) && continue
    x, y = getfield(a.weights, k), getfield(b.weights, k)
    (x === nothing && y === nothing) || (x isa NamedTuple ? x == y : (size(x) == size(y) && all(x .=== y))) || error("weights.$k differs")
end
for k in fieldnames(typeof(a.spec))
    k === :emission && continue
    string(getfield(a.spec, k)) == string(getfield(b.spec, k)) || error("spec.$k differs")
end
b.spec.emission === (LOGQ ? :constant : :state_dependent) || error("emission not stored")
LOGQ && (all(iszero, b.weights.Wd) || error("logq: Wd must stay 0"))
for k in propertynames(a.scaling)
    string(getproperty(a.scaling, k)) == string(getproperty(b.scaling, k)) || error("scaling.$k differs")
end
propertynames(b.scaling) == (propertynames(a.scaling)..., NEWKEYS...) || error("unexpected scaling keys")
nqo = length(a.scaling.out_scaling.sigma)
REF = load(joinpath(@__DIR__, "..", "..", "analysis", "data", "data_track_dns512_les64_Re2000.0_tsim100.0_f64_lmwray3_qois.jld2"))
Q, QS = REF["q"], REF["q_star"]
# gate (iii): the deployed mean, bit for bit
const maxd = let rng = Xoshiro(20261116), nwarm = 100, md = 0.0
for t in 1:20
    n = rand(rng, 4001:39000)
    warm = Q[:, (n - nwarm + 1):n] .- QS[:, (n - nwarm):(n - 1)]
    ma = RF.StochLSTM(a.spec, a.weights, a.scaling; spinnup_data = warm, rng = Xoshiro(1), gate = 0.0, stochastic = false)
    mb = RF.StochLSTM(b.spec, b.weights, b.scaling; spinnup_data = copy(warm), rng = Xoshiro(1), gate = 0.0, stochastic = false)
    for k in 1:nwarm
        RF.get_next_item_timeseries(ma, QS[:, n - nwarm + k - 1]); RF.get_next_item_timeseries(mb, QS[:, n - nwarm + k - 1])
    end
    da, db = RF.get_next_item_timeseries(ma, QS[:, n]), RF.get_next_item_timeseries(mb, QS[:, n])
    md = max(md, maximum(abs, db .- da))
end
md
end
maxd == 0 || error("the deployed mean differs from k1a's: max |dQ_b - dQ_a| = $maxd")
# logd on record windows (k1a's input map), against the fit's formula; uclip share
const KB = b                                    # step3_data.jl reuses the name b
include(joinpath(@__DIR__, "step3_data.jl"))
st = RF.LSTMState(KB.spec, TE)
tw = haskey(hd, "tw") ? hd["tw"] : Matrix{Float64}(I, size(Wdep, 2), size(Wdep, 2))
const ml, ncl = let ml = 0.0, ncl = 0
for bcol in round.(Int, range(cfg.h + 1, size(Xf, 2); length = 200))
    RF.cnn_window!(st, KB.weights, KB.spec, reshape(TE.(Xf[:, bcol]), :, 1))
    if LOGQ          # deployed log σ = logd + log f(q*ⁿ) against the fit's bd + β log(clamp(q*ⁿ) / q_ref)
        qs = rec.q_star[:, cols[bcol]]
        dep = Float64.(st.logd) .+ log.(RF.powerlaw_factor(qs, KB.scaling.scale_beta, KB.scaling.scale_qref, KB.scaling.scale_qclip))
        ref = hd["bd"] .+ diag(hd["Wd"]) .* log.(clamp.(qs, hd["scale_qclip"][:, 1], hd["scale_qclip"][:, 2]) ./ hd["scale_qref"])
    else
        dep = Float64.(st.logd)
        ref = hd["Wd"] * (tw * (Float64.(st.h) .- hd["hbar"])) .+ hd["bd"]
    end
    ml = max(ml, maximum(abs, dep .- ref))
    if KB.spec.uclip !== nothing
        raw = Float64.(KB.weights.Wd) * Float64.(st.h) .+ Float64.(KB.weights.bd)
        ncl += count(x -> x < KB.spec.uclip[1] || x > KB.spec.uclip[2], raw)
    end
end
(ml, ncl)
end
@printf("wrote %s (eltype %s, head %s)\n", fd, TE, LOGQ ? "logq" : "h")
@printf("  weights identical but %s; spec identical%s; scaling identical%s\n", LOGQ ? "bd" : "Wd, bd",
        LOGQ ? "" : " but emission (:state_dependent)", LOGQ ? " but + scale_beta, scale_qref, scale_qclip" : "")
@printf("  gate (iii): deployed dQ on 20 record windows, max |head - k1a| = %.1e (bit for bit)\n", maxd)
@printf("  logd vs the fit's formula on 200 record windows: max |diff| %.2e; uclip %s clamps %d of %d entries\n", ml,
        string(KB.spec.uclip), ncl, 200 * nqo)
@printf("  sha256 %s\n", bytes2hex(open(sha256, fd)))
