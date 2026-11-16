# A copy of an exported step-4 network closure (StochLSTM_seed<s>.jld2) whose white draws are replaced by a diagonal AR(2)
# on its own draws: M1 of the noise-memory card (analysis/cards/noise_memory_k1.md, 2026-11-13). The AR comes from
# `noise_memory_k1.jl` (its <closure>_m1.jld2, one variant). Only the head (`bd` = log sd of the innovation, `LR` = the
# lower Cholesky factor of its correlation) and `scaling.ar_phi` change; the mean (every other weight, the skip `Ws`, the
# rest of the scaling) is copied byte for byte. Deployment: `StochLSTM` draws e = exp(logd) .* (LR ε) and, with
# `scaling.ar_phi`, adds z_n = e_n + Σ_k φ_k ⊙ z_{n-k} in place of e_n (src/ts_lstm_online.jl, ts_noise.jl, the
# recursion LinReg's AR uses). No src change.
#
# Usage, from lib/RikFlow:
#   julia --project=. exp_square_HIT/tools/ar_closure_noise.jl <src dir> <dst dir> <m1 jld2> <variant a|b> [seed=1]
#   dirs under exp_square_HIT/output/TO_LSTM, e.g. step3/closures/LinReg1_nt_CNN_crps_nt_headcorr
#   step3/closures/LinReg1_nt_CNN_crps_nt_headcorr_ar2b step3/noise_memory/LinReg1_nt_CNN_crps_nt_headcorr_m1.jld2 b
# Checks after writing (the card's gate 3): every weight but bd and LR identical (===); the scaling identical but for
# ar_phi; one deployed step on 20 random windows: the mean y bit-identical, D R D = the fitted Σ_ξ to 1e-12; and the
# deployed closure (stochastic = false) along 400 record steps after a 100-step replay: dQ identical to the source's.
using JLD2, LinearAlgebra, Printf, Random, SHA
using RikFlow
const RF = RikFlow
include(joinpath(@__DIR__, "m4_data.jl"))                 # load_m4_qois (the extracted QoI cache)

length(ARGS) >= 4 || error("usage: ar_closure_noise.jl <src dir> <dst dir> <m1 jld2> <variant a|b> [seed=1]")
const TO = joinpath(@__DIR__, "..", "output", "TO_LSTM")
src, dst, m1f, var = joinpath(TO, ARGS[1]), joinpath(TO, ARGS[2]), joinpath(TO, ARGS[3]), Symbol(ARGS[4])
seed = length(ARGS) >= 5 ? parse(Int, replace(ARGS[5], "seed=" => "")) : 1
var in (:a, :b) || error("variant must be a or b")
fs, fd = joinpath(src, "StochLSTM_seed$seed.jld2"), joinpath(dst, "StochLSTM_seed$seed.jld2")
isfile(fs) || error("no closure at $fs")
ispath(fd) && error("$fd exists; not overwriting")

M = load(m1f)
basename(src) == M["closure"] || error("$m1f was fitted on $(M["closure"]), not $(basename(src))")
abspath(M["closure_file"]) == abspath(fs) || @warn "the M1 fit read $(M["closure_file"])"
v = M["variants"][var]
d = load(fs)
w, s, sc = d["weights"], d["spec"], d["scaling"]
s.emission === :constant || error("emission is $(s.emission), not :constant")
s.uclip === nothing || error("uclip = $(s.uclip)")
all(iszero, w.Wd) || error("Wd is not zero")
any(k -> hasproperty(sc, k), (:ar_phi, :eta_ar)) && error("the source already carries a noise memory")
nq = length(w.bd)
size(v.phi) == (2, nq) || error("phi is $(size(v.phi))")
Tb = eltype(w.bd)
LRn = Matrix(cholesky(Symmetric(v.R)).L)
w2 = merge(w, (; bd = Tb.(log.(v.sd)), LR = eltype(w.LR).(LRn)))
sc2 = merge(sc, (; ar_phi = Matrix{Float64}(v.phi)))
ex = merge(d["extras"], (; noise_memory = "M1 variant $var: diagonal AR(2) on the closure's own draws, the residual given the noisy history at the fixed point",
                          noise_memory_source = ARGS[1], noise_memory_source_sha256 = bytes2hex(open(sha256, fs)),
                          noise_memory_fit = ARGS[3], noise_memory_fit_sha256 = bytes2hex(open(sha256, m1f))))
mkpath(dst)
jldsave(fd; spec = s, weights = w2, scaling = sc2, version = d["version"], extras = ex)

# --- checks (gate 3) -------------------------------------------------------------------------------------------------
a, b = RF.load_stochlstm(fs), RF.load_stochlstm(fd)
for k in fieldnames(typeof(a.weights))
    k in (:bd, :LR) && continue
    x, y = getfield(a.weights, k), getfield(b.weights, k)
    (x === nothing && y === nothing) || (x isa NamedTuple ? x == y : (size(x) == size(y) && all(x .=== y))) ||
        error("weights.$k differs")
end
for k in propertynames(a.scaling)
    string(getproperty(a.scaling, k)) == string(getproperty(b.scaling, k)) || error("scaling.$k differs")
end
Set(propertynames(b.scaling)) == union(Set(propertynames(a.scaling)), Set([:ar_phi])) || error("scaling keys")
b.scaling.ar_phi == v.phi || error("ar_phi not stored exactly")
Sb = Diagonal(exp.(Float64.(b.weights.bd))) * (Float64.(b.weights.LR) * Float64.(b.weights.LR)') * Diagonal(exp.(Float64.(b.weights.bd)))
eS = maximum(abs, Sb .- v.S_xi) / maximum(abs, v.S_xi)
eS < 1e-12 || error("D R D differs from the fitted Σ_ξ by $eS")
rng = Xoshiro(20261113)
nin = size(a.weights.Ws, 2)
T = eltype(a.weights.Wx)
maxdy = 0.0
for t in 1:20
    x = reshape(randn(rng, nin), :, 1)
    sta, stb = RF.LSTMState(a.spec, T), RF.LSTMState(b.spec, T)
    RF.cnn_window!(sta, a.weights, a.spec, x)
    RF.cnn_window!(stb, b.weights, b.spec, x)
    global maxdy = max(maxdy, maximum(abs, sta.y .- stb.y))
end
maxdy == 0 || error("the mean differs on random windows: max |dy| = $maxdy")
# the deployed closure, stochastic = false, along the record (a 100-step replay of recorded dQ, then 400 predictions)
rec = load_m4_qois(; track_file = joinpath(TO, "..", "data_track_dns512_les64_Re2000.0_tsim100.0_f64_lmwray3.jld2"))
n0 = 4001
warm = rec.q[:, (n0 - 99):n0] .- rec.q_star[:, (n0 - 100):(n0 - 1)]      # the recorded corrections dQ^n = q^{n+1} - q*^n
run(f) = (m = RF.StochLSTM(f.spec, f.weights, f.scaling; spinnup_data = copy(warm), rng = Xoshiro(7), stochastic = false);
          reduce(hcat, [copy(RF.get_next_item_timeseries(m, rec.q_star[:, n])) for n in (n0 - 100):(n0 + 399)]))
Da, Db = run(a), run(b)
Da == Db || error("the deployed mean differs along the record: first column $(findfirst(j -> Da[:, j] != Db[:, j], axes(Da, 2)))")
@printf("wrote %s\n  M1 variant %s: phi1 %s | phi2 %s\n  innovation sd %s (target units; the source's %s)\n",
        fd, var, join((@sprintf("%.3f", x) for x in v.phi[1, :]), " "), join((@sprintf("%.3f", x) for x in v.phi[2, :]), " "),
        join((@sprintf("%.4f", x) for x in v.sd), " "), join((@sprintf("%.4f", x) for x in exp.(Float64.(a.weights.bd))), " "))
@printf("  GATE 3 PASS: every weight but bd and LR identical; scaling identical but ar_phi; the mean bit-identical on 20 random\n")
@printf("  windows and along 500 deployed steps (stochastic = false, 100 replayed); D R D = Σ_ξ to %.1e\n  sha256 %s\n",
        eS, bytes2hex(open(sha256, fd)))
