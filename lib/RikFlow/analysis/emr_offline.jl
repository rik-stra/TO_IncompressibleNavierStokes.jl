# EMR offline gate (card `analysis/cards/emr.md`; candidate (c) of `meta_files/lit_own_draws_2026-11-11.md` §5.4;
# Rik, 2026-11-11: "let us consider this one", offline first). Kondrashov, Chekroun & Ghil 2015 (KCG), Physica D 297:33.
#
#     julia --startup-file=no --project=. analysis/emr_offline.jl [LinReg1_nt] [--exog q|qstar|dq] [--ridge 1e-6]
#           [--p N] [--boot 500] [--block 200] [--scan] [--clean]
#
# `--clean` (Rik, 2026-11-11, via the literature session: "Yes, rerun clean"; KCG's own setting): the main level is the
# clean-fitted LinReg1 (λ = 0) and r0 its residual on the recorded history, with no window noise; no m2 comparison (no
# deployed AR shares LinReg1's mean). Everything else as the gate.
#
# The model (scaled output units of the deployed LinReg; card "Model"):
#   main level:      q^n = LinReg1_nt(history^n) + r0^n           (the deployed mean, unchanged)
#   hidden level m:  r_{m-1}^{n+1} − r_{m-1}^n = L_m [x^n; r0^n; …; r_{m-1}^n] + r_m^n,   m = 1..p
#   last level:      r_p ~ N(0, Q), white, constant Q
# x the exogenous block (`--exog`): "q" the corrected level q^n (default), "qstar" the next predictor q*^{n+1}, "dq" the
# correction dQ^n = q^n − q*^n; each minus its fit-rows mean. The PARTNER has no x (L_m's x-block ≡ 0): with p levels it
# is the least-squares VAR(p) of r0 (the levels' spans nest), the full-matrix cousin of m2 = `LinReg1_nt_ar2nw`.
#
# Data, as m2's AR: r0 = e, the deployed mean's residual GIVEN THE NOISY HISTORY (Eq. window noise, white N(0, Σ) draws of
# its `stoch_distr`), EXACT in the noise: the lagged covariances of u = [x; e] are the record's (1/N, `resid_lagcov`'s
# convention) plus the noise's expectation A W_l A' on the e block (x is on record in the anchored frame). Every level's
# residual is a filter of u (taps at offsets 0..m), so the successive least squares (KCG App. A) are filter covariances:
# no draws anywhere. Fit on the deployed mean's own fit rows (1–10 TU), judged on 10–100 TU (rows as
# `noise_ar_offline.jl`). Nothing fitted on 10–100 TU.
#
# The gate (card "Gate"; criteria fixed before the gate ran on the record):
#   (i)   Lq resolved held out and restoring: per QoI, the held-out one-step MSE gain over the partner (90 % CI > 0) and
#         the steady-state response of r0 to a sustained x anomaly, diag G, G = (I − Σ Φ_j)⁻¹ Σ Ψ_j (CI < 0). Item passes
#         in ≥ 4 of 6 QoIs including both middle-band ones. Reported: the leads 40 / 200 (0.1 / 0.5 TU, open loop on the
#         recorded x), the gains against m2, diag L_1's x-block.
#   (ii)  levels: the first p ≤ 5 whose last residual has |ρ1| < 0.05 in every QoI on the fit rows; passes if it exists
#         and holds held out. Reported: R² of each level and of one extra level (→ 0.5 when the last is white, KCG App. A).
#   (iii) η-test: max over lags −20..20 of |corr(r_p^n, x^{n+l})| (own QoI, held out) < 0.05 for every QoI (a white r_p
#         gives a sampling sd 1/√N ≈ 0.005). Reported: the cross-QoI maximum and corr(r_p², x) (state-dependent variance,
#         which constant-Q EMR cannot carry).
#   (iv)  reference only (the restoring acts through the LES; open loop cannot show it): the long-run variance ratio
#         1 + 2 Σ_{k≤200} ρ(k) of the r0 that the closure draws with x held at its mean, against m2's AR and the partner's;
#         and of r0 driven open loop by the recorded x.
#   (v)   reference, added after the gate ran (asked by the literature session, lit note §5.5–5.6): each level's own
#         persistence (spectral radius of I + its block on r_{m-1}; ⚠️ at ≥ 0.95, gotcha #73) and the last level's noise
#         set by the discrete Lyapunov relation (SLICK's recipe) instead of the one-step residual. Neither enters (i)–(iii).
# Intervals: 90 % percentile, block bootstrap (blocks of `--block` rows = 0.5 TU; fit and held-out blocks resampled
# independently, the levels refitted per replicate; m2 is fixed).
#
# Pure parts (tests V99, `test/test_emr.jl`, evaluate them from this file's text): the fir_* algebra, fit_emr, emr_filters,
# emr_to_arx, arx_pred_err, arx_companion, lyap_doubling, arx_lagcov, lrv_of, arx_gain, emr_state, psd_keep_trace,
# lyap_level_noise, block_lagsums, block_moments.

include(normpath(joinpath(@__DIR__, "noise_ar_offline.jl")))   # heldout_design (+ lrs_noise_ar_variant.jl: window_map,
                                                                # ar_lagcov, window_lagcov, lagcov, LRS, NQ, LABELS, QSR, …)

const EMR_LEADS = (1, 40, 200)       # one step, 0.1 TU, 0.5 TU
const EMR_K = 210                    # lags of u's covariance kept on 10–100 TU (≥ the longest lead + p)
const EMR_PMAX = 5
const EMR_RIDGE = 1e-6               # card D2 (default): on the standardised regressors, per unit of the Gram matrix
const EMR_RHO1 = 0.05                # (ii)
const EMR_ETA = 0.05                 # (iii)

# ---------------------------------------------------------------------------------------------------------------
# Filters of the joint series u_t (d components): y_t = Σ_{i=1}^{span} W_i u_{t+lo+i-1}, W = [W_1 … W_span]
# ---------------------------------------------------------------------------------------------------------------

"A filter (; lo, W): y_t = Σ_i W_i u_{t+lo+i-1}, W = [W_1 … W_span] (n × d·span)."
fir(lo, W) = (; lo = Int(lo), W = Matrix{Float64}(W))
fir_span(F, d) = size(F.W, 2) ÷ d
fir_hi(F, d) = F.lo + fir_span(F, d) - 1
fir_shift(F, s) = fir(F.lo + s, F.W)
fir_mul(A, F) = fir(F.lo, A * F.W)

"`F` with zero taps added so that it spans offsets lo..hi."
function fir_pad(F, d, lo, hi)
    lo <= F.lo && hi >= fir_hi(F, d) || error("fir_pad: [$lo, $hi] does not contain [$(F.lo), $(fir_hi(F, d))]")
    W = zeros(size(F.W, 1), d * (hi - lo + 1))
    c0 = (F.lo - lo) * d
    W[:, (c0 + 1):(c0 + size(F.W, 2))] .= F.W
    return fir(lo, W)
end

"a F + b H (same output size)."
function fir_add(F, H, d; a = 1.0, b = 1.0)
    lo, hi = min(F.lo, H.lo), max(fir_hi(F, d), fir_hi(H, d))
    return fir(lo, a .* fir_pad(F, d, lo, hi).W .+ b .* fir_pad(H, d, lo, hi).W)
end

"The filters' outputs stacked."
function fir_vcat(Fs, d)
    lo, hi = minimum(F.lo for F in Fs), maximum(fir_hi(F, d) for F in Fs)
    return fir(lo, reduce(vcat, [fir_pad(F, d, lo, hi).W for F in Fs]))
end

"""
    fir_cov(G, F, H) -> E[(F u)_t (H u)_t']

From u's lagged covariances G = [Γ_0, …, Γ_K], Γ_l = E[u_t u_{t-l}'] (`lagcov`, Γ_{-l} = Γ_l'): Σ_{a,b} F_a Γ_{a-b} H_b'
over the common offsets. Needs K ≥ the spread of the offsets.
"""
function fir_cov(G, F, H)
    d = size(G[1], 1)
    lo, hi = min(F.lo, H.lo), max(fir_hi(F, d), fir_hi(H, d))
    span = hi - lo + 1
    span <= length(G) || error("fir_cov: needs lag $(span - 1), G holds $(length(G) - 1)")
    Fp, Hp = fir_pad(F, d, lo, hi), fir_pad(H, d, lo, hi)
    Gl = [lagcov(G, l) for l in (1 - span):(span - 1)]          # Γ_l at Gl[l + span]
    T = zeros(d * span, d * span)
    for b in 1:span, a in 1:span
        T[((a - 1) * d + 1):(a * d), ((b - 1) * d + 1):(b * d)] .= Gl[a - b + span]
    end
    return Fp.W * T * Hp.W'
end

"The filter applied to the series U (N × d) on the rows where every tap is inside: (rows, Y)."
function fir_apply(F, U)
    N, d = size(U)
    t0, t1 = max(1, 1 - F.lo), min(N, N - fir_hi(F, d))
    Y = zeros(max(t1 - t0 + 1, 0), size(F.W, 1))
    for i in 1:fir_span(F, d)
        off = F.lo + i - 1
        Y .+= U[(t0 + off):(t1 + off), :] * F.W[:, ((i - 1) * d + 1):(i * d)]'
    end
    return t0:t1, Y
end

# ---------------------------------------------------------------------------------------------------------------
# EMR fit, ARX form, prediction, stationary statistics
# ---------------------------------------------------------------------------------------------------------------

"""
    fit_emr(G, nq; p, exog = true, ridge = 0.0)

The EMR hidden levels on u = [x; e] (nq + nq components; G its lagged covariances), level by level by least squares:
    r_{m-1,t+1} − r_{m-1,t} = L_m [x_t; r_{0,t}; …; r_{m-1,t}] + r_{m,t},   r_0 = e,   m = 1..p
(`exog = false`: no x_t, the partner). `F[m+1]` is r_m as a filter of u (taps at offsets 0..m). Ridge on the standardised
regressors (each divided by its rms), `ridge` per unit of the 1/N-normalised Gram matrix. Returns the levels `L`, the
filters `F`, `Q` = E[r_p r_p'], each level's R² per component 1 − E[r_m²] / E[(Δr_{m-1})²], and the ARX form.
"""
function fit_emr(G, nq; p, exog = true, ridge = 0.0)
    d = size(G[1], 1)
    d == 2nq || error("fit_emr: u has $d components, not 2 nq = $(2nq)")
    Fx = fir(0, hcat(Matrix(1.0I, nq, nq), zeros(nq, nq)))
    F = [fir(0, hcat(zeros(nq, nq), Matrix(1.0I, nq, nq)))]
    L, R2 = Matrix{Float64}[], Vector{Float64}[]
    for m in 1:p
        Y = fir_add(fir_shift(F[m], 1), F[m], d; b = -1.0)
        Z = fir_vcat(exog ? vcat([Fx], F) : F, d)
        Ezz, Eyz, Eyy = fir_cov(G, Z, Z), fir_cov(G, Y, Z), fir_cov(G, Y, Y)
        s = sqrt.(diag(Ezz))
        Lm = ((Eyz ./ s') / (Matrix(Symmetric(Ezz ./ (s * s'))) + ridge * I)) ./ s'
        Fm = fir_add(Y, fir_mul(Lm, Z), d; b = -1.0)
        push!(L, Lm)
        push!(F, Fm)
        push!(R2, 1 .- diag(fir_cov(G, Fm, Fm)) ./ diag(Eyy))
    end
    Q = Matrix(Symmetric(fir_cov(G, F[end], F[end])))
    return (; L, F, Q, R2, arx = merge(emr_to_arx(F[end], nq, p), (; Q)), p, exog, ridge, nq)
end

"The residual filters r_0..r_p of given levels `L` (the recursion `fit_emr` builds them by)."
function emr_filters(L, nq; exog = true)
    d = 2nq
    Fx = fir(0, hcat(Matrix(1.0I, nq, nq), zeros(nq, nq)))
    F = [fir(0, hcat(zeros(nq, nq), Matrix(1.0I, nq, nq)))]
    for m in eachindex(L)
        Y = fir_add(fir_shift(F[m], 1), F[m], d; b = -1.0)
        Z = fir_vcat(exog ? vcat([Fx], F) : F, d)
        push!(F, fir_add(Y, fir_mul(L[m], Z), d; b = -1.0))
    end
    return F
end

"""
    emr_to_arx(Fp, nq, p) -> (; Phi, Psi)

The last level's filter ξ_t = Σ_{s=0}^{p} W_s u_{t+s}, whose leading tap is [0 I] (asserted), read as the ARX
e_{t+p} = Σ_{j=1}^{p} (Φ_j e_{t+p-j} + Ψ_j x_{t+p-j}) + ξ_t:  Φ_j = −W_{p-j}[e-block], Ψ_j = −W_{p-j}[x-block].
"""
function emr_to_arx(Fp, nq, p)
    d = 2nq
    Fp.lo == 0 && fir_hi(Fp, d) == p || error("emr_to_arx: the last level spans [$(Fp.lo), $(fir_hi(Fp, d))], not [0, $p]")
    tap(s) = Fp.W[:, (s * d + 1):((s + 1) * d)]
    maximum(abs, tap(p) .- hcat(zeros(nq, nq), Matrix(1.0I, nq, nq))) < 1e-10 ||
        error("emr_to_arx: the leading tap is not [0 I]")
    return (; Phi = [-tap(p - j)[:, (nq + 1):d] for j in 1:p], Psi = [-tap(p - j)[:, 1:nq] for j in 1:p])
end

"""
    arx_pred_err(arx, nq, k) -> filter at τ

The error e_{τ+k} − ê_{τ+k} of the k-step prediction from e up to e_τ and the exogenous x up to x_{τ+k-1} (the recorded
series: open loop): ê_{τ+j} = Σ_i Φ_i ê_{τ+j-i} + Ψ_i x_{τ+j-i}, ê_{τ+j} = e_{τ+j} for j ≤ 0. k = 1: the innovation.
"""
function arx_pred_err(arx, nq, k)
    p, d = length(arx.Phi), 2nq
    lo = 1 - p
    span = k - lo + 1
    ecol(off) = ((off - lo) * d + nq + 1):((off - lo + 1) * d)
    xcol(off) = ((off - lo) * d + 1):((off - lo) * d + nq)
    E = Dict{Int,Matrix{Float64}}()
    for j in lo:0
        W = zeros(nq, d * span)
        W[:, ecol(j)] .= Matrix(1.0I, nq, nq)
        E[j] = W
    end
    for j in 1:k
        W = zeros(nq, d * span)
        for i in 1:p
            W .+= arx.Phi[i] * E[j - i]
            W[:, xcol(j - i)] .+= arx.Psi[i]
        end
        E[j] = W
        delete!(E, j - p)
    end
    W = -E[k]
    W[:, ecol(k)] .+= Matrix(1.0I, nq, nq)
    return fir(lo, W)
end

"The companion matrix of e_t = Σ_j Φ_j e_{t-j}: state [e_t; …; e_{t-p+1}]."
function arx_companion(Phi)
    p, n = length(Phi), size(Phi[1], 1)
    A = zeros(n * p, n * p)
    A[1:n, :] .= reduce(hcat, Phi)
    p > 1 && (A[(n + 1):end, 1:(n * (p - 1))] .= Matrix(1.0I, n * (p - 1), n * (p - 1)))
    return A
end

"P = A P A' + Q (ρ(A) < 1) by doubling: P = Σ_k A^k Q A^k'."
function lyap_doubling(A, Q; tol = 1e-15, maxit = 100)
    P, Ak = Matrix{Float64}(Q), Matrix{Float64}(A)
    for _ in 1:maxit
        dP = Ak * P * Ak'
        P .+= dP
        maximum(abs, dP) <= tol * maximum(abs, P) && return Matrix(Symmetric(P))
        Ak = Ak * Ak
    end
    error("lyap_doubling: no convergence (spectral radius $(maximum(abs, eigvals(A))))")
end

"""
    arx_lagcov(arx, L) -> (; G, rho)

[Γ_0, …, Γ_L] of e driven by ξ ~ N(0, Q) alone (x held at 0, i.e. at its mean) and the companion's spectral radius;
G = nothing when ρ ≥ 1.
"""
function arx_lagcov(arx, L)
    p, n = length(arx.Phi), size(arx.Phi[1], 1)
    A = arx_companion(arx.Phi)
    rho = maximum(abs, eigvals(A))
    rho < 1 || return (; G = nothing, rho)
    Qc = zeros(n * p, n * p)
    Qc[1:n, 1:n] .= arx.Q
    S = lyap_doubling(A, Qc)
    G = Vector{Matrix{Float64}}(undef, L + 1)
    G[1] = S[1:n, 1:n]
    for k in 1:L
        S = A * S                                       # E[s_{t+k} s_t'] = A^k P
        G[k + 1] = S[1:n, 1:n]
    end
    return (; G, rho)
end

"The long-run variance ratio 1 + 2 Σ_{k=1}^{K} ρ_k per component (App. `app:ar-fit`'s measure)."
lrv_of(G; K = 200) = [1 + 2 * sum(G[k + 1][i, i] for k in 1:K) / G[1][i, i] for i in 1:size(G[1], 1)]

"The steady-state response of e to a sustained unit x: G = (I − Σ Φ_j)⁻¹ Σ Ψ_j."
arx_gain(arx) = (I - sum(arx.Phi)) \ sum(arx.Psi)

"""
    emr_state(L, nq; exog = true) -> (; A, B, R)

The levels as a state space, s = [r_0; …; r_{p-1}]: s_{t+1} = A s_t + B x_t + [0; …; I] ξ_t. `R[m]` = I + the block of
L_m acting on r_{m-1}: level m's own persistence (its eigenvalues flag a near-unit root, gotcha #73).
"""
function emr_state(L, nq; exog = true)
    p = length(L)
    A, B = zeros(p * nq, p * nq), zeros(p * nq, nq)
    blk(j) = ((j * nq) + 1):((j + 1) * nq)
    R = Matrix{Float64}[]
    for m in 1:p
        off = exog ? nq : 0
        exog && (B[blk(m - 1), :] .= L[m][:, 1:nq])
        A[blk(m - 1), blk(m - 1)] .+= Matrix(1.0I, nq, nq)
        for j in 0:(m - 1)
            A[blk(m - 1), blk(j)] .+= L[m][:, (off + j * nq + 1):(off + (j + 1) * nq)]
        end
        m < p && (A[blk(m - 1), blk(m)] .+= Matrix(1.0I, nq, nq))
        push!(R, A[blk(m - 1), blk(m - 1)])
    end
    return (; A, B, R)
end

"The nearest PSD matrix (negative eigenvalues set to 0), rescaled to keep the trace."
function psd_keep_trace(Q)
    E = eigen(Symmetric(Matrix{Float64}(Q)))
    P = E.vectors * Diagonal(max.(E.values, 0.0)) * E.vectors'
    return Matrix(Symmetric(P .* (tr(Q) / tr(P))))
end

"""
    lyap_level_noise(f, G) -> (; Q, Qraw, offrel, P0)

The last level's noise set by the discrete Lyapunov relation instead of the one-step residual (the SLICK recipe, lit note
§5.5): with P0 the data's lag-0 covariance of the hidden state s = [r_0; …; r_{p-1}] (filters of u, moments `G`) and A
the levels' transition with x at its mean (`emr_state`), M = P0 − A P0 A'; the noise enters the last level only, so
Qraw = M's last block, and Q its nearest PSD matrix with the trace kept. `offrel` = the largest entry of M outside the
last block over the largest inside: how far one noise at the last level can match the state's covariance.
"""
function lyap_level_noise(f, G)
    nq, p = f.nq, f.p
    st = emr_state(f.L, nq; exog = f.exog)
    Fs = fir_vcat(f.F[1:p], 2nq)
    P0 = Matrix(Symmetric(fir_cov(G, Fs, Fs)))
    M = P0 .- st.A * P0 * st.A'
    last = ((p - 1) * nq + 1):(p * nq)
    Qraw = Matrix(Symmetric(M[last, last]))
    Mo = copy(M)
    Mo[last, last] .= 0
    return (; Q = psd_keep_trace(Qraw), Qraw, offrel = maximum(abs, Mo) / maximum(abs, Qraw), P0)
end

# ---------------------------------------------------------------------------------------------------------------
# Moments by block (exact full-sample values; block bootstrap)
# ---------------------------------------------------------------------------------------------------------------

"""
    block_lagsums(U, L, blen) -> (; S, s, n, edges)

Per block of `blen` consecutive rows of U (N × d; the last block takes the remainder): S[:, :, l+1, b] =
Σ_{t ∈ b, t > l} u_t u_{t-l}' (u_{t-l} may lie in the block before), s[:, b] = Σ_{t ∈ b} u_t, n[b] the rows. Summed over
all blocks and divided by N: the biased lagged covariances of `resid_lagcov`.
"""
function block_lagsums(U, L, blen)
    N, d = size(U)
    nb = max(1, N ÷ blen)
    edges = [((b - 1) * blen + 1):(b == nb ? N : b * blen) for b in 1:nb]
    S, s, n = zeros(d, d, L + 1, nb), zeros(d, nb), zeros(Int, nb)
    for (b, r) in enumerate(edges)
        n[b] = length(r)
        s[:, b] .= vec(sum(U[r, :]; dims = 1))
        for l in 0:L
            t = max(first(r), l + 1):last(r)
            isempty(t) && continue
            S[:, :, l + 1, b] .= U[t, :]' * U[t .- l, :]
        end
    end
    return (; S, s, n, edges)
end

"""
    block_moments(B, sel, noise; centre = false) -> [Γ_0, …, Γ_L]

u's lagged covariances from the blocks `sel` (repeats allowed: a bootstrap draw) plus the noise's expected part
`noise[l+1]` (independent of the record, zero mean). `centre`: the data part minus ū ū' (for correlations).
"""
function block_moments(B, sel, noise; centre = false)
    N = sum(B.n[sel])
    L = size(B.S, 3) - 1
    ub = vec(sum(B.s[:, sel]; dims = 2)) ./ N
    return map(0:L) do l
        g = dropdims(sum(view(B.S, :, :, l + 1, sel); dims = 3); dims = 3) ./ N .+ noise[l + 1]
        centre ? g .- ub * ub' : g
    end
end

# ---------------------------------------------------------------------------------------------------------------
# Data, statistics, report
# ---------------------------------------------------------------------------------------------------------------

"""
    emr_data(name, r; exog = "q", xmu = nothing, K = EMR_K)

u_t = [x_t; z_t] of the deployed LinReg `name` on consecutive rows `r` (scaled output units): z the clean residual minus
μ_η, x the exogenous block minus `xmu` (the fit rows' mean; computed when nothing). `noise[l+1]`: the expected lagged
covariance of the window noise's part of e (white N(0, Σ) draws, Σ = the deployed `stoch_distr`), A W_l A' on the e block.
"""
function emr_data(name, r; exog = "q", xmu = nothing, K = EMR_K, noise = true)
    m = load(joinpath(LRS, name, "LinReg.jld2"))
    @assert m["hist_var"] == :q_star_q && m["include_predictor"] && m["fitted_qois"] == collect(1:NQ)
    (haskey(m, "ar_phi") || haskey(m, "scale_beta")) && error("$name: give the white mean model (no ar_*, scale_*)")
    h = m["hist_len"]
    d = heldout_design(m, r)
    Ct = Matrix(Matrix(m["c"])')
    mu = Vector{Float64}(mean(m["stoch_distr"]))
    Sig = Matrix(cov(m["stoch_distr"]))
    so = m["scaling"].out_scaling
    smu, osg = vec(so.mu), vec(so.sigma)
    Z = d.Ys .- d.Xs * Ct .- mu'
    X = if exog == "q"
        copy(d.Ys)                                                    # q^n
    elseif exog == "qstar"
        (permutedims(QSR[:, collect(r) .+ 1]) .- smu') ./ osg'        # q*^{n+1}
    elseif exog == "dq"
        d.Ys .- (d.X[:, 1:NQ] .- smu') ./ osg'                        # q^n − q*^n
    else
        error("exog: $exog (q, qstar, dq)")
    end
    xmu === nothing && (xmu = vec(mean(X; dims = 1)))
    X = X .- xmu'
    M = window_map(h, d.isg)
    A = (Ct' * M) .* repeat(osg, h)'
    Gz = ar_lagcov(zeros(2, NQ), Sig, K + h)
    noise = map(0:K) do l
        Nl = zeros(2NQ, 2NQ)
        noise && l < h && (Nl[(NQ + 1):end, (NQ + 1):end] .= A * window_lagcov(Gz, h, l) * A')
        Nl
    end
    return (; U = hcat(X, Z), noise, xmu, osg, h, Sig, mu, Ct, A, exog, rows = r)
end

"The deployed AR of `name` (m2) as an ARX with Ψ = 0, after checking it shares the mean model of `base`."
function m2_arx(name, base)
    a, b = load(joinpath(LRS, name, "LinReg.jld2")), load(joinpath(LRS, base, "LinReg.jld2"))
    Matrix(a["c"]) == Matrix(b["c"]) && mean(a["stoch_distr"]) == mean(b["stoch_distr"]) ||
        error("$name does not share $(base)'s mean model")
    phi = Matrix{Float64}(a["ar_phi"])
    size(phi, 1) == 1 && (phi = [phi; zeros(1, NQ)])
    Z = zeros(NQ, NQ)
    return (; Phi = [Matrix(Diagonal(phi[1, :])), Matrix(Diagonal(phi[2, :]))], Psi = [Z, Z],
            Q = Matrix{Float64}(a["ar_sigma_xi"]), phi)
end

ex_fir(nq, off) = fir(off, hcat(Matrix(1.0I, nq, nq), zeros(nq, nq)))
ee_fir(nq, off) = fir(off, hcat(zeros(nq, nq), Matrix(1.0I, nq, nq)))
"corr of two filters' outputs (per component pair on the diagonal: own QoI)."
fir_corr(G, F, H) = (C = fir_cov(G, F, H); C ./ (sqrt.(diag(fir_cov(G, F, F))) * sqrt.(diag(fir_cov(G, H, H)))'))
"ρ_k of a filter's output, k = 1..K, per component (rows k)."
fir_acf(G, F, K) = (v = diag(fir_cov(G, F, F)); permutedims(reduce(hcat, [diag(fir_cov(G, F, fir_shift(F, -k))) ./ v for k in 1:K])))

"Every gate statistic for one set of moments (fit G, held-out G and its centred version)."
function emr_stats(Gf, Gh, Ghc, nq, p, ridge, m2; leads = EMR_LEADS, lrvK = 200, eta_lags = -20:20)
    fe = fit_emr(Gf, nq; p, exog = true, ridge)
    fp = fit_emr(Gf, nq; p, exog = false, ridge)
    mse = Dict{Tuple{String,Int},Vector{Float64}}()
    mods = m2 === nothing ? (("full", fe.arx), ("partner", fp.arx)) : (("full", fe.arx), ("partner", fp.arx), ("m2", m2))
    for (nm, a) in mods, k in leads
        E = arx_pred_err(a, nq, k)
        mse[(nm, k)] = diag(fir_cov(Gh, E, E))
    end
    gp = Dict(k => 1 .- mse[("full", k)] ./ mse[("partner", k)] for k in leads)
    gm = m2 === nothing ? nothing : Dict(k => 1 .- mse[("full", k)] ./ mse[("m2", k)] for k in leads)
    gpm = m2 === nothing ? nothing : Dict(k => 1 .- mse[("partner", k)] ./ mse[("m2", k)] for k in leads)
    xi = fe.F[end]
    rho1_fit, rho1_ho = fir_acf(Gf, xi, 1)[1, :], fir_acf(Ghc, xi, 1)[1, :]
    rho1p_ho = fir_acf(Ghc, fp.F[end], 1)[1, :]
    xc = [fir_corr(Ghc, xi, ex_fir(nq, l)) for l in eta_lags]
    eta_own = vec(maximum(abs, reduce(hcat, [diag(c) for c in xc]); dims = 2))
    eta_all = maximum(maximum(abs, c) for c in xc)
    lv(a) = (s = arx_lagcov(a, lrvK); s.G === nothing ? fill(NaN, nq) : lrv_of(s.G; K = lrvK))
    return (; fe, fp, Lq = diag(fe.L[1][:, 1:nq]), gain = diag(arx_gain(fe.arx)), gp, gm, gpm, mse, rho1_fit, rho1_ho,
            rho1p_ho, eta_own, eta_all, lrv_full = lv(fe.arx), lrv_partner = lv(fp.arx), lrv_m2 = m2 === nothing ? fill(NaN, nq) : lv(m2),
            rho_full = maximum(abs, eigvals(arx_companion(fe.arx.Phi))),
            rho_partner = maximum(abs, eigvals(arx_companion(fp.arx.Phi))),
            lev_rho = [maximum(abs, eigvals(R)) for R in emr_state(fe.L, nq).R],
            lev_rho_p = [maximum(abs, eigvals(R)) for R in emr_state(fp.L, nq; exog = false).R])
end

"The x-driven part of r0 open loop: the ARX filter of the recorded x (from rest, the first `burn` rows dropped)."
function x_driven(arx, X; burn = 2000)
    p, (N, n) = length(arx.Phi), size(X)
    y = zeros(N, n)
    for t in (p + 1):N
        v = zeros(n)
        for j in 1:p
            v .+= arx.Phi[j] * y[t - j, :] .+ arx.Psi[j] * X[t - j, :]
        end
        y[t, :] .= v
    end
    return y[(burn + 1):end, :]
end

pct(v, q) = quantile(filter(isfinite, v), q)
ci(vs) = (pct(vs, 0.05), pct(vs, 0.95))
function fci(x, vs; d = 3, sc = 1.0)
    lo, hi = ci(vs)
    return @sprintf("%.*f [%.*f, %.*f]", d, sc * x, d, sc * lo, d, sc * hi)
end

function emr_gate(name = "LinReg1_nt"; m2name = "$(name)_ar2nw", exog = "q", ridge = EMR_RIDGE, p = nothing, clean = false,
                  nboot = 500, blen = 200, seed = 1, io = stdout, scan = false)
    m = load(joinpath(LRS, name, "LinReg.jld2"))
    # the mean model's own fit rows: recorded by the noise training, else found by reproducing c (`source_rows`)
    rf = haskey(m, "noise_fit_rows") ? (m["noise_fit_rows"][1]:m["noise_fit_rows"][2]) :
         first(source_rows(name, m, Matrix(m["c"]); io = devnull))
    # as noise_ar_offline.jl; "qstar" reads q*^{n+1}, which the record holds one step less far
    rh = (first(steps_of(10, 100)) + 1):min(last(steps_of(10, 100)), size(QR, 2) - 1, size(QSR, 2) - (exog == "qstar"))
    nq = NQ
    fit = emr_data(name, rf; exog, noise = !clean)
    ho = emr_data(name, rh; exog, xmu = fit.xmu, noise = !clean)
    Bf, Bh = block_lagsums(fit.U, EMR_K, blen), block_lagsums(ho.U, EMR_K, blen)
    allf, allh = 1:length(Bf.n), 1:length(Bh.n)
    Gf = block_moments(Bf, allf, fit.noise)
    Gh, Ghc = block_moments(Bh, allh, ho.noise), block_moments(Bh, allh, ho.noise; centre = true)
    m2 = m2name === nothing ? nothing : m2_arx(m2name, name)
    println(io, "==== EMR offline gate: $name, x = $exog, ridge $ridge, ", clean ? "clean record (no window noise)" :
            "window noise as m2 (white N(0, Σ))", "; fit rows $(first(rf))-$(last(rf)) (1-10 TU), ",
            "held out $(first(rh))-$(last(rh)) (10-100 TU); blocks of $blen rows ($(length(Bf.n)) / $(length(Bh.n)))")
    println(io, "     QoIs: ", join(LABELS, " "))
    e0 = maximum(abs, Gf[1][(nq + 1):end, (nq + 1):end] .- fit.Sig) / maximum(diag(fit.Sig))
    @printf(io, "  check: Γ^e_0 on the fit rows vs %s's self-consistent Σ: rel. %.1e (must be ~0)\n", name, e0)
    oc(G) = diag(fir_corr(G, ex_fir(nq, 0), ee_fir(nq, 1)))
    Gfc = block_moments(Bf, allf, fit.noise; centre = true)
    println(io, "  corr(x^n, r0^{n+1}) fit | held out: ", fmt(oc(Gfc); d = 3), " |", fmt(oc(Ghc); d = 3))
    println(io, "  corr(x^n, r0^n)     fit | held out: ", fmt(diag(fir_corr(Gfc, ex_fir(nq, 0), ee_fir(nq, 0))); d = 3), " |",
            fmt(diag(fir_corr(Ghc, ex_fir(nq, 0), ee_fir(nq, 0))); d = 3))
    # beyond the EMR's two-lag reach: does r0 depend on x at long lags (a slow restoring would show as negative values)?
    lagx = (1, 5, 20, 40, 100, 200)
    xl(G) = permutedims(reduce(hcat, [diag(fir_corr(G, ee_fir(nq, 0), ex_fir(nq, -l))) for l in 1:200]))   # 200 × nq
    xf, xh = xl(Gfc), xl(Ghc)
    println(io, "  corr(r0^n, x^{n-l}), l = ", join(lagx, " "), " | min max over l = 1..200; fit rows || held out:")
    for i in 1:nq
        @printf(io, "  %-9s %s | %6.3f %6.3f || %s | %6.3f %6.3f\n", LABELS[i], fmt(xf[collect(lagx), i]; d = 3),
                extrema(xf[:, i])..., fmt(xh[collect(lagx), i]; d = 3), extrema(xh[:, i])...)
    end
    # the levels, p = 1 .. PMAX + 1 (point estimates)
    println(io, "\n  levels (point estimates; full = with x, partner = without):")
    psel = nothing
    for pp in 1:(EMR_PMAX + 1)
        s = emr_stats(Gf, Gh, Ghc, nq, pp, ridge, m2; leads = (1,), lrvK = 200)
        @printf(io, "  p = %d  R² of level %d full %s | partner %s\n", pp, pp, fmt(s.fe.R2[end]; d = 3), fmt(s.fp.R2[end]; d = 3))
        @printf(io, "         ρ1 of the last level: full fit %s | held out %s | partner held out %s\n", fmt(s.rho1_fit; d = 3),
                fmt(s.rho1_ho; d = 3), fmt(s.rho1p_ho; d = 3))
        @printf(io, "         diag G %s | one-step gain over the partner (%%) %s | ρ(companion) %.4f / %.4f\n",
                fmt(s.gain; d = 4), fmt(100 .* s.gp[1]; d = 3), s.rho_full, s.rho_partner)
        psel === nothing && pp <= EMR_PMAX && all(abs.(s.rho1_fit) .< EMR_RHO1) && (psel = pp)
    end
    p === nothing && (p = psel)
    println(io, "  stopping rule (|ρ1| < $EMR_RHO1 in every QoI on the fit rows, p ≤ $EMR_PMAX): p = ",
            psel === nothing ? "none" : psel, p == psel ? "" : "; using p = $p (--p)")
    p === nothing && (p = EMR_PMAX; println(io, "  ⚠️ no p ≤ $EMR_PMAX whitens lag 1; the gate uses p = $p"))
    scan && return nothing
    s0 = emr_stats(Gf, Gh, Ghc, nq, p, ridge, m2)
    sx = emr_stats(Gf, Gh, Ghc, nq, p + 1, ridge, m2; leads = (1,))
    # bootstrap
    rng = Xoshiro(seed)
    bs = Vector{Any}(undef, nboot)
    for b in 1:nboot
        sf, sh = rand(rng, allf, length(allf)), rand(rng, allh, length(allh))
        bs[b] = emr_stats(block_moments(Bf, sf, fit.noise), block_moments(Bh, sh, ho.noise),
                          block_moments(Bh, sh, ho.noise; centre = true), nq, p, ridge, m2)
    end
    col(f) = reduce(hcat, [f(s) for s in bs])                 # nq × nboot
    row(i, f) = vec(col(f)[i, :])
    # (i)
    println(io, "\n==== gate at p = $p (90 % block-bootstrap CI, $nboot replicates)")
    println(io, "(i) the x-block: diag L_1's x-block | steady-state response diag G | held-out MSE gain over the partner (%)")
    pass_i = falses(nq)
    for i in 1:nq
        g1 = row(i, s -> s.gp[1])
        gg = row(i, s -> s.gain)
        pass_i[i] = ci(g1)[1] > 0 && ci(gg)[2] < 0
        @printf(io, "  %-9s Lq %s | G %s | lead 1 %s | lead 40 %s | lead 200 %s  %s\n", LABELS[i],
                fci(s0.Lq[i], row(i, s -> s.Lq); d = 5), fci(s0.gain[i], gg; d = 4), fci(s0.gp[1][i], g1; d = 3, sc = 100),
                fci(s0.gp[40][i], row(i, s -> s.gp[40]); d = 2, sc = 100),
                fci(s0.gp[200][i], row(i, s -> s.gp[200]); d = 2, sc = 100), pass_i[i] ? "PASS" : "fail")
    end
    m2 === nothing || println(io, "    gain over m2 (%), leads 1 / 40 / 200; partner over m2 (%), lead 1:")
    for i in (m2 === nothing ? (1:0) : 1:nq)
        @printf(io, "  %-9s %s | %s | %s || partner %s\n", LABELS[i], fci(s0.gm[1][i], row(i, s -> s.gm[1]); d = 2, sc = 100),
                fci(s0.gm[40][i], row(i, s -> s.gm[40]); d = 2, sc = 100), fci(s0.gm[200][i], row(i, s -> s.gm[200]); d = 2, sc = 100),
                fci(s0.gpm[1][i], row(i, s -> s.gpm[1]); d = 2, sc = 100))
    end
    ev = eigvals(arx_gain(s0.fe.arx))
    println(io, "    eigenvalues of G (real parts): ", fmt(sort(real.(ev)); d = 4))
    item_i = count(pass_i) >= 4 && pass_i[3] && pass_i[4]
    println(io, "  (i) ", item_i ? "PASS" : "FAIL", " ($(count(pass_i)) of 6 QoIs; middle band ", pass_i[3] && pass_i[4] ? "both" : "not both", ")")
    # (ii)
    println(io, "\n(ii) levels: p = $p; ρ1 of the last level, held out | R² of the last level | R² of one more level (→ 0.5)")
    for i in 1:nq
        @printf(io, "  %-9s %s | %.3f | %.3f\n", LABELS[i], fci(s0.rho1_ho[i], row(i, s -> s.rho1_ho); d = 3), s0.fe.R2[end][i],
                sx.fe.R2[end][i])
    end
    acf20 = fir_acf(Ghc, s0.fe.F[end], 20)
    println(io, "    max |ρ_k| of the last level, k = 1..20, held out: ", fmt(vec(maximum(abs, acf20; dims = 1)); d = 3))
    println(io, "    R² of each level (full, fit rows): ", join((fmt(r; d = 3) for r in s0.fe.R2), " ||"))
    item_ii = psel !== nothing && p == psel && all(abs.(s0.rho1_ho) .< EMR_RHO1)
    println(io, "  (ii) ", item_ii ? "PASS" : "FAIL")
    # (iii)
    println(io, "\n(iii) η-test: max_l |corr(r_p^n, x^{n+l})|, l = -20..20, held out (own QoI) | all pairs: ", @sprintf("%.3f", s0.eta_all))
    for i in 1:nq
        @printf(io, "  %-9s %s\n", LABELS[i], fci(s0.eta_own[i], row(i, s -> s.eta_own); d = 3))
    end
    # state-dependent variance (point, + blocks of rows)
    rows, Xi = fir_apply(s0.fe.F[end], ho.U)
    X2 = ho.U[rows, 1:nq]
    cv = [cor(Xi[:, i] .^ 2, X2[:, i]) for i in 1:nq]
    nbl = length(rows) ÷ blen
    cvb = map(1:nboot) do _
        ix = reduce(vcat, [((k - 1) * blen + 1):(k * blen) for k in rand(rng, 1:nbl, nbl)])
        [cor(Xi[ix, i] .^ 2, X2[ix, i]) for i in 1:nq]
    end
    println(io, "    corr(r_p², x) held out (data part; the noise adds a constant): ",
            join((fci(cv[i], [c[i] for c in cvb]; d = 2) for i in 1:nq), "  "))
    item_iii = all(s0.eta_own .< EMR_ETA)
    println(io, "  (iii) ", item_iii ? "PASS" : "FAIL")
    # (iv)
    println(io, "\n(iv) reference only, open loop: long-run variance ratio (200 lags) of r0 drawn with x at its mean")
    for (lab, f) in (("full", s -> s.lrv_full), ("partner", s -> s.lrv_partner), ("m2", s -> s.lrv_m2))
        lab == "m2" && m2 === nothing && continue
        println(io, "  ", rpad(lab, 8), join((fci(f(s0)[i], row(i, f); d = 2) for i in 1:nq), "  "))
    end
    y = x_driven(s0.fe.arx, ho.U[:, 1:nq])
    vy = vec(var(y; dims = 1))
    lag = arx_lagcov(s0.fe.arx, 200)
    if lag.G !== nothing
        vx = diag(lag.G[1])
        ay = [acf(y[:, i], 1:200) for i in 1:nq]
        Sy = [vy[i] * (1 + 2 * sum(ay[i])) for i in 1:nq]
        tot = (Sy .+ vx .* s0.lrv_full) ./ (vy .+ vx)
        println(io, "  full, driven open loop by the recorded x as well: x-part variance / ξ-part ", fmt(vy ./ vx; d = 3),
                "; long-run variance ratio of the sum ", fmt(tot; d = 2))
        # the restoring's size where it would act: the x-part added per step against x's own one-step change
        dx = vec(std(diff(ho.U[:, 1:nq]; dims = 1); dims = 1))
        println(io, "  per step: sd of the x-part / sd of x's one-step change ",
                join((@sprintf("%.1e", v) for v in sqrt.(vy) ./ dx), " "))
    end
    @printf(io, "  spectral radius of the companion: full %.4f, partner %.4f\n", s0.rho_full, s0.rho_partner)
    # (v) variants asked by the literature session (lit note §5.5-5.6; added after the gate ran, reference only)
    println(io, "\n(v) reference, added after the gate: per-level persistence and a Lyapunov-matched level noise")
    for m in 1:p
        R, Rp = emr_state(s0.fe.L, nq).R[m], emr_state(s0.fp.L, nq; exog = false).R[m]
        @printf(io, "  level %d, I + the block on r_%d: spectral radius full %s, partner %s; |eigenvalues| full %s%s\n", m,
                m - 1, fci(s0.lev_rho[m], [s.lev_rho[m] for s in bs]; d = 3),
                fci(s0.lev_rho_p[m], [s.lev_rho_p[m] for s in bs]; d = 3), fmt(sort(abs.(eigvals(R))); d = 3),
                maximum(abs, eigvals(R)) >= 0.95 || maximum(abs, eigvals(Rp)) >= 0.95 ? "  ⚠️ near-unit root" : "")
    end
    @printf(io, "  whole state (levels eliminated): full %.4f, partner %.4f%s\n", s0.rho_full, s0.rho_partner,
            max(s0.rho_full, s0.rho_partner) >= 0.95 ? "  ⚠️ near-unit root" : "")
    sd_fit = sqrt.(diag(fit.Sig))                       # Γ^e_0 on the fit rows (= Σ, checked above)
    sd_ho = sqrt.(diag(Ghc[1])[(nq + 1):end])
    for (lab, f) in (("full", s0.fe), ("partner", s0.fp))
        ly = lyap_level_noise(f, Gf)
        a_ls, a_ly = f.arx, merge(f.arx, (; Q = ly.Q))
        g_ls, g_ly = arx_lagcov(a_ls, 200), arx_lagcov(a_ly, 200)
        sdd(g) = sqrt.(diag(g.G[1]))
        println(io, "  $lab: Q_Lyapunov / Q_least-squares (diag) ", fmt(diag(ly.Q) ./ diag(f.Q); d = 3),
                @sprintf("; min eigenvalue of the raw Q %.1e (max %.1e); M outside the last block / inside %.1e",
                         minimum(eigvals(Symmetric(ly.Qraw))), maximum(eigvals(Symmetric(ly.Qraw))), ly.offrel))
        println(io, "    drawn r0 sd / data sd, fit rows: least squares ", fmt(sdd(g_ls) ./ sd_fit; d = 3), " | Lyapunov ",
                fmt(sdd(g_ly) ./ sd_fit; d = 3), "; held out: ", fmt(sdd(g_ls) ./ sd_ho; d = 3), " |",
                fmt(sdd(g_ly) ./ sd_ho; d = 3))
        println(io, "    long-run variance ratio: least squares ", fmt(lrv_of(g_ls.G); d = 2), " | Lyapunov ",
                fmt(lrv_of(g_ly.G); d = 2))
    end
    println(io, "  (the level noise changes neither the point forecasts nor the levels' residuals: (i)-(iii) are unchanged)")
    println(io, "\n==== verdict: (i) ", item_i ? "PASS" : "FAIL", ", (ii) ", item_ii ? "PASS" : "FAIL", ", (iii) ",
            item_iii ? "PASS" : "FAIL", " -> ", item_i && item_ii && item_iii ? "build the online part (Rik decides)" :
            "do not build the online part")
    return (; s0, sx, bs, p, psel, item_i, item_ii, item_iii)
end

if abspath(PROGRAM_FILE) == @__FILE__
    function argval(flag, default)
        i = findfirst(==(flag), ARGS)
        return i === nothing ? default : ARGS[i + 1]
    end
    vals = ("--exog", "--ridge", "--p", "--boot", "--block")
    pos = [a for (i, a) in enumerate(ARGS) if !startswith(a, "--") && (i == 1 || !(ARGS[i - 1] in vals))]
    clean = "--clean" in ARGS
    name = isempty(pos) ? (clean ? "LinReg1" : "LinReg1_nt") : pos[1]
    emr_gate(name; m2name = clean ? nothing : "$(name)_ar2nw", clean, exog = argval("--exog", "q"),
             ridge = parse(Float64, argval("--ridge", string(EMR_RIDGE))),
             p = (v = argval("--p", nothing); v === nothing ? nothing : parse(Int, v)),
             nboot = parse(Int, argval("--boot", "500")), blen = parse(Int, argval("--block", "200")),
             scan = "--scan" in ARGS)
end
