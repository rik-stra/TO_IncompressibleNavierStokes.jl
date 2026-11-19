# ARMA(2,1) fit for a LinReg's residual (2026-11-19; card `analysis/cards/arma21.md`; Rik: "evaluate an ARMA(2,1)
# based closure online ... trained on the ACF over 100 lags"). Per QoI
#
#     (1 − φ1 B − φ2 B²) z_t = (1 + θ B) ξ_t,
#
# deployed by `RikFlow.LinReg` through the `ar_theta` key (`src/time_series_methods.jl`). Stdlib only, so the tests
# include it bare (V104, `test/test_linreg_arma.jl`); `lrs_ar_variant.jl <src> 21a` builds with it.

using LinearAlgebra, Statistics

"Search box for θ in the ARMA(2,1) fit (`arma21_ls`): θ ≤ 0 (Rik, 2026-11-19, card `analysis/cards/arma21.md` D1)."
const ARMA_THETA = (-0.9999, 0.0)
"Largest pole modulus the fit may reach (Rik, 2026-11-19, card D3: the fit as specified)."
const ARMA_RMAX = 0.9999

"""
    arma21_acov(p1, p2, th) -> (γ0, γ1, γ2)

Autocovariances at lags 0-2 of the ARMA(2,1) per unit innovation variance, from
γ0 − φ1 γ1 − φ2 γ2 = 1 + θ (φ1 + θ),  γ1 − φ1 γ0 − φ2 γ1 = θ,  γ2 − φ1 γ1 − φ2 γ0 = 0
(eliminated in closed form; θ = 0 is the AR(2) variance (1 − φ2) / ((1 + φ2)((1 − φ2)² − φ1²))). Lags k ≥ 3
follow the AR recursion. Defined for a stationary AR part.
"""
function arma21_acov(p1, p2, th)
    a = (1 + p2) / (1 - p2)
    g0 = (1 + th * (p1 + th) + p1 * th * a) / ((1 - p2^2) - p1^2 * a)
    g1 = (p1 * g0 + th) / (1 - p2)
    return g0, g1, p1 * g1 + p2 * g0
end

"ARMA(2,1) ACF at lags 0:L and γ0, the marginal variance per unit innovation variance."
function arma21_acf(p1, p2, th, L)
    g0, g1, g2 = arma21_acov(p1, p2, th)
    r = zeros(L + 1)
    r[1] = 1.0
    L >= 1 && (r[2] = g1 / g0)
    L >= 2 && (r[3] = g2 / g0)
    for k in 3:L
        r[k + 1] = p1 * r[k] + p2 * r[k - 1]
    end
    return r, g0
end

"Σ_{k=1..L} (ρ_ARMA(k) − racf[k+1])², without allocating (the fit's objective)."
function arma21_sse(p1, p2, th, racf, L)
    g0, g1, g2 = arma21_acov(p1, p2, th)
    r1, r2 = g1 / g0, g2 / g0
    s = (r1 - racf[2])^2 + (L >= 2 ? (r2 - racf[3])^2 : 0.0)
    a, b = r2, r1                       # ρ(k−1), ρ(k−2)
    @inbounds for k in 3:L
        c = p1 * a + p2 * b
        s += (c - racf[k + 1])^2
        b, a = a, c
    end
    return s
end

"Moduli of the AR part's poles (roots of z² − φ1 z − φ2), largest first."
arma_poles(p1, p2) = (d = sqrt(complex(p1^2 + 4p2)); sort(abs.([(p1 + d) / 2, (p1 - d) / 2]); rev = true))

"""
Inside the fit's set: the AR(2) rule (φ1 ≥ 0, φ2 ≤ 0; 🔒 2026-10-07), stationary with poles ≤ ARMA_RMAX, and θ in
`thr`. With φ2 ≤ 0 ≤ φ1 the largest pole modulus is (φ1 + √(φ1² + 4φ2))/2 for real poles and √(−φ2) for complex ones.
"""
function arma21_ok(p1, p2, th, thr; rmax = ARMA_RMAX)
    (p1 >= 0 && p2 <= 0 && thr[1] <= th <= thr[2]) || return false
    d = p1^2 + 4p2
    r = d >= 0 ? (p1 + sqrt(d)) / 2 : sqrt(-p2)
    return r <= rmax
end

"Nelder–Mead (standard coefficients) on an unconstrained vector; derivative-free, deterministic."
function nelder_mead(f, x0; step = 0.1, maxit = 4000, ftol = 1e-13, xtol = 1e-9)
    n = length(x0)
    X = [float.(copy(x0)) for _ in 1:(n + 1)]
    for i in 1:n
        X[i + 1][i] += step
    end
    Fv = [f(x) for x in X]
    for _ in 1:maxit
        o = sortperm(Fv); X = X[o]; Fv = Fv[o]
        abs(Fv[end] - Fv[1]) <= ftol * (1 + abs(Fv[1])) && maximum(norm(X[i] - X[1]) for i in 2:(n + 1)) < xtol && break
        xc = sum(X[1:n]) / n
        xr = xc + (xc - X[end]); fr = f(xr)
        if fr < Fv[1]
            xe = xc + 2 * (xc - X[end]); fe = f(xe)
            fe < fr ? (X[end] = xe; Fv[end] = fe) : (X[end] = xr; Fv[end] = fr)
        elseif fr < Fv[n]
            X[end] = xr; Fv[end] = fr
        else
            xk = fr < Fv[end] ? xc + 0.5 * (xr - xc) : xc + 0.5 * (X[end] - xc)
            fk = f(xk)
            if fk < min(fr, Fv[end])
                X[end] = xk; Fv[end] = fk
            else
                for i in 2:(n + 1)
                    X[i] = X[1] + 0.5 * (X[i] - X[1]); Fv[i] = f(X[i])
                end
            end
        end
    end
    i = argmin(Fv)
    return X[i], Fv[i]
end

"""
    arma21_ls(racf; L = 100, thr = ARMA_THETA, extra = (), rmax = ARMA_RMAX) -> (p1, p2, th, sse)

ARMA(2,1) whose ACF best matches `racf` (lags 0:L) at lags 1..L by least squares, over the AR(2) rule's set and θ in
`thr` (`arma21_ok`). Global by construction: a grid on φ2 ∈ [−0.98, 0], φ1 ∈ [0, 1.98] at 0.02, and a grid of real
pole pairs at 0.02 made dense near the unit circle (0.98 … 0.9999), both with θ at 0.02 and dense near ±1 inside
`thr`; then Nelder–Mead (twice, the second from the first's end with a small step) from the 20 best grid points and
from each `extra` candidate (e.g. the AR(2) on the same lags, θ = 0), in a smooth map onto the closed set
(φ2 = −R² sin²a, φ1 = (R − φ2/R) sin²b, θ = lo + (hi − lo) sin²c, R = `rmax`: exactly the set where every pole
has modulus ≤ R); the best is returned. Near-white
ACFs have flat valleys (pole–zero pairs that nearly cancel): the minimum is then not unique.
"""
function arma21_ls(racf; L = 100, thr = ARMA_THETA, extra = (), rmax = ARMA_RMAX)
    lo, hi = thr
    sse(p1, p2, th) = arma21_ok(p1, p2, th, thr; rmax) ? arma21_sse(p1, p2, th, racf, L) : Inf
    # θ: 0.02 steps plus a dense set near ±1 (slow pole–zero pairs live there), clipped to the box
    edge = (0.98, 0.99, 0.995, 0.998, 0.999, 0.9995, 0.9999)
    ths = sort(unique(filter(t -> lo <= t <= hi, [lo; hi; collect(-0.98:0.02:0.98); collect(edge); .-collect(edge)])))
    cand = Tuple{Float64, Float64, Float64, Float64}[]
    for p2 in -0.98:0.02:0.0, p1 in 0.0:0.02:1.98, th in ths      # complex and real poles
        e = sse(p1, p2, th)
        isfinite(e) && push!(cand, (e, p1, p2, th))
    end
    rs = [collect(0.0:0.02:0.96); collect(edge)]                   # real poles a ≥ b ≥ 0, dense near the unit circle
    for (ia, a) in enumerate(rs), b in rs[1:ia], th in ths
        e = sse(a + b, -a * b, th)
        isfinite(e) && push!(cand, (e, a + b, -a * b, th))
    end
    sort!(cand; by = first)
    starts = [(c[2], c[3], c[4]) for c in cand[1:min(20, length(cand))]]
    append!(starts, [Tuple(Float64.(c)) for c in extra])
    R = rmax
    # the closed set exactly: φ2 ∈ [−R², 0] (complex poles inside R), φ1 ∈ [0, R − φ2/R] (real poles ≤ R)
    tomap(x) = (q2 = -R^2 * sin(x[1])^2; q1 = (R - q2 / R) * sin(x[2])^2; (q1, q2, lo + (hi - lo) * sin(x[3])^2))
    frommap(p1, p2, th) = [asin(sqrt(clamp(-p2 / R^2, 0, 1))), asin(sqrt(clamp(p1 / (R - p2 / R), 0, 1))),
                           asin(sqrt(clamp(hi > lo ? (th - lo) / (hi - lo) : 0.0, 0, 1)))]
    f(x) = (p = tomap(x); e = sse(p...); isfinite(e) ? e : 1e300)
    best = (Inf, (NaN, NaN, NaN))
    for s in starts
        e0 = sse(s...)
        isfinite(e0) && e0 < best[1] && (best = (e0, s))
        x, v = nelder_mead(f, frommap(s...))
        x, v = nelder_mead(f, x; step = 0.01)
        v < best[1] && (best = (v, tomap(x)))
    end
    p1, p2, th = best[2]
    return p1, p2, th, best[1]
end

"""
    arma_filter(z, p1, p2, th) -> (m, v)

The deployed warm start's filter (`time_series_methods.jl`, `ar_warm_residual!`) along a whole series: m[t] =
E[ξ_t | z_1..z_t] in z's units and v[t] its variance per unit innovation variance, t ≥ 3, started at ξ_2 ~ N(0, 1);
m[1:2] = 0, v[1:2] = 1. Once v is small, m is the inverse filter ξ_t = z_t − φ1 z_{t−1} − φ2 z_{t−2} − θ ξ_{t−1}.
"""
function arma_filter(z, p1, p2, th)
    N = length(z)
    m = zeros(N); v = ones(N)
    for t in 3:N
        e = z[t] - p1 * z[t - 1] - p2 * z[t - 2] - th * m[t - 1]
        F = th^2 * v[t - 1] + 1
        m[t] = e / F
        v[t] = th^2 * v[t - 1] / F
    end
    return m, v
end

"""
One-step dispersion: the model's one-step predictive variance σ_ξ² (1 + θ² v) over the realised squared one-step
error of its own filter (`arma_filter`), t > 100; 1 = calibrated one step ahead, < 1 under-dispersed.
"""
function arma_disp(z, p1, p2, th, s2xi)
    m, v = arma_filter(z, p1, p2, th)
    t = 101:length(z)
    e = z[t] .- p1 .* z[t .- 1] .- p2 .* z[t .- 2] .- th .* m[t .- 1]
    return mean(s2xi .* (1 .+ th^2 .* v[t .- 1])) / mean(abs2, e)
end
