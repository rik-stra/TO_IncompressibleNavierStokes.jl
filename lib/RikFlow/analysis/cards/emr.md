# Card: e1 — EMR two-level residual model on the noise-trained unregularized baseline (offline gate), opened 2026-11-11

Spec: `meta_files/lit_own_draws_2026-11-11.md` §5.4 (candidate (c)); Rik, 2026-11-11: "let us consider this one",
offline first, by a new agent. Source: Kondrashov, Chekroun & Ghil 2015 (KCG), Physica D 297:33, `[F]` (lit note).
⚠️ **Motivated post hoc**: proposed after m2, q1 and q2 were scored coupled (the AR on LinReg1_nt restores the short-lead
calibration and costs the long runs; claim C5).

🔒 Gate criteria below were fixed (in the script header and here) before the gate ran on the record.

- [ ] Rik has seen the card.
- [ ] D1–D4 decided (defaults used for the gate; none changes the verdict, see Post hoc).
- [ ] D5: build the online part? **Recommendation: no** (the gate fails).

## Model (scaled output units of LinReg1_nt)

- **Main level:** q^n = LinReg1_nt(history^n) + r0^n (the deployed mean, unchanged).
- **Hidden level m = 1..p:** r_{m−1}^{n+1} − r_{m−1}^n = L_m [x^n; r0^n; …; r_{m−1}^n] + r_m^n.
- **Last level:** r_p ~ N(0, Q), white, constant Q.
- **x** (D1): the corrected level q^n minus its fit-rows mean.
- **Fit:** least squares level by level (KCG App. A), ridge (D2) on the standardised regressors.
- **Stopping (D3):** the first p ≤ 5 with |ρ1| < 0.05 of the last level in every QoI on the fit rows (R² of one more
  level → 0.5).
- **Partner:** the same levels without x. With p levels it is exactly the least-squares VAR(p) of r0 (the levels' spans
  nest), a full-matrix m2. Also compared with m2 itself (`LinReg1_nt_ar2nw`, deployed φ, Σ_ξ).
- **Data, as m2:** r0 = LinReg1_nt's residual given the noisy history (Eq. window noise, white N(0, Σ) draws of its
  `stoch_distr`). Exact in the noise: every level's residual is a filter of u = [x; r0], so each level's normal
  equations are filter covariances of u's lagged covariances (the record's, 1/N, plus the noise's expectation A W_l A' on
  the r0 block). No draws. Fit on LinReg1_nt's fit rows 405–3999 (1–10 TU), judged on 10–100 TU (rows 4001–40000).
- **ARX form** (what the closure would draw, and what the gate reads): eliminating the levels gives
  r0^{n} = Σ_{j≤p} (Φ_j r0^{n−j} + Ψ_j x^{n−j}) + ξ. The steady-state response of r0 to a sustained x anomaly is
  G = (I − Σ Φ_j)⁻¹ Σ Ψ_j; restoring means diag G < 0.

## Gate (offline only; no online closure is built before Rik decides)

Script `analysis/emr_offline.jl` (`julia --startup-file=no --project=. analysis/emr_offline.jl`; 3.5 min on the laptop).
90 % percentile intervals, block bootstrap: 0.5 TU blocks (17 fit, 180 held out), resampled independently, the levels
refitted per replicate, 500 replicates; m2 fixed.

- **(i)** per QoI: held-out one-step MSE gain over the partner (same p) with CI > 0, AND diag G with CI < 0. The item
  passes in ≥ 4 of 6 QoIs including Z[7,15] and E[7,15]. Reported: leads 40 / 200 (0.1 / 0.5 TU, open loop on the
  recorded x), gains over m2, diag of L_1's x-block.
- **(ii)** the stopping rule finds p ≤ 5, and at that p held-out |ρ1| < 0.05 in every QoI.
- **(iii)** η-test: max over lags −20..20 of |corr(r_p^n, x^{n+l})| (own QoI, held out) < 0.05 in every QoI.
- **(iv)** reference only (the restoring acts through the LES; open loop cannot show it): long-run variance ratio of the
  drawn r0 (x at its mean) against m2's and the partner's.
- **Build the online part only if (i), (ii) and (iii) pass**, and then only on Rik's word.

## Decisions for Rik (defaults proposed; the gate ran at the defaults)

- **D1 — exogenous block.** Default: the corrected level q^n (anomaly; with no intercept in the levels, level and anomaly
  differ only by the mean). Alternatives: q*^{n+1} (the next predictor), dQ^n = q^n − q*^n. Scanned: same p, same
  verdict (one-step gain over the partner within ±0.15 % for all three).
- **D2 — ridge.** Default 1e-6 on the standardised regressors (per unit of the Gram matrix; it acts only where the six
  levels are collinear). Scanned 0, 1e-4, 1e-2: verdict unchanged; the resolved diag G of Z[7,15] and E[16,32] at 1e-6
  shrinks to ~0 at 1e-2 (Post hoc).
- **D3 — number of levels.** Default: the stopping rule, which gives p = 2 (two hidden levels).
- **D4 — window noise.** Default as m2 (white N(0, Σ) draws in the window). Clean (LinReg1, no window noise) rerun on
  Rik's word, 2026-11-11 (Post hoc (vi)): same verdict. Not run: the self-consistent variant (the
  EMR's own coloured draws in the window, as q1 did for m2); q1 showed that this consistency did not change the coupled
  outcome, and (i) gives it nothing to act on.
- **D5 — the online part.** Recommendation: **do not build** (gate FAIL). If Rik wants it anyway, the list is below.

## If built (not started)

- Online state: the ARX form needs only the last p residuals and the last p x's. The existing AR closures already keep
  the residual state (`ar_state`, `ts_noise.jl`; diagonal φ). Needed: full matrices Φ_j, the Ψ_j x term with x = the
  scaled level q^n minus `emr_xmu`, new keys in `LinReg.jld2`, and `draw_eta` reading q^n.
- Initialisation (KCG App. B): the AR closures warm-start from the last p replayed steps' realised residual (clean,
  from the recorded history; `ar_warm_residual!` in `time_series_methods.jl`), with a burn-in from zero as fallback.
  In the ARX form this is the same push plus the recorded q^n of those steps: no backward integration is needed.
- Export (a builder writing `LinReg1_nt_emr2`) and tests: Ψ = 0 with diagonal Φ must reproduce m2 bit for bit; the
  warm start must equal the data's residual and x.

## Post hoc (2026-11-11, laptop; the gate ran once at the defaults, then the D1/D2 scans)

**Verdict: (i) FAIL, (ii) PASS, (iii) FAIL (borderline) → do not build the online part.** Logs (gate + D1/D2 scans)
in the side-session notes folder `local_54bf9f03-…/emr_*.log`; numbers in `results_LSTMS.md` §39. Two runs of the
gate gave identical output (seed 1).

- (i) The x-block adds nothing held out. One-step gain over the partner −0.08 to +0.02 % (none resolved above 0;
  E[16,32] resolved below); at 0.1 and 0.5 TU −0.01 to −0.35 % (resolved worse in E[7,15], E[16,32]). diag G is
  negative and resolved in Z[7,15] and E[16,32], but this is collinearity among the six levels: it vanishes at ridge 1e-2
  with the same zero gain. Along the realised anomalies the q-driven part of r0 has ≤ 0.3 % of the ξ-driven part's
  variance; per step its sd is 0.5–1.2 % of the sd of q's own one-step change.
- Why: LinReg1_nt's penalty (its window noise) does not reach q^{n−1}, q*^n or the bias, so its residual keeps the
  least-squares orthogonality there: on the fit rows corr(q^n, r0^{n+1}) = 0.000 in all six QoIs (held out ≤ 0.056,
  positive). Over l = 1…200 lags corr(r0^n, q^{n−l}) stays within −0.020 to 0.017 on the fit rows (held out −0.020 to
  0.055): the record holds no slow restoring for any hidden level to learn.
- (ii) p = 2; held-out |ρ1| ≤ 0.030; R² of a third level 0.500–0.505.
- (iii) 0.018–0.056 held out; E[0,6] 0.056, Z[7,15] 0.053, E[7,15] 0.050 at or over the line. The last level's variance
  follows the level (corr(r_2², q) 0.12–0.34), which a constant Q cannot carry.
- (iv) Long-run variance ratio of the drawn r0: EMR 1.58–3.10, partner 1.57–3.09, m2 1.69–2.96. The EMR draws m2's
  low-frequency power.
- (v) Added after the gate on the literature session's request (lit note §5.5–5.6), reference only:
  - the last level's noise from the discrete Lyapunov relation (SLICK) = the least-squares Q to three digits, PSD
    without projection; the drawn r0's sd is the data's on the fit rows, 0.95–0.99 of it held out, under either Q;
  - each level's persistence: level 1 0.615 [0.594, 0.631], level 2 0.119; whole state 0.510. No near-unit root.
  - Neither touches (i)–(iii).
- (vi) **Clean-record rerun** (Rik, via the literature session, 2026-11-11: "Yes, rerun clean"; D4 = clean, KCG's own
  setting; `--clean`): main level LinReg1 (λ = 0), r0 = its residual on the recorded history, no window noise, no m2.
  **Verdict unchanged: (i) FAIL, (ii) PASS, (iii) FAIL.**
  - p = 1: r0 is white already (R² of level 1 0.500–0.509, held-out ρ1 ≤ 0.040), so no hidden memory to fit.
  - The q-block's gain over the partner is −0.002 to +0.002 % one step and ~0 at 0.1–0.5 TU; diag G within ±0.0002, not
    resolved.
  - corr(r0^n, q^{n−l}) over 1–200 lags: [−0.013, 0.011] fit, [−0.008, 0.038] held out.
  - η-test 0.029–0.069 (three QoIs over 0.05).
  - Persistence 0.022; long-run variance ratio of the drawn r0 0.97–1.00.
- Not in the criteria, added after the first run (descriptive): the long-lag correlations, the D1/D2 scans, (v) and (vi).
- Tests V99 (`test/test_emr.jl`): 74 pass. One claim corrected while writing them: successive least squares does not
  recover a two-level generating EMR level by level when x is exogenous (level 1 misses r_1, which correlates with r0);
  the gate reads the ARX that the fit implies, and the one-level recovery and the partner = VAR(p) identity are pinned.
