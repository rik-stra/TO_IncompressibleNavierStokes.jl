# Card: x1 — an "X-only" mean model (no past corrections in the regressor), offline check, opened 2026-11-11

Spec: `meta_files/lit_own_draws_2026-11-11.md` §5.6 (Crommelin & Edeling 2021 `[F]`, Gagne 2020 `[F]`: conditioning a
closure on its own previous subgrid term is not robust; conditioning on the resolved state is). Rik, 2026-11-11, via the
literature session: "Yes, check it". Offline only; Rik decides on any coupled runs.
⚠️ **Motivated post hoc**: proposed after the step-2b, m2, q1/q2 and EMR results.

🔒 The criterion below was written before the check ran.

## Model

At λ = 0, LinReg1's history (q, q*) spans (q*, dQ): it conditions on the past corrections, and online on its own past
draws. Two variants leave the corrections out of the regressor (λ = 0, h = 5, LinReg1's target q^n, scaling and fit
rows 405–3999 = 1–10 TU; judged on 10–100 TU):
- **A (default):** [q*^n; q*^{n−1}; …; q*^{n−5}; 1], the starred history only;
- **B:** [q*^n; q^{n−1}; …; q^{n−5}; 1], the corrected history only.
Both still see past corrections through the LES's q*: the physical channel. Each gets its own MVG (Σ = the MLE of its
residual on the fit rows), as LinReg1.

## Measures (script `analysis/xonly_offline.jl`)

Per QoI, unit LinReg1's clean rms on 10–100 TU (as Table `tab: own-draws`):
1. the one-step error on the recorded history (the cost of dropping dQ);
2. the response per unit draw, √((error on noisy inputs / fitted noise)² − 1), with Eq. window noise (white N(0, Σ)
   draws of the variant's own Σ, anchored at the prediction step; exact, no draws). References: LinReg1 2.45 / 2.38,
   LinReg1_nt 0.66 / 0.76, LinReg7 0.58 / 0.57 (middle band);
3. the residual ACF on the recorded and on the noisy history, and its long-run variance ratio (200 lags);
4. cond(X'X) of the scaled design.
Intervals: 90 % block bootstrap as the EMR gate (0.5 TU blocks; fit and held-out blocks resampled independently, the
fit redone per replicate) for 1 and 2; for 3 the held-out blocks only, fit fixed; 4 is a point value.

## Criterion (written before the run)

A variant is **worth coupled runs** only if, in **both** Z[7,15] and E[7,15]:
- its response per unit draw is ≤ 0.80 (point estimate), and
- its error on the recorded history is clearly below LinReg1_nt's 1.96 / 2.12: the 90 % CI's upper end below it.

That is, it beats step 2b's trade-off offline. Otherwise: report, no runs. Rik decides on any coupled runs.

## Expected

- A loses most of the one-step skill that the corrections carry, maybe beyond LinReg1_nt's error. Its response stays
  sizeable, because q* differences still carry the past draws.
- B: q^{n−1} carries no draw in the anchored frame, so its response may be small. Its error is between LinReg1's and A's.

## Post hoc (2026-11-11, laptop; one run, seed 1, 500 replicates; log `xonly_offline.log` in the side-session notes folder)

**Verdict: A FAIL, B FAIL → no coupled runs.**

| QoI | Z[0,6] | E[0,6] | Z[7,15] | E[7,15] | Z[16,32] | E[16,32] |
|---|---|---|---|---|---|---|
| A (q* only): error / LinReg1's | 3.43 [3.36, 3.96] | 1.56 [1.53, 1.60] | **8.24** [7.93, 9.19] | **15.0** [14.6, 17.3] | 2.85 [2.68, 3.21] | 2.94 [2.84, 3.23] |
| A: response per unit draw | 1.84 [1.35, 3.40] | 1.61 [1.01, 3.36] | **4.44** [3.76, 5.64] | **2.78** [2.07, 4.44] | 4.01 [3.01, 5.73] | 6.93 [5.69, 8.54] |
| B (q only): error / LinReg1's | 1.27 [1.25, 1.28] | 1.26 [1.24, 1.28] | 1.01 [1.00, 1.01] | 1.03 [1.01, 1.03] | 1.01 [0.99, 1.01] | 1.01 [0.99, 1.01] |
| B: response per unit draw | 0.62 [0.56, 0.76] | 0.48 [0.42, 0.67] | **2.30** [2.18, 2.43] | **2.06** [1.97, 2.18] | 0.76 [0.58, 1.00] | 1.17 [1.01, 1.36] |
| LinReg1: response | 0.94 | 0.99 | 2.46 | 2.38 | 1.03 | 1.30 |

- **A** loses the skill: 8 and 15 times LinReg1's error in the middle band (LinReg1_nt 1.96 / 2.12; LinReg7 7.7 / 11.8).
  Its response is larger than LinReg1's: rebuilding the corrections from q* differences, it reads the draws those
  differences carry. Its recorded residual is strongly coloured (lag 1 0.86–0.98, long-run variance ratio 44–88).
- **B** keeps the skill: 1.01 / 1.03 of LinReg1's error in the middle band, 1.26–1.27 in the large scales. But its
  response is 2.30 / 2.06, nearly LinReg1's. 🔑 The corrected levels carry the past corrections too:
  q^{n−1} − q^{n−2} is the LES tendency plus dQ^{n−1}, and q*^n supplies the tendency. So "q only" spans nearly what
  (q, q*) spans, and the own-draw response does not come from the dQ columns alone.
- Taken together: in our regressor the past corrections cannot be removed without removing the skill. The X-only
  configuration of Crommelin & Edeling (A) costs what LinReg7's ridge costs offline, without lowering the response.
- cond(X'X): LinReg1 3.4e12, A 6.6e10, B 3.7e10.
- ⚠️ On the response measure: √((noisy / fitted)² − 1) equals the gain √(response variance / Σ) when Σ is the clean
  residual's (LinReg1, A, B: both are printed and agree within 0.11, the held-out clean error against the fitted sd). For a self-consistent Σ (LinReg1_nt) it does not:
  the formula gives 0.20 / 0.20 there, and the quoted 0.66 / 0.76 is the gain. The criterion is failed under either.
- Wiring checks: the full design's least squares is LinReg1's c (prediction 7e-14), its Σ is LinReg1's MVG (3e-9), and its
  noisy / drawn equals `noise_ar_offline.jl`'s (3e-6). No test file: this is an offline check, not a builder.
