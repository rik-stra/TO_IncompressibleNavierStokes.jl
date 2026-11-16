# Card: an explicit noise memory on step 4's best mean (k1a + AR(2) on its own draws), opened 2026-11-13

Rik, 2026-11-13 (via the paper session): "how about we try 2. Explicit noise memory". In parallel, the step-4 session tries
a windowed bias loss.

⚠️ **Motivated post hoc.** This was proposed after:
- the step-4 and step-5 reviews;
- the mechanism tests;
- the histnoise test (the clean start does not explain LinReg1_nt's narrow short-lead spread).

k1a (`LinReg1_nt_CNN_crps_nt_headcorr`) has the best long runs (D 0.32), but its short leads are too narrow: 13–15
calibrated cells against LinReg1's 28. It draws white noise while its residual is red.

🔒 **Once any coupled number of M1 exists, nothing above "Post hoc" changes.**

## M1 (the linear version)

**Mean.** k1a's deployed mean, frozen: the same `StochLSTM` weights, skip, scaling and input map, byte for byte. Only
the emission head (`bd`, `LR`) and `scaling.ar_phi` change.

**Noise.** A diagonal AR(2) on the closure's own draws, in the standardised target:
- z^n = Φ1 z^{n-1} + Φ2 z^{n-2} + ξ^n, with ξ^n ~ N(0, Σ_ξ) and Σ_ξ = D R D. This is the head's draw, and
  `StochLSTM`'s existing `ar_phi` recursion (`ts_noise.jl`, shared with LinReg's m2/q1).
- Zero mean: no μ is added, so the mean stays k1a's.
- Deployment needs no src change.

**Fit: the residual given the noisy history, at the fixed point (as q1, with the mean frozen).**
- Rows: 1–10 TU, k1a's noise rows (`S_noisy`). 🔒 Nothing past 10 TU.
- **Paths.** R = 8 continuous paths of the AR over those record columns:
  - burnt in for 500 steps;
  - fixed standard normals (common random numbers across iterations, so the map is deterministic);
  - each path enters every later window through the anchored window noise (`window_noise`, Eq. window noise), as
    online.
- **Residual.** e^n = y^n − m(x^n + dx^n). m is k1a's deployed mean (`cnn_window!`, Float64), skip included.
- **Fit.** From e's lagged second moments about zero, Γ_k for k = 0–20, pooled over the paths:
  - φ per QoI by `ar2_ls` on Γ_k[i,i]/Γ_0[i,i], restricted to φ1 ≥ 0, φ2 ≤ 0;
  - R from the exact innovation covariance;
  - all as q1 (`ar_from_lagcov`, reused unchanged from `lrs_noise_ar_variant.jl`).
- **Iteration.** Start from k1a (φ = 0, its Σ). Stop when φ repeats exactly and Σ_ξ changes by < 1e-8 relative. A
  φ cycle is broken as in q1: hold each candidate φ fixed and keep the one with the smaller excess ACF objective.

**D1 (proposed): Φ diagonal.** Full A1 and A2 would need new src in the CNN noise path, owned by the step-5 session,
and the deadline is Tue 17 Nov. The fit reports the residual's off-diagonal lag-1 correlation, so we see what the
diagonal misses.

**D2 (Rik decides at the gate; both are computed offline): the level of the draws.**
- **(a) q1's rule.** D matches the AR's marginal variance to the residual's Γ_0, so level and colour are both at the
  fixed point. k1a's learned sd is 1–5 % above its residual under its own noise, so (a) also lowers the level a
  little (k1a's ×0.92 arm: D 0.38, b −3.8 %).
- **(b) k1a's level** (recommended). The AR's marginal variance is k1a's learned sd², so M1 differs from k1a in
  colour only. Only φ and R iterate.

## Offline report (desktop or laptop, before any coupled run)

1. **The fixed point:** iterations, the last relative change, φ, and the innovation sd over the marginal sd.
2. **The colour match per lag:** the drawn AR's ACF against the residual's, given the noisy history at the fixed point.
   - on the fit rows (1–10 TU) and held out (10–100 TU);
   - lags 1, 2, 5, 10, 20.
3. **The long-run variance ratio** 1 + 2 Σ_{k=1}^{K} ρ_k:
   - the drawn AR's, exact (K = 200);
   - the residual's, empirical, on 10–100 TU (K = 50 and 200);
   - and the drawn AR's against white (1).
4. **The response to own draws**, rms(m(x + dx) − m(x)) / noise sd, with the skip included.
   - The mean is deterministic, so this is exact given the path: the corrected measure, with no Monte Carlo of the
     mean.
   - On 10–100 TU, 3 paths with the step-5 seeds (`Xoshiro(4000 + rep)`).
   - The check: k1a with its white draws must give 0.511 0.416 0.769 0.808 0.423 0.566 to the third decimal
     (`gen_owndraws.jl`, CRN).
5. **The noisy error over the drawn sd** (k1a 1.08 1.09 1.14 1.08 1.11 1.14).
6. **A short-lead spread proxy**, labelled as a proxy: sqrt(Var Σ_{t≤L} z_t, AR / white) at leads 25, 50, 100 and 200.
   This is the spread of the summed draws, without the closure–solver feedback.
7. **The white limit (a check).** With φ ≡ 0 and k1a's Σ, the residual's correlation on 1–10 TU must be k1a's
   `S_noisy` correlation, up to Monte Carlo noise (max |Δρ| ≤ 0.05; `S_noisy` used 4 independent windows per row).

## The gate before any coupled run (Rik, via the paper session)

1. The fixed point is reached (the stopping rule above, or a 2-cycle broken by the tie-break, reported).
2. **The response to own draws ≤ 1.02 × k1a's in every QoI.**
3. **The mean equals k1a's bit for bit.**
   - Every weight but `bd` and `LR` is identical (`===`).
   - `scaling` is identical but for `ar_phi`.
   - The deployed closure with `stochastic = false` gives k1a's mean on 20 random windows exactly.

## Coupled (only after the gate and Rik's go-ahead)

- **A training hindcast against k1a**, which reuses `D6train_LinReg1_nt_CNN_crps_nt_headcorr` if it matches; short-lead
  calibration is the target. Then **5 long runs** with k1a's replica seeds.
- **Prediction:** better short-lead calibration than k1a. That means a higher spread–skill ≤ 0.5 TU, moving toward 1,
  with the ensemble-mean error unchanged.
- **Risk to watch:** m2 and q1, where AR colour cost the long runs (D 0.96 against LinReg1_nt's 0.76) through
  low-frequency power. Does k1's excursion-preventing mean protect against that?

## Post hoc

### Offline, 2026-11-13 (laptop, `--project=.`)

The tool and the closure:
- `tools/noise_memory_k1.jl` (8 paths, 3591 fit rows) writes
  `TO_LSTM/step3/noise_memory/LinReg1_nt_CNN_crps_nt_headcorr_m1.jld2`.
- `tools/ar_closure_noise.jl … b` writes the closure `step3/closures/LinReg1_nt_CNN_crps_nt_headcorr_ar2b`
  (sha256 cfc05724…). It is not deployed.

**Checks.**
- **The white limit (card item 7):** PASS. Under the injected diagonal head, the residual's sd is 0.99–1.01 of
  `S_noisy`'s and its correlation is within 0.022.
  - A first version compared against k1a's deployed, correlated Σ; that is not what `S_noisy` used (|Δρ| 0.136).
- **k1a's own response:** the white path reproduces `gen_owndraws.jl`'s CRN numbers, 0.512 0.416 0.769 0.808
  0.423 0.566 against 0.511 … 0.566. Its noisy error over the drawn sd is 1.08 1.09 1.14 1.08 1.11 1.14, as reported.

**k1a's residual given its own white draws is red, but only over a few steps.**
- Lag 1: 0.34 0.33 0.47 0.54 0.16 0.25. Lag 2: 0.15 0.13 0.14 0.24 0.02 0.05. About 0 from lag 5.
- The largest off-diagonal lag-1 cross-correlation is 0.25; the diagonal Φ leaves it out.
- The residual's long-run variance ratio on 10–100 TU is 2.2–4.9 (K = 50), against the white draws' 1.

**Fixed points.**

| | (b) k1a's level | (a) q1's rule (level = the residual's) |
|---|---|---|
| reached | yes: 27 iterations, last ΔΣ 2.2e-10; a 2-cycle of identical lattice points, tie-break gap 0 | **no: a runaway** |
| φ1 | 0.485 0.417 0.969 1.196 0.229 0.359 | → 1.60 in every QoI |
| φ2 | 0 0 −0.346 −0.456 0 0 | → −0.995 |
| innovation sd / marginal sd | 0.88 0.91 0.65 0.51 0.97 0.93 | — |
| marginal sd / k1a's | 1 (by construction) | 1.03–1.10 at iteration 1, 1.1–2.2 at 10, 17–528 at 60 |

(b) is AR(1) in the large and small scales and an underdamped AR(2) in the middle band. Its pole moduli are 0.59 and
0.68, with periods of ~10 and ~13 steps.

**M1 (b) on 10–100 TU, against k1a** (per QoI Z[0,6] E[0,6] Z[7,15] E[7,15] Z[16,32] E[16,32]):

| | k1a | M1 (b) |
|---|---|---|
| drawn ACF, lag 1 / 2 | 0 / 0 | 0.49 0.42 0.72 0.82 0.23 0.36 / 0.24 0.17 0.35 0.53 0.05 0.13 |
| residual ACF, lag 1, 1–10 TU / 10–100 TU | 0.16–0.54 / 0.16–0.56 | 0.45 0.40 0.73 0.82 0.22 0.36 / 0.46 0.40 0.73 0.82 0.22 0.38 |
| long-run variance ratio, drawn (K 200) | 1 | 2.88 2.43 2.98 3.81 1.60 2.12 |
| long-run variance ratio, residual (K 50 / K 200) | 4.91 2.56 2.23 3.30 2.40 2.72 / 6.48 2.92 2.63 3.79 2.36 3.38 | 5.19 2.84 2.90 4.10 2.64 3.07 / 6.58 3.17 3.05 4.21 2.58 3.74 |
| **response to own draws** | 0.512 0.416 0.769 0.808 0.423 0.566 | **0.611 0.495 0.916 1.001 0.456 0.589** |
| noisy error / drawn sd | 1.08 1.09 1.14 1.08 1.11 1.14 | 1.13 1.12 1.25 1.23 1.13 1.15 |
| spread proxy, lead 25 (summed draws, no feedback) | 1 | 1.65 1.53 1.71 1.93 1.25 1.43 |

**The gate.**
1. Fixed point: (b) PASS; (a) has none.
2. **Response to own draws / k1a's: 1.19 1.19 1.19 1.24 1.08 1.04. FAIL** (≤ 1.02 required).
3. Mean bit-identical: **PASS**. Every weight but `bd` and `LR` is identical, and `scaling` is identical but for
   `ar_phi`. y is identical on 20 random windows and along 500 deployed steps (stochastic = false, 100 replayed).
   D R D = Σ_ξ to 1e-16.

**Reading.**
- The colour is self-consistent at k1a's level: the drawn ACF equals the residual's within ~0.03 at lags 1–2, on the
  fit rows and held out.
- But k1a's network responds more strongly to coloured draws in its window than to white ones. That is 4–24 % more
  per unit noise, most in the large and middle scales. A persistent perturbation of the history reads as signal.
- So the residual met online exceeds the drawn noise more (1.12–1.25 against 1.08–1.14). Drawing at that level
  (q1's rule) has no fixed point: colour and level feed each other until the AR reaches the unit circle.
- The memory would widen the summed draws a lot at short leads (proxy 1.25–1.93 at lead 25), which is the target. But
  the stronger response is what the gate guards against: it would also add width and low-frequency power to the long
  runs (the drawn long-run variance ratio is 1.6–3.8). That is m2's and q1's risk.
- No coupled run, as the gate rules. Whether to waive gate 2 for the training hindcast only is Rik's decision.

### Waiver (Rik, 2026-11-13, given in the paper session and relayed: "Yes, hindcast only")

Gate 2 is waived for **the training hindcast only**.
- **Run:** M1 (b) = `step3/closures/LinReg1_nt_CNN_crps_nt_headcorr_ar2b` through `run_d6_train_lstm.sh`: 5 training ICs
  × 10 members, the same member seeds as k1a's `D6train_LinReg1_nt_CNN_crps_nt_headcorr`. The members draw the same
  N_Q normals per step, so they pair with k1a's (common random numbers).
- **Reported against k1a:** spread–skill per lead and calibrated cells (short-lead calibration is the target); the
  ensemble-mean error, since a stronger response may cost skill; the spread ratio; guard firings; divergences.
- **The long runs stay behind the gate.** None runs without Rik's explicit word.
- **Prediction, written before the run:** a higher spread–skill ≤ 0.5 TU than k1a's, toward 1, and more calibrated
  cells. The stronger response may also raise the ensemble-mean error a little.
- **Submitted** (Rik: "Yes, go ahead"): the closure copied to Snellius (sha256 equal), training hindcast job 29229950
  (gpu_a100).

### Training hindcast, scored 2026-11-16 (Rik: "Yes, check and score")

Job 29229950: COMPLETED in 17 min. The log shows the AR deployed as fitted. All 50 members are back, and the set digest
equals Snellius's (794b27db…). Scored with `train_hindcast.jl LinReg1_nt_CNN_crps_nt_headcorr …_ar2b` and
`calibrated_count` (band 0.8–1.25). Joint mask; paired with k1a, member for member.

**Spread-skill per lead** (columns Z[0,6] E[0,6] Z[7,15] E[7,15] Z[16,32] E[16,32]):

| lead (TU) | M1 (b) | k1a |
|---|---|---|
| 25 (0.0625) | 1.41 0.73 1.16 1.30 1.80 1.53 | 1.07 0.50 0.60 0.68 1.22 1.04 |
| 50 (0.125) | 1.24 0.83 1.56 1.31 1.15 1.23 | 0.99 0.55 0.70 0.61 0.64 0.67 |
| 100 (0.25) | 1.00 0.78 1.04 1.02 1.37 1.37 | 0.59 0.49 0.74 0.70 1.14 1.13 |
| 200 (0.5) | 0.85 1.28 0.74 0.75 0.76 0.76 | 0.53 0.85 0.43 0.44 0.45 0.45 |
| 400 (1.0) | 0.68 0.83 1.14 1.08 1.36 1.35 | 0.51 0.63 0.87 0.82 1.01 1.01 |
| 1000 (2.5) | 1.71 1.55 3.41 3.37 2.87 2.90 | 1.18 1.66 1.65 1.67 1.57 1.59 |
| pooled ≤ 0.5 TU | **0.78 0.79 0.99 1.00 1.02 1.03** | 0.48 0.52 0.59 0.59 0.63 0.62 |
| pooled 0.5–3 TU | 1.32 1.58 1.33 1.32 1.32 1.32 | 0.89 1.06 0.89 0.89 0.88 0.88 |

**Calibrated cells** (training hindcast, 36 cells):
- 12 for both.
- ≤ 0.5 TU (24 cells): M1 9, k1a 7.
- > 0.5 TU (12 cells): M1 3, k1a 5.

**Ratios M1 / k1a:**

| window | spread | error of the ensemble mean |
|---|---|---|
| ≤ 0.5 TU | 1.72 1.54 1.75 1.75 1.70 1.70 | 1.05 1.01 1.04 1.03 1.04 1.03 |
| 0.5–3 TU | 1.43 1.36 1.44 1.44 1.41 1.41 | 0.97 0.91 0.96 0.97 0.94 0.94 |
| leads 25 / 50, Z[0,6] only | 1.78 / 1.81 | **1.36 / 1.44** |

**Guard, divergences, bias.**
- Guard: 123 of 60 000 forecast steps (0.21 %), in 2 members; k1a 0.
- Divergences: none.
- Bias at lead 200: −6.9 % (k1a −5.8 %). At lead 1000: +3.5 % (k1a +6.1 %).
- Member steps below the training range: 2.8–3.4 % (k1a 1.0–1.2 %).

**Verdict against the prediction.**
- **The short-lead spread is right on average:** pooled ≤ 0.5 TU spread-skill 0.78–1.03, against k1a's 0.48–0.63. The
  spread is 1.54–1.75× k1a's. The proxy said 1.25–1.93 at lead 25.
- **The per-lead calibration gains little:** 9 against 7 of 24 cells ≤ 0.5 TU.
  - Too wide at lead 25 (1.30–1.80 in 4 QoIs).
  - Still too narrow at lead 200 in four QoIs (0.74–0.76; k1a 0.43–0.45).
- **At 0.5–3 TU it is too wide:** 1.32–1.58 against k1a's 0.88–1.06. With the guard firing, this is the long-run risk
  (m2, q1) already visible at 1–3 TU.
- **The ensemble-mean error holds** at +1–5 % ≤ 0.5 TU, except Z[0,6] at leads 25–50 (+36–44 %): the stronger
  response costs skill in the largest scales first.

### Correction, 2026-11-16: no submission deadline

Rik, via the paper session: "this was an artificial deadline, please do remove it. the only deadline there is is the
aim to start writing on dec 1".
- D1's reason "the deadline is Tue 17 Nov" no longer holds. Its other reason stands: full A1, A2 need new src in the
  step-5 session's noise path.
- The text above "Post hoc" is left as written, because a coupled number now exists.
- The aim is a complete set of results before writing starts on 1 Dec.
