# Card: a learned, level-dependent Gaussian noise head on k1's frozen mean — opened 2026-11-13

Rik, via the paper session (2026-11-13): "Learned head on k1". It follows from the diagnostic `k1a_level_dependence.md`
(side-session notes): under its own noisy history k1a's residual spread is still level-dependent (top / bottom tenth sd
1.47 1.41 1.89 1.56 2.85 2.50; R² 0.84–0.97), while k1a's constant noise is too wide at the low levels (up to 1.67×) and too
narrow at the high ones (0.59–0.76× in the top tenth). The step-5 generators learned a flat spread: a training failure, not
missing information.

⚠️ **Motivated post hoc** (after steps 4, 5 and the mechanism tests were scored coupled).
🔒 **Nothing above "Post hoc" changes once a coupled number exists.**

## Closure: `k1_head_sd` (name provisional)

- **Mean:** k1a's deployed mean, exactly (LinReg1_nt's skip + k1's network; the old k1, step-4 z0 verdict KEEP). Every
  weight but the emission head is k1a's, byte for byte.
- **Noise:** Gaussian, Σ(h) = D(h) R D(h), D = diag exp(Wd h + bd), with h = k1's last hidden layer (64 tanh features of the
  window: the current predictor q*ⁿ and the five lags), R = k1a's refitted correlation (LR, fixed). Wd starts at 0 and bd at
  k1a's log sds, so **update 0 is k1a exactly**. A symmetric Gaussian on a frozen mean adds no mean push (no drift by
  construction).
- **Deployment: no new src.** `emission = :state_dependent` is allowed for `arch = :cnn`; the deployed closure draws
  y + exp(Wd h + bd) ⊙ (LR ε) (`cnn_window!`, `sample_emission!`), h computed from the closure's own (noisy) history.
  The export = k1a's file with emission `:state_dependent`, Wd and bd replaced.

## Training (`exp_square_HIT/tools/level_head_fit.jl`; plain arrays, no AD: logσ is linear in h, so the CRPS gradient is closed form)

- **Loss:** the closed-form Gaussian CRPS per QoI, summed (step 4's family), of the truth against N(μ, σ²) with μ = k1a's
  mean and σ = exp(Wd h + bd), both on the noisy window.
- **Own noise in the history (head mode, stop-gradient):** every training window carries the head's CURRENT noise, one draw
  per lag; **the lag at step n−j draws with the sd at that past state** (the head on k1's hidden layer of the recorded window
  at n−j), times LR ε; injected as Eq. window noise; the frozen mean (skip included) reads the noisy window. Disclosed: the
  past state's sd is evaluated on its recorded window, not on its own noisy one.
- **Protocol:** stage 1 on 1–8.2 TU, early stop on 8.2–10 TU (one fixed set of normals for the validation's lag noise),
  refit on 1–10 TU for the best update count; Adam lr 1e-3, plateau decay; L2 weight decay on Wd ∈ {0, 1e-3, 1e-2, 1e-1, 1},
  seeds 1–3 (batch order and noise draws; the start is the same); the rule = the seed-mean validation CRPS; seed 1 deployed.
  Disclosed: k1a's mean is fitted on all of 1–10 TU, so the validation residual is in sample for the mean.

## Offline gate (before any coupled run), at the candidate, on 10–100 TU (every 10th step), each closure under its own noise

- (i) the spread per tenth of the level tracks sd_b: top / bottom tenth ratio of the drawn sd close to 1.47 1.41 1.89 1.56
  2.85 2.50;
- (ii) a one-step CRPS gain over k1a, each under its own noise (paired normals);
- (iii) the mean is k1a's bit for bit (so the response to its own draws is k1a's): checked on the export;
- (iv) calibration per tenth: noisy error / drawn sd close to 1 in every tenth (k1a: too wide at the lows, too narrow at
  the highs).

## Coupled (gpu_a100; after the gate)

Training hindcast (the short-lead effect; defect rule against k1a), then 5 × 100 TU long runs with k1a's replica seeds.

- **Prediction (written 2026-11-13, before any fit):** fewer collapses (narrower noise at the low levels) and more peaks
  (wider at the high ones), so b and D at or better than k1a's (D 0.32, b −3.3 %); short leads about k1a's, calibration a
  little better.
- **Rule:** better = D ≤ 0.30 and |b| ≤ 2.5 %; ≈ k1a = D 0.30–0.40; worse = D > 0.4. Reported: collapses and peaks per
  100 TU, the KS split, the tail split of the bias.

## Built

### Amendment 2026-11-16, before any coupled number: gate (ii) is the PAIRED comparison

Rik (via the paper session, 2026-11-16): **"Yes, paired gate"**.

- **Why.** "CRPS under own noise" rewards shrinking the noise, because a smaller history noise makes the frozen mean more
  accurate. Uniform σ multiplier m on k1a, one-step CRPS on 8.2–10 TU:
  - history noise following m: 3.840 / 3.950 / 4.081 / 4.227 / 4.387 at m = 0.8 / 0.9 / 1.0 / 1.1 / 1.2;
  - σ scored at m, history at k1a's noise: 4.149 / 4.104 / 4.081 / 4.077 / 4.090.
  - So an early stop or a gate on the first line selects less noise whatever the shape. That is why every first fit stopped
    at update 0.
- **Gate (ii) now.** The head's σ against k1a's σ, scored on the SAME noised windows (the same mean): the spread's skill
  alone. Reported on the head's own noise (ii-a) and on k1a's (ii-b).
  - "Each under its own noise" (ii-c) stays a reported diagnostic, biased toward less noise.
- **Early stop.** Uses the same paired criterion (`RIKFLOW_HEAD_VALINJ=paired`, the default in `level_head_fit.jl`).

### Fits 2026-11-13 to 16 (desktop; logs in the desktop's tmp `head_grid/`)

- **Features.** h centred on the fit rows' mean; deployed as the same affine map.
  - Whitening (`RIKFLOW_HEAD_WHITEN`): k1's features have sd ≈ 0.05.
- **Grid.** wd {0, 1e-3, 1e-2, 1e-1, 1} × seeds 1–3, with bd learned or frozen (shape only).
  - Fixed-point mode (`RIKFLOW_HEAD_MODE=fixedpoint`): the same stop-gradient own-noise objective, as full-batch fits on
    the head's own noised windows.
- **Result: the head on h learns only the level.**
  - Rule: wd 0, seed-mean val −0.335 %.
  - On 10–100 TU: (ii-a) −0.26 %, (ii-b) −0.09 %, (ii-c) +3.1 %. bd ×1.02–1.17. wd 1 (Wd ≈ 0) gives (ii-a) −0.25 %.
  - With bd frozen: (ii-a) −0.00 %, (ii-b) +0.02 %.
  - Gate (i) fails: drawn sd top/bottom 1.00–1.04 against 1.47–2.85. Gate (iv) fails: k1a's pattern (0.60–0.88 at the
    bottom tenth, 1.25–1.63 at the top).
  - The same with whitening, and with full-batch fixed-point fits.
- **Cause (`hdiag2/3`, clean rows).** cov(h) has 6 eigenvalues ≥ 0.02 of the largest; the rest are < 2e-6.
  - The level lives in those near-null directions: R²(log q* ~ h) 0.86–0.91 with all 64, but a CRPS head on the 6 main
    directions is flat (ratio 1.01–1.11).
  - Opening the near-null directions (1e-8, 1e-10) overfits. Held out (10–100 TU): ratio up to 10.3, CRPS +0.56 … −1.91 %
    per QoI.
  - A head on log q*ⁿ (step 2's power law) matches the held-out spread: ratio 1.49 1.39 2.88 2.26 3.45 2.99 against the
    empirical 1.62 1.52 3.04 2.70 3.70 3.65. CRPS −0.29 −0.23 −1.68 −1.61 −2.51 −2.11 % per QoI, the same as in sample.
- **Proposed design change (needs Rik's word).** The level head as step 2's power law on k1's frozen mean:
  σ_q = exp(bd_q) (clamp(q*ⁿ_q)/q_ref,q)^β_q, with (bd, β) fitted under own noise (stop-gradient, paired early stop;
  `RIKFLOW_HEAD_FEAT=logq`).
  - Deployed with no src change: k1a's file with bd replaced and `scaling.scale_beta / scale_qref / scale_qclip`
    (`ts_lstm_online.jl`; tested in `test_cnn_closure.jl`). Export: `tools/level_head_export.jl`.

## Offline

### Candidate: the power-law head on k1's mean, `k1_head_pl` (2026-11-16)

🔒 **Design change approved by Rik (2026-11-16).** He asked "Is this a step on top of the already tried powerlaw runs?" and
was told:
- it is step 2's power law (the same form and deploy keys as LinReg1_pl, S2b–S2e, step 3a's c1 and q2, none of which
  improved resolvably), now on k1's mean, with β and the level refitted under own noise.
He then answered **"Yes, copy and submit"**. It is labelled "c1 on k1", not a new noise model. The prediction and the rule
under "Coupled" apply unchanged.

- **Fit.** `RIKFLOW_HEAD_FEAT=logq RIKFLOW_HEAD_MODE=fixedpoint RIKFLOW_HEAD_KFP=14`, wd 0, seeds 1–3 (12 parameters).
  - Converged: the paired validation changes < 1e-4 by outer step 14 (−1.380 / −1.366 / −1.402 %).
  - SGD (seed 1) reaches the same point (−1.328 %).
- **Learned parameters (seed 1).** β = 0.62 0.53 1.64 1.30 1.24 1.22; bd × 1.015 1.021 1.092 1.044 0.968 1.016.
  - q_ref and the clip are taken on the fit rows.
- **Gate on 10–100 TU (8 draws × 3600 windows), seeds 1 / 2 / 3:**
  - **(i) shape.** Drawn sd top/bottom tenth, seed 1: 1.49 1.40 3.19 2.43 3.34 3.10 (seeds alike). Its own residual
    under its own noise: 1.62 1.49 3.33 2.64 3.61 3.57.
    - The card's target (k1a's own-noise residual): 1.47 1.41 1.89 1.56 2.85 2.50.
    - The head's narrower noise at low levels dilutes the level dependence less, so its self-consistent target is
      steeper. ✅ It tracks its own residual (0.88–0.93 of the ratio).
  - **(ii) paired (amended).**
    - (ii-a) −1.637 / −1.624 / −1.651 % on its own noise; per QoI (seed 1) −0.45 −0.31 −2.49 −1.67 −2.48 −2.34.
    - (ii-b) −0.693 / −0.698 / −0.684 % on k1a's.
    - (ii-c) diagnostic, each under its own noise: +1.9 to +2.1 %.
    - ✅ (The h head: (ii-a) −0.26 %.)
  - **(iii) mean.** On the export, 20 record windows: deployed dQ = k1a's bit for bit (max |Δ| 0.0). ✅
    - Deployed log σ = the fit's to 1e-16; no uclip.
  - **(iv) calibration.** Noisy residual / drawn sd per tenth: 0.97–1.15, the top tenth 1.03–1.15 (k1a: 0.60–1.71). ✅
- **Export.**
  - Path: `TO_LSTM/step3/closures/k1_head_pl/StochLSTM_seed1.jld2` (desktop; sha256 `eb941004…657c9f`).
  - Source: `step5/head_plfp14_wd0.0_s1.jld2`.
  - Contents: k1a's file with bd replaced and `scaling.scale_beta / scale_qref / scale_qclip`; spec unchanged (emission
    :constant, Wd = 0).

## Post hoc

- **2026-11-16, submitted** (Rik: "Yes, copy and submit").
  - Closure copied desktop → laptop → Snellius; sha256 `eb941004…657c9f` equal on all three.
  - Snellius checkout at `6bf53ed8`. Its uncommitted edits by another session (`D6_HIST_NOISE`, LinReg only, default off)
    do not touch the LSTM path.
  - Deployment check on Snellius's checkout (temporary script, removed), PASS:
    - deployed dQ = k1a's bit for bit on 10 record windows;
    - noise sd head / k1a at one state (400 draws) 0.883 0.873 0.631 0.682 0.590 0.634, equal to the predicted
      exp(Δbd) f(q*).
  - Jobs (gpu_a100):
    - training hindcast `29308050` (`run_d6_train_lstm.sh step3/closures/k1_head_pl`, array 1);
    - long runs (`run_online.sh lstm 2 <r>`, r = 1–5 = k1a's replica seeds, `-t 00:30:00`,
      `RIKFLOW_M4_MODEL_DIR=output/TO_LSTM/step3/closures/k1_head_pl`): `29308157`, `29308158`, `29308159`, `29308162`,
      `29308163`.
    - These replace `29308051`–`29308055`, which were chained `afterok` on the hindcast. Rik: "Yes, drop it". Snellius
      refuses `scontrol update` of a dependency, so they were cancelled while pending and resubmitted without it.
  - The defect rule (`train_hindcast.jl k1_head_pl LinReg1_nt_CNN_crps_nt_headcorr`) is checked when the hindcast lands;
    if it flags, Rik decides on the long runs.
- **2026-11-16, scored** (Rik: "all runs are done").
  - All six job records COMPLETED (hindcast 17:38; long runs 10.5–11 min each).
  - Copied Snellius → laptop; sha256 equal (5 replicas, and the 50 hindcast files one by one).
  - Scored with `train_hindcast.jl`, `longrun_stats.jl`, `gate_census.jl`, and copies of the step-4 reviewer's
    `s4_longrun_decomp.jl`, `tail_bias.jl`, `peak_collapse.jl` (logs in the step-5 session's scratchpad, `head_*.log`).
  - **Training hindcast. Defect rule: none.**
    - No divergence; 0 gate firings.
    - Spread-skill ≤ 0.5 TU 1.07–1.08 × k1a's: spread +6–7 %, error equal (0.995–0.999).
    - 1–3 TU: spread 0.88–0.91, error 0.94–0.95 of k1a's (5 ICs in sample; not resolved).
    - Member steps below the training range halved (0.005–0.011 against 0.010–0.012).

  | 5 × 100 TU, k1a's seeds | D (single runs) | b [range] | CRPS₁₀₀ | e₁₀₀ | SS | guard | KS raw / mean-m. / mean+sd-m. | mean / ref | sd / ref | b low / mid / high | peaks / collapses per 100 TU |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | reference | — | — | — | — | — | — | — | 1 | 1 | — | 8.0 / 4.0 |
  | k1a | 0.32 (0.17–0.51) | −3.3 [−5.0, −1.1] | 0.369 | 0.655 | 1.12 | 0.002 % | 0.32 / 0.19 / 0.20 | 0.96–0.98 | 1.02–1.07 | −1.69 / −0.77 / −0.87 | 2.6 / 6.4 |
  | k1a × 1.08 noise | 0.32 (0.27–0.38) | −2.6 [−3.3, −0.8] | 0.368 | 0.645 | 1.17 | 0 | 0.32 / 0.20 / 0.20 | 0.97–0.98 | 1.04–1.08 | −1.72 / −0.20 / −0.69 | 3.6 / 7.6 |
  | **k1_head_pl** | **0.35 (0.38–0.52)** | **−3.0 [−4.3, −2.1]** | 0.380 | 0.669 | 1.11 | 0.0005 % (1 step) | 0.35 / **0.15** / **0.16** | 0.96–0.98 | 1.05–1.09 | −1.54 / −0.85 / −0.59 | **4.0** / 7.0 |

  - **Rule (written before any fit): ≈ k1a** (D 0.35, inside 0.30–0.40; |b| 3.0 % > 2.5 %).
  - **Prediction partly right.**
    - Right: more peaks, 4.0 against 2.6 per 100 TU, the most of any k1 closure (reference 8.0).
    - Wrong: more collapses, 7.0 against 6.4, between k1a and k1a × 1.08 (7.6).
    - b and D within k1a's range (b −3.0 vs −3.3; D 0.35 vs 0.32); the single-run D range is narrower but higher
      (0.38–0.52).
    - The long-run CRPS₁₀₀ is 3 % worse (0.380 vs 0.369), e₁₀₀ 2 % worse.
  - **Reading.**
    - The level-dependent spread improves the SHAPE of the long-run distribution: KS with the mean matched is 0.15
      (k1a 0.19, every k1 closure so far 0.19–0.20), and more peaks reach the reference's high tail (high-tail part of b
      −0.59 vs −0.87).
    - It does not touch the mean shift that dominates D (mean / ref 0.96–0.98, as k1a's).
    - The overall spread is wider (sd / ref 1.05–1.09), so the raw KS does not gain.
    - The low-tail part of b improves slightly (−1.54 vs −1.69), yet collapses are a little more frequent. The narrower
      noise at low levels does not keep runs out of the drained states; the wider noise at high levels may push more of
      them down after peaks (peaks followed by a collapse within 2 TU: 20 % vs 15 %).
    - As step 2's power law on LinReg1 (narrower and better shaped, no resolved gain), level-dependent noise alone does
      not move the long-run mean.
