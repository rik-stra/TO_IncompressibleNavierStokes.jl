# Card: LinReg1_nt with noise on its initial history (training hindcast), opened 2026-11-11

Paper: Results step 2b (`sec:res-lin-noise`), Fig. `res-s2b-spread`; the hindcast protocol (evaluation.tex,
`sec:hindcast`: every member replays 100 recorded corrections, so the closure's history starts clean).
Rik, 2026-11-11 (via the paper session): "let the coloured noise training agent run one training hindcast of
linreg1_nt (with noise on the initial history) to check this."

⚠️ **Motivated post hoc.** Proposed after Fig. `res-s2b-spread` existed: LinReg1_nt's ensembles are too narrow up to
0.5 TU on the held-out hindcast (spread-skill 0.61–0.74 against LinReg1's 0.82–0.95). Diagnostic only: no closure,
no clause, no tuning; the training hindcast is in-sample.

🔒 **Once the noisy run's numbers exist, nothing above "Post hoc" changes.**

## Question and hypothesis

LinReg1_nt was trained with white draws in its h = 5-step history window (Eq. `eq: window noise`): at every
training row the window carries the draws the closure would have made. At the first forecast step of a hindcast
the window holds the record, with no draws. **Hypothesis (Rik):** this clean start makes the ensembles too narrow
up to 0.5 TU.

## Run

| | closure | start of the forecast | output | partner |
|---|---|---|---|---|
| noisy start | `LinReg1_nt`, white, as deployed (unchanged) | history window with draws N(0, Σ) | `output/D6train_LinReg1_nt_hn` | clean start |
| clean start | the same | the replayed record (as every hindcast) | `output/D6train_LinReg1_nt` (**reused**: Snellius A100, job 28588678, 2026-10-26, Julia 1.13.0) | — |

- **Perturbation.** At the end of the 100-step replay, each member's history window gets independent draws
  η^{n-j} ~ N(0, DΣD), j = 1..h, put on the history exactly as in training (anchored at the prediction step n):
  q^{n-k} −= η^{n-k+1} + … + η^{n-1} (k ≥ 2), q^{n-k*} −= η^{n-k} + … + η^{n-1}; every lag's dQ and Dq* carry their own
  η once, and the current predictor q^{n*} (the solver's) is not touched. Σ = the closure's own `stoch_distr`
  covariance, which is its training Σ (V100: M (I ⊗ DΣD) M′ equals the file's `noise_sigma_dx` exactly).
- **Only the closure's history buffer changes, never the LES state.** `LinReg`'s new keyword `hist_eta` is applied
  once, right after the last replayed step's history push (`apply_hist_eta!`).
- **Seeds.** The draws come from `Xoshiro(hist_noise_seed(seed))`, a stream derived from the member's own seed and
  apart from it, so each member keeps its clean partner's forecast draws step for step (CRN).
- **ICs and members:** the training hindcast, 5 ICs inside 1–10 TU (k = 5, 11, 16, 22, 28) × M = 10, as step 3a.
- **Pairing:** `D6_PAIR_WITH` checks every member's seed against the clean file and records where it first leaves
  it (expected: the first forecast step, column nwarm + 1 = 101).

## Tests (before any GPU time)

- **V100** (`test/test_hist_noise.jl`, 4 items, laptop 2026-11-11; with V72, V73, V86: 294 pass):
  Σ = 0 (`hist_eta = zeros`) reproduces the clean closure bit for bit (outputs, history, RNG stream); the
  perturbation in the regressor's scaled units equals training's window map times the draws (rtol 1e-12) and moves
  the first forecast correction by D c dx with the member's own draw unchanged; the draws are N(0, DΣD) per lag,
  independent across lags; an AR or scaled residual, a wrong size and an unknown `D6_HIST_NOISE` are refused.
- **On the GPU, stage 1 of the job** (`batch_scripts/run_d6_train_hn.sh`): `D6_HIST_NOISE=zero` on two members
  (k 5 m 1, k 28 m 10) must reproduce the clean members bit for bit (q and dQ, `pair_first_diff = 0`), or the job
  stops before stage 2. This also checks that the reused clean run is reproducible with today's code.

## Expectation, written before the run

**The clean start explains little of the narrow short-lead spread.**
- The transient lasts h = 5 steps; the first scored lead is 25.
- m2 (`LinReg1_nt_ar2nw`) has the same mean model, the same clean start and the same drawn sd, and is calibrated at
  ≤ 0.5 TU on the held-out set (0.92–1.04): what differs is the colour of the draws, not the start.
- **Offline estimate** (`analysis/histnoise_estimate.jl`; the closure linearised, the solver as persistence
  q^{m+1*} = q^m; added variance against the clean run's own ensemble variance on this training hindcast):

  | lead | 1 | 5 | 10 | 25 | 50 | 100 |
  |---|---|---|---|---|---|---|
  | spread ratio noisy/clean, range over the QoIs | 1.05–1.30 | 1.04–1.16 | 1.03–1.09 | 1.016–1.022 | 1.008–1.013 | 1.003–1.013 |

  The first correction's response to the window has 0.35–0.76 of the drawn sd (the gain). Past ~lead 200 the
  linearisation grows without bound (no solver damping) and is not used.

**Expected outcome:**
- spread ratio noisy/clean at leads 25 and 50 within 1.00–1.05 in every QoI, and pooled over ≤ 0.5 TU ≤ 1.05;
- ensemble-mean error ratio 0.95–1.05 at ≤ 0.5 TU;
- at 0.5–3 TU no change beyond sampling (the members decorrelate, so ratios of 1 ± 0.1 are noise);
- no divergence, no guard firings (the clean run has none).

**Refuted** (the paper session's criterion: spread-skill ≤ 0.5 TU rising to ≥ 0.8 in most QoIs), on this in-sample
hindcast where even LinReg1 sits at 0.61–0.78 (pooled ≤ 0.5 TU; LinReg1_nt 0.45–0.61, its spread 0.77–0.79 of
LinReg1's at error ratio 0.99–1.05), if **either**
- R1: the pooled ≤ 0.5 TU spread-skill of the noisy start is ≥ 0.8 in ≥ 4 of 6 QoIs, or
- R2: it closes most of the in-sample gap to LinReg1: spread ratio noisy/clean pooled over ≤ 0.5 TU ≥ 1.20 in
  ≥ 4 of 6 QoIs.

A ratio between 1.05 and 1.20 means the clean start explains a part of the gap; the report gives the share.

## Report (hand-over notes, then a paragraph to the paper session)

Spread-skill per lead (25, 50, 100, 200, 400, 1000) and per QoI for both runs; spread and ensemble-mean error
ratios noisy/clean at ≤ 0.5 TU and 0.5–3 TU (`analysis/train_hindcast.jl LinReg1_nt LinReg1_nt_hn`); guard
firings; divergences; the pairing record; a verdict against the expectation above.

## Cost

One job on gpu_a100: 52 members × ~20 s + two start-ups ≈ 25 min.

## Post hoc

**Run.** Rik, 2026-11-11: "yes go ahead". The 4 files were copied to the Snellius checkout (at `cb189c9f`, the 3
tracked files unmodified there; LF, sha256 checked). Job **29127197** (gpu_a100, 20:51, exit 0). Rik: "Yes, copy and
score". 52 files on the laptop, set digests equal to Snellius (`D6train_LinReg1_nt_hn` aeaed3ab…, `_hn0` 23041b99…).
- Stage 1 PASS: with Σ = 0 the members k 5 m 1 and k 28 m 10 are bit-identical to the clean run (q and dQ,
  `pair_first_diff = 0`). So the reused clean run is today's code's run too.
- Stage 2: all 50 members carry their clean partner's seed and first leave it at column 101, the first forecast step
  (`pair_ok` 50/50). No divergence. **Guard:** one member (k 11 m 2) fired on 45 steps, leads 935–1198 (2.3–3.0 TU;
  E[16,32] down to 0.0096), 0.08 % of the forecast steps; the clean run fired on none. (LinReg1 fires on 246 steps in
  2 members of this hindcast, m2 on 83 in 1.)

**Spread-skill per lead** (`train_hindcast.jl LinReg1_nt LinReg1_nt_hn LinReg1`; columns Z[0,6] E[0,6] Z[7,15]
E[7,15] Z[16,32] E[16,32]):

| lead (TU) | noisy start | clean start |
|---|---|---|
| 25 (0.0625) | 1.10 0.46 0.63 0.78 1.14 0.94 | 1.11 0.46 0.63 0.77 1.10 0.90 |
| 50 (0.125) | 0.88 0.56 1.00 0.82 0.90 1.02 | 0.89 0.56 0.98 0.82 0.87 0.98 |
| 100 (0.25) | 0.60 0.49 0.74 0.69 1.01 0.99 | 0.60 0.49 0.74 0.70 1.01 1.00 |
| 200 (0.5) | 0.46 0.80 0.39 0.38 0.44 0.44 | 0.45 0.81 0.38 0.38 0.44 0.44 |
| 400 (1.0) | 0.71 0.67 1.16 1.13 1.23 1.23 | 0.73 0.67 1.27 1.25 1.30 1.30 |
| 1000 (2.5) | 1.34 1.30 2.57 2.63 2.14 2.20 | 1.43 1.81 2.08 2.08 2.07 2.08 |
| pooled ≤ 0.5 TU | 0.45 0.52 0.55 0.55 0.61 0.60 | 0.45 0.52 0.55 0.55 0.61 0.61 |
| pooled 0.5–3 TU | 1.13 1.18 1.05 1.05 1.04 1.04 | 1.14 1.20 1.08 1.08 1.08 1.08 |

**Ratios noisy/clean** (ensemble sd; rmse of the ensemble mean):

| window | spread | error |
|---|---|---|
| lead 25 | 0.976 0.989 0.994 0.999 1.028 1.029 | 0.989 0.996 0.994 0.986 0.992 0.989 |
| lead 50 | 0.985 0.989 0.995 1.004 1.016 1.020 | 1.001 0.992 0.978 0.993 0.980 0.980 |
| ≤ 0.5 TU | 1.004 1.007 1.002 1.002 1.001 1.001 | 1.002 1.000 1.002 1.002 1.002 1.002 |
| 0.5–3 TU | 1.043 1.037 1.024 1.026 1.008 1.010 | 1.052 1.049 1.054 1.056 1.052 1.052 |

**The added spread itself, measured on the paired members** (`histnoise_estimate.jl --measured`: sd of noisy − clean
over the clean ensemble sd), against the offline estimate written above:

| lead | 1 | 5 | 10 | 25 | 50 | 100 |
|---|---|---|---|---|---|---|
| measured | 0.27–0.85 | 0.26–0.53 | 0.21–0.38 | 0.17–0.22 | 0.12–0.19 | 0.07–0.11 |
| estimated | 0.32–0.83 | 0.30–0.59 | 0.25–0.42 | 0.18–0.21 | 0.13–0.16 | 0.07–0.16 |

The difference noisy − clean correlates with the clean member's deviation at −0.24 to +0.06 (leads 10–100). That is
within the sampling of 10-member ensembles (sd ≈ 0.15), and it is what puts the lead-25 ratio below
sqrt(1 + 0.2²) ≈ 1.02 in four QoIs.

**Verdict against the expectation.**
- Held: the pooled ≤ 0.5 TU spread ratio is 1.001–1.007 (≤ 1.05) at an unchanged error (1.000–1.002). At 0.5–3 TU,
  spread 1.01–1.04 and error 1.05–1.06 are within the stated ±0.1 of sampling. No divergence. The added spread is the
  estimated one, lead by lead.
- **Missed, as worded:** "within 1.00–1.05 in every QoI at leads 25 and 50". Four QoIs at lead 25 and three at
  lead 50 fall below 1.00 (down to 0.976 and 0.985), by the sampling above. And "no guard firings": one member, late (2.3 TU).
- **Not refuted.** R1: the pooled ≤ 0.5 TU spread-skill is 0.45–0.61 with the noisy start, the clean start's values,
  far from 0.8. R2: the spread ratio is 1.001–1.007, not ≥ 1.20.

**Reading.** The clean start does not explain LinReg1_nt's narrow short-lead spread. The noise on the history adds
about 0.2 of the clean spread in quadrature at lead 25, which is +2 % at most, and less after. That is ~0–1 % of
spread where the in-sample gap to LinReg1 is ~27–30 % (LinReg1_nt's ≤ 0.5 TU spread is 0.77–0.79 of LinReg1's). The
transient is gone by lead ~100, and the scored leads start at 25. This is consistent with m2, which has the same mean
and the same clean start but coloured draws, and is calibrated at ≤ 0.5 TU (in-sample 0.67–0.92). Caveats: in-sample
(5 ICs × 10), and only LinReg1_nt's own Σ was used; the measurement is paired, so at leads ≤ 100 it is precise; past
0.5 TU the members decorrelate and the ratios are sampling.

Code (uncommitted; Rik commits): `src/time_series_methods.jl`, `tools/run_d6.jl`, `tools/d6_lib.jl`,
`batch_scripts/run_d6_train_hn.sh`, `analysis/train_hindcast.jl`, `analysis/histnoise_estimate.jl`,
`test/test_hist_noise.jl`, this card.
