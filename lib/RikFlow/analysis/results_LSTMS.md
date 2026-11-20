# Results — M4, the stochastic LSTM, on HIT

Companion to [`results.md`](results.md) (M0 and the DDN). **Where a number here disagrees with a
design document, this file is the measurement.** M4 is `plan.md` §3's off-grid exploratory cell —
the stochastic LSTM of Barthel Sørensen et al. — and enters no attribution difference.

🔑 **This file was rewritten on 2026-09-24 to keep only what still stands.** The round-by-round
record — superseded protocols, the GPU investigation, scans run under flawed batching — is in git
history (last full version: commit `973e2d9a`). Everything below is either a definition, the
protocol as it is now, or a result that the current conclusions rest on.

**Status, 2026-09-29 (§10–§13; plan.md *Start here* has the order).**
- 🏁 **Finalist: `Splice1_E0x7_ar2`** — LinReg1 with LinReg7's (λ = 1) E[0,6] coefficient row and
  an AR(2) residual. It is linear; no network. At M = 10 on all 46 selection ICs it is **level with
  LinReg1 on CRPS (−0.02 %, CI ±4.2 %)** and ahead on calibration (30/30 vs 24/30 cells) and
  stability (tail 13 vs 22, gate 14 vs 26) (§13g). It goes to the confirmation block, scored once.
- **Nothing beats LinReg1 on skill.** No single λ + AR(2) does (§13e). Paper 3's per-QoI penalty
  rule is level at best, with worse calibration (§13i). The lever is **per-QoI λ + a coloured
  residual**: ridge helps only E[0,6], and ridge + white noise is always under-dispersed.
- **Nonlinear mean (M3ᶠ): closed at this data volume.** The MLP (§11) and the LSTM-memory variant
  (§13d) both return update 0.
- **Nonlinear noise (M0ᵛ): the only resolved nonlinear gain**, −8.9 % against its matched M0, but on
  an h = 2 mean 30 % behind LinReg1 (§13h). Next: the LSTM scale on the finalist's mean.
- ⚠️ M = 5 mini-D6s are too noisy for cells this close (§13g). Screen finalists at M = 10.

**Status, 2026-09-24.**
- Offline, the protocol is settled and the best fit (stride 100, `:storn`, 10 000 updates) is the
  best M4 model on held-out data by a wide margin (§5).
- 🔴 **Online, every fit that predicts the LEVEL `q` fails the same two ways** — a hard ceiling on
  the top band and a spurious flat state — and neither `beta` nor rollout fine-tuning fixes it (§6).
- ✅ **Predicting the CORRECTION instead removes both** (§7). With the latent entering the decoder
  as well as the cell (`:vrnn`), the correction's persistence also matches the reference's. What
  remains is over-dispersion. §7 is a screen — single short CPU runs — not a result yet.

---

## 1. The model

Four variants, one flag apart. With `x_t` the regressor row and `y_t` the output:

```
z_t  ~  q(z_t | x_t) = N( mu_z , sigma_z )     mu_z = B_mu e_t ,  sigma_z = softplus(B_sig e_t)
e_t  =  tanh( W_e x_t + b_e )                  dense encoder; n_encoder = 0 drops it (used here)
h_t  =  LSTM( [x_t ; z_t] , h_{t-1} )
y_t  =  V1 h_t  +  V2 z_t  +  c                linear output
```

| `arch` | `z` drawn | `z` → cell | `z` → decoder (`V2`) | is |
|---|---|---|---|---|
| `:lstm` | no | no | no | deterministic LSTM |
| `:vaernn` | yes | no | yes | noise at the output only |
| `:storn` | yes | yes | no | STORN — "upstream" noise only |
| `:vrnn` | yes | yes | yes | VRNN — upstream and at the output |

- 🔴 **The first line is the encoder `q(z|x_t)`, not the prior**; the prior is `N(0, I)`. The encoder
  sees only `x_t` — settled against the reference implementation (`ben-barthel/learning_dynamics`).
- **Dimensions:** input 19 (`q*^n`, `q^{n-1}`, `q*^{n-1}`, bias; `h = 1`, `N_Q = 6`), hidden **16**,
  latent **4**, no encoder layer — **~2 950 parameters** against 21 594 training target values. The
  source's 60/60/60 would be 43 128, twice the data; we test their architectural claim at `N_Q = 6`,
  not their model.
- **Emission head** (`emission`): `:none` (default — the decoder is deterministic and `z` is the only
  noise), `:constant`, or `:state_dependent` (`Sigma = D R D`, `log d` linear in `h_t`).
- **What the output means** (`scaling.target`, carried with every fit, read by the deployed closure):

| target | network predicts | closure returns `dQ =` |
|---|---|---|
| `:q` (every fit before 2026-09-23) | the level `q^n` | `qhat - q*` |
| `:dQ` | the recorded correction `dQ^n` | the prediction itself |
| `:logr` | `r = log1p(dQ / q*)` | `q* (exp(r) - 1)` — the level stays positive |

The inputs, including the level history, are the same for all three; only the output head differs.

## 2. The objective

```
L  =  sum_t [  -log p( y_t | mu_y(h_t, z_t), Sigma )  +  beta * KL( q(z_t|x_t) || N(0, I) )  ]
```

- `emission = :none`: the first term is a plain sum of squares — the source's objective. With a
  head it is a Gaussian log-density, so losses are on a different scale and never share a column.
- ⚠️ **`beta`, never `lambda`** — `lambda` is this project's ridge parameter.
- The ELBO uses one `z` draw; validation holds its noise draws fixed so the curve is a function of
  the parameters alone.
- Training carries a free precision factor for `Sigma`; deployment a correlation matrix. V41 checks
  the two give the same density.

## 3. Training protocol (as it stands)

| | |
|---|---|
| data | R1's tracking record, `train_range = (400, 4000)` (1–10 TU); trailing 20% of **rows** is the inner validation block (early stopping only) |
| segments | `L = 500`, `burn = 100` (unscored warm-up), **stride 100**, **full-length segments only, tiled from the END** of the block |
| batching | 32 segments, uniform random, last partial batch dropped (`batch_eff = min(32, nseg)`) |
| optimiser | Adam, `lr = 1e-2`, ×0.3 on a plateau of 20 validations **counted from the last decay**, floor **`min_lr = 1e-4`** |
| validation | every 2 updates; everything schedule-related is paced in **updates** |
| stopping | at `min_lr` and 100 validations without a new best, **or** < 0.5% gain over the last 500 updates; else the epoch cap |
| returned | the best-validation iterate (a warm start is validated at update 0 and can be returned) |
| device | **CPU** — one M4 update is a chain of ~20 000 dependent kernel launches; the GPU was measured ~7x slower than the same node's CPU, and no differentiable fused RNN exists in Julia |

`L` and `burn` come from the level's ACF crossings (1/e at 116–142 steps; ringing period ~400),
not from `T_int`. Precision: Float32 model, Float64 solver, converted at the closure's two
boundaries only.

**Fixes that change how older numbers read** (each has a test):

| fix | what it did before | test |
|---|---|---|
| split by row, not by segment list | at any stride < `L - burn`, validation rows were also training rows | V53 |
| full-length segments only | a lone short tail segment was batched alone and owned up to half the updates | V53/V55 |
| tile from the end | the dropped short segment was the rows next to validation (379 rows at stride 400, 19 at stride 20) | V39 |
| plateau counted from the last decay | a loss spike cascaded the rate to its floor in 160 updates | V56 |
| windowed stop + `min_lr` 1e-4 | a run at 1e-5 improved 36% more over 27 000 updates and never stopped | V57 |
| `:constant` emission really constant | `Wd` was trained under `:constant`, so it was state-dependent — the `:lstm` control `StochLSTM7` included | V59 |

## 4. Scoring

- Offline: the reconstruction term (`beta = 0`) on a **common validation set** (rows 2980:3599, the
  post-split fits' early-stopping set — it ranks, it does not test), and SSE on the **held-out
  window** (steps 4000–7600, teacher-forced, deployed step, one draw).
- ⚠️ **Step 6501 dominates the held-out error**: truth at the 96–100th percentile of all six QoIs
  at once; ±100 steps around it is 5.7% of the window and 17–58% of every model's squared error.
- Online: free-running in the solver (`12_online_StochLSTM.jl`). 🔴 **Summed KS on the level cannot
  carry the comparison** — the reference's own 10 TU windows span 0.38–1.32 (#61), and fig15's
  4 TU flat episode scored inside that band. The diagnostics that discriminate:

| diagnostic | on Z[16,32] unless named | reference, 100 TU | reference, ten 10 TU windows |
|---|---|---|---|
| **flat** | fraction of 0.5 TU windows with sd < 30% of the reference's median 0.5 TU sd | 3.6% | 0–7.4% |
| **>2900** | fraction of time above 2900 | ~5% | 0–12.9% |
| max / min | range reached | 3794 / 721 | 2780–3790 / 721–1270 |
| sd ratio | against the reference's 100 TU sd | 1 | 0.62–1.19 |
| **`dQ` lag-1** | lag-1 autocorrelation of the correction on E[0,6] | 0.743 | **0.72–0.77** |

## 5. Offline: the stride scan and held-out skill

`:storn`, `beta = 1e-4`, seed 1 (cell `StochLSTM2`). Rows 1, 3, 4 hit their 3000-update cap; stride
100 was re-run to 10 000 updates (still improving 2% per 500 at the end).

| point | updates | common-val recon | held-out SSE | SSE excl. ±100 of 6501 |
|---|---|---|---|---|
| **stride 100, b32, 10 000 updates** | 10 000 (cap) | **2.89e-4** | **3.63** | **1.96** |
| stride 100, b32 | 3000 (cap) | 4.97e-4 | 5.73 | 3.54 |
| stride 400, b32 | 3000 (cap) | 5.32e-4 | 7.75 | 4.16 |
| stride 50, b32 | 3000 (cap) | 6.22e-4 | 7.81 | 4.42 |
| pre-split `:storn` (flawed protocol) | 3000 | 6.22e-4 | 8.67 | 4.56 |
| pre-split `:vrnn` | 3000 | 6.93e-4 | 6.63 | 5.48 |
| `:lstm` control | — | (other units) | 15.59 | 12.34 |

- Held-out error falls with validation loss (5.73 → 3.63), so the longer run generalises rather than
  overfits.
- ⚠️ **The stride question is not settled**: only stride 100 got 10 000 updates, and at 3000 stride 50
  was worse than 400. The `(400, b2)` control cannot be read — its run was cut by a decay cascade
  (since fixed), and its 10 000-epoch re-run crawled at the old 1e-5 floor
  ([fig14](figures/fig14_lstm_b2_long_run.png)).
- `beta = 1e-2` (cell `StochLSTM3`, stride 100): held-out SSE 4.41, 21% worse than `1e-4`.

## 6. Online with the level target: a ceiling and a flat state

Cluster runs, 100 TU, 5 replicas (3 for `beta = 1e-2` teacher-forced); replica `i` shares IC, OU
forcing and latent seed across models.

![M4 online, 10 TU](figures/fig15_lstm_online_s100.png)
![M4 online ensembles, 100 TU](figures/fig16_lstm_online_ensembles.png)

| | flat | longest flat | summed KS | sd ratio Z16 | `dQ` lag-1 | Z16 max |
|---|---|---|---|---|---|---|
| `beta 1e-4` | 19–35% | 2.7–6.3 TU | 0.90–1.21 | 0.92–0.96 | 0.93–0.94 | 2868–2919 |
| `beta 1e-4`, rollout fine-tune | 16–20% | 3.7–7.5 TU | **0.82–0.97** | 0.90–0.94 | 0.96 | 2880–2901 |
| `beta 1e-2` | 2.5–5.2% | 0.6–0.9 TU | 1.46–1.61 | 0.79–0.89 | 0.94 | 2858–2871 |
| `beta 1e-2`, rollout fine-tune | 0.7–2.6% | 0.3–0.8 TU | 1.59–1.75 | 0.66–0.77 | 0.97 | 2874–2913 |
| LinReg1 | 3.3–5.7% | 0.6–1.0 TU | 0.59–1.01 | 1.19–1.42 | 0.76 | 3398–4652 |
| reference | 3.6% | — | — | 1 | 0.743 | 3794 |

- ✅ **Numerically stable**: every replica finite over 100 TU, clamp never fired.
- 🔴 **`beta = 1e-4` is bistable** — every replica switches between an active state and a flat one
  near Z16 ≈ 1600. `beta = 1e-2` removes the flat state but narrows the marginal.
- 🔴 **All 22 M4 replicas cap Z16 at 2858–2919** where the reference reaches 3794 and LinReg1 4652.
  Ruled out: the architecture's bound (`c ± Σ|V1|` = 4647); missing data (trained targets reach 3097);
  representation (teacher-forced, every fit reaches 3019–3068 at the 6501 excursion); the hidden
  state's age (teacher-forced error does not grow past the trained 500 steps). **It is the closed
  loop**: with its own history fed back, the model damps excursions.
- **The exposure, measured offline**: scored with its own output fed back into the level lags, the
  stride-100 fit's validation loss is **3.4x** its teacher-forced one (already at a 100-step horizon).
- **Rollout training** (`train_stochlstm(...; rollout = K)`, `tools/m4_rollout_train.jl`, V58) feeds
  the model's output back into the level lags after the burn-in, `q*` replayed. As a fine-tune
  (`L = 200`, `K = 100`, lr 1e-4, ~1400 updates) it cut the rollout loss 9–14% with teacher-forced
  unchanged — **but online it moves only the marginals** (better at `1e-4`, narrower at `1e-2`) and
  touches neither the ceiling nor the correction's persistence.

## 7. Online with the correction as the target — screening (2026-09-23/24)

🔴 **A screen, not results**: one seed, fits from scratch at the §3 protocol (they stop at the
floor after ~220–280 updates, but the **returned iterate is update 18–70** — see §7b), one 10 TU replica each, run on this workstation's CPU (a different backend from
the cluster runs: statistics, not trajectories, compare). Judged against the reference's own 10 TU
windows (§4). Fits by `tools/m4_explore_fit.jl`, scored by `analysis/m4_screen.jl`.

**Why the target**: a level-predicting network has to produce the level itself, and in the closed
loop it will not climb; predicting the correction lets the level come from the solver,
`q = q* + dQ`, with the network supplying a bounded adjustment (Rik). Offline this also removes the
exposure: the fed-back level is `q* + dQ`, so the model's own error barely enters its input
(**rollout/teacher-forced 1.00x**, against 3.4x for the level target).

| 10 TU, replica 1 | flat | >2900 | Z16 max | Z16 min | sd ratio | summed KS | `dQ` lag-1 | clamp |
|---|---|---|---|---|---|---|---|---|
| **reference, 10 TU windows** | **0–7.4%** | **0–12.9%** | **2780–3790** | **721–1270** | **0.62–1.19** | **0.38–1.32** | **0.72–0.77** | 0 |
| level target, `:storn` (cluster baselines, first 10 TU) | 0–42% | 0% | 2822–2868 | — | 0.69–1.00 | 0.86–2.61 | 0.91–0.98 | 0 |
| level target, `:vaernn` | 7.0% | 0% | 2801 | 1559 | 0.58 | 2.32 | 0.950 | 0 |
| `dQ`, `:storn`, beta 1e-4 | 6.4% | 14.8% | 5171 | **4** | 1.63 | 0.51 | 0.971 | 28 |
| `dQ`, `:storn`, beta 1e-2 | 2.3% | 20.1% | 6520 | 680 | 1.98 | 0.68 | 0.978 | 0 |
| `dQ`, `:storn`, beta 0.1 | 3.4% | 16.3% | 5097 | 412 | 1.66 | 0.53 | 0.947 | 0 |
| `dQ`, `:storn`, state-dependent emission | 5.5% | 17.6% | 4749 | 233 | 1.81 | 0.68 | 0.035 | 34 |
| `dQ`, `:storn`, constant emission | 2.2% | 28.2% | 8982 | 441 | 2.98 | 1.21 | 0.070 | 0 |
| **`dQ`, `:vrnn`, beta 1e-4** | **0.0%** | 16.9% | **4181** | **521** | **1.51** | 1.07 | **0.741** | **0** |
| → the five pending variants were screened at **20 TU × 3 replicas** instead: §7b | | | | | | | | |

1. ✅ **Predicting `dQ` removes the ceiling and the flat state together**: Z16 spends 15–28% of the
   time above 2900 (the level target: 0%), flat time is inside the null, and summed KS is the best
   of any M4 run (0.51). Mean offsets across the six QoIs are the smallest of any closure (+0.01 to
   +0.23 sd for `:storn`, `beta 1e-4`).
2. 🔴 **But it over-corrects.** Every `dQ` variant is wider than the reference (sd ratio 1.5–3.0). With
   noise in the cell only (`:storn`) it also fails downward: one run drained the top band — Z16 to 4
   against a reference minimum of 721, E[16,32] below the `1e-2` gate, the clamp firing 28 times. Its
   deployed correction is close to a conditional mean (dQ sd 0.21–0.55 of the reference's in the four
   lower bands; the network explains ~43% of the `dQ` variance).
3. 🔑 **Where the noise enters is the lever.**
   - cell only (`:storn`): the correction is far too persistent (0.95–0.98), at any `beta` up to 0.1;
   - white noise at the output (emission heads): far too white (0.04–0.07), and the widest runs;
   - **cell and decoder (`:vrnn`)**: **0.741, on the reference's 0.743**, and the only `dQ` fit with no
     drain, no clamp and the smallest overshoot.
4. 🔴 **The `dQ`/`logr` fits OVERFIT within tens of updates** — they are early-stopped, not converged.
   Validation bottoms out at update 26–70 and then rises while training keeps falling (`dq_storn`:
   best 1.70 at update 26, 2.30 at 200 with training at 1.10); the plateau rule then walks the rate
   to its floor and the stop fires ~200 updates later, so the deployed model is the update-26–70
   iterate. The level target keeps improving for 10 000 updates. Reason: the correction is mostly
   unpredictable (~43% of its variance explained) and the learnable part is found in ~30 updates;
   after that ~2 950 parameters memorise the 8 TU training block's noise. **Regularisation (smaller
   `n_hidden`, larger `beta`, weight decay, lower `lr`) or more training data is therefore a lever
   for this target in a way it was not for the level.**
5. What remains is **the upward swing — under-damped excursions** (the level target erred the other
   way). The multiplicative target `:logr` is the attack: its correction scales with `q*`, and its
   level cannot go negative.

### 7a. Regularisation against the correction target's overfitting (2026-09-24, laptop, branch `m4-regularization`)

⚠️ **Run in parallel with §7b–§7j on the desktop and merged afterwards; read it in that light.** Its
fits are on the architecture WITHOUT the linear skip, and §7c finds that architecture never learned
the linear part — which is the deeper reason these fits overfit, and why the ranking below says little
about the skip models. Its **weight decay is the UNCOUPLED form** (`decay_couple = false`: each update
shrinks every weight by `wd`, whatever the rate); the desktop fits (`m4_diag_fit.jl`,
`m4_window_fit.jl`) use the coupled default (`lr * wd`). The same `wd` is not the same decay across the
two — at `lr = 1e-2`, uncoupled `1e-3` is coupled `0.1`.

Offline only. `dQ` target, `:vrnn`, `L = 500`, seed 1, from scratch; each fit scored by the
**held-out R² of the correction** (`m4_heldout_skill`: teacher-forced, latent at its mean, per QoI,
on a window disjoint from training and from the stopping set). New: `train_stochlstm(...;
weight_decay, decay_couple = false)` (V74); `m4_explore_fit.jl` overrides `NHIDDEN`, `WD`, `TRAINRANGE`.
Figure: `analysis/plot_m4_reg_loss.jl` → [fig17](figures/fig17_lstm_reg_loss.png).

![loss decay, regularisation sweep](figures/fig17_lstm_reg_loss.png)

| fit | best at update | held-out R², steps 4000–7600 | lower four bands | top two | R², steps 12400–16000 |
|---|---|---|---|---|---|
| baseline (`n_hidden` 16) | 70 | 0.127 | −0.40 … −0.07 | 0.93 / 0.92 | 0.176 |
| `n_hidden` 10 | 70 | 0.172 | −0.40 … −0.03 | 0.93 / 0.91 | |
| **`n_hidden` 6** | 74 | **0.274** | **−0.06 … +0.01** | 0.89 / 0.83 | |
| **`n_hidden` 6 + wd 1e-3** | 74 | **0.279** | −0.05 … +0.01 | 0.89 / 0.83 | **0.291** |
| beta 1e-2 | 70 | 0.119 | −0.40 … −0.07 | 0.93 / 0.91 | |
| beta 1 | 110 | −0.028 | −0.64 … −0.11 | 0.90 / 0.90 | |
| wd 1e-4 / 1e-3 / 1e-2 | 70 / 84 / 132 | 0.124 / 0.126 / 0.129 | ≤ −0.03 | 0.93 / 0.92 | |
| lr 1e-3 | 384 | 0.179 | −0.30 … −0.06 | 0.88 / 0.91 | |
| lr 1e-3 + wd 1e-3 | **2434** | 0.262 | −0.07 … −0.01 | 0.85 / 0.89 | 0.230 |
| `:storn` + wd 1e-3 | 26 | 0.237 | −0.13 … −0.04 | 0.88 / 0.86 | |
| **training range 1–30 TU** (a protocol change) | 92 | — (inside its training range) | | | **0.337** (lower −0.05 … +0.15, top 0.93 / 0.93) |
| *level target, 10 000 updates (for scale)* | 9998 | *0.475* | *0.45 0.34 −0.04 0.37* | *0.94 / 0.78* | |

- 🔑 **The overfitting is capacity against data.** `n_hidden` 6 roughly doubles held-out skill
  (0.127 → 0.274; 0.176 → 0.291 on the second window) by taking the four lower bands from clearly
  negative to about zero, at a small cost in the top two; the train/val gap all but closes.
  **Three times the data does best** (0.337, lower bands positive, top bands kept at 0.93) — but
  moves the training range off the project's 1–10 TU partition, so it is Rik's call.
- **`beta` and weight decay alone do nothing** (beta 1 is worse); the best iterate stays at ~70.
- ⚠️ **lr 1e-3 + wd 1e-3 does not overfit, but for the wrong reason**: validation falls to update
  2434 (the sweep's lowest, 1.55) while training loss RISES from ~600 — the per-update decay is not
  scaled by the learning rate, so once the rate decays the decay dominates and shrinks the network.
  Regularisation by attrition; wd 1e-2 shows the same, stronger. (The coupled default avoids this.)
- None reaches the level target's lower-band skill (0.34–0.45): that part of the correction is
  learnable, the correction target does not learn it from 8 TU of data.
- **Next candidate, as written on the laptop**: `n_hidden` 6 (+ wd 1e-3) on 1–30 TU, then the online
  screen. ⚠️ Superseded as a plan by §7c–§8, which put the linear skip in first and found the
  recurrence then adds no residual mean on 1–10 TU. §7c scores held-out LOSS (0.5 × SSE, lower is
  better) on 50–100 TU, not this section's R², so the two tables do not compare number for number.

### 7b. 20 TU × 3 replicas on a GPU (2026-09-24)

Same fits, run on the shared desktop's RTX 3090 (`12_online_StochLSTM.jl`, CUDA, `RIKFLOW_ONLINE_IC`),
scored by `TSCREEN=20 m4_screen.jl` against the reference cut into five disjoint 20 TU windows.

🔑 **Why 20 TU, not 10**: 11% of the reference's 10 TU windows never exceed 2900 — a capped run can pass
the ceiling test by chance — against 0 of 81 sliding 20 TU windows. Over 20 TU the reference's flat
fraction is ≤ 6.9%, sd ratio ≤ 1.18 and `dQ` lag-1 0.727–0.753 (5th–95th percentile of sliding windows),
tight enough to fail every mode seen so far. Resolving an sd ratio of 1.05 against 1.2 needs ~50 TU;
that is the refit's job, not the screen's.

| 20 TU, replicas 1–3 | flat | >2900 | Z16 max | Z16 min | sd ratio | summed KS | `dQ` lag-1 | clamp |
|---|---|---|---|---|---|---|---|---|
| **reference, five 20 TU windows** | **0.2–6.9%** | **1.9–12.2%** | **3100–3790** | **721–1080** | **0.86–1.14** | **0.27–0.77** | **0.726–0.750** | 0 |
| `dQ`, `:vrnn`, beta 1e-4 | 0.8–2.5% | 7.5–10.9% | 3750–3815 | 419–743 | 1.26–1.37 | 0.69–0.99 | 0.61–0.67 | 0 |
| `dQ`, `:storn`, L 200 | 0.0–4.0% | 14.0–19.5% | 4903–6568 | 205–760 | 1.73–1.91 | 0.84–1.04 | 0.98 | 0 |
| `logr`, `:storn`, beta 1e-4 | 1.1–6.8% | 3.2–6.4% | 3353–4550 | 534–703 | 1.20–1.45 | 1.51–1.71 | 0.98 | 0 |
| `logr`, `:storn`, state-dependent emission | 0.0–0.8% | 8.5–13.8% | 3644–4323 | 580–692 | 1.34–1.51 | 1.06–1.16 | 0.03–0.04 | 0 |
| `logr`, `:vrnn`, beta 1e-4 | **NaN at t ≈ 8.45 TU in all three replicas** | | | | | | | |

1. 🔴 **No variant passes.** Every surviving fit is over-dispersed in both tails (sd ratio ≥ 1.20, a
   minimum below the reference's 721 in 11 of 12 runs).
2. 🔴 **The `:vrnn` + `dQ` lead does not hold up.** Its 0.741 lag-1 was one 10 TU replica: split by time,
   all three GPU replicas start near the reference (0.52–0.72 over 0.25–5 TU) and lose persistence
   later (0.60–0.65 over 10–20 TU, reference 0.72). One CPU replica cannot exclude a backend effect;
   replica 3's 0.515 in its first 5 TU says realisation spread is enough. Its correction on E[0,6]
   has 0.24–0.29 of the reference's `dQ` sd (CPU and GPU alike) — §7's conditional-mean finding.
3. 🔴 **`logr` does not fix the dispersion** (1.20–1.51, no better than `dQ`), and **with `:vrnn` it
   blows up**. The trigger is shared: all replicas replay the reference's OU forcing, which drives a
   large-scale excursion at t ≈ 8 (E[0,6] at z = 2.0 in the reference itself). The `dQ` fit's
   correction stays negative there and the level recovers by t = 8.25; the `logr` fit's correction on
   E[0,6] turns positive and grows with the level (+1.3 → +4.4 sd in 0.25 TU), and the run overflows
   0.2 TU later. Consistent with a biased multiplicative correction, `q*·(e^r − 1)`, feeding back in
   proportion to the level — a reading, not tested.
4. 🔑 **Persistence follows where the noise enters, not the target** — now for both targets: cell
   only (`:storn`) 0.98, emission head 0.03–0.04, cell + decoder (`:vrnn`) 0.61–0.67 (`dQ`).
5. ⚠️ **These are barely-trained networks.** Every fit's best validation came at update **18–70**,
   still at `lr = 1e-2`; thereafter training loss falls (to 1.1–1.5) while validation rises, the
   schedule decays to the floor and the stop rule fires ~200 updates later. `logr_b1e-4` and
   `logr_b1e-4_ems` are 18–20 full-batch steps from their initialisation. 24 segments from 9 TU of
   record is little data; more updates will not help, more data or regularisation might.

### 7c. Why the fits overfit: they never learned the linear part (2026-09-24)

Diagnosed with `tools/m4_diag_fit.jl`: every checkpoint scored on a **held-out 50–100 TU window**
(one teacher-forced pass, latent at its mean, 100-step warm-up), in the loss `elbo` trains on
(0.5 × SSE per step over the six QoIs, standardised `dQ`), beside a **least-squares map on the
same regressor**. 16 fits per round on the desktop CPU, ~2–10 min each.

🔴 **The LSTMs sat at the h = 0 linear floor.** A least-squares map on the fits' own inputs
(h = 1: `q*^n`, `q^{n-1}`, `q*^{n-1}`, bias) scores **0.284** held out, R² 0.93 / 0.57 / 0.96 /
0.98 / 0.995 / 0.99, with coefficients up to **119** — a precise cancellation between the level
lag and the predictor (`sd(q)/sd(dQ)` is 16–97). Without the lag (h = 0) it scores **1.75**. Every
M4 fit so far scored 1.6–2.1: **they never learned to use the lag**, fitted what `q*` alone gives,
then overfitted the rest. More data does not change that (no-skip `:vrnn` on 1–50 TU: 1.70 against
a floor of 0.262), so it is structural: the output `V1 tanh(·)` has no linear path from the input.

🔑 **Fix: a linear skip `y += Ws x`** (`LSTMSpec(; skip = true)`, V60), seeded with the
least-squares map and `V1 = V2 = 0`, so update 0 IS the linear model; `Ws` is then **frozen**
(`freeze = (:Ws,)`) and the recurrence models the residual. Freezing is a convenience, not a
necessity: joint and frozen `:vrnn` end at the same held-out 0.291 (best checkpoint 0.287). At the
least-squares optimum the `Ws` gradient is ~0 (norm 9e-3) but Adam normalises it, so every early
step moves each coefficient by ~`lr` and costs ~+0.03 held out; freezing avoids that.
⚠️ **Correction (same day):** the round-1 `:vrnn`/`:vaernn` skip fits were seeded with `V1 = 0` only,
so their decoder skip `V2 z`, `z = Bmu x`, added a random linear map: the seed scored **3.01**, not
0.284, and the drop "0.284 → 1.14 in two updates" first reported here was training recovering from
that, not destroying the seed. `:storn`/`:lstm` fits (incl. the lead candidate) were seeded exactly;
the driver now zeroes `V2` as well. Their end points are unaffected (the table below).

| round 1: residual mean (`:none` emission) | held out (linear floor) |
|---|---|
| no skip, 1–10 TU / 1–50 TU | **2.089** (0.284) / **1.704** (0.262) |
| skip, 1–10 TU: `:vrnn` `:storn` `:vaernn`, `n_hidden` 8–32, `L` 100–1000, `lr` 1e-2/1e-3, weight decay, joint or frozen | **0.285–0.303** (0.284) |
| skip, h = 2 | 0.252 (0.249) |
| skip, 1–50 TU | **0.253** (0.262) — the only fit that beats its floor, still improving at the stop |

**On 1–10 TU the recurrence finds no residual mean at all**; architecture, capacity and sequence
length are irrelevant once the linear part is in. With 5× the data it finds 3.4%.

**What the linear map leaves is noise** — held out: residual sd 0.07–0.27 of `dQ`'s in five
QoIs and **0.66 in row 2**, nearly white (lag-1 0.04–0.22, rows 3–4 0.77/0.87 decaying in ~5
steps), correlated within band pairs (0.90 / 0.67 / 0.89), excess kurtosis 0.7–1.5 — M0's η, not
something a mean model can predict. That is why a latent-only fit (`:none`) returned a correction
with 0.25 of the reference's sd online.

| rounds 2–3: noise heads on the frozen skip, 1–10 TU | held-out NLL / step | vs linear + constant η |
|---|---|---|
| linear mean + closed-form residual covariance (M0's structure) | −4.564 | — |
| constant head, trained from Σ = I | −3.1 to −3.7 | worse: the head needs ~440 updates, the mean overfits in ~100 and the schedule stops it |
| constant head seeded at the residual covariance (`SEEDHEAD`) + LSTM mean | −4.564, best iterate = update 0 | 0: the LSTM mean never helps |
| **linear mean + LSTM-driven state-dependent scale (`lin_sd`)** | **−4.881** | **+0.32** (h = 2: +0.40; 1–50 TU: +0.41) |
| LSTM mean + state-dependent scale | −4.82 to −4.87 | +0.25 to +0.30 (`L` 200–1000, `n_hidden` 16/32 alike) |
| `:storn` / `:vrnn` latent + state-dependent scale | −4.83 / −4.55 | +0.27 / 0 |

🔑 **Offline the well-trained M4 is: linear mean, learned state-dependent noise scale** — the L2
lever, learned by a recurrence. A latent path and a residual mean only cost, at this data volume.

### 7d. Online: the linear skip fixes persistence; the closed-loop bias is the mean map's (2026-09-24)

20 TU on the desktop's RTX 3090, scored against the reference cut into 20 TU windows (`m4_screen.jl`,
`M4_SCREEN_SUBDIR=diag`) plus per-QoI moments: the mean offset in reference sd (reference 20 TU
windows: −0.21…+0.29), the sd ratio, and `sd(dQ)` against the reference correction's. All `dQ`
target, trained on 1–10 TU. Linear-plus-η models (`rdg_h<h>_l<λ>`) are closed-form ridge fits
deployed through the same closure (`:lstm`, skip, `V1 = 0`, head seeded at each fit's own residual
covariance) — M0's structure in the M4 code path.

| model (replicas) | stable | mean offset | sd ratio | dQ lag-1 | >2900 | KS |
|---|---|---|---|---|---|---|
| **reference** | | **−0.2…+0.3** | **0.86–1.14** | **0.73–0.75** | **1.9–12.2%** | **0.27–0.77** |
| `:vrnn` latent on the skip, with or without an emission head (6) | **0/6** — NaN at t = 5–13 | | | | | |
| linear + LSTM-driven noise scale, h = 1 (3) | 3/3, clamp 34× in one | +0.4…+1.7 | **1.7–2.4** | 0.75–0.78 | 19–38% | 1.5–2.2 |
| linear + η, h = 1, λ = 0 (3) | 3/3 | **+0.8…+1.1** | 1.04–1.43 | 0.77–0.79 | 19–33% | 2.0–2.3 |
| — same, noise × 0.5 / noise ≈ 0 (3+3) | 6/6 | +1.0…+1.5 / **+0.8…+1.2** | 0.87–1.10 / 0.76–0.94 | 0.86 / 0.97 | 17–36% | 2.3–3.1 |
| linear + η, h = 1, λ = 3e-6 (2) | 2/2, clamp 120× in one | 0…+0.57 | 1.42–1.45 | 0.77 | 6–16% | 0.75–0.91 |
| **linear + η, h = 1, λ = 1e-5 (2)** | 2/2 | **−0.25…+0.12** | 1.33–1.44 | **0.74–0.75** | **9–11%** | **0.67–0.97** |
| linear + η, h = 1, λ = 3e-5 / 1e-4 / 3e-4 / 1e-3 (2 each) | 8/8, clamp at 1e-3 | −0.3…0 → −0.7…−0.3 | 1.5 → 2.3 | 0.71 → 0.23 | 9–15% | 1.0–1.7 |
| linear + η, h = 2, λ = 0 (3) | 3/3 | −0.3…+0.6 | 1.08–1.46 | 0.76–0.78 | 10–19% | 0.91–1.11 |
| linear + η, h = 3 / 5 / 10, λ = 0 (3 each) | 9/9 | +0.2…+2.0 / +1.0…+2.3 / +0.8…+1.6 | **0.81–1.20** | 0.76–0.79 | 22–53% | 2.7–3.9 |
| 🏆 **M4: linear skip h = 2 + LSTM-driven noise scale (`r3_lin_sd_h2`) (3)** | **3/3**, clamp 0 | −0.65…+0.36 | **1.02, 1.02**, 1.44 | 0.76–0.78 | **2.8, 5.6**, 14.8% | **0.47, 0.64**, 0.95 |

1. ✅ **The skip fixes what every earlier M4 fit got wrong**: the correction's persistence (lag-1
   0.74–0.79 against the reference's 0.73–0.75; the old fits read 0.03 or 0.98) and its size
   (row 2's `sd(dQ)` 0.99–1.09 with η, against 0.25 latent-only).
2. 🔴 **A `:vrnn` latent on the skip diverges** at the shared t ≈ 8 forcing excursion — 6/6, with
   or without an emission head. Its encoder `μ_z = B_μ x` is linear in the raw inputs, so an
   excursion off the training range drives it without bound (a reading, not tested).
3. 🔴 **The best offline model is worse online** (offline→online rank reversal): the LSTM-driven
   noise scale (+0.32 nats held out) over-disperses 1.7–2.4× in closed loop, plausibly an excursion
   → larger scale → larger excursion feedback that teacher-forced data cannot show.
4. 🔑 **The +1 sd bias of the linear map is the MEAN, not the noise**: it is unchanged at noise
   × 0.5 and ≈ 0. The noise sets the spread and the correction's whiteness — calibrated η gives the
   reference's lag-1 (0.78 vs 0.74); without it 0.97 and row 2 at 0.55 of its sd.
5. 🔑 **Ridge λ is a bias dial on the `dQ` target and it crosses zero near λ = 1e-5** (penalty
   `λ N`, standardised design): +1 sd at 0, −0.5 sd at 1e-3, monotone, while spread grows and
   persistence falls with λ. The same dial `results.md` §4b found for LinReg1 — and gotcha #63's
   round-off-regularised LinReg1 (h = 5, runs 6–9% low) sits on the other side of zero from the
   exact h = 5 fit here (+1 to +2.3 sd high).
   🔑 **Joint training does not choose λ for you.** From an exact seed a jointly trained skip stays
   on the unregularised least-squares map (`:storn` 0.03 output-sd from it, nearest ridge λ = 0;
   `:lstm` + η returns update 0) — the LS map IS the optimum of the teacher-forced one-step loss,
   while λ ≈ 1e-5 is set by the closed-loop bias, which no one-step objective contains. Only an
   objective through the solver (L5) or an online choice of λ (online selection — Rik's call) can.
6. 🔑 **Deeper lags get the spread right (sd ratio ≈ 1 at h ≥ 3) but not the bias**, which is not
   monotone in h (+1, +0.4, +1.8, +2, +1.5 sd at h = 1, 2, 3, 5, 10): a high-gain cancelling map
   (max |C| 119 → 2527) is sensitive in closed loop to small differences between fits. λ acts on the
   gain directly; the combination deep h + small λ is the unrun next step (set F/G below).

7. 🏆 **The first M4 variant that passes the screen: `r3_lin_sd_h2`** — frozen least-squares skip
   at h = 2, head seeded at the residual covariance, an LSTM (16 hidden, `:lstm`, `V1 = 0` frozen)
   driving only the log-scale `Wd h + bd`; best iterate at update 36. In **2 of 3 replicas** it sits
   inside the reference band on flat time, the ceiling (2.8 / 5.6%), both tails (Z16 3183–3272 /
   765–808 — the first M4 run above the reference's minimum of 721), the sd ratio (1.02) and summed KS
   (0.47 / 0.64); the misses are row 2's mean (−0.5 sd) and a slightly persistent correction (0.76–0.78).
   Replica 1 is over-dispersed (1.44). 🔑 **Here offline and online agree**: +0.40 nats held out over
   its linear base, and better than that base online (KS 0.47–0.95 vs 0.91–1.11) — whereas at h = 1
   the same head over-dispersed. The learned noise scale helps once the mean is good enough.

⚠️ **All of this is 20 TU, 2–3 replicas, one seed** — a screen. Shared GPU; noise-free timings are
not quoted.

### 7e. Window mode: short q*-only windows, reset every prediction (2026-09-24, branch `m4-short-lstm`)

The model (Rik): input `x_t = [q*_t; 1]` only (h = 0), `LSTMSpec(; window = W)`; the deployed closure
resets the state every step and replays the last `W` inputs, each with its OWN latent draw -- `eps_t`
is drawn once, when step `t` is first predicted, and reused in the `W - 1` later windows that replay it
(V61). Training: `L = W`, `stride = 1`, `burn = W - 1` (only the deployed prediction is scored), every
row a window end -- 2 870 windows, 89 updates/epoch. Driver `tools/m4_window_fit.jl`; held-out 50-100
TU, same unit as §7c (0.5 x SSE per step, standardised `dQ`). One seed, CPU, ~1 min per fit.

| W = 10, 1-10 TU | held out | best at update |
|---|---|---|
| linear, `[q*_n; 1]` | 1.752 | — |
| linear, the whole stacked window `[q*_{n-9..n}; 1]` | **1.460** | — |
| (§7c: linear with the level lag `q^{n-1}`) | (0.284) | — |
| `:vrnn` 16/4, no skip | 1.971 | 120 |
| — `lr = 1e-3` | 1.978 | 620 |
| — all 10 outputs scored (`burn = 0`) | 2.080 | 120 |
| — frozen linear skip on `x_n`, `V1 = V2 = 0` seed | 1.749 | 40 |

1. 🔴 **Dropping the level lag costs a factor 5 before any network is involved**: the best linear map
   on ten `q*` steps scores 1.46 against 0.284 with `q^{n-1}`. `q^{n-1} = q*^{n-1} + dQ^{n-1}`, so what
   is lost is the previous correction (lag-1 0.74) -- not recoverable from the predictor history.
2. 🔴 **No fit reaches even the `q*_n` floor without the skip** (1.97 vs 1.75), and none reaches the
   window floor; with the skip frozen the recurrence adds nothing (1.749). Not undertraining: train
   loss falls 5.4 -> 1.25 while inner validation and held out both turn up after ~120 updates.
   Stride 1 multiplies windows, not information -- they overlap in 9 of 10 steps of one 9 TU record.
3. **The source's KL (`kl_mode = :reference`, V62) changes nothing at the same `lam`**: 1.970 / 2.079
   / 1.736 against 1.971 / 2.080 / 1.749 (last / all / skip). Its KL is SUMMED over batch x steps,
   so its weight scales with the geometry: at the source's 32 x 100 and `lam = 1e-4` a `z`-vector's KL
   weighs 0.32 against one step's SSE; at 32 x 10 with the last step scored the same `lam` gives
   0.0032. Matched to 0.32 (`lam = 1e-2` last, `1e-3` all) the posterior collapses onto the prior
   (`sigma_z` 0.99 at `lam = 1e-2`, 0.5 at 1e-4) and held out is slightly worse, 2.07 / 2.11.

### 7f. The q*-only search: increments, the skip, validation, and a conditional-VAE encoder (2026-09-24)

Plan and checklist: [`plan_m4_search.md`](plan_m4_search.md). Driver `tools/m4_window_fit.jl`, W = 10,
16 hidden / 4 latent, one seed; held out 50-100 TU in dQ units (0.5 x SSE, CRPS over 32 draws,
spread/skill = ensemble sd / rmse of the ensemble mean). Online 20 TU x 3 on the desktop 3090.

**The linear structure.** Least squares on `[q*_n, q*_{n-1}]` scores 1.458 (on `q*_n` alone 1.752);
more lags add nothing (W = 10: 1.460, W = 40: 1.565). It needs coefficients of ~130 -- the increment
of q*, tiny in scaled units -- which no network learned. `FEAT = diff` feeds the standardised
increment as a fixed invertible `input_map` (V63): the no-skip LSTM then gains (1.97 -> 1.83), but
still does not reach the linear map. 🔴 **Online, every model with the `[q*, Δq*]` skip diverged,
0/9 by step 191**, the pure linear + eta included: `q*_n = S(q*_{n-1} + dQ_{n-1})`, so the increment
carries the model's own last correction and the gain-130 map closes a runaway loop.

**Two review findings, measured.** (i) Validation blocks spread through 1-10 TU (with embargo)
select WORSE fits than the trailing block -- held out 1.95-2.02 vs 1.736 -- because they share the
training regime and do not penalise the residual the LSTM grows on the skip; kept as `VAL=blocked`,
default `tail`. (ii) Held-out inputs beyond the training range explain nothing: 3.6-4.9% of rows,
and clamping them moves the linear floor 0.5%. Held-out dQ leaves the training range on 0.08-0.8% of
steps, and the fits track those steps at least as well as the rest (slope 0.35 no skip, 0.54-0.61
with the skip). 🔑 The linear skip is the unbounded output path (`:storn`/`:lstm` are otherwise capped
at `cdec +- sum|V1|`), so it is now on by default and frozen (joint training leaves the LS map
within ~20 updates, 1.96-2.00 held out).

**The latent is not a predictive distribution (the finding of the day).** With the source's encoder
`q(z | x)`, which never sees the target, spread/skill is **0.05-0.11** at any `beta` (1e-4 or 1e-2,
sigma_z ~ 1): the decoder ignores `z` because noise only raises the squared error. CRPS 0.500 against
linear + eta's 0.378. `posterior = :xy` (V65) trains `q(z_t | x_t, dQ_t)` and deploys the prior:

| q*-only, W = 10 | held out | CRPS | spread/skill |
|---|---|---|---|
| linear + eta | 1.752 | **0.378** | 0.85-1.08 |
| `:vrnn` + skip, source encoder | 1.736 | 0.500 | 0.05-0.11 |
| `:vrnn` + skip, **conditional encoder** | 1.806 | 0.382 | 0.71-0.88 |
| — state-dependent head / `beta` 0.3 / 3 / nz 2, 8 / W 5, 20 / last-step score | 1.75-1.93 | 0.379-0.392 | 0.64-1.29 |

With level history (h = 1, `q_star_q`) the same holds: CVAE CRPS 0.1287 vs linear + eta 0.1284,
spread/skill 0.95-0.99; source encoder 0.17-0.18, spread/skill 0.01-0.20.

**Online, q* only (20 TU x 3).**

| | stable | flat | >2900 | Z16 min | sd ratio | KS | `dQ` lag-1 | clamp |
|---|---|---|---|---|---|---|---|---|
| **reference** | | 0.2-6.9% | 1.9-12.2% | 721-1080 | 0.86-1.14 | 0.27-0.77 | 0.73-0.75 | 0 |
| `:storn` + skip, source encoder | 3/3 | 1.7-3.3% | 7.5-10.7% | 511-639 | 1.22-1.33 | **0.55-0.69** | 0.997 | 0 |
| `:vrnn` + skip, source encoder | 3/3 | 1.3-2.7% | 6.0-8.4% | 521-654 | 1.22-1.27 | 0.42-1.27 | 0.92-0.94 | 0 |
| — W = 5 / W = 20 | 2/3, 3/3 | | | 207-243 | 1.4-1.8 | 1.2-2.3 | 0.96-0.98 | 18-453 |
| linear + eta / + LSTM noise scale | 3/3 | | | 160-206 | 1.4-2.0 | 2.3-3.2 | 0.32-0.57 | 242-719 |
| `:vrnn` + skip, conditional encoder | 3/3 | 1.4-4.4% | 5.0-6.8% | 162-233 | 1.78 | 1.8-2.7 | 0.43-0.62 | 344-532 |
| no skip (raw / diff) | 2/3, 3/3 | | | 120-178 | 1.8-2.7 | 1.1-1.8 | 0.67-0.79 | 72-304 |

1. 🔴 **Nothing q*-only passes.** The mean is linear-limited, and the noise is either negligible
   (source encoder: stable, clamp-free, KS in band, but the correction is `q*`'s own persistence,
   0.93-0.997, and still 1.2-1.3x too wide) or calibrated for one step (linear + eta, the
   conditional VAE), which the closed loop amplifies to 1.4-2.0x with the clamp firing -- §7d's
   finding, now for a learned latent too.
2. 🔑 The window length does not set the persistence (W = 5 / 10 / 20: 0.98 / 0.93 / 0.97), so the
   0.93 is not the noise tying.

### 7g. With level history: the conditional VAE online (2026-09-24)

Same protocol as §7f, `x_t = [q*_t; q_{t-1}; q*_{t-1}; (q_{t-2}; q*_{t-2};) 1]` (`H`, `HIST_VAR=q_star_q`),
frozen skip seeded with least squares (`LAMBDA = 0`) or the ridge map. Offline every fit sits on its
linear floor (0.284 at h = 1, 0.249 at h = 2); the conditional VAE matches linear + eta on CRPS
(0.1287 vs 0.1284; h = 2 0.1097 vs 0.1095) with spread/skill 0.95-0.99, the source encoder does not
(0.17-0.18, spread/skill 0.01-0.20). Online, 20 TU x 3, all 27 runs finite:

| | sd ratio | KS | `dQ` lag-1 | clamp | mean offset (sd) | Z16 min | >2900 |
|---|---|---|---|---|---|---|---|
| **reference** | **0.86-1.14** | **0.27-0.77** | **0.73-0.75** | 0 | **-0.2..+0.3** | 721-1080 | 1.9-12.2% |
| CVAE h = 1, lambda 0 | **0.91-1.17** | 2.1-2.4 | 0.79-0.80 | 0 | +0.8..+1.1 | 1076-1530 | 15-25% |
| CVAE h = 1, lambda 3e-6 / 1e-5 | 1.3-1.7 / 1.6-2.3 | 0.8-1.0 / 0.6-1.2 | 0.77-0.80 | 0-272 | 0..+0.6 / -0.1..+0.2 | 56-590 | 11-20% |
| linear + eta h = 1, lambda 0 / 1e-5 | 0.96-1.28 / 1.37-1.69 | 0.8-1.2 / 1.1 | 0.74-0.78 | 0 / 0-236 | +0.1..+0.7 / -0.1..-0.5 | 78-978 | 6-20% |
| **linear + eta h = 2, lambda 0** | **1.11-1.52** | **0.77-1.10** | 0.76-0.78 | **0** | +0.1..+0.5 | 562-745 | 9.6-17% |
| CVAE h = 2, lambda 0 / 3e-6 | 1.23-1.35 / 1.5-2.0 | 1.6-1.7 / 0.9-1.3 | 0.78-0.81 | 0 / 0-268 | +0.5..+0.9 / +0.1..+0.6 | 48-1010 | 14-19% |
| `:storn` h = 1, source encoder | 0.83-0.88 | 2.4-3.0 | 0.96 | 0 | +0.8..+1.2 | 1114-1408 | 12-21% |

1. 🔴 **No variant passes the screen.** Nearest: linear + eta at h = 2 -- 2 of 3 replicas inside the band
   on flat, >2900 and sd ratio (1.11 / 1.12), KS 0.77 / 0.78; misses on the minimum (562-621) and the
   persistence (0.76-0.78).
2. 🔑 **One dial governs everything: the linear mean's lambda trades closed-loop bias for spread.**
   lambda = 0 runs high (+0.5 to +1.1 sd), any ridge removes the bias and over-disperses (1.3-2.3, the
   clamp firing) -- for the CVAE and for eta alike (§7d found it for eta).
3. 🔑 **The conditional VAE is the first latent that is a real predictive distribution**, and at
   h = 1 it has the best spread of any model (0.91-1.17 in all three replicas, clamp 0) with near-right
   persistence (0.79-0.80). Online it behaves like calibrated eta, not better: its learned temporal
   structure does not remove the mean's bias, which one-step training cannot see (§7d point 5).

### 7h. Two checks before closed-loop training (2026-09-25)

**(a) A QoI surrogate of the solver is NOT a usable training environment -- no-go.**
`analysis/m4_surrogate_check.jl` linearises the LF step around the recorded trajectory,
`q*_n = q*_n^rec + sum_k A_k (q_{n-k} - q_{n-k}^rec)` (A_k by least squares on 1-10 TU), and runs the
deployed closures through it exactly as online. One step it is near-perfect (R^2 0.998-0.99997), but
its propagator has spectral radius **1.013 (p = 1) / 1.60 (p = 2)** -- it AMPLIFIES deviations the real
LES damps -- and in closed loop it gets the bias's sign wrong for 5 of 6 fits (linear + eta h = 1:
-0.9..-2.3 sd against online -0.5..+0.7; h = 2: -0.3..-1.6 against -0.5..+0.5) and the spread 1.5-5x
too large; only the h = 1 CVAE's +1.0..+1.6 matched online's +0.7..+1.1. A least-squares Jacobian of a
near-identity map estimated from natural variability is confounded by the forcing; it is not the
solver's response. 🔑 A rollout that replays the recorded q* cannot see the bias either (§7), so closed-
loop training needs either the solver's measured QoI response or the solver itself.

**(b) Resetting the state per prediction (window) beats a persistent state.** Same inputs, CVAE,
frozen skip; persistent fits by `m4_diag_fit.jl` (`POST=xy`, L 500/200), 20 TU x 3:

| | sd ratio | flat | `dQ` lag-1 | clamp |
|---|---|---|---|---|
| reference | 0.86-1.14 | 0.2-6.9% | 0.73-0.75 | 0 |
| **window W = 10, h = 1** | **0.91-1.17** | 0.2-8.1% | **0.79-0.80** | **0** |
| persistent h = 1, L = 500 | 2.2-2.6 | 0.4-3.9% | 0.88-0.89 | 700-1180 |
| persistent h = 1, L = 200 | 0.63-1.15 | 5-8% | 0.86 | 0 |
| **window W = 10, h = 2** | 1.23-1.35 | 1.4-6.3% | 0.78-0.79 | 0 |
| persistent h = 2, L = 500 | 0.38-1.28 | **9-19%** (the flat state of §6 returns) | 0.84 | 0-107 |

The persistent state makes the same model over-dispersed or erratic across replicas, and more
persistent; the reset window is consistent. The +0.5..+1 sd mean bias is common to both.
⚠️ `elbo` now takes the KL over EVERY step for `posterior = :xy` (a burn-in `z` must not code its target
for free); window fits scored all steps and are unaffected.

**(c) A rollout with REPLAYED q* is the wrong environment -- tested directly.**
`analysis/m4_replay_rollout.jl` runs the deployed closure over 50-99.5 TU with the recorded q* supplied
each step, so the level lags are the model's own `q* + dQhat` and the predictor does not respond:

| fit | teacher-forced 0.5·SSE | replayed-q* rollout (mean / seeds) | online, real solver |
|---|---|---|---|
| linear + eta h = 1, lambda 0 | 0.284 | **explodes (~1e50)** | stable 3/3 |
| CVAE h = 1, lambda 0 | 0.285 | **explodes** | stable 3/3 |
| linear + eta / CVAE h = 2, lambda 0 | 0.249 / 0.250 | **NaN** | stable 3/3 |
| linear + eta h = 1, lambda 1e-5 | 0.341 | 2.76 / 3.8 | stable 3/3 |
| CVAE h = 1, lambda 1e-5 | 0.364 | 3.73 / 4.7-4.8 | stable 3/3 |

🔑 The fits' key feature is the cancellation `a q*_n + b q_{n-1}` (|a|, |b| ~ 119), i.e. the increment
`q*_n - q_{n-1}`, which is meaningful only because the solver makes `q*_n = S(q_{n-1})`. Replay `q*`
and the cancellation partner is gone: `q_n = q*_n + dQhat(q_{n-1})` has a loop gain of ~119. The
earlier "1.00x exposure" (§7) was measured on fits that ignored the lag (§7c) and does not transfer.
So closed-loop training needs a q* that RESPONDS to the correction: a surrogate of the solver.

**(d) An MLP surrogate on the current step only (Rik's spec) is unstable -- no-go.**
`analysis/m4_mlp_surrogate.jl`: `q*_{n+1} = q*_n + dQ_n + Delta`, `Delta ~ N(mu(u), sigma(u)^2)`,
`u = [q*_n; dQ_n]`, an MLP (2 x 64 tanh) and a linear head, Gaussian NLL on 1-10 TU. The MLP overfits
(best val NLL at epoch 200: -2.33 against -4.81 on training); in closed loop it **diverges in 18 of 18
runs within 240-1160 steps**, and does so even with the record's own corrections replayed (dmean -55 to
+82 sd): as a dynamical system it has no attractor. The linear head diverges in 14 of 18; its 4
survivors carry the online bias's sign (h = 1 CVAE +1.3..+1.7 against GPU +0.8..+1.1). 🔑 A map on the
six QoIs integrates its own step error; what holds the LES on its attractor lives in the unresolved
field and the forcing. The online bias is an equilibrium shift of exactly that kind.

**(e) The solver's MEASURED response to a correction (38 GPU replay runs).** `12_online_StochLSTM.jl` with
`RIKFLOW_M4_NWARM` >= the run length only replays the recorded dQ; `RIKFLOW_PERT=j,m,delta` adds a sustained
step (±0.5 sd(dQ_j) from step m, m = 200 / 1000 / 1800, 400 steps); `analysis/m4_response.jl` reads q* =
q[:, n+1] − dQ[:, n]. The GPU is deterministic (two identical baselines agree exactly) and the replay
tracks the record to ≤ 3e-3 q-sd over 2000 steps.
- 🔑 **The solver passes a correction on ~1:1.** One-step kernel diagonal 0.98 / 1.02 / 0.82 / 1.04 / 0.51 /
  1.03; the step response grows ~linearly (S_k ≈ k in four bands to k = 10–25): an integrator.
- Restoring appears only after ~50–100 steps in bands 1, 3, 5; bands 2, 4, 6 still hold 30–115 (per unit
  step) at k = 200. At k = 200 the spread across start times rivals the signal and the symmetric part is
  17–27% of the response (not linear).
  ⚠️ **Corrected 2026-10-07** (re-read from `response_kernel.jld2`, `plot_paper_secs45.jl step`): the
  restoring line above holds for band 1 only. Peaks of the mean S_k[j, j]: Z[0,6] k = 75 (52/65/152 per
  start time), **Z[7,15] k = 15 (5.0), then negative (−13…−29 at k = 200)**, **Z[16,32] k = 34 (4.6)**,
  E[16,32] k = 106 (34, falling to 28–32 at 200 in every start time); E[0,6], E[7,15] do not restore.
  S_k ≥ 0.8 k up to k = 15 / 124 / 1 / 45 / 0 / 17 (bands 1–6): bands 3 and 5 are not integrators.
- A linear-response surrogate on this kernel truncated at 200 steps has no restoring force and diverges
  (18/18 at lambda = 0, most at 1e-5). Not a training environment -- but it explains §7d/§7g: a constant bias
  in the correction is summed over the restoring time into a large LEVEL offset, and white one-step noise is
  summed into over-dispersion.

### 7i. Closed-loop calibration against the training period, and the dense VAE (2026-09-27)

Rik allowed closed-loop calibration against **training-period statistics only** (the level over 1-10 TU).
Tools: `scaling.dq_offset` (a per-QoI constant added to the deployed correction), `scaling.noise_scale`
(scales every latent and emission draw, window mode; V67), `tools/m4_offset_variant.jl`,
`tools/m4_calibrate.jl` (level Jacobian from +-offset runs, damped Newton step), `analysis/m4_calib_score.jl`.

**Why ridge + a noise scale cannot do it.** On the h = 1 CVAE, lambda removes the bias (|mean error| over
QoIs: 0.93 at 0, 0.16 at 3e-6, 0.10 at 1e-5) but the level's sd grows (1.0 -> 1.3 -> 1.8 x training), and
scaling the noise by 0.7 or 0.5 barely changes that at lambda > 0: the over-dispersion is DYNAMICAL -- the
shrunk map damps the loop less -- not the noise. An offset moves the mean without touching the gain.

**The level Jacobian (+-0.05 sd(dQ) per QoI, replica 1):** entries 5-64 q-sd per dQ-sd, cond 623, signs
physical (an enstrophy correction in the smallest bands lowers every level); -0.5 sd(dQ) offsets diverged,
and so did -0.05 in QoI 1. **The Newton step** is <= 0.03 sd(dQ) (bands 5-6), 0.002-0.006 elsewhere.

| h = 1 CVAE (`b_xy_h1`) | mean error vs 1-10 TU per QoI (sd) | sd / training sd |
|---|---|---|
| uncalibrated | +0.85..+1.10 | 0.86-1.13 |
| offset x 0.5 | +0.32..+0.55 | 0.90-1.40 |
| **offset x 1 (`xy1_N1`)** | **-0.10..+0.13 (all 3 replicas)** | 1.07-1.42 |
| offset x 1.5 | -0.35..-1.22 | 1.41-1.86 |

Reference-band screen, 20 TU:

| `xy1_N1` | flat | >2900 | Z16 max / min | sd ratio | KS | `dQ` lag-1 | clamp |
|---|---|---|---|---|---|---|---|
| **reference** | 0.2-6.9% | 1.9-12.2% | 3100-3790 / 721-1080 | 0.86-1.14 | 0.27-0.77 | 0.73-0.75 | 0 |
| r1 | 4.1% | 7.1% | 3952 / 191 | 1.35 | **0.69** | 0.790 | 177 |
| r2 | 5.8% | 10.3% | 3405 / 823 | 1.19 | **0.52** | 0.771 | 0 |
| r3 | 3.3% | 9.2% | 3585 / 794 | 1.18 | **0.43** | 0.784 | 0 |

🔑 **KS inside the reference band in all three replicas -- a first for any model in this search.** r2/r3 are
in band on everything but the sd ratio (1.18-1.19 vs <= 1.14) and persistence (0.77-0.78 vs <= 0.75).

**More replicas, and the drain.** Replicas 4-5 of `xy1_N1` (not used in the calibration) sit -0.4..-0.8 sd
low with the clamp firing; with r1, 3 of 5 replicas fall into a DRAINED state (Z16 min 166-281 vs the
reference's 721). A constant offset adds dissipation to bands 5-6 at every state, pushing low excursions into
collapse. **A state-proportional offset** (`scaling.offset_ref`, `c .* q* ./ mean_{1-10 TU}(q*)`, V68) -- the
same `c`, shrinking as a band drains -- removes it:

| `xy1_R1_s0.8` (state-proportional offset, noise x 0.8), 5 replicas | in band |
|---|---|
| flat 3.0-5.5% / >2900 3.1-9.3% / clamp 0 | 5/5 / 5/5 / 5/5 |
| **KS 0.36-0.66** | **5/5** |
| sd ratio 0.96-1.18 | 4/5 |
| Z16 max 3140-3825 / min 434-965 | 4/5 / 3/5 |
| **`dQ` lag-1 0.79-0.80** (reference 0.73-0.75) | **0/5** |

Training-period score |mean error| 0.09 sd, |log sd ratio| 0.06. The calibrated h = 2 linear + eta is worse
(full step drains, clamp > 1700; damped step sd 1.14-1.70). Persistence is the remaining gap.

**The fair comparison: calibrate the linear model the same way** (h = 1, state-proportional offset from its
own Jacobian, noise x 0.8; 20 TU x 5):

| | sd ratio | KS (in band) | Z16 min | `dQ` lag-1 | clamp |
|---|---|---|---|---|---|
| **calibrated deep (CVAE)** `xy1_R1_s0.8` | 0.96-1.18 | 0.36-0.66 (**5/5**) | 434-965 | 0.79-0.80 | 0 |
| calibrated linear + eta `le1_R1_s0.8` | 1.02-1.32 | 0.53-1.54 (3/5) | 256-807 | 0.78-0.80 | 0 |
| calibrated linear + AR(1) eta | 1.08-1.28 | 0.58-1.50 (2/5) | 257-706 | 0.81-0.83 | 2/5 |
| LinReg1-equivalent h = 5, one step (+1.2..+2.8 sd before) | 1.09-1.22 | 1.63-2.12 (0/3) | 251-302 | 0.77-0.78 | 2/3 |

🔑 **Calibration closes most of the gap; the deep model stays ahead** (KS in band 5/5 vs 3/5, tighter spread,
better lower tail). Most of the "improvement over LinReg" is the calibration, a smaller part the model. The
h = 5 map starts so far off (+1.2..+2.8 sd) that one Newton step overshoots into the drained state; a second
step is running.

**Over 100 TU the difference is clear** (`analysis/m4_screen_long.jl`, 3 replicas each, both calibrated the
same way on 1-10 TU):

| 100 TU | whole-run KS | sd ratio | mean offset vs the 100 TU reference (sd) |
|---|---|---|---|
| **calibrated deep** `xy1_R1_s0.8` | **0.35-0.49** | 1.12-1.22 | **+0.01..+0.11** |
| calibrated linear `le1_R1_s0.8` | 0.89-1.34 | 1.13-1.18 | −0.36..−0.64 |

🔑 The linear calibration does not hold beyond the 20 TU it was tuned on (it drifts half an sd low); the deep
one does. A second Newton step brings the h = 5 LinReg1-equivalent to KS 1.06-1.17, sd 1.09-1.31, >2900
10.7-18.2%, clamp 0 -- better, still behind.

**Seed robustness -- negative.** The recipe (h = 1 CVAE, its own Jacobian, one Newton step, state-proportional
offset, noise x 0.8) was repeated on training seeds 2 and 3. Offline the three fits are identical (held out
0.285-0.286, CRPS 0.128-0.129); online they are not:

| 20 TU x 5 | |mean err| / |log sd err| | behaviour |
|---|---|---|
| seed 1, own step (`xy1_R1_s0.8`) | 0.09 / 0.06 | healthy 5/5 |
| seed 2, own full step | 1.53 / 0.67 | 4/5 lock HIGH (Z16 never below its initial 1887, sd ratio 0.4-0.5) |
| seed 2, own damped step (mu = 100) | 0.27 / 0.39 | over-dispersed 1.3-1.7, clamp 5/5 |
| seed 2, seed 1's offset transferred | 0.84 / 0.63 | drains (Z16 min 51-129), clamp |
| seed 3, seed 1's offset transferred | 0.87 / 0.56 | locks high / drains / diverges |
| seed 3, own Jacobian | -- | cannot be formed: both +-0.05 runs in QoI 4 diverge; base replica 1 off by 4.4 sd |

🔴 **The closure is multistable** -- a healthy state, a drained one and a high-locked one -- and which basin a
fit lands in depends on sub-0.05 sd(dQ) differences in the correction and on the training seed; the level
Jacobian is ill-conditioned (cond ~1000-2800) and strongly nonlinear. **Seed 1's success is one basin, not a
recipe.** Any claim of the calibrated CVAE over LinReg needs a calibration that finds the healthy basin
reliably (a line search along the Newton direction is being tried on seed 2), or it rests on one seed.

**Also this round:** integrated regression (the skip fitted on k-step sums, `SUMK`) diverged 9/9 online;
**the dense VAE** (`arch = :dense`, V66: a 2-layer MLP on the window, no recurrence) matches the LSTM offline
exactly (floor 0.285, CRPS 0.1287) and online within noise (sd ratio 0.95-1.51, KS 1.7-2.1 uncalibrated) --
the recurrence neither helps nor hurts.

### 7j. White vs coloured noise -- and a model that LEARNS the colour (2026-09-27)

`analysis/m4_noise_colour.jl`: the closure run teacher-forced (K = 20 noise seeds) over a window; the
model's NOISE is each draw minus the ensemble mean, the data's RESIDUAL is the recorded dQ minus it. The
residual ACF is the colour the data asks for, the noise ACF the colour the model makes. Parameters are
fitted on the training window only (`RIKFLOW_COLOUR_TRAIN=1`); held out 50-100 TU confirms.

**The data's residual is coloured in the middle bands**, white elsewhere (training 1-10 TU, h = 1 mean):

| | Z[0,6] | E[0,6] | Z[7,15] | E[7,15] | Z[16,32] | E[16,32] |
|---|---|---|---|---|---|---|
| residual ACF lag 1 / 2 / 10 | 0.11 / 0.12 / −0.02 | 0.04 / 0.04 / 0.00 | **0.73 / 0.40 / 0.00** | **0.82 / 0.66 / −0.23** | 0.02 / −0.11 / 0.05 | 0.18 / 0.02 / 0.05 |

**Every model so far makes WHITE noise** (ACF 0.00 at every lag, one-step spread calibrated 0.90-0.99):
linear + eta, the window CVAE with a tied latent, the untied CVAE, and the dense CVAE. 🔑 The tied window
gives the CVAE the MEANS for colour but no INCENTIVE: with an i.i.d. prior the conditional encoder explains
each step's residual by that step's own z, so past z's are useless to the decoder; and ~all of its noise
turns out to be the white emission head (colouring only the head reproduces the target colour).

**Imposed colour: AR(1) on eta** (`scaling.eta_ar`, V69), a = the training residual's lag-1 per QoI -- on
the linear mean this is M0^c (plan L7). It matches lags 1-2 (Z[7,15] 0.73 / 0.53 vs 0.73 / 0.40) but not
the negative lobe (lag 5: +0.21 vs −0.19).

**Learned colour: the VRNN prior** `p(z_t | h_{t-1})` (`LSTMSpec(; prior = :learned)`, V70), trained with
KL(q(z_t | x_t, dQ_t) || p(z_t | h_{t-1})). With an emission head the white head still absorbs the residual
(noise ACF 0); without one, beta = 1 and 0.1 collapse the posterior (spread 5-19% of the residual's). At
**beta = 0.001, no head (`lp_none_b0.001`)** it learns the colour:

| held out 50-100 TU | Z[7,15] lag 1 / 2 / 5 / 10 | E[7,15] lag 1 / 2 / 5 / 10 | white bands lag 1 | spread vs residual |
|---|---|---|---|---|
| data residual | 0.80 / 0.49 / −0.03 / 0.02 | 0.88 / 0.73 / 0.25 / −0.11 | 0.04-0.32 | 1 |
| **learned prior** | **0.75 / 0.50 / −0.01 / −0.13** | **0.81 / 0.61 / 0.15 / −0.13** | 0.00-0.31 | 0.75-0.91 |
| same model, standard prior (control) | −0.24 / −0.19 / 0.01 / 0.00 | −0.23 / −0.16 / 0.01 / 0.00 | −0.23..−0.38 | 1.5-3.0 |

🔑 **The learned prior reproduces the colour -- including the negative lobe AR(1) cannot -- and keeps the
white bands white; the identical model with the i.i.d. prior makes anti-correlated noise 1.5-3x too wide.**
Offline cost: mean 0.303 vs 0.285, CRPS 0.132 vs 0.128 (one-step metrics cannot see colour). Online: running.

**Online, 20 TU x 5 (uncalibrated unless named):**

| | sd ratio | KS | `dQ` lag-1 | clamp |
|---|---|---|---|---|
| **reference** | 0.86-1.14 | 0.27-0.77 | 0.73-0.75 | 0 |
| linear + white (M0) | 0.96-1.28 | 0.84-1.92 | **0.770-0.781** | 0 |
| linear + AR(1) (M0^c) | 0.99-1.24 | 1.06-2.07 | 0.804-0.812 | 0 |
| deep + white | 0.91-1.17 | 2.0-2.4 | 0.774-0.802 | 0 |
| deep + AR(1) | 0.97-1.28 | 2.1-2.4 | 0.804-0.820 | 0 |
| **calibrated deep + white** (`xy1_R1_s0.8`) | 0.96-1.18 | **0.36-0.66** | 0.79-0.80 | 0 |
| calibrated deep + AR(1) | 1.03-1.38 | 0.33-0.78 | 0.811-0.830 | 2/5 |
| deep + LEARNED colour (`lp_none_b0.001`) | 1.68-2.73 | 1.48-1.79 | 0.77-0.84 | 4/5 |

🔴 **Colour does not help online, imposed or learned.** AR(1) raises the correction's persistence (+0.03)
without improving KS; the learned-colour model is 1.7-2.7x too wide. 🔑 A reading consistent with §7h(e): the
solver passes a correction on ~1:1, so a persistent noise is SUMMED into the level -- with lag-1 0.8 its
summed variance is ~(1+a)/(1-a) ~ 9x a white one's. The residual's colour in the record is the colour of the
correction the TRACKED run needed, conditional on its state; reproducing it unconditionally over-disperses.
**Calibrating the learned-colour model does not rescue it**: every variant (full Newton step at noise x 1 /
0.7 / 0.5, a damped step) drains -- Z16 minimum 19-100, clamp 785-3823, sd ratio 2.2-3.2. It reproduces the
colour offline and runs away online: its coloured innovations are summed by the solver. A negative result
for the paper, with a mechanism.

**The factorial** (h = 1, identical inputs):

| mean \ noise | white | coloured, imposed (AR(1)) | coloured, learned |
|---|---|---|---|
| linear | `b_lin_eta_h1` (M0) | `colour/lin_h1_ar` (M0^c) | -- |
| deep (CVAE) | `b_xy_h1` / calibrated `calib/xy1_R1_s0.8` | `colour/xy_h1_ar` / `colour/xy1_R1_s0.8_ar` | `lp_none_b0.001` |

## 8. Where it stands, and what is open

**2026-09-29 — superseding the list below** (details §13):
- 🏁 **Finalist `Splice1_E0x7_ar2`** (§13g): level with LinReg1 on CRPS, ahead on calibration and
  stability. **Open (Rik):** when to spend the confirmation block (76–97 TU) on it, with LinReg1
  alongside, at full D6 density.
- **Next cell: M0ᵛ on the finalist's mean**, i.e. the LSTM noise scale (§13h's −8.9 %) on the h = 5
  LinReg1/splice mean instead of the h = 2 skip. It needs the skip seeded from a `LinReg.jld2`.
- **Closed:** the nonlinear mean at h = 2 (§11, §13d); single λ + AR (§13e); lag-1-exact AR(2)
  (§13c); taking Z[0,6] or the small-scale rows from ridge (§13f); AR(1).
- **Open, cheap:** the paper-3 base-λ scan's last point (LinReg16, §13i); the M = 5 low-priority
  cells (LinReg2 ± AR, LinReg8 ± AR), which only extend the λ ladder.
- `r3_lin_sd_h2` below is no longer the lead candidate. Its noise-scale idea survives as M0ᵛ.

**2026-09-24 (superseded):**

- 🏆 **Lead candidate (2026-09-24): `r3_lin_sd_h2`** — linear skip at h = 2 + LSTM-driven noise scale
  (§7c/§7d). Passes the 20 TU screen in 2 of 3 replicas; no earlier variant passed at all. The old
  architecture (no skip) never learned the linear part (§7c) — every §7/§7b fit sat at the h = 0 floor.
- **Before any M4 number is quoted**: refit it properly (5 seeds, S6), then 100 TU × 5 replicas
  against LinReg1 and the DDN.
- **Next screens** (built or trivially buildable with `tools/m4_diag_fit.jl` and the λ recipe in §7d):
  the (h, λ) grid around the bias zero-crossing (h = 2 at λ = 3e-6 / 1e-5, h = 5 at λ = 3e-6 / 1e-5 /
  3e-5, h = 10 at 1e-5) — then the LSTM noise scale on the best of those bases.
- **Open, Rik's call**: the calibrated η over-disperses in closed loop wherever the mean is weak;
  a noise amplitude fitted *online* would fix it but is online model selection, which the protocol
  rules out (decisions log 2026-08-14/17).
- ✅ **Why every fit overfit after 18–70 updates** (§7b point 5): answered in §7c — they never learned
  the linear map, so there was nothing left to fit but noise. `:logr` is answered (§7b point 3).
- **Open**: whether rollout training helps the `dQ`/`logr`
  targets online (offline exposure is already 1.00x, so it would have to act through the solver's
  response, which the replayed-`q*` surrogate cannot see); the stride question at matched budgets;
  the §6.3 capacity × `beta` × latent grid, which should now be run on the winning target.
- **The emission-head bug** (§3) means `StochLSTM7`, the `:lstm` control, was fitted with a
  state-dependent head; refit it before quoting it as a constant-noise control.

## 9. How to reproduce

```bash
# from lib/RikFlow. Training uses the `training` project (the only one with Lux).
julia --project=training -e 'using Pkg; Pkg.instantiate()'
julia --project=training exp_square_HIT/10_setup_lstm.jl          # the configuration table

# the stride scan (cluster: sbatch batch_scripts/run_m4_sweeps.sh stride); a subset of rows:
RIKFLOW_M4_POINTS=3 RIKFLOW_M4_EPOCHS=10000 \
  julia --project=training exp_square_HIT/tools/m4_stride_scan.jl 2 1
# export a scan point as a deployable fit
julia --project=training exp_square_HIT/tools/m4_export_point.jl \
  stride_scan_StochLSTM2_seed1_points3_cap10000.jld2 100 32
# offline scores
julia --project=training analysis/m4_common_val.jl
julia --project=training analysis/m4_traj_heldout.jl

# rollout fine-tune of an exported fit (cluster: run_m4_sweeps.sh rollout)
RIKFLOW_M4_INIT=StochLSTM2_s100b32_points3_cap10000 RIKFLOW_M4_L=200 RIKFLOW_M4_BURN=100 \
  julia --project=training exp_square_HIT/tools/m4_rollout_train.jl

# an exploratory fit (target, arch, beta, emission, L, rollout, warm start -- see the header)
RIKFLOW_X_TAG=dq_vrnn_b1e-4 RIKFLOW_X_TARGET=dQ RIKFLOW_X_ARCH=vrnn \
  julia --project=training exp_square_HIT/tools/m4_explore_fit.jl

# online, cluster (GPU partition, M4 on the CPU; the fit's cell index after `lstm`)
RIKFLOW_M4_MODEL_DIR=$PWD/exp_square_HIT/output/TO_LSTM/<fit dir> sbatch exp_square_HIT/batch_scripts/run_online.sh lstm 2 1
# online, locally on the CPU (~1.2 s/step; the IC extract is written once by tools/m4_extract_ic.jl)
RIKFLOW_ONLINE_DEVICE=cpu RIKFLOW_ONLINE_IC=$PWD/exp_square_HIT/output/online_ic_data_track_dns512_les64_Re2000.0_tsim100.0_f64_lmwray3.jld2 \
RIKFLOW_ONLINE_TSIM=10 RIKFLOW_M4_MODEL_DIR=$PWD/exp_square_HIT/output/TO_LSTM/explore/<tag> \
  julia -t 3 --project=. exp_square_HIT/12_online_StochLSTM.jl 2 1

# online scoring
julia --project=analysis analysis/m4_online_ensemble.jl     # 100 TU ensembles (fig16)
julia --project=analysis analysis/m4_screen.jl              # short runs against the 10 TU null

# §7c/§7d (2026-09-24): a fit with checkpoints scored on 50-100 TU, and the lead candidate
RIKFLOW_D_TAG=r3_lin_sd_h2 RIKFLOW_D_ARCH=lstm RIKFLOW_D_EMISSION=state_dependent RIKFLOW_D_H=2 \
RIKFLOW_D_SKIP=1 RIKFLOW_D_FREEZE=Ws,V1 RIKFLOW_D_SEEDHEAD=1 \
  julia --project=training exp_square_HIT/tools/m4_diag_fit.jl
# closed-form linear + eta models (M0's structure in the M4 code path), one per lambda
RH=1 LAMS=0,3e-6,1e-5,3e-5,1e-4 julia --project=training exp_square_HIT/tools/m4_linear_eta.jl
# online on a local GPU (desktop RTX 3090; cap CUDA.jl's pool on a shared card)
JULIA_CUDA_SOFT_MEMORY_LIMIT=4GiB RIKFLOW_ONLINE_IC=$PWD/exp_square_HIT/output/online_ic_data_track_dns512_les64_Re2000.0_tsim100.0_f64_lmwray3.jld2 \
RIKFLOW_ONLINE_TSIM=20 RIKFLOW_M4_MODEL_DIR=$PWD/exp_square_HIT/output/TO_LSTM/diag/r3_lin_sd_h2 \
  julia --project=. exp_square_HIT/12_online_StochLSTM.jl 2 1
TSCREEN=20 M4_SCREEN_SUBDIR=diag julia --project=analysis analysis/m4_screen.jl
julia --project=analysis analysis/m4_online_moments.jl diag/r3_lin_sd_h2 diag/rdg_h1_l1e-05
```

⚠️ **Julia 1.13 buffers stderr to a plain file until exit**, so `julia ... > log` shows nothing while
it runs (the desktop runs used `script -qfec "julia ..." log` for a TTY). A SLURM log is a plain file.

⚠️ On a 16 GB workstation keep it to three Julia processes and no analysis alongside; Claude Code's
low-memory reaper stopped background jobs twice at four.

## 10. Plan step 0 checks (2026-09-28): mini-D6 power and M0ᶜ gates

`analysis/d6_power.jl` (step 0(c)) and `analysis/m0c_checks.jl` (M0ᶜ checks (i), (ii) and the acceptance
diagnostic, plan §3 / §21 item 3 / gotcha #72(iii)). CPU only. **What ran on what:** M0ᶜ (i)–(iii) ran on
**real data** (R1's tracked cache, the existing 20 TU online runs, the measured response kernel). The mini-D6 power
analysis ran on a **synthetic surrogate only**, because the D6 member files were not on the desktop yet (see
10a for the command). 🔒 No step past 74 TU was read.

### 10a. Mini-D6 power — ✅ REAL D6 (LinReg1 vs LinReg7), run 2026-09-28

Real run: `analysis/d6_power.jl` on the full D6 member files, 87 paired ICs, t = 10.25–96.25 TU, M = 10.
Log: `analysis/output/d6_power_D6_LinReg1_D6_LinReg7.jld2`. The per-IC CRPS difference has ACF 0.12 / −0.05 /
0.10 at lags 1–3, inside the ±0.21 band, so b = 1–2 is adequate: b = 1/2/4 changes the full-set half-width by
≤ 8%.

**The known difference (full set, A − B).**
- Primary CRPS (grid): 0.1982 vs 0.2346, Δ = **−0.036**. LinReg1 is 16% better.
- Skill: 0.4957 vs 0.5099, Δ −0.014.
- In-band: 27 vs 5.

**Minimum detectable difference (MDD).** 90% CI half-width of the paired primary CRPS, in reference-sd units
(real data):

| pool | K | M | pairing | N_LEAD | CRPS MDD | resolves LinReg1−LinReg7? | skill MDD |
|---|---|---|---|---|---|---|---|
| all | 87 | 10 | CRN | 400 | 0.014 | yes | 0.019 (Δ −0.018: **no**) |
| all | 87 | 5 | noCRN | 400 | 0.021 | yes | 0.030 |
| t ≥ 52 | 45 | 10 | CRN | 400 | 0.017 | yes (Δ −0.028) | 0.022 |
| t ≥ 52 | 45 | 5 | CRN | 400 | 0.016 | yes | 0.024 |
| **t ≥ 52** | **45** | **5** | **noCRN** | **400** | **0.026** | **yes (Δ −0.028), barely** | 0.030 |
| t ≥ 52 | 30 | 5 | noCRN | 400 | 0.036 | 8–17% of subsets | 0.039 |
| all | 30 | 5 | noCRN | 400 | 0.031–0.036 | 50–83% | 0.039–0.047 |

**What this means for the funnel (plan §7).**
1. **Primary score: CRPS is the right choice.** Skill/climatology cannot resolve even the known LinReg1–LinReg7
   gap at any size tested (MDD 0.019–0.047 against |Δ| ≤ 0.027). The in-band count resolves that gap easily
   (MDD 6–9 against +22), but only because the gap is large.
2. **30 ICs is not enough. Use every package in the block.** For a cross-family screen (noCRN), 45 late ICs ×
   M = 5 give MDD ≈ 0.026 CRPS ≈ **13% of LinReg1's CRPS**. So the mini-D6 detects an improvement of about
   LinReg1-vs-LinReg7 size, 13–16%, and **not a few-percent gain**.
3. **M = 5 costs little against M = 10** (0.016 vs 0.017 with CRN). N_LEAD 400 costs nothing on the primary
   score, whose leads are ≤ 200 steps.
4. ⚠️ **The "t ≥ 52" pool here is D6's 1 TU-spaced ICs over 52–96 TU**, i.e. selection *and* confirmation
   blocks. The selection block alone (52–74 TU) has ~22 of D6's ICs, or ~46 packages at the full 0.48 TU
   spacing. Adjacent packages are ~0.5 TU apart, and whether they add independent information is unmeasured
   here: the lag-1 ACF at 1 TU is 0.12. So the table's 45-IC row is an **optimistic** bound for the selection
   block. Plan on MDD ≈ 0.026–0.036, i.e. a mini-D6 that sees **≥ 13–18% CRPS improvements only**.
5. **Consequence for the kill criterion (D-13).** A null at mini-D6 size means "no gain ≥ ~15%", not "no gain".
   A smaller real gain needs the confirmation D6 at M = 10 with CRN-free pairing, MDD ~0.02 at 45 ICs, or more ICs.

#### Synthetic validation (the machinery; written before the real files arrived)


Method. Paired A − B on the same ICs, policy A (an IC is dropped if either closure lost a member). Three scores:
- (a) **primary**: fair ensemble CRPS in reference-sd units, averaged over 6 bands × leads ≤ 0.5 TU. Two lead
  sets: the grid {25, 50, 100, 200} and every 5th step ("dense").
- (b) mean skill/climatology over the cells ≤ N_LEAD.
- (c) the in-band count.

Subsamples: K ∈ {30, 45, 90 (= all 87)}, drawn as contiguous or strided IC sets, from all ICs or only those with
t ≥ 52 TU. M ∈ {10, 5, 5-noCRN}, N_LEAD ∈ {1000, 400}. Each subsample gets an IC moving-block bootstrap (2000
replicates). The block length is b = ⌈1 TU / narrowest spacing⌉, which gives 1–2. MDD = the 90% CI half-width.

🔴 **"noCRN" is the row to size a cross-family screen on.** LinReg1 and LinReg7 share member seeds, so their
members 1..M are common random numbers. An LSTM-vs-MVG screen is paired by IC only (plan §7). noCRN scores A's
members 1–5 against B's members 6–10.

**Validation on the surrogate.** Six ringing AR(2) bands (1 TU period), D6's IC spacing, and B's error set 3%
larger with 0.8× the spread, so the difference is known. Checks:
- A scored against itself gives differences of exactly 0.
- Bootstrap 90% CI coverage of the known difference over 60 independent replicates is **83–90%**: CRPS 85/83–88%,
  skill 83–90%. It is slightly liberal, so read the MDDs as ~10% optimistic.
- The b ∈ {1, 2, 4} sensitivity moves the MDD by ≤ 20%.
- N_LEAD 400 vs 1000 does not change (a) at all, since its leads are ≤ 200 steps. It moves (b) and (c) only through
  the cell set.

The synthetic MDDs (CRPS, sd units, CRN / noCRN) are **not transferable numbers**. They depend on the surrogate's
error model: CRN pairing shrinks the MDD ~5× here (K = 45 strided: 0.005 vs 0.028). Only the machinery is
validated.

**To run on the real files once they are copied** (`analysis/output/D6_LinReg1/`, `D6_LinReg7/`,
`analysis/data/hf_reference_new_tsim100.0_f64_lmwray3_qois.jld2`):

```bash
cd lib/RikFlow && julia --startup-file=no --project=analysis analysis/d6_power.jl   # ~minutes; caches the arrays
# other pair / dirs: D6_POWER_A=<dir> D6_POWER_B=<dir>;  D6_POWER_NBOOT, D6_POWER_NSUB, D6_POWER_TAU
```

It prints the full-set A − B, the per-IC ACF check on the block length, and one row per (pool, mode, K, M, N_LEAD).
Each row gives est / sd-across-subsamples / MDD / %-resolved for each score. Reference: §4c has skill 0.4957 vs
0.5099 (Δ −0.014) and in-band 27 vs 5.

### 10b. M0ᶜ check (i): does the closed loop with white η already make the middle-band persistence? — **yes**

`m0c_checks.jl i`. Every 20 TU online run of a linear + η closure on disk, steps 101–8000:
- **ONLINE dQ ACF**: the correction the closure actually applied.
- **online residual**: dQ − μ(x_online), with μ the deployed closure run `stochastic = false` on the online inputs.
  The method is validated by `colour/lin_h1_ar`, where it recovers the imposed AR(1) (0.73 / 0.82).
- The tracked record over the same 0.25–20 TU window, for comparison.

Middle bands, lag 1 / 5 / 20:

| | Z[7,15] dQ | E[7,15] dQ | Z/E[7,15] residual lag 1 |
|---|---|---|---|
| **tracked record** | 0.98 / 0.74 / 0.34 | 0.99 / 0.82 / 0.32 | 0.76 / 0.86 (data, h = 1 mean) |
| white M0, h = 1 (`r2_lin_const`, 3 runs) | 0.98 / 0.87 / 0.49 | 0.99 / 0.92 / 0.44 | −0.00 / −0.00 |
| same, noise × 0.5 / noise ≈ 0 (`_n05`, `_n0`) | 0.99 / 0.92 / 0.59 · 1.00 / 0.93 / 0.60 | 1.00 / 0.93 / 0.44 · 1.00 / 0.94 / 0.42 | ≈ 0 |
| white M0, h = 1, window (`b_lin_eta_h1`, 5) | 0.98 / 0.85 / 0.47 | 0.99 / 0.90 / 0.34 | ≈ 0 |
| white M0, h = 2 / 3 / 5 / 10 | 0.98–0.99 / 0.77–0.90 / 0.44–0.71 | 0.99 / 0.83–0.90 / 0.37–0.61 | ≈ 0 (data 0.28/0.18 at h = 2, ≈ 0 at h ≥ 3) |
| M0ᶜ, AR(1) η (`colour/lin_h1_ar`, 5) | 0.99 / 0.88 / 0.44 | 1.00 / 0.91 / 0.26 | 0.73 / 0.82 (imposed) |

🔑 **The white closed loop already makes all of the correction's persistence, and more.** At every h and every lag
≥ 1 the online middle-band dQ ACF is ≥ the tracked one. It is +0.1 to +0.2 too persistent at lags 5–20, and it
stays that way with the noise switched off. So the persistence comes from the mean map plus the solver, not from η.
The exception is ridge: `rdg_h1_l1e-05` (λ = 1e-5) has lag 1 of 0.91 / 0.90, below the data's, but it is still
above the data at lags ≥ 5.

The data residual's 0.76 / 0.86 is colour *relative to μ on the tracked states*. The loop reproduces it in dQ
without any help. AR(1) η adds nothing to dQ's lag 1 (0.99 → 0.99–1.00) and removes the lag-20 memory in E[7,15]
(0.44 → 0.26).

⚠️ `m4_screen.jl`'s "dQ lag-1 0.73–0.75 / 0.77–0.79" is **E[0,6]**; the same number here is 0.74 tracked and
0.77–0.79 online.

### 10c. M0ᶜ check (ii): the h control — **the middle-band colour vanishes at h ≥ 5**

`m0c_checks.jl ii`. Float64 least squares on the M0 design (`build_history`, `:q_star_q`, level target, bias last).
Residual ACF lags 1 / 2 / 5 / 10, in-sample → held-out 52–74 TU:

| fit | cond(X) raw / std | max\|C_std\| | Z[7,15] | E[7,15] | other bands, \|lag 1\| max (held) | sd held/fit |
|---|---|---|---|---|---|---|
| 1–10, h = 1 | 2.9e8 / 4.9e3 | 1.1 | 0.76 0.41 −0.20 0.00 → **0.78** 0.44 −0.14 | 0.86 0.69 0.12 −0.26 → **0.87** 0.70 0.16 −0.24 | 0.23 (E[16,32]) | 0.89–0.99 |
| 1–10, h = 2 | 2.3e9 / 4.1e4 | 2.1 | 0.30 0.04 → 0.35 0.02 | 0.18 0.11 → 0.24 0.07 | 0.06; lag 2 −0.24 (Z[16,32]) | 0.88–0.99 |
| 1–10, h = 5 | 7.9e10 / 1.9e6 | 18.7 | −0.01 −0.00 → **0.07** −0.07 | −0.02 0.00 → **0.05** −0.09 | 0.04 | 0.89–1.00 |
| 1–10, h = 6 | 1.3e11 / 2.8e6 | 39.3 | 0.01 → 0.09 −0.06 | 0.00 → 0.07 −0.07 | 0.05 | 0.90–1.00 |
| 1–50, h = 1 | 2.7e8 / 4.6e3 | 1.1 | 0.76 0.40 → 0.79 0.45 | 0.86 0.69 → 0.88 0.70 | 0.24 | 0.84–0.92 |
| 1–50, h = 2 | 2.1e9 / 3.7e4 | 2.1 | 0.28 → 0.37 | 0.18 → 0.27 | 0.08 | 0.83–0.93 |
| 1–50, h = 5 | 6.9e10 / 1.6e6 | 21.5 | −0.01 → **0.11** −0.03 | −0.02 → **0.09** −0.07 | 0.04 | 0.83–0.93 |
| 1–50, h = 6 | 1.1e11 / 2.6e6 | 17.6 | 0.00 → 0.12 −0.02 | 0.00 → 0.11 −0.05 | 0.04 | 0.83–0.93 |

🔑 **§7j's 0.73 / 0.82 is an h = 1 artefact.** It is the part of the dynamics that two more lags of q/q* absorb.
At h = 2 it is already 0.2–0.4, and at LinReg1's h = 5 the in-sample residual is white to ±0.02. Held out, a
residual lag-1 of 0.05–0.12 is left, with a small negative lag 2. h + 1 (h = 6) changes nothing further.

⚠️ The standardised design's cond is ~2e6 at h = 5–6 (the §3 identifiability warning stands). ⚠️ The held-out
residual sd is **0.83–0.93×** the in-sample sd on the 1–50 TU fits. The 52–74 TU block is quieter than the fit
window, which is not the "14–18% wider" of RH-1 on 50–100 TU.

### 10d. Acceptance diagnostic (iii): kernel-weighted noise power

`m0c_checks.jl iii`. P = Var(Σ_{k=1..200} G_k e_{n−k}), with G the measured impulse kernel (§7h(e),
`response/response_kernel.jld2`; its diagonal step response at k = 200 is −0.8 / 115.5 / −19.4 / 55.5 / −0.7 /
29.2). Every noise is set to the residual's variance. The table gives the ratio to white, diagonal kernel, per band;
"data" is the residual series itself filtered, in-sample / held-out 52–74 (the latter rescaled to the fit
variance).

| residual of | band | ρ₁ | AR(1) | AR(2)-YW | AR(2)-LS (lags 1–20) | data fit / held |
|---|---|---|---|---|---|---|
| **h = 5, 1–10 TU (M0)** | Z[7,15] | −0.01 | 0.98 | 0.98 | 0.98 | 1.08 / 1.14 |
| | E[7,15] | −0.02 | 0.97 | 0.97 | 0.96 | 1.07 / 1.21 |
| | other four | ≈ 0 | 1.00 | 1.00 | 1.00 | 0.89–0.98 / 0.87–1.30 |
| h = 5, 1–50 TU | all | ≈ 0 | 0.97–1.00 | 0.97–1.00 | 0.96–1.00 | 0.95–1.02 / 1.01–1.20 |
| h = 1, 1–10 TU (§7j's) | Z[7,15] | 0.76 | 5.12 | 3.07 | **2.73** | 2.74 / 2.86 |
| | E[7,15] | 0.86 | 11.13 | 8.17 | **4.58** | 3.54 / 4.42 |
| | Z/E[0,6], Z/E[16,32] | 0.01–0.21 | 1.02–1.50 | 0.82–1.45 | 0.73–1.54 | 1.00–1.79 / 1.53–2.22 |

With the full 6 × 6 kernel (simulated, lag-0 cross-correlation kept), every ratio lies in 0.92–1.11 for the AR fits
and 0.84–1.30 for the data. Cross-band terms dominate the output variance there, and the diagonal colour barely
registers.

🔑 **Where there is colour (h = 1), no AR fit is at or below white.** AR(1) is 5–11× white, which is §7j's
over-dispersion with its mechanism. The ACF-fitted AR(2) matches the data residual in Z[7,15] (2.73 vs 2.74 / 2.86)
and is 1.3× above it in-sample in E[7,15] (4.58 vs 3.54; held out 4.42). So the plan's corrected expectation holds
(#72(iii)): faithful colour *raises* the kernel-weighted power, it never lowers it. At h = 5 there is nothing to
fit. The AR fits collapse to white (0.96–1.00), and the data residual sits at 0.84–1.30× white, with no band-
specific excess.

⚠️ The kernel is truncated at 200 steps (0.5 TU) and bands 2 / 4 / 6 have not settled by then (§7h(e)), so P
under-weights the lowest frequencies. That strengthens the AR(1) conclusion.

### 10e. Verdict — **do not build M0ᶜ** (plan §21 item 3)

Both of §21 item 3's stop conditions hold, independently:
- (i) The online middle-band ACF of the white M0 already matches the data's persistence, and exceeds it at
  lags ≥ 5, at every h. With noise off it is the same.
- (ii) The colour vanishes at h = 5: in-sample |ρ₁| ≤ 0.02, held-out 0.05–0.12.

The acceptance diagnostic agrees. At the M0 design (h = 5) an AR(p) fit is white. At h = 1, where the colour exists,
every AR fit raises the kernel-weighted power 2.7–11× over white.

The one open end is the small held-out residual lag-1 of 0.05–0.12 at h = 5–6 (1–50 TU fit). It is too small to
carry a cell, and it is below the online loop's own excess persistence.

### 10f. Per-QoI breakdown (Rik asked: does the verdict hold for all six QoIs?) — 2026-09-28

Same `m0c_checks.jl i ii iii` run, all six QoIs. Full log: job scratch `m0c_full.log`.

**(ii) Tracked-record residual ACF of the LS mean, lags 1 / 2.** 1–10 TU fit, in-sample → held-out 52–74 TU.

| QoI | h = 1 | h = 2 | h = 3 (from (i)'s tracked resid) | **h = 5 (M0)** |
|---|---|---|---|---|
| Z[0,6] | 0.09 0.11 → 0.13 0.11 | −0.01 0.01 → 0.03 −0.00 | 0.03 −0.00 | −0.00 −0.00 → 0.04 −0.01 |
| E[0,6] | 0.03 0.02 → 0.06 0.02 | −0.00 −0.01 → 0.02 −0.02 | 0.02 0.01 | −0.00 0.00 → 0.03 −0.01 |
| Z[7,15] | **0.76 0.41** → 0.78 0.44 | **0.30** 0.04 → **0.35** 0.02 | 0.06 −0.01 | −0.01 −0.00 → 0.07 −0.07 |
| E[7,15] | **0.86 0.69** → 0.87 0.70 | **0.18** 0.11 → **0.24** 0.07 | 0.01 0.04 | −0.02 0.00 → 0.05 −0.09 |
| Z[16,32] | 0.01 −0.14 → 0.04 −0.14 | −0.01 **−0.22** → 0.01 **−0.24** | 0.00 0.03 (lag 5: 0.16) | −0.00 0.00 → 0.03 −0.04 |
| E[16,32] | 0.21 0.03 → 0.23 0.02 | 0.06 **−0.15** → 0.06 **−0.19** | −0.00 −0.01 (lag 5: 0.14) | 0.00 0.00 → 0.02 −0.05 |

On the 1–50 TU fit at h = 5, the held-out lag 1 is 0.01 / 0.01 / **0.11 / 0.09** / 0.04 / 0.04, and lag 2 is
−0.01…−0.07.

**(i) Online dQ ACF of the white-η linear closure at h = 5 (`diag/rdg_h5_l0`, 3 × 20 TU) against the tracked
record, lags 1 / 5 / 20.**

| QoI | online | tracked | online − tracked at lag 20 |
|---|---|---|---|
| Z[0,6] | 0.98 / 0.89 / 0.71 | 0.95 / 0.80 / 0.50 | +0.21 |
| E[0,6] | 0.78 / 0.34 / 0.06 | 0.74 / 0.21 / −0.02 | +0.08 |
| Z[7,15] | 0.99 / 0.80 / 0.50 | 0.98 / 0.74 / 0.34 | +0.16 |
| E[7,15] | 0.99 / 0.85 / 0.55 | 0.99 / 0.82 / 0.32 | +0.23 |
| Z[16,32] | 1.00 / 0.99 / 0.96 | 1.00 / 0.99 / 0.96 | 0.00 |
| E[16,32] | 1.00 / 0.98 / 0.95 | 1.00 / 0.97 / 0.94 | +0.01 |

The same pattern holds at h = 1, 2, 3 and 10 and in window mode: online ≥ tracked at every lag, in every QoI.

**(iii) Kernel-weighted power at h = 5, P/P_white.** AR(1) / AR(2) fits are 0.96–1.01 in all six QoIs. The data
residual is 0.89–1.08 in-sample and 0.87–1.30 held out.

**Per-QoI reading.**
1. **At h = 5 the M0ᶜ verdict holds for all six QoIs.** The in-sample residual is white to ±0.02 at lags 1, 2, 5
   and 10 everywhere. Held out, the largest residual is in the middle bands: lag 1 0.05–0.07 on the 1–10 TU fit,
   0.09–0.11 on 1–50. That is small, but twice the other bands'.
2. **Check (i) has no power in the small-scale bands.** Their dQ ACF is 0.94–1.00 out to lag 20 both tracked and
   online (the correction follows the slowly varying level), so "online ≥ tracked" is automatic there. The verdict
   for Z/E[16,32] rests on (ii) and (iii) alone.
3. **In the large and middle bands the loop is TOO persistent.** Online exceeds tracked by +0.08 to +0.23 at
   lag 20. That is a mean-map + solver property, not a missing-noise property, and it is a target for the mean
   (M3ᶠ), not for colour.
4. 🔴 **At h = 2, the design of M3ᶠ and M0ᵛ, colour remains in 4 of 6 QoIs.** The middle bands have lag 1
   0.18–0.37. The small-scale bands have a **negative lag 2 of −0.15 to −0.24**, which is new: it is absent at
   h = 1 and h = 5. The matched M0@h2 baseline carries the same residual, so the paired comparisons stay fair.
   But a closure at h = 2 leaves this structure in the noise, while h = 3 removes it (all |ρ₁,₂| ≤ 0.06, with a
   residual lag-5 of 0.14–0.16 in the small-scale bands).
5. ⚠️ **The online residuals at h ≥ 5 show small-scale ρ₁ −0.07…−0.16 and ρ₂ +0.11…+0.19.** The deployed noise
   is white, so this is a reconstruction artefact of μ(x_online): likely Float32 inputs through a cond ~2e6 design.
   It is not colour.

### 10g. Under ridge: the deployed λ ladder's residual is coloured, strongly from λ = 1e-2 on (2026-09-28, Rik asked)

`analysis/m0c_ridge.jl` applies every archived `TO_LRS/LinReg<n>` fit **exactly as deployed** (per-QoI scaling,
`c · [x; 1]`, output scaling, level target), teacher-forced on R1's tracked record at h = 5. The fit window is
1–10 TU (the ladder's train range) and the held-out window is 52–74 TU.

*Wiring check.* Deployed LinReg1 against the Float64 LS refit of (ii): the per-QoI residual ACFs agree to
≤ 0.01. The max point difference is 0.17 sd, the expected round-off spread of two fits at cond ~2e6 (#63).

Residual lag 1 per QoI, fit → held out (lags 2/5/10 in the log), and residual sd relative to LinReg1:

| fit | λ (LinReg, `:normal`) | Z[0,6] | E[0,6] | Z[7,15] | E[7,15] | Z[16,32] | E[16,32] | sd / sd(LinReg1) |
|---|---|---|---|---|---|---|---|---|
| LinReg1 | 0 | −0.00 → 0.04 | −0.00 → 0.03 | −0.01 → 0.07 | −0.02 → 0.05 | −0.00 → 0.02 | −0.00 → 0.02 | 1 |
| LinReg5 | 1e-5 | −0.00 → 0.04 | −0.00 → 0.03 | 0.05 → 0.13 | 0.03 → 0.09 | −0.00 → 0.02 | 0.01 → 0.03 | 1.00–1.02 |
| LinReg6 | 1e-4 | 0.00 → 0.05 | −0.00 → 0.03 | **0.20 → 0.27** | **0.21 → 0.27** | 0.00 → 0.03 | 0.03 → 0.05 | 1.00–1.08 |
| LinReg2 | 1e-2 | 0.11 → 0.14 | 0.02 → 0.05 | **0.76 → 0.78** | **0.83 → 0.85** | 0.19 → 0.21 | 0.30 → 0.32 | 1.0–2.6 |
| **LinReg7** | **1** (on the D6 front) | **0.77** | **0.44** | **0.95** | **0.97** | **0.81** | **0.85** | **1.2–11.4** |
| LinReg8 | 10 | 0.94 | 0.70 | 0.98 | 0.98 | 0.94 | 0.95 | 1.8–26 |
| LinReg9 | 100 | 0.97 | 0.89 | 0.99 | 0.99 | 0.97 | 0.97 | 3.4–47 |
| LinReg10 | 1e4 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 15–200 |

(From λ = 1 on, fit and held-out lag 1 agree to ±0.02.)

**Reading.**
1. **The λ = 0 verdict (10b–10f) does not transfer to ridge.** Ridge shrinks the mean's dynamics, and whatever it
   takes out reappears as a *coloured* residual.
   - First in the middle bands: λ = 1e-4 gives lag 1 0.20–0.27.
   - At λ = 1e-2 the middle bands are back at the h = 1 level (0.76–0.85).
   - At **λ = 1 (LinReg7) all six QoIs are coloured**: lag 1 0.44–0.97, lags 5–10 up to 0.53. The residual sd is
     1.2× (E[0,6]) to 11× (E[7,15]) LinReg1's.
2. **LinReg7's MVG noise is white with that inflated variance, and D6 still finds it under-dispersed** (spread–skill
   median 0.559, 5/36 in band, `results.md` §4c). The closed loop sets its spread, not the one-step Σ. The coloured
   residual has far more low-frequency power than the white draw at the same variance (§10d: AR(1) at 0.8 is
   5–11× white). So **a coloured residual on the ridge-stabilised mean is a plausible fix for exactly the
   calibration price ridge pays on the D6 front.** This is untested; it is a hypothesis, not a result.
3. **Consequence for M0ᶜ (plan §21 item 3):** the gate is closed for the λ = 0 baseline, but **open for the
   ridge-stabilised cells**: LinReg7-type M0, and M3ᶠ's ridge skip.
   - Next checks, all CPU: (i) the kernel-weighted power of an AR fit to LinReg7's residual against its white Σ;
     (ii) the D1 joint (mean, AR) fit at λ = 1, which also lets part of the dynamics back into the mean;
     (iii) the online dQ ACF of LinReg7's D6 members against the tracked record.
   - The GPU test would be a mini-D6 of LinReg7 + AR(p) against LinReg7, which is a same-family pairing.
4. **M3ᶠ inherits this.** Its frozen skip is ridge-fitted. Which skip λ matters depends on the M4-path convention,
   which is not LinReg's (#72(i)). So the skip's residual ACF must be measured per λ before its noise head is
   declared white.

### 10h. Ridge + colour, three CPU checks on LinReg7 (λ = 1, h = 5) — 2026-09-28

`analysis/m0c_ridge_colour.jl`. Log in job scratch: `m0c_ridge_colour.log`. Fit window 1–10 TU, held out
52–74 TU. The D6 ICs used end by 74 TU.

**(3) Online: LinReg7's white noise destroys the correction's persistence; LinReg1 keeps it.** Per-member dQ ACF
over the 1200-step forecasts, averaged, against the tracked record on the same steps. 63 ICs, ~630 members per
closure.

| QoI | tracked, lag 1 / 2 / 5 / 20 | **LinReg1** online | **LinReg7** online | sd(dQ) on/trk, LR1 / LR7 |
|---|---|---|---|---|
| Z[0,6] | 0.95 0.90 0.78 0.44 | 0.95 0.90 0.77 0.48 | **0.40** 0.52 0.42 0.22 | 1.01 / 0.73 |
| E[0,6] | 0.74 0.54 0.21 −0.01 | 0.75 0.57 0.27 0.02 | **0.39** 0.35 0.15 0.01 | 1.02 / 0.90 |
| Z[7,15] | 0.98 0.92 0.70 0.25 | 0.98 0.92 0.71 0.32 | **0.05** 0.30 0.25 0.13 | 1.06 / 1.01 |
| E[7,15] | 0.99 0.96 0.80 0.27 | 0.99 0.96 0.80 0.34 | **0.06** 0.35 0.28 0.12 | 1.04 / 0.83 |
| Z[16,32] | 0.99 0.99 0.98 0.92 | 1.00 0.99 0.98 0.94 | 0.96 0.97 0.96 0.91 | 1.26 / 1.01 |
| E[16,32] | 0.99 0.98 0.96 0.90 | 0.99 0.99 0.97 0.91 | 0.90 0.93 0.92 0.87 | 1.25 / 1.01 |

- **LinReg1 reproduces the tracked persistence to ≤ 0.07 at every lag, in every QoI.**
- **LinReg7 does not.** Its lag 1 is below its lag 2 in the four large/middle QoIs: a white component carries most
  of the variance on top of a persistent signal. That is the white MVG draw at the inflated residual variance of
  §10g (8–11× LinReg1's in the middle bands).
- So ridge does not remove the dynamics from the correction. It moves them from the mean into a residual, and then
  **samples that residual as white noise**.

**(1) Kernel-weighted power: LinReg7's white Σ under-delivers low-frequency power by ~3×.** P/P_white at LinReg7's
residual variance, measured solver kernel (§10d):

| QoI | ρ₁ | AR(1) | AR(2)-LS | data residual | full 6×6 kernel: AR(1) / AR(2)-LS / data |
|---|---|---|---|---|---|
| Z[0,6] | 0.77 | 6.4 | 8.4 | 11.0 | 2.72 / 2.55 / 2.80 |
| E[0,6] | 0.44 | 2.5 | 2.2 | 2.3 | 2.37 / 2.09 / 2.96 |
| Z[7,15] | 0.95 | 13.9 | 6.8 | 8.6 | 3.72 / 2.89 / 3.08 |
| E[7,15] | 0.97 | 33.6 | 9.9 | 10.7 | 4.21 / 3.02 / 3.18 |
| Z[16,32] | 0.81 | 6.3 | 7.2 | 6.3 | 3.21 / 2.72 / 2.72 |
| E[16,32] | 0.85 | 10.4 | 6.8 | 8.3 | 3.22 / 2.73 / 2.74 |

- With the full kernel, the data residual carries **2.7–3.2×** the white noise's power.
- The ACF-fitted AR(2) comes within ≈ 10% of it (2.1–3.0). AR(1) overshoots in the middle bands (3.7–4.2).
- 🔑 **A consistency check, not a proof.** A ~3× power deficit is a spread deficit of √(2.7–3.2) = 1.64–1.79.
  D6 measured LinReg7's spread–skill median at **0.559**, i.e. a deficit of **1/0.559 = 1.79** (`results.md`
  §4c). The two agree to within the precision of either.
- The white noise *also* over-delivers absolute power against LinReg1's (white7/white1 = 1.4–1.5, full kernel).
  So LinReg7 has more total noise than LinReg1 but in the wrong frequencies.

**(2) Joint (mean, AR) fit at λ = 1** (`fit_ridge(λ = 1)` reproduces the deployed LinReg7 `c` to 1.7e-3, so the
convention matches).

| model | held-out NLL/row | AR a₁ (a₂) | held-out innovation lag 1 | innovation sd / white sd | ‖C − c₇‖/‖c₇‖ |
|---|---|---|---|---|---|
| LinReg7 mean + AR(1), two-stage | −32.61 | 1.00 0.85 0.98 0.96 0.94 0.94 | −0.11 −0.20 0.77 0.83 0.12 0.34 | 0.25–0.98 | 0 |
| LinReg7 mean + AR(2), two-stage | −34.38 | a₁ 1.07–1.89, a₂ −0.16…−0.95 | −0.30…0.46 | 0.13–0.99 | 0 |
| **joint mean + AR(1)** | **−36.68** | 0.79 0.30 0.93 0.95 0.95 0.95 | **0.02–0.09** | 0.08–0.88 | 4.5 |
| joint mean + AR(2) | −36.68 | ≈ AR(1) (a₂ small) | 0.02–0.08 | 0.08–0.88 | 4.5 |

- The joint fit is the only one with white held-out innovations, and it beats the two-stage colour by 2.3–4.1
  nats/row. For reference, LinReg7 white is −21.43 under a full-covariance Gaussian; that is a different
  normalisation, so only the ordering is comparable.
- ⚠️ **One-step likelihood is exactly what failed to predict online before** (§25 of plan.md: LR+C had the best
  NLL and was +87% over-dispersed).
- ⚠️ **Both fits put AR poles at 0.93–1.00.** Two-stage AR(1) has **a = 1.00 in Z[0,6], a unit root**, and the
  two-stage AR(2) roots sit near the unit circle (a₁ 1.89, a₂ −0.95 in Z[7,15]). The joint fit re-estimates the mean
  wholesale (‖ΔC‖ = 4.5‖c₇‖) and lets a near-integrating residual carry the dynamics that ridge removed. That
  risks reintroducing the loop gain ridge was bought for.

**Verdict.**
- The hypothesis of §10g survives all three checks.
  - (3) LinReg7's online correction has lost the persistence LinReg1 keeps.
  - (1) Its white Σ is short of low-frequency power by the factor that matches its D6 under-dispersion.
  - (2) An AR(2) fitted to its residual ACF restores that power to within ~10%.
- **Candidate cell: "M0ᶜ-ridge" = LinReg7's mean + a stationary AR(2) fitted to the residual ACF** (two-stage,
  mean untouched, so ridge's stability argument is kept).
  - Prefer the ACF-fitted AR(2) (stationary by construction, power within ~10%) over the likelihood-optimal fits,
    whose poles are at the unit circle.
  - The joint fit is a second variant, flagged for stability.
  - Test: mini-D6 on the selection block against LinReg7, same member seeds (a same-family pairing, so CRN
    applies).
  - Pass: spread–skill moves toward 1 with no loss of stability and no loss of CRPS.
- **Needs code.** `LinReg` has no AR residual, and the M4 path's `scaling.eta_ar` is AR(1) only (V69). An AR(2)
  η on the LinReg sampler must also be warm-started, from the replayed residuals, not zero.

**Reproduce:** `julia --startup-file=no --project=training analysis/m0c_checks.jl [i] [ii] [iii]`. Part (i) takes
a few minutes, (ii) + (iii) about 1 min. It writes `analysis/output/m0c_checks_*.jld2`.

## 11. M3ᶠ and the matched M0@50 (plan step 1, 2026-09-28)

**Question.** On the existence window, does a small residual network on top of a frozen ridge skip beat
the matched linear model on the same inputs (plan.md §3, *The reduced ladder*; §7, *Screening funnel*)?

**Partition used (plan.md §7).** Training on R1, 1–50 TU. Fit rows are the first 80% (1.0–40.2 TU).
The tail (40.2–50 TU) is the early-stopping validation, as in every window fit. Offline held-out
scoring is on **52–74 TU only** (8801 one-step rows, teacher-forced). The reference for the online
scores is truncated to **t ≤ 74 TU** (`REF_TU_MAX=74`). Nothing here reads 76–97 TU.

**Design.**
- h = 2 inputs `[q*_n; q_{n-1}, q*_{n-1}; q_{n-2}, q*_{n-2}; 1]` (31 regressors).
- **M0@50** = ridge skip + constant correlated η seeded at the training-residual covariance
  (`tools/m4_linear_eta.jl`, deployed as `:lstm`, `V1 = 0`).
- **M3ᶠ** = the SAME skip, frozen, plus a 2-layer tanh MLP with `n_hidden = 16` on the same regressor.
  - It uses `arch = :dense`, `n_latent = 0`, `W = 1`: no latent path and no extra lags, so "same
    inputs" is literal.
  - The output layer is zero-initialised (`V1 = 0`), so update 0 **is** M0@50(λ).
  - The noise head is **constant, white, correlated Gaussian** (`emission = :constant`, `SEEDHEAD=1`,
    trained jointly).
  - Weight decay acts on the network only (`WD_EXCLUDE=bd,Araw`).
  - Training: `BATCH=256 LR=1e-2 VAL_EVERY=100 PATIENCE=30 STOP_PATIENCE=80 STOP_WINDOW=20000 EPOCHS=400`.
    That is 13–24k updates, about 1.5 min per fit on the CPU.
- **λ convention (M4 code path, not LinReg's; gotcha #72(i)).**
  - The objective is `‖Y − C X‖² + λ N_fit ‖C_{-bias}‖²`, with the regressor standardised by the
    1–50 TU training mean and sd and `dQ` standardised likewise.
  - So λ is a **per-row** penalty, and every column except the trailing bias is penalised (checked in
    `m4_window_fit.jl` and `m4_linear_eta.jl`: `Diagonal([fill(λ N, nin − 1); 0])`, where the bias is
    the last regressor).
- Weight decay is Optimisers' coupled AdamW: each update shrinks the weights by `lr × WD`.

### 11a. Offline, held-out 52–74 TU (one-step, teacher-forced; loss = 0.5 SSE/step over the six standardised dQ)

**The linear floor on the same inputs** is least squares, λ = 0: **held 0.2098, ensemble CRPS
0.10101**. Adding one more set of lags does not change this much: the stacked W = 10 window of the
full regressor, fitted by least squares, scores 0.2074 (−1.1%).

| model | held loss | vs M0(λ) | CRPS | vs M0(λ) | spread/skill per QoI | ‖g‖/‖Ws x‖ | ‖g‖/‖resid‖ |
|---|---|---|---|---|---|---|---|
| **M0@50 λ = 0** | **0.2098** | — | **0.10101** | — | 1.05 1.05 1.17 1.18 1.17 1.16 | — | — |
| M0@50 λ = 1e-5 | 0.2623 | — | 0.13361 | — | 1.06 1.06 1.07 1.11 1.15 1.12 | — | — |
| M0@50 λ = 1e-4 | 0.4478 | — | 0.18811 | — | 1.05 1.06 1.01 1.10 1.12 1.08 | — | — |
| M3ᶠ λ = 0, WD 1e-2 (s1/s2/s3) | 0.2098 ×3 | 0.00 / −0.00 / −0.00% | 0.10101 / 0.10090 / 0.10098 | 0.00 / −0.11 / −0.03% | ≈ M0 | 0 / 0.004 / 0.004 | 0 / 0.014 / 0.013 |
| M3ᶠ λ = 0, WD 1e-1 | 0.2098 ×3 | −0.01% ×3 | 0.10097 / 0.10090 / 0.10100 | −0.05 / −0.11 / −0.02% | ≈ M0 | 0.003 / 0.003 / 0.004 | 0.011 / 0.011 / 0.014 |
| M3ᶠ λ = 1e-5, WD 1e-2 | 0.2527 / 0.2490 / 0.2482 | −3.7 / −5.1 / −5.4% | 0.1292 / 0.1278 / 0.1274 | −3.3 / −4.3 / −4.6% | 1.05–1.14 | 0.059 / 0.060 / 0.069 | 0.17 / 0.17 / 0.20 |
| M3ᶠ λ = 1e-5, WD 1e-1 | 0.2617 / 0.2608 / 0.2613 | −0.2 / −0.6 / −0.4% | 0.1334 / 0.1329 / 0.1331 | −0.2 / −0.5 / −0.4% | 1.06–1.14 | 0.020 ×3 | 0.057 ×3 |

Held-out Gaussian NLL at λ = 0: M3ᶠ −7.207…−7.214 per step, against linear + η −7.210.

🔴 **Verdict: no network beats the linear floor on the same inputs.**
- **At λ = 0**, the network stays near its zero initialisation. Its output is 1–1.4% of the skip's
  held-out residual, and it changes CRPS by 0.00 to −0.11% (noise level). The held-out loss does not
  move.
  - The same holds for every pilot: `n_hidden` 32, batch 64 at `LR 3e-3`, and `W = 10` (which
    returned update 0 at `LR 1e-2`, and −0.09% CRPS / +0.03% loss at `3e-3`).
  - §7c's +3.4% for a recurrent `:vrnn` on 1–50 TU is **not** reproduced by a feed-forward residual
    on the matched h = 2 regressor. That gain may have come from its longer memory, not from
    nonlinearity; this was not tested here.
- **At λ = 1e-5**, the network "beats M0(λ)" by 3.7–5.4% (WD 1e-2), but **that gain is linear**.
  - Regress g(x) on x over the training rows. The linear part explains **86–92%** of g's held-out
    variance.
  - Skip + linear part scores **0.2475–0.2510, better than skip + g** (0.2482–0.2527). The
    nonlinear remainder hurts.
  - At WD 1e-1 the linear share is 0.46.
  - So the network is rebuilding the part of the least-squares map that ridge shrank (skip-residual
    sd grows 2.7–3.6× in the middle bands at 1e-5, §11c). It stays 18–20% worse than the λ = 0 floor
    (0.2098).
  - This is gotcha #72(i)'s concern seen from the other side. A frozen ridge skip does not hold the
    loop gain if the residual network is free to put it back. **Weight decay 1e-1 mostly stops it**:
    the gain falls to −0.2…−0.6%.
- The linear-share numbers come from `tools/m4_linfrac.jl`. Attribution in one sentence: **L1 (nonlinear mean)
  is zero offline at h = 2 on 1–50 TU.**

### 11b. Stage-2 smoke, 20 TU × 3 free-running (GPU, local IC extract), reference truncated to ≤ 74 TU

`m4_screen.jl` and `m4_online_moments.jl` with `REF_TU_MAX=74`.
- The reference null now has only 3 windows of 20 TU: flat 0.3–7%, >2900 1.9–12%, sd ratio
  0.93–1.12, KS 0.28–0.72, dQ lag-1 on E[0,6] 0.73–0.75, dmean ±0.28 sd.
- **All 15 runs are stable. The clamp/gate fired 0 times.**

| run (replicas r1/r2/r3) | KS | Z16 sd ratio | >2900 | Z16 min | dQ lag-1 E06 | mean offset, worst QoI (sd) | sd ratio range, six QoIs |
|---|---|---|---|---|---|---|---|
| M0@50 λ = 0 | 0.90 / 0.55 / 0.69 | 1.38 / 1.02 / 1.15 | 13 / 1.8 / 8.0% | 679 / 689 / 807 | 0.75–0.76 | E06 −0.40 / −0.56 / −0.32 | 1.02–1.45 |
| M0@50 λ = 1e-5 | 0.64 / 0.83 / 0.62 | 1.31 / 1.10 / 1.11 | 12 / 4.2 / 7.4% | 792 / 726 / 1027 | 0.72–0.74 | −0.07 / −0.27 / −0.19 | 1.01–1.37 |
| M0@50 λ = 1e-4 | 0.96 / 0.65 / 0.43 | 1.41 / 1.19 / 1.10 | 11 / 9.4 / 6.3% | 740 / 739 / 1090 | **0.55–0.57** | −0.17 / −0.19 / +0.07 | 0.95–1.41 |
| M3ᶠ λ = 0, WD 1e-1, s1 | 1.06 / 0.63 / 0.53 | 1.46 / 0.94 / 1.02 | 14 / 1.6 / 5.9% | 563 / 718 / 1012 | 0.75–0.76 | E06 −0.43 / −0.61 / −0.39 | 0.94–1.54 |
| M3ᶠ λ = 1e-5, WD 1e-2, s2 | 0.72 / 0.72 / 0.58 | 1.39 / 1.18 / 1.02 | 14 / 4.5 / 4.1% | 828 / 466 / 884 | 0.74–0.75 | −0.05 / −0.26 / −0.12 | 1.02–1.41 |

- **At h = 2 on 1–50 TU there is no large closed-loop bias to remove.** λ = 0 is within about
  ±0.2 sd everywhere except E[0,6] (−0.3…−0.6 sd). λ = 1e-5 is at −0.05…−0.27 sd in all QoIs. So
  the "zero crossing" is weak and lies between 0 and 1e-5 for E[0,6] only. The +1 sd bias of §7d
  (h = 1, 1–10 TU) does not appear here.
- λ = 1e-4 decorrelates the correction (lag-1 0.55 against the reference's 0.73–0.75) and shrinks
  sd(dQ) to 0.65–0.88 of the reference's.
- The M3ᶠ runs track their M0 replica by replica, as expected from 11a.
  - λ = 0: the same pattern, slightly wider in r1.
  - λ = 1e-5: the network restores sd(dQ) in the middle bands, 1.13–1.25 of the reference against
    0.71–0.77 for M0(1e-5), and moves the level statistics little.
- Every cell over-disperses in r1 (sd ratio 1.3–1.5). This is a replica effect common to all
  models: the same seed and IC give the same excursion.
- **Smoke only; no winner is claimed** (plan §7).

### 11c. Is a white constant head adequate at each skip λ? (coordinator request; cf. §10g)

This is the per-QoI ACF of the **skip-only (M0@50) residual**, teacher-forced on 52–74 TU, at lags
1/2/5, with the residual sd in standardised dQ units. Standardisation is by the 1–50 TU training
dQ statistics; QoIs are Z/E by band.

| skip λ | Z[0,6] | E[0,6] | Z[7,15] | E[7,15] | Z[16,32] | E[16,32] |
|---|---|---|---|---|---|---|
| 0 | .01/−.01/.01 (sd .231) | .01/−.02/.01 (.589) | **.37**/.04/−.05 (.099) | **.27**/.10/−.04 (.052) | .02/**−.23**/.08 (.053) | .08/−.17/.08 (.059) |
| 1e-5 | .21/.13/.08 (.250) | .06/−.02/.01 (.589) | **.88/.64/.20** (.265) | **.93/.79/.32** (.185) | .30/−.02/.16 (.060) | .47/.17/.03 (.084) |
| 1e-4 | .61/.48/.43 (.332) | .27/.03/.04 (.616) | **.96/.86/.56** (.501) | **.97/.91/.63** (.359) | .71/.52/.53 (.085) | .76/.56/.28 (.119) |

- **λ = 0**: the white head is adequate in the outer bands. The middle bands carry a weak lag-1
  (0.27–0.37) that is gone by lag 2, and the small-scale band has a lag-2 lobe of −0.2.
- **λ = 1e-5**: the white head is **not** adequate in Z/E[7,15]. The residual there is lag-1
  0.88–0.93, and its sd is 2.7–3.6× the λ = 0 value. That persistent part is exactly what M3ᶠ's
  network re-learns linearly in 11a.
- **λ = 1e-4**: coloured in every QoI but E[0,6].
- This matches §10g's LinReg ladder at h = 5: ridge re-colours the residual.
- The numbers come from `tools/m4_residacf.jl`.

### 11d. Stage-4 long free runs (100 TU × 1 replica)

This is `m4_screen_long.jl` with `REF_TU_MAX=74`. Each chunk is scored against the 3-window
(0–74 TU) reference band. The whole run is scored against the 0–74 TU reference marginal. Stage 4 is
a pass/fail gate, not a selection score, and one replica is far short of the plan's 3.

| run | chunk KS, 0–20 … 80–100 TU | chunk Z16 sd ratio | Z16 min | clamp | dQ lag-1 E06 | whole run: KS / sd ratio | mean offset per QoI (sd) |
|---|---|---|---|---|---|---|---|
| M0@50 λ = 0 | 0.90 0.84 1.04 0.49 1.05 | 1.38 0.77 1.17 0.97 0.85 | **341** (40–60 TU) | 0 | 0.75–0.76 | 0.65 / 1.06 | −0.22 **−0.49** −0.05 −0.01 −0.27 −0.24 |
| M0@50 λ = 1e-5 | 0.64 0.65 1.18 0.41 0.92 | 1.31 0.93 1.04 1.15 0.84 | 716 | 0 | 0.73 | 0.59 / 1.08 | −0.20 −0.13 −0.18 −0.19 −0.25 −0.24 |
| M3ᶠ λ = 1e-5, WD 1e-2, s2 | 0.72 0.50 1.31 0.57 0.81 | 1.39 1.09 1.12 1.18 1.07 | 483 (80–100 TU) | 0 | 0.73–0.75 | 0.68 / 1.19 | −0.15 −0.07 −0.19 −0.18 −0.26 −0.25 |
| M3ᶠ λ = 0, WD 1e-1, s1 | 1.06 0.78 1.30 0.72 1.07 | 1.46 0.87 1.18 0.86 0.91 | **358** (40–60 TU) | 0 | 0.75–0.76 | 0.74 / 1.10 | −0.26 **−0.57** −0.08 −0.04 −0.30 −0.27 |

- **All runs are stable, with 0 clamp over 100 TU.**
- There is **no drift and no locked basin**. The offsets are a steady −0.1…−0.3 sd from about
  20 TU on, and E[0,6] sits at −0.5 sd at λ = 0.
- λ = 0 makes one deep Z[16,32] excursion, to 341 for M0 and 358 for M3ᶠ (reference minimum 721).
  It happens in the same 40–60 TU chunk, as the shared seed and IC would predict.
- M3ᶠ λ = 0 reproduces M0 λ = 0 chunk by chunk: same E[0,6] offset, KS 0.74 against 0.65.
- The M3ᶠ λ = 1e-5 run sits between its two M0 neighbours and is somewhat wider (sd 1.19).
- Nothing here separates M3ᶠ from M0.

### 11e. Verdict for the next stage

- **M3ᶠ does not pass stage 1 in any meaningful sense.**
  - At λ = 0 it passes the "no worse than M0 on CRPS" gate trivially, because it *is* M0 to within
    0.1%.
  - At λ = 1e-5 its offline gain is the ridge being undone, not a nonlinear mean.
  - Under the recommended kill criterion (D-13), the mini-D6 is expected to show no resolvable
    paired difference for λ = 0 M3ᶠ. That is the "stop and talk to Rik" branch.
- **If the mini-D6 is run anyway, it is cheap to include:**
  - (i) the pair **M0@50 λ = 0 vs M3ᶠ λ = 0, WD 1e-1, s1** — the L1 test proper; expect a null;
  - (ii) **M0@50 λ = 1e-5** — the smallest-bias M0 online here.
  - M3ᶠ λ = 1e-5 WD 1e-2 is effectively a partially un-ridged linear map, a point *between* M0(0) and
    M0(1e-5). It should not be read as L1.
- Not done here and worth one line to Rik: M3ᶠ with **more memory** (W = 10 or a recurrence on the
  h = 2 regressor) against the stacked-window linear floor (0.2074). That is the only place §7c's
  +3.4% could live, and it would be a memory effect, not a nonlinear-mean effect.

### 11f. Fits and runs (all under `exp_square_HIT/output/TO_LSTM/p4/`)

- M0@50: `m0_50_h2_l0`, `m0_50_h2_l1e-05`, `m0_50_h2_l0.0001`, each with 20 TU replicas 1–3.
  - `m0_50_h2_l0` and `m0_50_h2_l1e-05` also have a 100 TU replica 1.
- M3ᶠ grid (12 fits): `m3f_l{0,1e-5}_wd{1e-2,1e-1}_s{1,2,3}`.
  - 20 TU × 3 for `m3f_l0_wd1e-1_s1` and `m3f_l1e-5_wd1e-2_s2` (the median seeds by held-out CRPS).
  - 100 TU r1 for `m3f_l1e-5_wd1e-2_s2`.
- Pilots, not part of the grid:
  - `m3f_l0_wd0_s1` (default stopping, 2000 updates);
  - `pilot_a…j` (W, `n_hidden`, LR, batch, WD scans at λ = 0 / 1e-5);
  - `probe_m0_l1e-4` (1 epoch; only its update-0 = M0(1e-4) scores are used).

### 11g. Reproduce

```bash
cd lib/RikFlow
# M0@50 (closed form, seconds)
RH=2 LAMS=0,1e-5,1e-4 TRAIN_TU=50 SCORE_TU=52,74 OUTSUB=p4 TAGPFX=m0_50 \
  julia --project=training exp_square_HIT/tools/m4_linear_eta.jl
# one M3f fit (~1.5 min CPU); the grid is LAMBDA in {0,1e-5} x WD in {1e-2,1e-1} x SEED in {1,2,3}
RIKFLOW_W_TAG=m3f_l0_wd1e-1_s1 RIKFLOW_W_OUTSUB=p4 RIKFLOW_W_ARCH=dense RIKFLOW_W_NZ=0 RIKFLOW_W_NH=16 \
RIKFLOW_W_W=1 RIKFLOW_W_H=2 RIKFLOW_W_HIST_VAR=q_star_q RIKFLOW_W_EMISSION=constant RIKFLOW_W_SEEDHEAD=1 \
RIKFLOW_W_LAMBDA=0 RIKFLOW_W_WD=1e-1 RIKFLOW_W_WD_EXCLUDE=bd,Araw RIKFLOW_W_SEED=1 \
RIKFLOW_W_TRAIN_TU=50 RIKFLOW_W_SCORE_TU=52,74 RIKFLOW_W_BATCH=256 RIKFLOW_W_VAL_EVERY=100 \
RIKFLOW_W_PATIENCE=30 RIKFLOW_W_STOP_PATIENCE=80 RIKFLOW_W_STOP_WINDOW=20000 RIKFLOW_W_EPOCHS=400 \
  julia --project=training exp_square_HIT/tools/m4_window_fit.jl
# online smoke (GPU, ~3.5 min alone, ~7 min with 3 concurrent); TSIM=100 for stage 4
JULIA_CUDA_SOFT_MEMORY_LIMIT=4GiB RIKFLOW_ONLINE_TSIM=20 \
RIKFLOW_ONLINE_IC=$PWD/exp_square_HIT/output/online_ic_data_track_dns512_les64_Re2000.0_tsim100.0_f64_lmwray3.jld2 \
RIKFLOW_M4_MODEL_DIR=$PWD/exp_square_HIT/output/TO_LSTM/p4/m3f_l0_wd1e-1_s1 \
  script -qfec "julia --project=. exp_square_HIT/12_online_StochLSTM.jl 2 1" log
REF_TU_MAX=74 TSCREEN=20 M4_SCREEN_SUBDIR=p4 julia --project=analysis analysis/m4_screen.jl
REF_TU_MAX=74 julia --project=analysis analysis/m4_online_moments.jl p4/m0_50_h2_l0 p4/m3f_l0_wd1e-1_s1
REF_TU_MAX=74 julia --project=analysis analysis/m4_screen_long.jl p4/m0_50_h2_l1e-05 p4/m3f_l1e-5_wd1e-2_s2
```

```bash
# the linear share of g (11a) and the skip-residual ACF (11c); both hold the held-out block at 52-74 TU
julia --project=training exp_square_HIT/tools/m4_linfrac.jl m3f_l1e-5_wd1e-2_s1 m3f_l0_wd1e-1_s2
julia --project=training exp_square_HIT/tools/m4_residacf.jl m0_50_h2_l0 m0_50_h2_l1e-05 m0_50_h2_l0.0001
```

- **Code added this step (additive; all defaults reproduce old runs):**
  - `LSTMSpec` accepts `arch = :dense, n_latent = 0`, and refuses it without an emission head or
    with `posterior = :xy`.
  - `train_stochlstm(...; decay_exclude)`.
  - `m4_window_fit.jl`: `SCORE_TU`, `OUTSUB`, `WD_EXCLUDE`; prints the train, validation and score
    windows, the M0(λ) = update-0 scores, ‖g‖ ratios, and the stacked full-regressor floor.
  - `m4_linear_eta.jl`: `TRAIN_TU`, `SCORE_TU`, `OUTSUB`, `TAGPFX`.
  - `m4_diag_fit.jl`: `SCORE_TU`.
  - New: `tools/m4_linfrac.jl` and `tools/m4_residacf.jl`.
  - `m4_screen.jl`, `m4_screen_long.jl`, `m4_online_moments.jl`: `REF_TU_MAX`.
  - Test V71: 46 new tests. The Lux suite is **841/841**; the stdlib suite is 2071 pass / 8 broken.

## 12. M0ᶜ-ridge: LinReg7 + AR(2) residual, mini-D6 (2026-09-28)

**Question** (from §10g/§10h): LinReg7's residual is coloured, and its white Σ under-delivers kernel-weighted
low-frequency power by ~3×. Does sampling that residual as a stationary AR(2) fix LinReg7's D6
under-dispersion (spread–skill median 0.559) without costing CRPS or stability?

**Answer.** It fixes the calibration and improves CRPS by a clearly resolved margin. But it fails the
declared gate-census clause: one member of 230 collapsed to a low-energy state. There is also a
low-energy tail across the ensemble (11 vs 0 members with a QoI below half the truth at 1 TU).
**Verdict: not a pass as declared** (four of five clauses met). It is a strong candidate whose one
failure is a stability signal, and that signal must be run down before promotion.

### 12a. Code

- **`src/time_series_methods.jl`, `LinReg`: optional AR(p ≤ 2) residual.** The model is
  η_n = μ_η + z_n, with z_n = Σ φ_k ⊙ z_{n−k} + ξ_n and ξ ~ N(0, Σ_ξ). μ_η is `mean(stoch_distr)`. The AR is
  diagonal. It lives in scaled units and enters exactly where the white draw enters.
  - Two new optional JLD2 keys: `ar_phi` (p × 6) and `ar_sigma_xi` (6 × 6).
  - Malformed or non-stationary AR keys are refused.
  - **Without the keys, the behaviour is bit-identical, RNG stream included.** The white branch is the same
    `rand(rng, stoch_distr)` call. It now sits inside `draw_eta`.
  - The AR path makes one `MvNormal(0, Σ_ξ)` draw per step, the same number of normals as the white path.
    So the member seeds give common random numbers across the two variants.
- **Warm start.** The replay is unchanged (dQ is emitted verbatim).
  - On the last p warm-up steps whose history is full, the model also computes the realised residual,
    `scale(q* + dQ) − c[x; 1] − μ_η`, from its own history and pushes it into the AR state.
  - Fallback: if fewer than p lags were filled (warm-up shorter than h + p), the state is replaced at the
    first prediction by 2000 burn-in steps of the recursion. This never happens in D6 (nwarm = 100).
- **Gate.** When `TURBULENCE_GATE` zeroes dQ, the AR state still advances. The draw comes before the gate, so
  the member's stream is not shifted.
- **`tools/run_d6.jl`** records `ar_order` and `ar_phi` in every member file and prints them. The run
  identity already separates the variants, because `model_name` is the model directory
  (`LinReg7` vs `LinReg7_ar2`).

### 12b. Variants built

Built with `exp_square_HIT/tools/lrs_ar_variant.jl`.
- Each variant directory holds a **byte copy of LinReg7's `LinReg.jld2`** plus the keys `ar_phi`,
  `ar_sigma_xi` and `ar_provenance`, and a copy of `parameters.jld2`. Every source key was checked equal.
- The AR is fitted to LinReg7's own scaled residual on steps 400–4000 (1–10 TU), evaluated as deployed.
- Σ_ξ = D R D:
  - R is the lag-0 correlation of the implied innovations (off-diagonal −0.39…0.76).
  - D matches the AR's stationary marginal variance to var(z).
- `var(z)` equals the deployed white Σ's diagonal to ≤ 0.5%.

**`LinReg7_ar2`** (`ar2_ls` on ACF lags 1–20):

| QoI | ρ₁(resid) | φ₁ | φ₂ | poles \|·\| | σ_ξ/sd(z) |
|---|---|---|---|---|---|
| Z[0,6] | 0.772 | 0.446 | 0.358 | 0.862, 0.416 | 0.672 |
| E[0,6] | 0.438 | 0.451 | −0.047 | 0.290, 0.162 | 0.901 |
| Z[7,15] | 0.948 | 1.221 | −0.340 | 0.792, 0.429 | 0.387 |
| E[7,15] | 0.967 | 1.608 | −0.669 | 0.818, 0.818 | 0.200 |
| Z[16,32] | 0.810 | 0.389 | 0.427 | 0.876, 0.487 | 0.665 |
| E[16,32] | 0.854 | 0.833 | −0.054 | 0.762, 0.071 | 0.612 |

All poles are ≤ 0.88: well inside the unit circle, unlike the likelihood fits of §10h(2).

**Kernel-weighted power, P/P_white (full 6×6 kernel, raw units):**
- AR(2): **2.04–2.99**. The data residual gives 2.72–3.18. This reproduces §10h (2.09–3.02).
- As built (Σ_ξ against the deployed white Σ): 1.92–3.34.
- Diagonal kernel: AR(2) gives 8.4 / 2.2 / 6.8 / 9.9 / 7.2 / 6.8, identical to §10h.

`LinReg7_ar1` (φ = ρ₁) is also built. Its full-kernel power is 2.35–4.23, overshooting in the middle bands
as §10h found.

**Offline sanity.** The deployed `RikFlow.LinReg` was run on the new file, teacher-forced on 1–10 TU.
- The warm-start state equals the data residual to 1.3e-15.
- The model noise ACF (lags 1/2/5/10) reproduces the fitted AR ACF to ≤ 0.05. Examples: Z[7,15] 0.91 0.76
  0.36 0.10 against the AR's 0.91 0.77 0.41 0.13; E[7,15] 0.96 0.87 0.49 0.02 against 0.96 0.88 0.53 0.10.
- **Marginal spread is calibrated**: sd(model)/sd(resid) = 0.98–1.03.
- The fit's lag-1 is below the residual's in the middle bands (0.91/0.96 against 0.95/0.97), because it is an
  ACF least-squares fit over 20 lags. So the data's one-step innovation under the fitted φ is smaller than
  σ_ξ:
  - xi_data/σ_ξ = 1.01 / 1.00 / **0.62 / 0.72** / 1.04 / 0.84.
  - So **one-step spread is over-dispersed ~1.4–1.6× in Z/E[7,15]**, by construction. The marginal
    variance, not the one-step variance, was matched.

### 12c. Tests

- New `test/test_linreg_ar.jl` (V73): **84/84**. It includes `test/legacy_linreg.jl`, a verbatim copy of the
  pre-AR `LinReg`, as the oracle. It covers:
  - bit-identity with the legacy code, on synthetic files and on the archived LinReg1/LinReg7 files: dQ,
    q_hist, and the RNG position, with gate firings included;
  - that the AR(2) path gives the AR ACF, marginal variance and Σ_ξ;
  - the warm start from the replay, the "replay draws nothing" property, the first-step recursion, and the
    short-warm-up fallback (with the RNG consumption checked);
  - that the gate zeroes dQ, still advances the state, and does not shift the stream;
  - the file round trip, the built variants, and that malformed or non-stationary AR is refused.
- `test_sources.jl`: **41 pass, 1 broken** (pre-existing). V38 now accepts `draw_eta(` as the draw site.
- `test_d6_ics/lstm/score.jl`: 508 pass, 1 broken.
- **Online, same draws.** The fresh `D6mini_LinReg7` run was compared with the existing full-length
  `D6_LinReg7` run: same member seeds, 95 members whose full run ends by 74 TU.
  - dQ agrees to a max relative difference of **6.6e-9** over all 500 columns.
  - It is not bitwise equal: GPU round-off, and the IC's recomputed QoIs already differ at 3.5e-16.
  - A different RNG stream would give O(1) differences from the first forecast column. So the online no-AR
    path makes the same draws as the pre-AR code.
- The warm-up is bit-identical in **230/230** members of each run (the node-side check in `run_d6.jl`).

### 12d. Mini-D6

- Setup: selection block, K = 46 (ordinals 88–133), M = 5, nlead = 400, the same member seeds. Paired by IC
  with common random numbers.
- Both runs took ~19–47 s per member depending on how many other sims were on the card.
- No member diverged in either run.

**Primary score** (`score_d6.jl --paired D6mini_LinReg7_ar2 D6mini_LinReg7`: fair CRPS, leads ≤ 0.5 TU, 6
standardised bands):

| | A = LinReg7_ar2 | B = LinReg7 | A − B | 90% IC-block CI |
|---|---|---|---|---|
| CRPS | 0.17966 | 0.19870 | **−0.01904 (−9.6%)** | **[−0.02766, −0.01209]** |

Per band A − B: −0.021 / −0.015 / −0.018 / −0.019 / −0.021 / −0.020. The improvement is in every band.

**Spread–skill on the level q** (30 cells, 6 bands × 5 leads 25–400 steps; S7 band [0.8, 1.25]):

| | median | in band | median \|log r\| | per-band medians (Z0 E0 Z7 E7 Z16 E16) |
|---|---|---|---|---|
| LinReg7 | 0.589 | 2/30 | 0.529 | 0.57 0.69 0.54 0.54 0.52 0.52 |
| **LinReg7_ar2** | **1.127** | **26/30** | **0.119** | 1.17 1.04 1.15 1.14 1.08 1.08 |

- The 4 out-of-band AR(2) cells are all **over**-dispersed (1.26–1.30), in Z/E[7,15] and E[16,32], at
  leads 25–100. This fits the middle-band one-step over-dispersion of 12b.
- LinReg7's own mini-D6 median, 0.589, agrees with the full D6 value of 0.559.

**Online dQ ACF against tracked on the same steps.** 215 members / 43 ICs whose run ends by 74 TU; lags 1 / 2 / 5 / 20.

| QoI | tracked | LinReg7 | **LinReg7_ar2** | sd(dQ) on/trk, LR7 / ar2 |
|---|---|---|---|---|
| Z[0,6] | 0.93 0.88 0.72 0.32 | 0.31 0.45 0.33 0.14 | **0.84 0.82 0.63 0.20** | 0.84 / 1.00 |
| E[0,6] | 0.73 0.53 0.21 −0.01 | 0.38 0.34 0.14 0.00 | **0.71 0.54 0.23 0.00** | 0.99 / 1.16 |
| Z[7,15] | 0.97 0.91 0.66 0.17 | −0.02 0.25 0.20 0.08 | **0.93 0.86 0.67 0.17** | 1.17 / 1.09 |
| E[7,15] | 0.98 0.95 0.76 0.15 | −0.01 0.31 0.23 0.07 | **0.98 0.94 0.74 0.12** | 0.99 / 1.05 |
| Z[16,32] | 0.99 0.97 0.95 0.82 | 0.89 0.91 0.89 0.78 | **0.97 0.97 0.94 0.80** | 1.12 / 1.32 |
| E[16,32] | 0.98 0.96 0.90 0.76 | 0.78 0.83 0.80 0.70 | **0.96 0.95 0.90 0.75** | 1.13 / 1.30 |

- AR(2) restores the correction's persistence: lag 1 is within 0.09 of tracked in every QoI.
- The lag 1 < lag 2 signature of §10h(3) is gone.
- The cost is a larger dQ amplitude in the small-scale bands (1.30× tracked, against 1.13×).

**Stability and gate census.**

| | diverged | gate firings (forecast steps) | members with a QoI < 0.5× truth at lead 1 TU | mean level bias at lead 1 TU (sd units) |
|---|---|---|---|---|
| LinReg7 | 0/230 | 0 / 92000 | 0 / 215 | −0.04 … −0.07 |
| LinReg7_ar2 | 0/230 | **3 / 92000** (1 member) | **11 / 215** | **−0.05 … −0.16** |

The gate firings are all in `ic260_m1` (t_k = 64.75 TU), at leads 397–400, all through E[16,32] = 0.0097–0.0100.
- That member drained its energy: Z[0,6] 316 against the truth's 860, Z[16,32] 260 against 1640.
- Its same-seed LinReg7 twin also drifted low (Z[0,6] 675, E[16,32] 0.036) but stayed above the gate.
- The AR's extra low-frequency power carries the same draws further. The bias columns and the 11-member
  low tail show that this is a skewed low-energy tail, not one bad member.
- As `TURBULENCE_GATE`'s docstring says, a firing on HIT means the run has left the attractor.

### 12e. Verdict against the pass criterion (declared before looking)

| clause | result | |
|---|---|---|
| spread–skill median closer to 1 | 0.589 → 1.127 (\|log\| 0.529 → 0.119) | ✅ |
| more cells in [0.8, 1.25] | 2 → 26 of 30 | ✅ |
| paired CRPS: 90% CI upper bound ≤ +0.005 | −0.0190, CI [−0.0277, −0.0121] | ✅ (A better, resolved) |
| no diverged members | 0 / 230 | ✅ |
| gate census not worse | 0 → 3 firings (1 member) | ❌ |

**Not a pass as declared.**
- Calibration and CRPS improve by far more than the power analysis could resolve (≈ 0.016; the observed
  effect is 0.019 with a CI clear of 0).
- The failing clause is small in count, but it is backed by a real low-energy tail (11 vs 0 members at
  < 0.5× truth) and a 2–3× larger mean negative level bias at 1 TU.
- This is the loop-gain risk §10h flagged, in a milder form: the poles are stationary, but more power at low
  frequency lets closed-loop energy drain further.

Next checks before promoting M0ᶜ-ridge:
- (i) Look at the low tail over the full 3 TU D6 horizon: does it grow or recover?
- (ii) Test a variance-matched AR whose one-step σ_ξ is also calibrated in the middle bands, which would
  remove the 1.26–1.30 over-dispersed cells. For example, a Yule–Walker lag-1-exact AR(2), or ar2_ls with a
  lag-1 constraint.
- (iii) Check whether the tail is a property of the E[16,32] channel. E[16,32] parks low in the gate
  failures here, as in the 2026-09-15 runs.

⚠️ The selection-block forecasts read the truth up to 75.25 TU inside the scorer. That is in the 74–76 TU
embargo, not the confirmation block, and is the plan §7 protocol. Every analysis in this section beyond the
scorer is restricted to runs ending by 74 TU.

### 12e′. The AR(1) comparator (`LinReg7_ar1`), scored after the verdict (2026-09-28)

Same mini-D6: selection block, K = 46, M = 5, nlead 400, same seeds. AR(1) at each QoI's residual lag 1
(φ = 0.772 0.438 0.948 0.967 0.810 0.854), with the marginal variance matched.

| | LinReg7 | **LinReg7_ar1** | LinReg7_ar2 |
|---|---|---|---|
| paired CRPS vs LinReg7 | — | **−0.0120 (−6.0%)**, 90% CI [−0.0225, −0.0049] | −0.0190 (−9.6%), [−0.0277, −0.0121] |
| spread–skill on q: median / in [0.8, 1.25] | 0.589 / 2 of 30 | **≈ 1.14 / 21 of 30** (9 misses, all over-dispersed at 1.27–1.32) | 1.127 / 26 of 30 |
| diverged | 0 / 230 | 0 / 230 | 0 / 230 |
| gate firings (forecast steps) | 0 | **19 / 92000** | 3 / 92000 |
| dQ lag 5, Z/E[7,15] (tracked 0.66 / 0.76) | 0.20 / 0.23 | **0.82 / 0.88** (too persistent) | 0.67 / 0.74 |
| sd(dQ) on/trk, Z/E[7,15] | 1.17 / 0.99 | 1.23 / 1.23 | 1.09 / 1.05 |

**Reading.**
- AR(1) is better than LinReg7 on CRPS and calibration, but worse than AR(2) on every row.
- It overshoots the middle bands' persistence at lags ≥ 5. The negative lobe that AR(2) reproduces is missing
  (§10d: AR(1) has 3.7–4.2× white power against the data's 3.1–3.2).
- It fires the gate 6× as often as AR(2).
- This confirms the §12e reading: the low-energy tail grows with the noise's low-frequency power. AR(2) is the
  better of the two; neither passes the gate clause as declared.
- Scored by the main session. The logs `score_ar1_paired.log`, `score_ar1_main.log` and `census_ar.log` are in
  job scratch.

### 12f. Reproduce

```bash
cd lib/RikFlow
# variants (+ fit tables, kernel power, offline sanity); --report re-prints without writing
julia --startup-file=no --project=training exp_square_HIT/tools/lrs_ar_variant.jl LinReg7 2 1
# tests
julia --project=test -e 'using TestItemRunner; TestItemRunner.run_tests("test"; filter = t -> endswith(t.filename, "test_linreg_ar.jl"))'
# mini-D6 (from exp_square_HIT/), once per V in LinReg7, LinReg7_ar2
JULIA_CUDA_SOFT_MEMORY_LIMIT=4GiB D6_CLOSURE=lrs D6_MODEL=$PWD/output/TO_LRS/$V/LinReg.jld2 \
  D6_BLOCK=selection D6_MEMBERS=5 D6_NLEAD=400 D6_OUT=$PWD/../analysis/output/D6mini_$V \
  julia --startup-file=no --project=.. tools/run_d6.jl --all
# scoring
julia --startup-file=no --project=analysis analysis/score_d6.jl --paired analysis/output/D6mini_LinReg7_ar2 analysis/output/D6mini_LinReg7
D6_OUT=analysis/output/D6mini_LinReg7_ar2 julia --startup-file=no --project=analysis analysis/score_d6.jl   # and _LinReg7
julia --startup-file=no --project=training analysis/m0c_ar_online.jl D6mini_LinReg7 D6mini_LinReg7_ar2 --vs-full D6_LinReg7
```
The logs are in the job scratch: `lrs_ar_variant*.log`, `logs/D6mini_*.log`, `score_*.log`, `m0c_ar_online.log`.
The level-bias and low-tail census is a short ad-hoc script: for runs ending by 74 TU, it computes
(member − truth)/sd(truth over 1–74 TU) at leads 100/200/400. Since §13 it is `analysis/tail_census.jl`.

## 13. M0ᶜ-ridge to promotion or rejection, and the rest of the ladder (2026-09-28 evening → night)

Order and rationale: `plan.md` → *Start here → 2026-09-28 (evening)*. Rik, 2026-09-28: judge the
low-energy tail **against both** LinReg7 (the declared, same-family reference) and LinReg1 (the
target). Branch `overnight-0928` (from `upstream-merge` @ `6de5deea`).

**Where §13 ends (2026-09-29).** All scores are paired fair CRPS at leads ≤ 0.5 TU on the
selection block, against LinReg1. The rows marked M = 10 are the decisive ones.

| model | what it is | CRPS vs LinReg1 | calibrated cells | tail | § |
|---|---|---|---|---|---|
| LinReg1 | λ = 0, white noise (the target) | — | 24/30 | 22 / 430 | g |
| **Splice1_E0x7_ar2** (M = 10) | LinReg1 + E[0,6] row at λ = 1 + AR(2) | **−0.02 %** (±4.2 %) | **30/30** | **13** / 430 | g |
| LinReg14_ar2 (M = 10) | paper-3 per-QoI λ, base 0.03, + AR(2) | +0.8 % | 22/30 | 15 / 430 | i |
| LinReg15_ar2 (M = 10) | paper-3 per-QoI λ, base 0.1, + AR(2) | +2.4 % | 25/30 | 12 / 430 | i |
| LinReg11_ar2 (M = 5) | single λ = 0.1 + AR(2) | +2.3 % | 30/30 | 6 / 215 | e |
| LinReg7_ar2 (M = 5) | single λ = 1 + AR(2) | +5.0 %, resolved | 26/30 | 11 / 215 | b′ |
| LinReg7 (M = 5) | single λ = 1, white | +16 %, resolved | 2/30 | 0 / 215 | b′ |
| r3_lin_sd_h2 (M = 5) | h = 2 skip + LSTM noise scale | +18.5 %, resolved | 17/30 | 0 / 215 | h |

### 13a. Where the tail lives (check (c)) — the small-scale band

`analysis/tail_census.jl` (new): per QoI and lead, members with q < 0.5× / 0.25× the tracked truth,
the mean level bias (q − truth)/sd(truth, 1–74 TU), the worst QoI per low member, and whether
members low at 1 TU are still low at the last lead. The q-to-truth column offset is taken from the
replayed warm-up and asserted, not assumed. Only members ending by 74 TU are read.

Mini-D6, 1 TU, 215 members / 43 ICs each (count < 0.5× truth at leads 0.25 / 0.5 / 1 TU):

| QoI | LinReg7 | LinReg7_ar2 | LinReg7_ar1 |
|---|---|---|---|
| Z[0,6] | 0 / 0 / 0 | 0 / 2 / 2 | 0 / 3 / 2 |
| E[0,6] | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 2 / 1 |
| Z[7,15] | 0 / 0 / 0 | 0 / 0 / 4 | 0 / 1 / 5 |
| E[7,15] | 0 / 0 / 0 | 0 / 1 / 3 | 0 / 1 / 5 |
| **Z[16,32]** | 0 / 0 / 0 | 0 / 1 / **11** | 0 / 1 / **16** |
| **E[16,32]** | 0 / 0 / 0 | 0 / 1 / **10** | 0 / 1 / **13** |
| worst QoI of every low member | — | Z[16,32] in 11/11 | Z[16,32] in 16/16 |

- **The tail is the small-scale band**, Z[16,32] first and E[16,32] with it. It is absent at
  0.25 TU: the forecast builds it; the IC does not carry it.
- 🔑 **The target has a tail of its own.** Full D6, all 630 members ending by 74 TU (63 ICs, M = 10,
  mostly 10–50 TU ICs, which the selection block does not use):

  | lead | LinReg1: Z[16,32] < 0.5× (< 0.25×) | LinReg7 |
  |---|---|---|
  | 0.5 TU | 2 (0) | 0 |
  | 1 TU | 23 (1) | 6 (0) |
  | 2 TU | 37 (9) | 5 (0) |
  | 3 TU | 38 (10) | 7 (0) |

  LinReg1 also has 2 divergences and many gate firings (3507 all-zero forecast dQ columns). Its
  worst QoI is Z[16,32] in 35 of 40 low members. In both LinReg1 and LinReg7, **no member low at
  1 TU is still low at 3 TU**: they recover, and the 3 TU low members are new ones.
- So in LinReg1's terms, "LinReg7_ar2 has a low-energy tail" reads "LinReg7_ar2 moved toward
  LinReg1's small-scale behaviour". The like-for-like comparison is 13b.

### 13b. The 3 TU horizon, same 19 ICs × 10 members as the full D6 (check (a))

`D6sel3_LinReg7_ar2`: odd ordinals 89–125 (t 52.75–70.25 TU, K = 19), M = 10, nlead 1200, the full
D6's member seeds — so it pairs member-for-member with `D6_LinReg1` and `D6_LinReg7`, restricted to
the same 19 ICs (`D6_T_MIN=52.5 D6_T_MAX=70.75` at scoring). 190 members, ~26 s each, 0 diverged.

**Primary score** (paired fair CRPS, leads ≤ 0.5 TU, 90 % IC-block CI, block 2 ICs):

| A − B | A | B | A − B | 90 % CI | reading |
|---|---|---|---|---|---|
| LinReg7_ar2 − **LinReg7** | 0.2006 | 0.2167 | **−0.0160 (−7.4 %)** | [−0.0273, −0.0051] | A better, resolved (as §12) |
| LinReg7_ar2 − **LinReg1** | 0.2006 | 0.1789 | **+0.0218 (+12.2 %)** | [−0.0018, +0.0452] | A worse, not resolved (CI just touches 0) |

Per band vs LinReg1: +0.045 (Z[0,6]), +0.012, +0.021, +0.018, +0.017, +0.018 — worse in every band,
most in Z[0,6].

**Spread–skill on q** (36 cells = 6 bands × leads 25, 50, 100, 200, 400, 1000; S7 band [0.8, 1.25]):

| | cells in band, leads ≤ 1 TU | median ratio, leads ≤ 1 TU |
|---|---|---|
| LinReg7 | 2/30 | 0.57 |
| **LinReg7_ar2** | **25/30** | 1.03 |
| LinReg1 | 24/30 | 1.12 |

LinReg7_ar2 at 2.5 TU is over-dispersed (1.8–1.9 in five QoIs), where the skill has already
saturated below the spread. The counts come from `ssband.sh` (job scratch) on the scorer's
LEVEL-q tables.

**Tail, same 190 members** (count < 0.5× truth, with < 0.25× in brackets; gate = all-zero forecast
dQ columns, 228 000 forecast steps per run):

| lead | LinReg7 Z[16,32] | **LinReg7_ar2** Z[16,32] | LinReg1 Z[16,32] |
|---|---|---|---|
| 0.5 TU | 0 | 3 | 2 |
| 1 TU | 0 | 7 (1) | 3 |
| 2 TU | 0 | 5 | 8 (5) |
| 3 TU | 1 | 9 (1) | 13 (5) |
| low at 1 TU → still low at 3 TU | — | 1 of 7 | 0 of 4 |
| gate firings | 0 | 111 | 1842 |
| any QoI < 0.5× at 3 TU (members) | 1 | 9 | 15 |

**Verdict, judged against both (Rik).**
- **Against LinReg7** (the declared clause): the AR costs stability. The tail goes 1 → 9 members at
  3 TU and 0 → 111 gate firings, for −7.4 % CRPS and 2 → 25 calibrated cells. The declared clause
  "gate census not worse" fails, as in §12.
- **Against LinReg1** (the target): the tail is **smaller** (9 vs 15 members at 3 TU; 1 vs 5 below
  0.25×; 111 vs 1842 gate firings) and the calibration equal (25 vs 24 of 30), but the CRPS is
  **12 % worse** (not resolved at K = 19; the point estimate is the size of LinReg1's lead over
  LinReg7).
- 🔑 **So LinReg7_ar2 does not beat the target. It is a new point on S2′'s front, between LinReg1
  and LinReg7:** LinReg1's calibration, most of LinReg7's stability, and a CRPS 40 % of the way
  from LinReg7 back to LinReg1. The remaining gap is the **mean**: ridge at λ = 1 shrinks it, and
  a residual model cannot restore mean skill. The next cells therefore fill the λ gap between
  1e-2 and 1 with the AR on top (LinReg11 λ = 0.1, LinReg12 λ = 0.3; 13e).

### 13b′. The target on the mini-D6 itself: LinReg1, 46 selection ICs, M = 5, 1 TU

`D6mini_LinReg1` has the same ICs and member seeds as every `D6mini_*` run. Paired primary score
(90 % IC-block CI, block 3 ICs) and the calibration and tail on the same 215 members that end by 74 TU:

| A vs B = LinReg1 | A − B | 90 % CI | per band A − B (Z0 E0 Z7 E7 Z16 E16) | spread–skill in band / median (leads ≤ 1 TU) | Z[16,32] < 0.5× at 1 TU | gate firings |
|---|---|---|---|---|---|---|
| LinReg1 | — | — | — | 25/30, 1.10 | 14 (1 < 0.25×) | 0 |
| LinReg7 | **+16.1 %** (LinReg1 −13.9 % of LinReg7) | resolved | +.037 **−.012** +.035 +.033 +.037 +.037 | 2/30, 0.59 | 0 | 0 |
| LinReg7_ar1 | **+9.1 %** | [+0.0068, +0.0249] | +.018 **−.025** +.026 +.026 +.024 +.024 | 21/30, 1.14 | 16 | 19 |
| **LinReg7_ar2** | **+5.0 %** | [+0.0003, +0.0195] | +.015 **−.028** +.016 +.015 +.016 +.016 | 26/30, 1.13 | 11 (1) | 3 |

- **The target keeps the lead on CRPS by a resolved 5 %.** LinReg7_ar2 matches its calibration
  (26 vs 25 of 30) and its 1 TU tail (11 vs 14), as on the 3 TU set (§13b). It is a front point,
  not a win.
- 🔑 **E[0,6] is the exception, in every ridge cell.** Ridge helps E[0,6] and hurts the other five
  bands; the AR widens the E[0,6] gain (−0.012 → −0.028). The plan's band table already had "DDN
  beats LinReg1 on E[0,6]". Multi-output ridge solves each output row independently, so **λ can be
  chosen per QoI row** at no cost: LinReg1's rows where λ = 0 is best, and a ridge + AR row where
  ridge is best. The E[0,6] gain alone is worth −0.028/6 ≈ −0.005 on the primary score (≈ −2.7 %).
  The λ-gap runs (13e) give the per-band optimum.
- The 1 TU census in 13a said "LinReg7 has no tail"; LinReg1 on the same members has 14. The AR
  moves LinReg7 toward LinReg1's small-scale behaviour, not past it.

### 13c. Variants built this session

`exp_square_HIT/tools/lrs_ar_variant.jl` gained `2c`: **AR(2) with the residual's lag 1 exact**
(`ar2_ls_lag1`: φ1 = r1(1 − φ2), φ2 by least squares on the ACF at lags 2–20). The marginal variance
is matched as before.

| variant | kernel power AR / white Σ (full 6×6, as built) | one-step calibration xi_data/σ_ξ, six QoIs (1 = calibrated) |
|---|---|---|
| LinReg7_ar2 (§12) | 1.92–3.34 | 1.01 1.00 **0.62 0.72** 1.04 0.84 |
| **LinReg7_ar2c** | 1.89–3.29 | 1.04 1.00 **0.75 0.78** 1.06 0.96 |
| LinReg2_ar2 (λ = 1e-2) | **1.03–1.08** | 1.00 1.00 0.85 1.09 1.00 1.00 |
| LinReg2_ar2c | 1.03–1.07 | 1.00 1.00 0.93 0.97 1.00 1.00 |
| LinReg11_ar2 (λ = 0.1, new) | 1.18–1.45 | residual lag 1: 0.40 0.13 0.87 0.93 0.52 0.63 |
| LinReg12_ar2 (λ = 0.3, new) | 1.44–2.01 | residual lag 1: 0.59 0.26 0.92 0.95 0.67 0.76 |
| LinReg8_ar2 (λ = 10) | **2.87–6.78** | 0.90 0.95 0.57 0.62 0.80 0.85 |
| LinReg8_ar2c | 2.87–6.72 | 0.99 0.99 0.69 0.67 0.97 0.94 |

- The lag-1 constraint fixes the outer bands' one-step spread but only halves the middle bands'
  over-dispersion. The data's lag 2 (0.82 in Z[7,15]) sits below what a smooth AR(2) with lag 1 = 0.95
  can produce: there is a white "nugget" on top of the persistent part, which an AR(2) cannot carry
  without an extra (ARMA) term.
- **λ = 1e-2 barely colours the residual** (middle bands only, lag 1 0.76/0.83). The AR adds 3–8 %
  power, so LinReg2_ar2 should score as LinReg2. **λ = 10 colours everything** (poles 0.82–0.92), and
  the AR adds 3–7× the white power: the largest correction and the largest tail risk.
- Marginal spread is calibrated in every variant (sd model/resid 0.97–1.03).

**Check (b), the lag-1-exact AR(2) on the mini-D6: a null.** `LinReg7_ar2c` against `LinReg7_ar2`:
CRPS +0.00027 (+0.15 %), CI [−0.00075, +0.00097]. Per band ≤ 0.0006. Spread–skill 25/30 in band,
median 1.15 (ar2: 26/30, 1.13). The over-dispersed cells do not go away; they move (Z/E[7,15] at
leads 25 and 100: 1.27–1.33). Tail 12 vs 11 members at 1 TU; gate 7 vs 3. Against LinReg1: +5.1 %,
CI [+0.0002, +0.0198], as ar2. **The one-step innovation calibration does not drive the ensemble
score; `ar2_ls` stays the construction.**

### 13c′. Per-QoI λ: splicing coefficient rows (new tool)

`exp_square_HIT/tools/lrs_splice.jl <dst> <src_1> … <src_6>` takes row i of `c` from `src_i` and
refits the Gaussian noise (MLE mean and covariance) on the spliced residual. Because
`5_train_LinReg.jl`'s ridge solves one least-squares problem per output column, with the same design,
penalty and data scaling, this is **exactly** a ridge fit with a per-QoI λ. Only the noise couples
the rows. The training rows are rebuilt with `create_history`'s construction, and every run checks
that each source's stored `stoch_distr` is reproduced (LinReg1: 2.1e-16 / 2.3e-16; LinReg7:
1.5e-17 / 3.4e-16, |Δμ|/sd and |ΔΣ|/|Σ|).

First cell, from §13b′'s per-band read: **`Splice1_E0x7`** = LinReg1 with LinReg7's E[0,6] row, and
`Splice1_E0x7_ar2`. The AR fitted to the spliced residual is null on LinReg1's five rows (φ ≈ 0,
white at h = 5 as §10c found) and φ = (0.451, −0.047) on E[0,6], identical to LinReg7_ar2's E[0,6]
row. The deployed `LinReg` loads the file and warm-starts to 6e-15. Both are queued for the mini-D6.

### 13e. The λ gap with AR(2), mini-D6 (46 selection ICs, M = 5, 1 TU)

All paired with the same member seeds; tail = members with a QoI < 0.5× truth at 1 TU (215 members
ending by 74 TU); spread–skill = the 30 level cells at leads ≤ 1 TU.

| cell (λ) | vs **LinReg1**: A − B, 90 % CI | per band vs LinReg1 (Z0 E0 Z7 E7 Z16 E16) | vs LinReg7 | spread–skill in band / median | tail | gate |
|---|---|---|---|---|---|---|
| LinReg1 (0) | — | — | −13.9 % | 25/30, 1.10 | 14 | 0 |
| LinReg13_ar2 (0.03) | +1.71 %, [−0.0029, +0.0085], not resolved | +.003 −.016 +.006 +.003 +.011 +.011 | — | 29/30, 1.11 | 7 | 0 |
| LinReg11 (0.1), white noise | +4.79 %, [+0.0016, +0.0184], resolved | +.008 −.018 +.013 +.010 +.017 +.018 | — | 15/30, 0.80 | 5 | 0 |
| **LinReg11_ar2 (0.1)** | **+2.3 %**, [−0.0024, +0.0121], not resolved | +.002 **−.020** +.009 +.007 +.013 +.013 | −11.9 % | **30/30**, 1.11 | **6** | **0** |
| LinReg12_ar2 (0.3) | +3.05 %, [−0.0020, +0.0157], not resolved | +.004 **−.024** +.012 +.010 +.015 +.015 | — | 29/30, 1.09 | 8 | 0 |
| LinReg7_ar2 (1) | +5.0 %, [+0.0003, +0.0195] | +.015 **−.028** +.016 +.015 +.016 +.016 | −9.6 % | 26/30, 1.13 | 11 | 3 |
| LinReg7 (1) | +16.1 % | +.037 **−.012** +.035 +.033 +.037 +.037 | — | 2/30, 0.59 | 0 | 0 |

- 🔑 **LinReg11_ar2 is the first cell this project has found that is competitive with the target on
  every axis at once.** CRPS is not resolvably worse than LinReg1 (+2.3 %, CI contains 0). It has
  **all 30 cells calibrated** against LinReg1's 25, **less than half LinReg1's low-energy tail**
  (6 vs 14 members), and 0 gate firings. Against the plan's own test ("better calibration or stability
  at no loss of skill") it is a candidate. Whether "not resolvably worse" is "no loss" is exactly what
  the CI bounds: at most +0.012 (+7 %).
- The per-band column says where the remaining CRPS cost sits: **E[0,6] gains (−0.020), Z[0,6] is
  level, and the middle and small-scale bands lose 0.007–0.013.** That is the per-QoI λ split
  §13b′ predicted, now with a λ-dependence: at 0.1 the loss outside E[0,6] is half what it is at 1.
  A splice taking E[0,6] (and possibly Z[0,6]) from the ridge cell and the rest from LinReg1 is the
  obvious next cell (§13c′).
- **The AR residual is a resolved gain at λ = 0.1**, not only at λ = 1: LinReg11 (white) −
  LinReg11_ar2 = +2.4 %, CI [+0.0013, +0.0090], positive in every band. It also moves calibration
  from 15/30 (median 0.80, under-dispersed) to 30/30. Ridge + white noise is under-dispersed at
  every λ ≥ 0.1 measured here; ridge + AR(2) is not.
- **A single λ never passes LinReg1.** With LinReg13 (λ = 0.03) the curve is +1.7 / +2.3 / +3.05 /
  +5.0 % at λ = 0.03 / 0.1 / 0.3 / 1. It approaches LinReg1 from above as λ → 0, and every point
  has better calibration (29–30/30) and half the tail. Only a per-QoI λ (§13f) gets ahead.
- **The λ trend is monotone** over 0.1 → 0.3 → 1: CRPS against LinReg1 +2.3 → +3.05 → +5.0 %.
  E[0,6]'s gain grows with λ (−0.020 → −0.024 → −0.028) and the other bands' loss grows faster.
  LinReg12_ar2 − LinReg11_ar2 = +0.7 % (CI [−0.0014, +0.0049]). So the optimum of a *single* λ is
  at or below 0.1. **LinReg13 (λ = 0.03)** was appended to `4_setup_search.jl`, fitted and queued with
  `_ar2`: middle-band residual lag 1 0.82/0.89, AR power ×1.06–1.17.
- ⚠️ **Selection-block multiplicity.** About ten cells are now being compared on the same 46
  selection ICs, so whichever cell ends up best has an optimistically biased margin (winner's
  curse). The protection is plan §7's design: the finalist goes to the **confirmation block**
  (76–97 TU, untouched), scored once. No cell here is claimed as beating LinReg1 on selection-block
  evidence alone.

### 13f. Per-QoI λ splices on the mini-D6 (M = 5) — ahead of LinReg1 at M = 5, level at M = 10 (§13g)

| cell | vs **LinReg1**: A − B, 90 % CI | per band vs LinReg1 (Z0 E0 Z7 E7 Z16 E16) | spread–skill in band / median | tail | gate |
|---|---|---|---|---|---|
| LinReg1 | — | — | 25/30, 1.10 | 14 | 0 |
| LinReg11_ar2 (single λ = 0.1) | +2.3 %, [−0.0024, +0.0121] | +.002 −.020 +.009 +.007 +.013 +.013 | 30/30, 1.11 | 6 | 0 |
| Splice11_S16x1_ar2 (LinReg11, Z/E[16,32] rows from λ = 0) | +2.03 %, [−0.0030, +0.0114] | +.001 −.020 +.009 +.006 +.012 +.012 | 29/30, 1.09 | 6 | 0 |
| Splice1_E0x11_ar2 (E[0,6] row from λ = 0.1) | −1.56 %, [−0.0088, +0.0042] | −.005 −.018 +.002 +.003 +.001 +.001 | 30/30, 1.09 | 7 | 0 |
| **Splice1_E0x7_ar2** (LinReg1, E[0,6] row from λ = 1, + AR(2)) | **−2.34 %**, [−0.0110, +0.0030], not resolved | **−.007 −.025** +.002 +.003 +.002 +.001 | **30/30, 1.07** | **7** | **0** |
| Splice1_E0x7 (the same splice, **white** noise, no AR) | −0.81 %, [−0.0096, +0.0068] | −.008 −.017 +.004 +.004 +.004 +.005 | 23/30, 1.02 (E[0,6] 0.71–0.84) | **3** | 0 |
| Splice1_E0x8_ar2 (E[0,6] row from λ = 10) | −1.98 %, [−0.0114, +0.0046] | −.006 −.029 +.003 +.004 +.004 +.004 | 30/30, 1.10 | 7 | 0 |
| Splice1_Z0E0x7_ar2 (Z[0,6] **and** E[0,6] rows from λ = 1) | +2.02 %, [−0.0033, +0.0105]; **+4.5 % vs Splice1_E0x7_ar2, resolved** [+0.0024, +0.0126] | +.001 −.028 +.015 +.013 +.010 +.011 | 24/30, 1.13 | 6 | 0 |

- 🔑 **Splice1_E0x7_ar2 is the first cell ahead of LinReg1 on the point estimate of every axis at
  once**: CRPS −2.3 %, all 30 cells calibrated (against 25), half the low-energy tail (7 against 14
  members), no gate firings, no divergences. Against LinReg11_ar2 it is resolved: −4.5 %, CI
  [−0.0166, −0.0002].
- The per-band column is the design working: E[0,6] keeps the ridge + AR gain (−0.025), the four
  middle and small-scale bands are within +0.003 of LinReg1, and **Z[0,6] gains too (−0.007)** — the
  E[0,6] row changes the large-scale dynamics the Z[0,6] row sees.
- **The small-scale band's CRPS is not set by its own row.** Giving LinReg11 back LinReg1's
  Z/E[16,32] rows changes nothing (−0.27 % against LinReg11_ar2, per band ≤ 0.001; the small-scale
  loss stays +0.012). That loss follows the λ = 0.1 **middle-band** rows: the 16–32 band is slaved
  to the dynamics below it. So a splice keeps LinReg1's middle rows, and only the large-scale
  E[0,6] row is a free choice. **The E[0,6]-λ scan: λ = 0.1 → −1.56 %, λ = 1 → −2.34 %, λ = 10 → −1.98 %**
  against LinReg1. The neighbours differ from λ = 1 by +0.8 % and +0.4 % (neither resolved). At
  λ = 10 the E[0,6] band itself still improves (−0.029), but its larger AR noise (E[0,6] residual
  2.3× LinReg7's variance, lag 1 0.71) leaks into the other five bands (+0.003–0.004). **λ = 1 is
  the E[0,6] optimum on this grid.**
- **Both parts of the lead cell carry.** The ridge row alone (white noise) gives −0.8 %. The AR
  gives a further −1.6 % (Splice1_E0x7 − Splice1_E0x7_ar2 = +0.0026, CI [−0.0008, +0.0053]) and
  **fixes the calibration**: without it the E[0,6] row is under-dispersed (0.71–0.84, LinReg7's
  signature, §10h), 23/30 in band; with it 30/30. The white splice has the smallest tail measured
  (3 members); the AR brings it to 7, still half of LinReg1's 14.
- **Only the E[0,6] row should come from ridge.** Taking Z[0,6] from λ = 1 as well costs a
  resolved 4.5 %: that row's residual is persistent (AR poles 0.86 / 0.42), and its noise drives
  the middle bands (+0.010–0.013) and loses Z[0,6]'s own gain. Calibration falls to 24/30. Z[0,6]
  in the lead cell gains *through* the E[0,6] row, not through its own.
- The CRPS gain is not resolved at K = 46, M = 5 (CI upper bound +0.003, +1.8 %). Two checks are
  queued: the 3 TU run on the full D6's 19 selection ICs × 10 members (a second estimate at twice
  M, with the 3 TU tail), and the plain splice `Splice1_E0x7` (how much is the row, how much is the
  AR). `Splice1_E0x8_ar2` (E[0,6] from λ = 10; AR power ×4) tests whether E[0,6]'s optimum is
  higher still.

### 13g. The lead splice at 3 TU on the full D6's 19 ICs × 10 — the lead is not confirmed

`D6sel3_Splice1_E0x7_ar2`, exactly as §13b (odd ordinals 89–125, M = 10, the full D6's seeds),
paired with `D6_LinReg1` / `D6_LinReg7` on the same members.

| | vs LinReg1 | vs LinReg7 | spread–skill, leads ≤ 1 TU | Z[16,32] < 0.5× at 3 TU (< 0.25×) | gate firings |
|---|---|---|---|---|---|
| LinReg1 | — | — | 24/30 | 13 (5) | 1842 |
| LinReg7_ar2 (§13b) | +12.2 %, [−0.0018, +0.0452] | −7.4 % | 25/30 | 9 (1) | 111 |
| **Splice1_E0x7_ar2** | **+4.37 %**, [−0.0027, +0.0162], not resolved | **−13.8 %**, resolved | **27/30** | 12 (1) | 192 |

Per band vs LinReg1: +.007 **+.016** +.007 +.009 +.004 +.004 — **E[0,6], the band that gained on the
mini-D6 (−0.025), is here the band that loses most.**

**Why the two views disagree: sampling, not a defect.**
- The 19 ICs are the odd-ordinal half of the mini-D6's 46. Scoring the mini-D6 runs (M = 5)
  on exactly those 19 ICs (`D6_T_MIN=52.5 D6_T_MAX=70.75 D6_STRIDE=2`):

  | splice − LinReg1 | 46 ICs, M = 5 | same 19 ICs, M = 5 | same 19 ICs, M = 10 (3 TU runs) |
  |---|---|---|---|
  | Splice1_E0x7_ar2 | −2.3 % | +1.3 % [−0.0100, +0.0113] | +4.4 % |
  | LinReg7_ar2 | +5.0 % | +8.9 % [−0.0043, +0.0374] | +12.2 % |

  About 3.5 points is the IC subset: those 19 ICs favour LinReg1. About 3 points is members 6–10:
  adding them moves LinReg1's score 0.1850 → 0.1789, while the two AR cells move by ≤ 0.0007
  (0.1873 → 0.1867, 0.2013 → 0.2006).
- It is not hardware. The Snellius `D6_LinReg1` and the desktop `D6mini_LinReg1` make the same draws:
  dQ agrees to 3.2e-9 over the 95 shared members that end by 74 TU (`m0c_ar_online.jl --vs-full`).
- 🔑 **Honest reading.** On CRPS, Splice1_E0x7_ar2 is **level with LinReg1 to within about ±4 %**. The
  three estimates span −2.3 … +4.4 %, and none is resolved. It is ahead on calibration (30/30 vs 25/30
  mini; 27/30 vs 24/30 at 3 TU) and on stability (1 TU tail 7 vs 14; 3 TU gate firings 192 vs 1842;
  < 0.25× members 1 vs 5). That is plan §2's "better calibration and stability at no resolvable loss
  of skill". It is **not** "beats LinReg1 on skill".
- **The decisive test: M = 10 on all 46 selection ICs** (`D6mini10_*`; members 1–5 hard-linked from
  the M = 5 runs, 6–10 new, same seed rule):

  | | CRPS | vs LinReg1 (90 % CI) | per band vs LinReg1 | spread–skill in band / median | tail at 1 TU (of 430) | gate |
  |---|---|---|---|---|---|---|
  | LinReg1 | 0.17592 | — | — | 24/30, 1.06 | 22 | 26 |
  | **Splice1_E0x7_ar2** | 0.17588 | **−0.02 %**, [−0.0072, +0.0075] | +.000 −.012 +.004 +.005 +.002 +.001 | **30/30, 1.03** | **13** | **14** |

  🔑 **Verdict on the selection block: level with LinReg1 on skill (a dead heat, CI ±4.2 %), ahead
  on calibration (30 vs 24 of 30) and stability (tail 13 vs 22, gate 14 vs 26).** That is plan §2's
  "better calibration and stability at no loss of skill", not "beats LinReg1 on skill". The
  mini-D6's −2.3 % at M = 5 was member noise. **This is the finalist for the confirmation block.**

### 13h. M0ᵛ: the LSTM noise scale is a resolved gain over its matched linear model — on a weak mean

Mini-D6 (46 ICs, M = 5), `D6_CLOSURE=lstm`, gate parity with LinReg. `r3_lin_sd_h2` = frozen
least-squares skip at h = 2 + an LSTM-driven state-dependent noise scale; `r2_lin_const_h2` = the
same skip + constant correlated η (the matched M0). Both are fitted on 1–10 TU (§7d).

| | vs r2_lin_const_h2 | vs LinReg1 | per band vs matched M0 | spread–skill / median | tail | gate |
|---|---|---|---|---|---|---|
| r2_lin_const_h2 (M0, h = 2) | — | +30.1 %, resolved | — | 16/30, 0.81 | 0 | 0 |
| **r3_lin_sd_h2 (M0ᵛ)** | **−8.9 %**, [−0.0292, −0.0129], resolved | +18.5 %, resolved | −.037 −.024 −.015 −.018 −.013 −.012 | 17/30, 0.82 | 0 | 0 |

- 🔑 **First resolved gain from a nonlinear component in this project**: the state-dependent noise
  scale (lever L2) improves on its matched linear-plus-constant-noise model by 8.9 % in every
  band, with no stability cost (no tail, no gate firings).
- **But on the wrong mean**: the h = 2, 1–10 TU skip is 30 % behind LinReg1 (h = 5), and both h = 2
  cells are under-dispersed (median 0.81–0.82). The gain does not transfer by itself.
- **Next cell: M0ᵛ on the lead mean** — the LSTM scale on LinReg1's h = 5 mean (or the splice's),
  fitted on the same 1–10 TU, deployed through `D6_CLOSURE=lstm`. It needs a skip seeded from a
  `LinReg.jld2` rather than refitted, or an h = 5 refit that reproduces LinReg1 (λ = 0 least squares,
  same rows: the same map up to round-off).

### 13i. Paper 3's per-QoI penalty (Rik, 2026-09-29)

Paper 3 rescales the ridge penalty per QoI: column i of C uses **λ_i = λ (σ_i/σ_1)²**, with σ_i the
sd of the scaled correction, and quotes the base λ. It is now `lambda_scaling = :paper3` in
`5_train_LinReg.jl` (default `:none`). There σ_i is taken on the fit's own rows as the target row
minus the predictor row `q*`, and each column gets one exact ridge solve with its λ_i.
`4_setup_search.jl` builds cells by splatting the cell NamedTuple, which is identical field for
field for the old two-field cells; cells 1–13 were re-checked equal.

On R1's 1–10 TU rows: σ = 0.0173 0.0248 0.0084 0.0104 0.0518 0.0369, so the multipliers are
**1 / 2.06 / 0.23 / 0.36 / 9.0 / 4.6**. The middle bands get the least ridge, E[0,6] about twice
Z[0,6]'s, and the small scales the most. That is the direction §13f found by hand. The Z[0,6] row
of each paper-3 cell equals the single-λ fit at the same base λ to 3e-15 (LinReg14/15/16 against
LinReg13/11/12), which checks the per-column solve.

| cell | base λ | λ_i (Z0 E0 Z7 E7 Z16 E16) | AR power ×, as built |
|---|---|---|---|
| LinReg14 | 0.03 | 0.030 0.062 0.007 0.011 0.270 0.137 | 1.15–1.23 |
| LinReg15 | 0.1 | 0.100 0.206 0.023 0.036 0.899 0.456 | 1.38–1.61 |
| LinReg16 | 0.3 | 0.300 0.618 0.070 0.108 2.70 1.37 | 1.80–2.27 |

⚠️ Paper 3's rule gives Z[0,6] the base λ. §13f found Z[0,6] best at λ = 0, so the rule may cost
there at the larger base λ. Each `_ar2` cell is run at **M = 10 on all 46 selection ICs**, against
`D6mini10_LinReg1` and the finalist `D6mini10_Splice1_E0x7_ar2`.

| cell (M = 10, 46 ICs) | vs LinReg1 | vs finalist | per band vs LinReg1 (Z0 E0 Z7 E7 Z16 E16) | spread–skill / median | tail (of 430) | gate |
|---|---|---|---|---|---|---|
| LinReg1 | — | +0.02 % | — | 24/30, 1.06 | 22 | 26 |
| Splice1_E0x7_ar2 (finalist) | −0.02 %, [−0.0072, +0.0075] | — | +.000 −.012 +.004 +.005 +.002 +.001 | **30/30**, 1.03 | 13 | 14 |
| LinReg14_ar2 (paper 3, base 0.03) | +0.79 %, [−0.0054, +0.0100] | +0.81 %, [−0.0077, +0.0113] | −.000 **−.010** +.003 +.001 +.008 +.007 | 22/30, 1.12 | 15 | 23 |
| LinReg15_ar2 (paper 3, base 0.1) | +2.39 %, [−0.0035, +0.0150] | +2.41 %, [−0.0054, +0.0155] | +.004 **−.011** +.007 +.005 +.010 +.010 | 25/30, 1.08 | 12 | 9 |
| LinReg16_ar2 (paper 3, base 0.3) | +4.02 %, [−0.0004, +0.0180] | +4.04 %, [−0.0011, +0.0170] | +.011 **−.014** +.012 +.010 +.012 +.012 | 28/30, 1.09 | 11 | 3 |

- At base 0.1 the rule gets E[0,6] right (−0.011, as the finalist's −0.012), but it puts
  λ = 0.1 on Z[0,6] and 0.02–0.04 on the middle rows. Those rows cost 0.004–0.007 each, and the
  small-scale bands follow them (+0.010; §13f). Not resolved against either reference.
- At base 0.03 the rule is level with LinReg1 on skill (+0.8 %; Z[0,6] and the middle bands level,
  E[0,6] −0.010), but calibration and stability fall back toward LinReg1's (22/30, tail 15, gate 23).
  The small-scale bands still lose (+0.007) at λ_i 0.27 / 0.14 on their own rows. **Neither base λ
  reproduces the finalist's combination** of LinReg1's skill *and* 30/30 calibration. That needs
  E[0,6] alone at λ ≈ 1 with its AR, and λ = 0 everywhere else, i.e. a multiplier profile paper 3's
  σ-rule does not produce (it ranks Z[16,32] above E[0,6]).
- **The base-λ scan is a clean one-parameter trade-off**: base 0.03 / 0.1 / 0.3 gives CRPS +0.8 /
  +2.4 / +4.0 % against calibration 22 / 25 / 28 of 30, tail 15 / 12 / 11 and gate 23 / 9 / 3. Every
  point is dominated by the finalist (−0.02 %, 30/30, 13, 14). **Verdict on paper 3's rule: it is
  the right idea (per-QoI λ) with the wrong profile for this testbed.** The profile that works is
  "ridge on E[0,6] only".

### 13j. M0ᵛ on the finalist's mean — worse, stopped early (2026-09-29)

**Setup.** `m4_diag_fit.jl` gained `RIKFLOW_D_SKIP_FROM=<TO_LRS model>`. It seeds the frozen skip
from a deployed LinReg's mean, translated into the fit's scaled-dQ coordinates by least squares on
that model's own predictions over the training rows. This is exact: residual 4e-13 for
`Splice1_E0x7`, 6e-13 for LinReg1. Fits (h = 5, 1–10 TU, held out 52–74 TU, `:lstm` +
`EMISSION=state_dependent`, `SEEDHEAD=1`), in `TO_LSTM/diag/`:

| fit | mean | trained | held-out NLL / step (linear + constant η) |
|---|---|---|---|
| `m0v_fin_sd` | Splice1_E0x7 | LSTM + head | −7.546 (−6.934) |
| `m0v_fin_const` | Splice1_E0x7 | head only; LSTM frozen at its random init | −7.556 (−6.934) |
| `m0v_lr1_sd` | LinReg1 | LSTM + head | −8.233 (−7.580) |

All three early-stop at update 24–30 (the known fast overfit). The state-dependent head gains
≈ +0.6 nats/step over a constant η. **Training the LSTM adds nothing over its random
initialisation** (sd vs const). The "const" fit is therefore not a constant-noise control: a frozen
random LSTM still feeds the head.

**Online, partial** (`m0v_fin_sd`, M = 10, the first 12 of 46 selection ICs, t 52.25–57.5 TU; the
run was stopped at Rik's decision after this read):

| vs | A − B | 90 % CI | per band (Z0 E0 Z7 E7 Z16 E16) |
|---|---|---|---|
| finalist Splice1_E0x7_ar2 | **+12.7 %** | [+0.0048, +0.0353] | +.025 **+.044** +.011 +.015 +.009 +.003 |
| LinReg1 | **+12.2 %** | [+0.0048, +0.0386] | +.024 +.022 +.016 +.021 +.014 +.007 |

Spread–skill 19/30 in band, median 0.88: **under-dispersed**, worst in E[0,6] (0.57–0.98) and in
the small-scale bands at short leads (0.56–0.67).

**Reading.** The one-step NLL gain did not carry online, again (plan §25: the best one-step
likelihood has repeatedly been the wrong online selector). Two causes are visible:
- a head fitted by early-stopped one-step likelihood under-states the multi-step spread;
- the white head drops the AR(2) colour the E[0,6] ridge row needs (§13f: the white splice's E[0,6]
  was also under-dispersed, 0.71–0.84).

`m0v_lr1_sd` was not run online (the same head, the same training). **If M0ᵛ is pursued**, the
head must change, not the number of runs:
- (a) keep the AR(2) and let the LSTM scale only its innovation; or
- (b) train the head on a multi-step / ensemble (CRPS) objective.

§13h's −8.9 % was against an h = 2 constant-η model whose own spread was too small (0.81). The
state-dependent scale helps a badly calibrated base; it does not help a calibrated one.

### 13d. M3ᶠ with memory — a null (the open item of §11e)

An `:lstm` recurrence over a W = 10 window of the same h = 2 regressor, on the frozen λ = 0 skip, with
the constant seeded head; 1–50 TU, held out 52–74 TU (`m4_window_fit.jl`, `p4/m3fmem_lstm_l0_*`):

| fit | updates | best iterate | held loss | CRPS | ‖g‖/‖resid‖ |
|---|---|---|---|---|---|
| LR 1e-2, WD 1e-2, seed 1 | 17 300 | **update 0** | 0.2098 (= M0) | 0.10117 (+0.00 %) | 0.000 |
| LR 3e-3, WD 0, seed 1 | 10 700 | **update 0** | 0.2098 (= M0) | 0.10117 (+0.00 %) | 0.000 |

The held-out loss never goes below the linear floor at any checkpoint (best held-out iterate 0.210).
Together with §11a's feed-forward null and §7c (the old +3.4 % was h = 1 against an h = 1 floor, and
one extra lag gives the same), **L1 is closed at this data volume: neither nonlinearity nor recurrent
memory improves on least squares at h = 2.** The only mean gain on record is linear, from stacking
10 lags (0.2074, −1.1 %).

## 14. R2: one linear model, two code paths — the premise was wrong, the control is built (2026-10-06, laptop)

Implementation testing (`paper/todo.md` R2), not a result (restart, 2026-10-06). **Question:** the
"same" h = 5, λ = 0 linear model ran −6 to −9 % low in the LinReg path and +1.0 to +2.3 sd high in
the network path (§7d point 5). Which is the implementation's fault?

**R2-0, one metric** (`analysis/r2_bias.jl`): mean offset of the level in HF-reference sd (vs its
100 TU mean, as `m4_online_moments.jl`). LinReg1's five R2 long runs: **−0.18 to −0.54 sd over
0–20 TU** (the §7d window), −0.16 to −0.53 over 0–100 TU, every replica and QoI. Against §7d's
+1.0 to +2.3 sd the gap is real: ~1.5–2.5 sd, opposite sign. (Tracked record vs HF reference:
< 0.7 % of an sd apart, so the reference choice is immaterial.)

**R2-1:** the deployed `TO_LRS/LinReg1` IS the exact Float64 λ = 0 fit — refit coefficients 4.9e-11
relative (below cond·eps), training SSE equal to 4e-15 (`analysis/r2_offline.jl`; as #63 already
found on 2026-09-16; todo.md's "round-off-regularised" premise misread #63, which is about the
pre-R2 archive).

🔴 **The two paths never ran the same model.** `m4_linear_eta.jl` (the §7d `rdg_h5_l0`) refits on
the first 80 % of the rows, **1–8.2 TU**, not 1–10 TU. Offline, one step, teacher-forced, in
sd(dQ) (`r2_offline.jl`):

| change from the deployed LinReg1 | mean shift | rms |
|---|---|---|
| refit on 1–8.2 TU (Float64) | 2e-5 to 6e-3 | 5e-3 to 5e-2 |
| Float32 evaluation, network-path style (x, coefficients, product) | ~1e-6 | 2e-5 to 2e-4 |

The two windows' coefficients differ by **83 % (Frobenius)** while their one-step predictions agree
to 0.5–5 %: cond(X) = 1.9e6, and the λ = 0 map's near-null directions are set by which rows are in
the fit. A closed-loop bias that depends on those directions can differ between the two fits; the
one-step numbers cannot say whether it does.

⚠️ **The LinReg path is not pure Float64 either.** In `get_next_item_timeseries(::LinReg, …)`,
`pred = draw_eta(…) .|> Float32`, so `pred[…] += c * data` stores the scaled level in Float32 before
`scale_output` (~1e-5 sd(dQ) per step). `closures.tex`'s "differs … in its floating-point
precision" needs that qualification.

**The control (`tools/m4_control.jl`, `TO_LSTM/diag/control_LinReg1/StochLSTM_seed1.jld2`).**
LinReg1's map translated in closed form into the network path's scaled-dQ regression (no refit;
residual **3.1e-12 sd(dQ)** over all 39 995 rows), `arch = :lstm` with `V1 = 0` (LSTM off), a
`:constant` head equal to LinReg1's own MVG Σ (checked to 1e-16 against the MLE covariance of its
training residuals; MVG mean 1.5e-15), weights Float32, cell `StochLSTM2` (index 2). **GATE 2 on the
file as deployed:** Σ to 1.3e-6; the real `StochLSTM` closure (`stochastic = false`), replayed 100
recorded steps from 400 starts per window, against LinReg1's mean on the same history: rms
**2e-5 to 1.4e-4 sd(dQ)**, max 7e-4, mean ≤ 1e-5, on 1–10 and 10–100 TU — Float32 round-off. PASS.

**Card (declared before the runs, Rik 2026-10-06):** one arm settles R2 — the Float32 control,
5 × 100 TU on Snellius, against LinReg1's five R2 long runs (same IC, same forcing). **Pass:** in
0–20 and 0–100 TU and in every QoI, the 5-replica mean offset has LinReg1's sign and the replica
ranges overlap (`r2_bias.jl` evaluates it). Pass → the implementation is cleared and §7d's
discrepancy belongs to the 1–8.2 TU refit (by elimination; pilot, not quoted). Fail → add the
Float64 control (needs a precision switch in `12_online_StochLSTM.jl`). ⚠️ The rule is coarse:
LinReg7 (−0.25 sd mean) passes it against LinReg1 (−0.37 sd). It catches R2's sign flip, not a
0.1 sd shift; R2-5 (the control's full hindcast) is the fine check.

**Runs (Snellius, checkout `conditional-density_time-series` @ `1b3fb354`).** Smoke 27655353 (1 TU,
replica 1): completed; warm-up dQ bit-identical to the record, finite, gate 0/300, and the level over
the warm-up bit-identical to LinReg1's replica 1 (same IC, forcing, solver). Production: 5 × 100 TU,
jobs 27655506–09, 27655511 (`run_online.sh lstm 2 <r>`, `RIKFLOW_M4_MODEL_DIR=…/control_LinReg1`,
IC from the tracked record, as LinReg1's R2 runs). ~0.01 s/step.

**Result (2026-10-06): ✅ PASS — R2 is resolved; the second implementation is cleared.** `r2_bias.jl`, 5 replicas each, mean offset in reference sd:

| | 0–20 TU | 0–100 TU |
|---|---|---|
| LinReg1, LinReg path | −0.34 to −0.41 | −0.31 to −0.41 |
| control, network path (Float32) | −0.26 to −0.34 | −0.29 to −0.39 |

Same sign and overlapping replica ranges in every QoI and both windows; over 100 TU the means agree to ~0.02 sd (ratio of means −4 to −12 % per replica, as LinReg1's). All 10 runs complete (40 000 steps) and finite; gate fired on 0.80–1.45 % of steps (control) vs 0.40–1.84 % (LinReg1). So §7d's +1 to +2.3 sd belonged to the 1–8.2 TU refit, not to the code path (by elimination; pilot, not quoted). Network closures deploy at Float32 as they are. Still open: R2-5, the control's full hindcast (= C0), when the network path is run. Cost: 5 × 7:40 on H100 = ~125 SBU.

**Reproduce**
```bash
# from lib/RikFlow
julia --startup-file=no --project=. analysis/r2_offline.jl                    # R2-1 + the offline table
julia --startup-file=no --project=training exp_square_HIT/tools/m4_control.jl  # build + GATE 2 (~1 min)
julia --project=analysis analysis/r2_bias.jl TO_LRS/LinReg1 TO_LSTM/diag/control_LinReg1   # R2-0 / the pass rule
```

## 15. Paper Secs. 4 and 5: the baselines and the residual colour (2026-10-06, laptop)

Paper numbers (the baselines are reused, Rik 2026-10-06; Sec. 5 is offline). Scripts:
`analysis/score_d6.jl --compare`, `analysis/baseline_extras.jl`, `analysis/colour_tables.jl`,
`analysis/tint_rule.jl`; figures (2026-10-07) `analysis/plot_paper_secs45.jl` -> `paper/figs/`, which
reprints the quoted numbers (all match). Hindcast: policy A, the 87 ICs all three baselines keep
(`D6_EXCLUDE_ICS=170,197,313`), M = 10.

**Table 4.1** (`--compare`; LinReg1 = B in every pair):

| | CRPS_0.5 | CRPS_all | norm. error | calibrated (reference) | flat (reference) |
|---|---|---|---|---|---|
| LinReg1 | 0.198 | 0.276 | 0.496 | 27 (35.6) | 23 (32.3) |
| LinReg7 | 0.235 | 0.309 | 0.510 | 5 (35.7) | 1 (32.5) |
| DDN | 0.526 | 0.577 | 0.846 | 4 (35.1) | 0 (32.2) |

Paired against LinReg1: LinReg7 CRPS_0.5 +18.4 % [+11.3, +25.9 %], count −22 [−27, −14],
normalized error +0.014 [−0.003, +0.033] (not resolved); DDN CRPS_0.5 +165 % [+149, +185 %], count
−23 [−27, −15], normalized error +0.350 [+0.314, +0.388].

**Hindcast bias of the ensemble mean by lead**, reference sd, mean over QoIs (range):
LinReg1 0.00 at 25 steps, −0.02 at 50, −0.10 at 100, −0.13 at 200, −0.21 at 400, −0.29 at 1000
(−0.27 to −0.32); LinReg7 −0.00 / −0.03 / −0.12 / −0.18 / −0.20 / −0.26; DDN −0.04 / −0.06 / −0.14 /
−0.33 / −0.31 / −0.50 (small scales −0.8 at 1000). Long-run level for comparison: LinReg1 −0.37 sd
(§14, 0–100 TU).

**Long-run bias per 10 TU block** (vs the reference over the same block, % of its mean, mean over 5
runs, range over QoIs): LinReg1 low in every block, from [−3.7, +0.1] to [−15.2, −9.2] %, already
[−6.8, −4.8] % in 0–10 TU, no trend; LinReg7 from [−0.6, +0.5] to [−12.3, −7.6] %; DDN [−30, +1.8] %.
The offset is reached within the first block and then varies with the block, not with time.

**LinReg1's residual, teacher-forced on the tracked record:** training 1–10 TU mean 0, sd = fitted
(by construction); held out 10–100 TU mean −0.016 to +0.024 fitted sd, sd 1.03–1.07 × fitted.

**Correction ACF in the long runs vs the tracked record (lags 1–200, dQ from step 101).**
⚠️ Corrected 2026-10-07 (`plot_paper_secs45.jl dqacf`, per run): the first version said "LinReg1
within 0.17 (E[0,6]), ≤ 0.11 in the other five", which is wrong in Z[7,15] and hid one run.
- LinReg1, max |run − record| over lags, per run: Z[0,6] 0.07–0.11, E[0,6] 0.06–0.09, Z[7,15]
  0.17–0.20, E[7,15] 0.10–0.16, Z[16,32] 0.07–0.18, E[16,32] 0.06–0.16 (runs 1, 2, 3, 5). For the mean
  of the 5 runs: 0.06 / 0.17 / 0.17 / 0.11 / 0.10 / 0.08. In Z[7,15] every run is more persistent
  than the record at lags 20–100 (gap +0.05 to +0.20).
- 🔑 **Replica 4's E[0,6] is one event**: dQ alternates in sign for ~12 steps at 36.26–36.30 TU, up to
  156 sd of the rest of the run, while Z[16,32] = 270 (reference minimum 721) and the guard fires at
  36.2275, 36.255, 36.26 and 36.30 TU. It alone sets that run's lag-1 to −0.18 (and the 5-run mean
  to 0.57); without ±1 TU around it the run gives 0.76, the other four 0.76, the record 0.74. The
  sign flips are not the guard's zero steps (lag-1 over ungated pairs in 30–40 TU: −0.62).
- LinReg7's lag 1 in the middle band is 0.06–0.11 per run against 0.98 (gap 0.88–0.90): a white
  component carries most of the variance.
(The pilot's "≤ 0.07 at every lag" of §10g was the hindcast at lags 1/2/5/20 on 63 ICs.)

**Colour tables** (`colour_tables.jl`; refits equal the deployed LinReg1/2/6/7/8 to ≤ 5e-11; paper
3's multipliers 1 / 2.060 / 0.234 / 0.359 / 8.993 / 4.558, = the desktop's stored values). ρ1 Z / E
per band, training || 10–100 TU; LRV = 1 + 2 Σ_{k≤200} ρ_k:

| mean model | [0,6] | [7,15] | [16,32] | LRV training (range) | LRV 10–100 TU (range) |
|---|---|---|---|---|---|
| q*^n (residual = dQ) | 0.96/0.75 ‖ 0.96/0.74 | 0.98/0.99 ‖ same | 1.00/1.00 ‖ same | 10.5–220 | 6.2–217 |
| h = 1, λ = 0 | 0.09/0.03 ‖ 0.13/0.05 | 0.76/0.86 ‖ same | 0.01/0.21 ‖ 0.02/0.20 | 0.5–3.4 | 2.1–4.3 |
| h = 2, λ = 0 | ≈0 ‖ 0.03/0.02 | 0.30/0.18 ‖ 0.29/0.18 | ≈0/0.06 ‖ ≈0/0.04 | 0.6–3.6 | 1.9–3.9 |
| h = 5, λ = 0 (LinReg1) | ≈0 ‖ 0.04/0.02 | ≈0 ‖ ≈0 | ≈0 ‖ ≈0 | 0.6–1.2 | 1.2–1.9 |
| h = 7, λ = 0 | ≈0 ‖ 0.04/0.02 | ≈0 ‖ ≈0 | ≈0 ‖ ≈0 | 0.6–1.3 | 1.4–1.9 |
| λ = 1e-4 | ≈0 ‖ 0.04/0.02 | 0.20/0.21 ‖ 0.19/0.21 | 0.01/0.03 ‖ ≈0/0.02 | 0.5–1.5 | 1.5–3.1 |
| λ = 1e-2 | 0.10/0.02 ‖ 0.13/0.04 | 0.76/0.84 ‖ 0.75/0.84 | 0.19/0.30 ‖ 0.19/0.28 | 0.5–3.4 | 1.9–9.2 |
| λ = 0.1 | 0.39/0.12 ‖ 0.41/0.15 | 0.87/0.93 ‖ same | 0.52/0.63 ‖ 0.52/0.62 | 1.0–7.6 | 2.5–17.5 |
| λ = 1 (LinReg7) | 0.77/0.44 ‖ 0.78/0.45 | 0.95/0.97 ‖ same | 0.81/0.85 ‖ same | 2.2–27 | 3.6–30 |
| λ = 10 | 0.94/0.70 ‖ 0.94/0.71 | 0.98/0.98 ‖ 0.98/0.99 | 0.94/0.95 ‖ 0.95/0.95 | 4.1–55 | 5.0–47 |
| paper 3, 0.03 | 0.20/0.08 ‖ 0.23/0.11 | 0.74/0.84 ‖ 0.73/0.84 | 0.66/0.67 ‖ 0.66/0.66 | 0.5–11.2 | 2.3–13.6 |
| paper 3, 0.3 | 0.59/0.37 ‖ 0.61/0.38 | 0.86/0.93 ‖ same | 0.89/0.87 ‖ same | 1.8–42.8 | 3.3–34.9 |
| LinReg^E 0.1 / 1 / 10 (E[0,6]) | E: 0.12 / 0.44 / 0.70 ‖ 0.15 / 0.45 / 0.71; other five = LinReg1 | | | E: 1.0 / 2.2 / 4.1 | E: 2.5 / 3.6 / 5.0 |

LRV per band (training): paper 3 at 0.03 gives 0.5/0.9 | 2.8/3.5 | **11.2**/2.7 — by ρ1 the middle
band is the most coloured, by LRV Z[16,32]. Residual sd, LinReg7 / LinReg1 (training): 1.85 / 1.16 /
7.93 / 11.49 / 1.99 / 2.84. **h = 7 vs h = 5**, one-step RMSE / sd(dQ) on 8.2–10 TU (fits on
1–8.2 TU): within 1 % in every QoI (E[0,6] 0.5818 vs 0.5819, Z[7,15] 0.1015 vs 0.1005 the largest change). **On Sec. 5's split** (2026-10-30, Rik: fits on 1-10 TU, error on 10-100 TU; `colour_tables.jl` prints it): h = 7 / h = 5 one-step RMSE 1.0047 1.0054 0.9994 0.9974 1.0037 1.0026 (within 0.6 %, worse in four QoIs); in-sample on 1-10 TU 0.987-0.995 (nested fits: can only fall). Each QoI's share of LinReg1's squared error on 8.2-10 TU, in units of sd(dQ) (net_sweep.jl's 1/2 SE; half the sum 0.2048 = its 0.2050): E[0,6] 82.7 %, Z[0,6] 11.7 %, middle and small 5.6 % (paper step 3a, "about 80 %").

**Recheck of the Sec. 4 hindcast claims on the 87 paired ICs** (2026-10-06, score_d6.jl functions,
`rank_histogram_by_lead` with `Xoshiro(SEED)`): median spread–skill ratio LinReg1 0.98, LinReg7
**0.58** (the draft's 0.56 was an earlier IC set), DDN 0.40; U-shaped cells (convexity CI > 0)
LinReg7 31, DDN 35, LinReg1 0; LinReg1 flat cells by lead 25…1000 = 4, 6, 4, 4, 5, 0 and cap-shaped
6 of 6 at 1000; resolved positive slope 11 / 20 / 25 cells (LinReg1 / LinReg7 / DDN), negative 2 / 4
/ 0; DDN normalized error Z/E[16,32] by lead 0.89/0.70, 1.36/1.08, 1.89/1.50, 1.67/1.35, 1.91/1.63,
1.57/1.33 (worse than climatology from lead 50 on, not at lead 25).

## 16. The AR(2) fit constrained to poles with a non-negative real part (2026-10-07, laptop)

🔒 **Rik, 2026-10-07: the rule for every AR(2) closure** ("make it the rule"; decided before any
round-1 hindcast, on the offline evidence below). Fit: `ar2_ls(racf; L = 20, nonneg = true)` in
`m0c_checks.jl` = Eq. (ACF fit) restricted to φ1 ≥ 0, φ2 ≤ 0 (⇔ both poles with real part ≥ 0: no
step-to-step alternating component, no oscillation faster than 4 steps), plus a 1e-4 line search on
φ2 = 0 (the refinement stalled short of the edge on a persistent synthetic ACF). Builder:
`lrs_ar_variant.jl <src> 2n` → `<src>_ar2n`. Tests V82 (`test_round1.jl`). Default `nonneg = false`
leaves every earlier fit bit-identical.

**Why.** The unconstrained fit (§12b) has a **negative real pole** where φ2 > 0: LinReg7 Z[0,6]
0.862 / −0.416 and Z[16,32] 0.876 / −0.487 (§12b listed moduli only); also paper 3's rule, Z[0,6] and
Z[16,32] at both bases. Evidence on the training window (1–10 TU), all offline:
- the residual does not alternate: LinReg7's ACF at lags 1–6 is 0.77 0.59 0.49 0.42 0.36 0.32 (Z[0,6])
  and 0.81 0.58 0.45 0.37 0.33 0.30 (Z[16,32]);
- the tracked correction dQ has lag-1 ACF 0.96 0.75 0.98 0.99 1.00 1.00 and a variance share above
  f = 1/4 of 0.013 0.090 0.0007 0.0003 0.0013 0.0014; two steps = 0.005 TU;
- variance share above f = 1/4 (AR spectrum vs residual periodogram), where the constraint binds:

| closure, QoI | residual | unconstrained | constrained |
|---|---|---|---|
| LinReg7 Z[0,6] | 0.085 | 0.141 | 0.056 |
| LinReg7 Z[16,32] | 0.053 | 0.150 | 0.051 |
| paper 3, 0.03, Z[0,6] | 0.384 | 0.377 | 0.357 |
| paper 3, 0.03, Z[16,32] | 0.113 | 0.163 | 0.136 |
| paper 3, 0.3, Z[0,6] | 0.171 | 0.181 | 0.126 |
| paper 3, 0.3, Z[16,32] | 0.028 | 0.103 | 0.033 |

  (unconstrained up to 3.7× the residual's share, constrained ≤ 1.2×);
- the power the solver passes on, Σ g_a g_b ρ_{|a−b|} with the measured diagonal kernel G (K = 200,
  `response_kernel.jld2`), relative to white, data / unconstrained / constrained: LinReg7 Z[0,6]
  11.36 / 8.44 / 8.49, Z[16,32] 6.38 / 7.22 / 7.45; paper 3 0.03: 1.87 / 1.71 / 1.57, 3.99 / 3.79 /
  3.72; paper 3 0.3: 5.98 / 4.45 / 4.43, 7.92 / 9.17 / 9.50 (constrained vs unconstrained ≤ 8 %);
- LinReg7, constrained: Z[0,6] φ = (0.837, 0), Z[16,32] (0.850, 0) — AR(1)s on the edge; lag-1 0.84 /
  0.85 vs data 0.77 / 0.81 (unconstrained 0.69 / 0.68); max |fit − data| at lags 1–20 0.157 / 0.163
  (unconstrained 0.141 / 0.138); LRV 11.3 / 12.4 (unconstrained 11.7 / 13.0, data 10.2 / 27.2). The
  other four QoIs: unconstrained fit feasible, unchanged. LinReg^E splices: only the white LinReg1
  rows move (|φ| ≤ 0.017 → 0); E[0,6] is feasible at every λ.
- On every real residual above, the constrained `ar2_ls` is at or below a 0.001-grid minimum over the
  restricted set (gap in the AR's ACF ≤ 0.0011).
- ⚠️ **The cost, found after the decision (built `LinReg7_ar2n`, offline sanity):** one-step
  under-dispersion where the constraint binds. Data innovation sd / σ_ξ under the fitted φ: Z[0,6]
  **1.170** constrained vs 1.007 unconstrained; Z[16,32] **1.114** vs 1.043 (σ_ξ/sd(z) 0.547 / 0.526 vs
  0.673 / 0.664): the AR(1) on the edge has lag 1 0.84 / 0.85 > the data's 0.77 / 0.81, so it predicts the
  next residual too confidently. Builder's own numbers (out_scaling residual): φ (0.838, 0), (0.850, 0);
  xi_d/σξ 1.169 / 1.118; warm start 1.3e-15; model-noise ACF = fitted ACF. Reported to Rik 2026-10-07.

**Artefacts:** all six `*_ar2n` (`LinReg7`, `Splice1_E0x11`, `Splice1_E0x7`, `Splice1_E0x8`, `LinReg14`,
`LinReg16`) built and `--report`-checked on the desktop 2026-10-07 @ `09099363` (log
`/export/scratch2/rik/tmp/build_ar2n_2026-10-07.log`; warm starts ≤ 5.6e-15). Where the constraint binds
(φ2 = 0): LinReg7 Z[0,6] / Z[16,32] (0.838, 0) / (0.850, 0); LinReg14 (0.233, 0) / (0.642, 0); LinReg16
(0.667, 0) / (0.901, 0). E[0,6] of the splices is free: (0.126, −0.011), (0.451, −0.047), (0.767, −0.130).
`LinReg7_ar2n` was also built on the laptop: φ and c identical, Σ_ξ within 8e-21 (Julia 1.12 vs 1.13) —
the desktop's six are the ones to copy to Snellius. The round-1 card and `paper/round1_gate01.md` name them.

## 17. Offline: does the residual's scale depend on the state? (2026-10-07, laptop; Rik asked)

`analysis/state_dependence.jl`. Deployed LinReg1 / LinReg7 teacher-forced on R1's tracked record,
residual standardised by its 1–10 TU sd (the constant MVG scale); fits on 1–10 TU, evaluated there
and on 10–100 TU (held out). State = the predicted level q*^n, as step 4p deploys it (first run with
q^{n−1}: the same to ±0.005 nats/step). Offline only; no setting chosen.

**Yes, strongly, and it is multiplicative.** LinReg1, sd ratio in the lowest .. highest quintile of
the QoI's own level (1–10 TU | 10–100 TU): middle and small scales **0.50–0.55 .. 1.34–1.40 | 0.60–
0.62 .. 1.53–1.57**; large scales 0.82–0.84 .. 1.12–1.18 | 0.91–0.96 .. 1.22–1.23. The same pattern by
the Z[16,32] level (the bands move together). LinReg7 weaker: 0.52–0.84 .. 1.14–1.32 | 0.69–0.92 ..
1.23–1.46. Squared residuals cluster beyond what the residual's own ACF implies (ACF(e²)_k − ρ_k² at
k = 1, 10, 50: LinReg1 0.04–0.17, LinReg7 −0.01–0.11) — the slowly varying level.

**Held-out NLL gain over the constant variance, nats/step, summed over the six QoIs** (Gaussian ML,
log-variance linear in the features):

| head | LinReg1 train / held | LinReg7 train / held |
|---|---|---|
| six current levels (7 parameters per QoI) | 0.536 / **0.513** | 0.342 / **0.294** |
| full regressor, 66 + 1 (ridge 1e-3) | 0.579 / 0.475 | 0.422 / 0.215 |
| **own-level power law σ ∝ (q*)^β (2 per QoI)**, `fit_powerlaw_scale`, clipped as deployed | 0.489 / **0.477** | 0.273 / **0.283** |

Per QoI (LinReg1, held out): 0.010 / 0.006 (large scales), 0.124 / 0.118 (middle), 0.109 / 0.110
(small). Exponents β, LinReg1: Z/E[0,6] 0.51 / 0.55, Z/E[7,15] **1.85 / 1.82**, Z/E[16,32] 1.28 / 1.36;
LinReg7: 1.03 / 0.51, 1.36 / 0.96, 0.72 / 1.06. The fit-window gain 0.489 equals the builder's
(`LinReg1_pl`, below): the paper's number, the artefact and the deployment use one fit (`ts_scale.jl`).

**Reading.** There is state dependence to learn, almost all of it in a fixed physical form: the
residual's scale grows with the QoI's own level, faster than proportionally in the middle and small
scales. In the middle and small scales the constant Σ's sd is therefore 1.6–2.0 times the residual's
in the lowest-level quintile (1/0.50–1/0.62), and 0.64–0.75 times it in the highest. ⚠️ Hypothesis only: relatively too much noise at
low levels could feed the deep downward excursions where the baselines' bias sits (Sec. 4.2). ⚠️ An
offline gain is necessary, not sufficient: the pilot LSTM head gained +0.6 nats/step offline and was
worse online (§13j, memory #75).

🔒 **Rik, 2026-10-07: added as closure 4p** ("add the power-law scale as a closure and a Sec. 5
subsection"): LinReg1's mean, η = μ_η + f(q*) ⊙ ε, ε ~ N(0, Σ_ε), f_i = (clip(q*_i)/q_ref,i)^β_i
(paper Sec. 6.4 Eq. power law, Sec. 5.6). Partner: LinReg1 (β = 0 is LinReg1 bit for bit, shared
random numbers). Code: `src/ts_scale.jl` (`powerlaw_factor`, `fit_powerlaw_scale`), `LinReg` keys
`scale_*` (`load_powerlaw_scale`, `draw_eta(m, q_star)`), builder `exp_square_HIT/tools/
lrs_scale_variant.jl` → `TO_LRS/LinReg1_pl`, tests V83 (`test/test_linreg_scale.jl`; V73 unchanged).
`LinReg1_pl` (laptop, 2026-10-07): β 0.514 / 0.554 / 1.849 / 1.823 / 1.276 / 1.365; clip/q_ref
0.36–1.56 (Z[16,32]) to 0.56–1.36 (Z[0,6]); fit-window gain 0.4892 nats/step; deployed draws ÷ f have
covariance Σ_ε to 0.003 (3601 draws) and reproduce the data's quintile pattern (e.g. Z[7,15] model
0.52 .. 1.33 vs data 0.50 .. 1.40).

## 18. Which residual model for step 1? AR(2) vs AR(1)+white vs two AR(1)s (2026-10-07, laptop; Rik asked)

`analysis/ar_family_compare.jl`, after the literature check (`meta_files/lit_ar2_restriction_2026-10-07.md`:
an AR(2) with two non-negative poles has a rounded ACF at the origin, so the fast-drop + slow-tail ACF of
Z[0,6] / Z[16,32] needs a negative pole; two AR(1)s with poles ≥ 0 can make it). Four models, all fitted
by Eq. (ACF fit) on 1–10 TU, marginal variance = the residual's: **AR2u** (unconstrained), **AR2c**
(φ1 ≥ 0, φ2 ≤ 0, the round-1 rule), **A1W** (AR(1) + white = ARMA(1,1)), **A1A1** (two AR(1)s, poles
in [0, 1) = ARMA(2,1); both sampled continuous-time processes). One-step = each model's exact best linear
predictor from its ACF (Durbin–Levinson, 50 lags); var ratio = realized / predicted one-step variance
(1 = calibrated, > 1 under-dispersed). Offline only; no setting chosen.

**Where the constraint binds** (train | 10–100 TU; kernel = power the measured diagonal kernel passes on,
K = 200, rel. white; data value first):

| QoI | model | ACF SSE 1–20 | LRV (data) | kernel (data) | share f ≥ ¼ (data) | var ratio | NLL gain |
|---|---|---|---|---|---|---|---|
| LinReg7 Z[0,6] | AR2u | 0.095 \| 0.104 | 11.7 (10.5) | 8.44 (11.38) | 0.139 (0.084) | 1.00 \| 1.06 | 0.392 \| 0.415 |
| | AR2c | 0.131 \| 0.154 | 11.3 | 8.50 | 0.056 | **1.34 \| 1.43** | 0.424 \| 0.441 |
| | A1W | 0.073 \| 0.074 | 12.3 | 8.48 | 0.152 | 0.85 \| 0.90 | 0.404 \| 0.433 |
| | A1A1 | **0.009 \| 0.020** | **52.4** | 6.72 | **0.080** | 1.02 \| 1.08 | **0.457 \| 0.482** |
| LinReg7 Z[16,32] | AR2u | 0.142 \| 0.186 | 13.0 (27.2) | 7.22 (6.37) | 0.150 (0.053) | 1.07 \| 1.11 | 0.369 \| 0.385 |
| | AR2c | 0.201 \| 0.269 | 12.4 | 7.45 | **0.051** | 1.22 \| 1.28 | 0.525 \| 0.532 |
| | A1W | 0.084 \| 0.108 | 14.2 | 6.97 | 0.180 | 0.82 \| 0.84 | 0.381 \| 0.407 |
| | A1A1 | **0.006 \| 0.034** | **22.8** | **6.70** | 0.095 | 0.79 \| 0.82 | 0.517 \| **0.538** |

Paper 3's rule, same pattern: A1A1 fits the ACF 5–40× better (Z[16,32] at 0.3: 0.002 vs 0.058–0.086) and
gets Z[16,32]'s LRV right (37.4 vs data 42.9; AR2 19–20; at 0.03: 15.3 vs 11.3, AR2 4.6–4.8), but
overshoots Z[0,6]'s (19.4 vs 3.1 train, 13.5 held) and passes less kernel power there (3.89 vs 5.99; AR2
4.5); one-step, AR2c is best calibrated in Z[16,32] (1.07 / 0.94), A1W in Z[0,6] at 0.3 (0.97). **Summed
one-step NLL gain over the six binding cells, train | held: AR2u 1.88 | 1.97, AR2c 2.26 | 2.32, A1W 1.88 |
2.00, A1A1 2.26 | 2.37.** Where the constraint does not bind, A1W/A1A1 collapse to one AR(1) and lose to
the AR(2) in the middle band (it needs the complex pair: e.g. LinReg7 E[7,15] SSE 0.001 vs 0.194).

🔒 **Rik, 2026-10-07: keep the constrained AR(2)** for every AR(2) closure; A1A1 stays a recorded candidate.

**Reading.** No model dominates. A1A1 matches the shape (ACF, high-frequency share) far better and has
the best summed held-out NLL, but its slow pole is extrapolated beyond lag 20 (Z[0,6]'s LRV 52 vs 10.5)
and it passes less solver power in Z[0,6] than the data (and than the AR(2)s). AR2c is within 0.05
nats/step of it summed, passes the same power as AR2u, and its cost is one-step under-dispersion in
LinReg7's Z[0,6] (var ratio 1.34 | 1.43). 🔴 **Found in passing, all four models: in the middle band the
ACF-fitted residual model is strongly one-step OVER-dispersed** (LinReg7 var ratio 0.38 / 0.51 for AR2,
0.27–0.36 for A1W/A1A1, Z/E[7,15]; also E[16,32] 0.69): the residual is smoother at one step than an
ACF fit over 20 lags implies. It is in the deployed `*_ar2(n)` too (builder `xi_d/σξ` 0.62 / 0.72 = sd
ratios). It is the price of fitting the ACF, not the one-step error (closures.tex says so); the coupled
runs respond to the kernel power, which the AR(2) matches within 7–21 % there (6.72 vs 8.49, 9.87 vs
10.66).

## 19. The lead-wise divergence policy, and the baselines rescored under it (2026-10-08, laptop; Rik decided)

**Decision (Rik, 2026-10-08, "use your recommendation"):** diverged hindcast members are included as
much as possible. A member is scored at every lead before its stop and left out of **both** closures
of a comparison (of all three in a table) from its stop on. Fair CRPS on the members that remain;
the finite-M factors of r and of the normalized error per IC (`W = 1 + 1/n_k`:
`r = sqrt(Σ W V / Σ E)`, `NE = sqrt(Σ E / Σ W) / σ`); rank histograms (M + 1 bins) use the ICs whose
ensemble is complete at that lead. Replaces policy A (drop the IC) as the paper's rule.

**Code:** `score_d6.jl` `LEADWISE` (default; `D6_POLICY=ic` restores policy A and is the only setting
for `D6_THIN_*`), `assemble` writes NaN from a diverged member's last column (the one that crossed
`nan_limit`) on, `crps_by_ic`/`cell_moments`/`cell_ratios`/`normalized_error` skip NaN with per-IC
factors (complete runs bit for bit as before), `mask_union!` in `paired_primary`/`paired_compare`,
`mask_joint!` and `ensemble_mean` for tables and figures, `rank_histogram_by_lead_lw`,
`spread_skill_by_lead_lw`. Score files get the tag `_lw`. Tests V84 (3 items); V81's policy modules
now set `D6_POLICY=ic`; the d6/round1 items pass (572 + 5 broken, as before).
`baseline_extras.jl` §1 and `plot_paper_secs45.jl` switched to lead-wise (no `D6_EXCLUDE_ICS`).
Not switched: `d6_delta.jl`, `plot_d6_rh.jl` (pilot-era readers of the bare policy-A files).

**The baselines (90 ICs, M = 10; LinReg1's three members stop 331, 612, 638 steps into the forecast,
so leads ≤ 200 lose nothing, lead 400 one member, lead 1000 three):**

| | CRPS_0.5 | CRPS_all | NE (36-cell mean) | calibrated | flat | median r | slope+ / slope− |
|---|---|---|---|---|---|---|---|
| LinReg1 | 0.2006 | 0.2777 | 0.498 | 28 | 21 | 0.95 | 13 / 2 |
| LinReg7 | 0.2386 | 0.3102 | 0.513 | 5 | 1 | 0.56 | 19 / 5 |
| DDN | 0.5316 | 0.5807 | 0.850 | 4 | 0 | 0.39 | 28 / 0 |

LinReg7 − LinReg1 on CRPS_0.5 +0.0380 (+18.95 %), 90 % CI [+0.0246, +0.0525], half-width 0.0140
(7.0 % of LinReg1's); calibrated count LinReg1 − LinReg7 = +23, CI [12, 27]; NE difference not
resolved (CI [−0.0006, +0.0328]). References: calibrated 35.5 / 35.7 / 35.2, flat 32.3 / 32.2 /
32.2. LinReg1's flat cells: 21 of 30 up to 1 TU, cap in all six at 2.5 TU. Bias of LinReg1's
ensemble mean (ref sd): −0.10 at 0.25 TU, −0.22 at 1 TU, −0.30 at 2.5 TU.

**Check:** the same scripts with `D6_POLICY=ic D6_EXCLUDE_ICS=170,197,313` reproduce every 87-IC
number of §15 exactly (CRPS_0.5 0.198 / 0.235 / 0.526, NE 0.496 / 0.510 / 0.846, calibrated
27 / 5 / 4, flat 23 / 1 / 0, slopes 11 / 20 / 25, medians 0.98 / 0.58 / 0.40), so every change above
is the policy (3 more ICs; the 4 masked entries), not the code. Scratch outputs:
`lw_cmp_L7_L1.txt`, `lw_cmp_DDN_L1.txt`, `lw_extras.txt` (session scratchpad, not kept).

## 20. Window scores: CRPS and the normalized error over every step (2026-10-08, laptop; Rik decided)

**Decision (Rik, 2026-10-08; plan and pre-implementation measurements in
`meta_files/handoff_window_scores_2026-10-08.md`):** CRPS_0.5 = the fair CRPS averaged over the ICs,
the six standardised QoIs and **every step 1–200**; CRPS_all = every step 1–1200 (the whole
forecast); the normalized error δ₀.₅ over steps 1–200 (per QoI `sqrt(ΣΣE / ΣΣW)/σ`, mean over QoIs).
r, the calibrated count (clause C), the rank histograms and the bias stay per lead (36 cells).
**Later the same day (Rik):** no δ_all (mean error near climatology past 0.5 TU for every closure;
does not resolve LinReg1 vs LinReg7; no attribution role); no flat count as a reported number
(overlaps the calibrated count; rank histograms stay as a figure, for the slope). Margin stays 10 %.

**Code (`score_d6.jl`):** `paired_load` (assemble every step once, `mask_union!`), `paired_primary`
on the window `1:max_lead` (`PRIMARY_MAX_LEAD = 200`, `WINDOW_ALL = 1200`), `window_delta_parts` /
`window_delta` / `paired_window_delta`, `paired_compare` (CRPS_0.5, CRPS_all, δ₀.₅, calibrated count
with reference; the reference no longer draws the flat count), `main` prints and saves the window
scores per closure. `d6_power.jl`: DENSE = every step (still policy A; the paper numbers come from
`window_scores.jl`). Tests: V71 updated (window grid), V84 (stop inside the window), V85 (one-step
window = cell; complete = RMSE/(σ√(1+1/M)); per-IC/step factor; paired_primary = mean over steps;
paired_compare has δ₀.₅ and no δ_all/flat). d6 + round1 items: 589 pass + 5 broken.

**The baselines (lead-wise, 90 ICs; `--compare` against LinReg1):**

| | CRPS_0.5 | CRPS_all | δ₀.₅ | calibrated (ref.) |
|---|---|---|---|---|
| LinReg1 | 0.2208 | 0.3903 | 0.4505 | 28 (35.6) |
| LinReg7 | 0.2630 | 0.4081 | 0.4812 | 5 (35.8) |
| DDN | 0.5553 | 0.6357 | 0.8329 | 4 (35.1) |

LinReg7 − LinReg1: CRPS_0.5 +0.0422, CI [+0.0268, +0.0589], half-width 0.0161 = 7.3 % of LinReg1;
CRPS_all +0.0178, CI [+0.0053, +0.0314]; δ₀.₅ +0.0306, CI [+0.0025, +0.0591] (resolved, just);
count −23, CI [−27, −12]. noCRN M = 5 (steps 1–200): half-width 0.0251 = 11.5 %. Per-IC CRPS_0.5
difference ACF lags 1–3: −0.01, 0.03, 0.20 (±0.21); blocks of 1/2/4: 0.0160/0.0161/0.0170.
These reproduce the handoff's pre-implementation measurements (`window_scores.jl`) exactly.
On the 87 ICs (`D6_POLICY=ic D6_EXCLUDE_ICS=170,197,313`): CRPS_0.5 0.2175 / 0.2576 / 0.5498,
CRPS_all 0.3893 / 0.4084 / 0.6340, δ₀.₅ 0.4450 / 0.4703 / 0.8247, calibrated 27 / 5 / 4 — the
lead-wise rule moves every CRPS and δ by < 2.5 % and the count by ≤ 1.
§15/§19's CRPS and NE values are the grid versions and are superseded for the paper.

## 21. Combining the QoIs; the bias in one unit (2026-10-12, laptop; Rik decided)

Rik: every measure is computed per QoI and then combined over the six (paper Sec. 3.4, Table
`tab: measures`), and the bias of the long runs and of the hindcast is given in one unit (%).

- **Long runs** (`longrun_stats.jl`, new): mean bias b = mean over the QoIs of b_i, per run and pooled;
  in every run of every baseline the six b_i have the same sign. Pooled b: LinReg1 −7.3 %, LinReg7
  −4.9 %, DDN −9.0 %. Long-run spread–skill with each QoI ÷σ_i before pooling (now also
  `score_m0_ddn.jl` `ss_of`): 1.525 / 0.988 / 0.977 (raw pooling gave 1.507 / 0.982 / 0.979).
- **Hindcast** (`baseline_extras.jl` §1, added): bias of the ensemble mean in % of the reference mean
  over the ICs (Eq. mean bias), mean over the QoIs, lead-wise, 90 ICs:

  | lead (steps) | 25 | 50 | 100 | 200 | 400 | 1000 |
  |---|---|---|---|---|---|---|
  | LinReg1 | 0.0 | −0.4 | −1.8 | −2.9 | −4.2 | −5.9 |
  | LinReg7 | 0.0 | −0.5 | −2.3 | −4.0 | −4.1 | −5.1 |
  | DDN | −0.8 | −1.2 | −2.7 | −7.3 | −7.2 | −10.9 |

  The σ-unit values of §15 reproduce exactly. At 0.5 and 2.5 TU the sign is the same in every QoI;
  at 25–50 steps the [16,32] bands of the LinRegs are slightly positive.

- **Scale figure (2026-10-13, Rik):** `plot_paper_secs45.jl scale` now shows, per tenth of the level
  (edges from 1-10 TU), the sd of the standardized residual about the bin mean (was the rms), for
  LinReg1 and LinReg7. LinReg1's bin means are at most 0.14 sd, so its numbers do not move (fifths
  0.50-0.55 / 1.34-1.40 either way); lowest / highest tenth, middle and small scales, 0.32-0.37 /
  1.43-1.47 (1-10 TU), 0.42-0.46 / 1.62-1.65 (10-100 TU). LinReg7's bin means reach 0.47 sd on 1-10 TU
  and 0.46 sd on 10-100 TU; its spread is 0.39-0.63 / 1.16-1.35 in the middle and small scales,
  and 0.57 / 1.20 in Z[0,6] (LinReg1 0.75 / 1.16).
- **Shape of the residual (2026-10-13, Rik):** `plot_paper_secs45.jl shape` (paper Fig. colour-shape).
  LinReg1, 10-100 TU, each curve standardized on that window: excess kurtosis ÷ constant scale ->
  ÷ power-law scale, Z/E[0,6] 0.60/0.63 -> 0.43/0.50, Z/E[7,15] 2.19/2.02 -> 0.35/0.32, Z/E[16,32]
  1.82/1.94 -> 0.25/0.29; |z| > 3 vs Gaussian, middle and small 4.0-4.4x -> 1.6-1.8x, large 2.1-2.2x
  -> 1.8-2.1x; |skew| <= 0.12. LinReg7 alike (kurtosis 0.54-1.16 -> 0.08-0.39), except a skewness of
  +0.23 in E[7,15] after the division.
- **Shape, LinReg7 and DDN (2026-10-13, Rik):** `fig_shape(name)` writes `colour_shape_<name>.pdf` for
  LinReg1, LinReg7 and the DDN (`ddn_residual`: dQ on the record about its 1-10 TU mean). DDN, constant
  scale: large and middle scales near Gaussian (10-100 TU kurtosis 0.45-0.74, |z| > 3 1.9-2.4x); small
  scales skewed, +0.54/+0.49 on 1-10 TU and -0.64/-0.57 on 10-100 TU (long low tail, almost no high
  tail). A power law fitted to the DDN's correction (beta -0.54 in [16,32]) makes the held-out small
  scales worse (skewness -1.28/-1.19).

## 22. The turbulence gate: census and gate-off reruns of the baselines (2026-10-13, laptop + Snellius; Rik reopened the lock)

**Census** (`analysis/gate_census.jl`; firing = identically-zero forecast `dQ` column, #35): the gate
fires in LinReg1 (hindcast 4498 / 1 077 981 forecast steps = 0.42 %, 35/900 members, 27/90 ICs, first
lead 302, none in the CRPS_0.5 window; long runs 2259 / 199 500 = 1.13 %, 5/5 replicas, 14 episodes)
and LinReg6 (long runs 0.80 %, 5/5, 13 episodes); never in LinReg7–10 or D6 LinReg7; the DDN has no
gate. Every firing is E[16,32]. Episodes: E[16,32] under 1e-2 for 0.2–1.5 TU.

**Switch:** `LinReg(...; gate)` (default `TURBULENCE_GATE`, `0.0` = off), `RIKFLOW_GATE=off` in
`run_d6.jl`, gate as 2nd argument of `run_online_array.sh`; output only into `*_nogate` dirs; files
record `gate_threshold`. `run_d6.jl` `D6_ONLY` (member subset) and `D6_PAIR_WITH` (seed check +
`pair_first_diff`). Tests V86 (default bit-identical to the pre-AR oracle; gate-off = gate-on up to the
first firing, CRN). `analysis/gate_pairs.jl` (pairing check, `assemble`), `longrun_stats.jl`
`LRS_NOGATE=1`, `baseline_extras.jl` `BX_NOGATE=1`.

**Runs** (Snellius; every rerun bit-identical to its gated original up to the original's first
firing): D6 LinReg1, the 35 fired members, gate off (A100, job 27992255) + the 865 never-fired
originals = `out/D6_LinReg1_nogate/`; long LinReg1/LinReg6 gate off (H100, 27993397/8) =
`out/TO_LRS/LinReg{1,6}_nogate/`.

**Gate effect, paired:**

| | gated | gate off |
|---|---|---|
| hindcast CRPS_0.5 / δ_0.5 | 0.2208 / 0.4505 | identical (by construction) |
| hindcast CRPS_all | 0.38888 | 0.38881 (−0.02 %, CI [−0.20 %, +0.15 %]) |
| hindcast calibrated cells | 28 | 27 (CI [−1, +1]) |
| hindcast bias of the ensemble mean, 2.5 TU | −5.9 % | −5.4 % (partly the joint mask) |
| hindcast diverged members | 3 | **21** (17 ICs, leads 368–1142, 52–332 steps after the first would-be firing) |
| long LinReg1 stable runs | 5 of 5 | **0 of 5** (die at 6.2, 16.0, 18.6, 82.0, 82.3 TU, each 0.23–0.5 TU into an episode) |
| long LinReg6 stable runs | 5 of 5 | 4 of 5 (r5 at 45.5 TU) |
| long LinReg6, r1–r4: b / D / ratio | −6.1 % / 0.80 / 1.45 | −5.8 % / 0.78 / 1.56 |

Sec. 4.2's ordering holds with gate-off LinReg1 (LinReg7 − LinReg1 CRPS_0.5 +19.1 %, CI [+12.1, +26.7] %;
calibrated 5 vs 27). **Reading:** the hindcast does not depend on the gate; LinReg1's long runs do —
the gate is what brings it back from a sub-threshold E[16,32] episode (#65's "alarm, not cause" is
half wrong). Sec. 5's dqacf cannot be redone gate-off (r4 dies at 6.2 TU, before the 36.3 TU event).

🔴 Diverged long-run files hold uninitialised `dQ` past `size(q, 2) - 1`: truncate. Incident: the first
long-run submission ran gated (env var lost) and overwrote 8 Snellius replicas; restored, arrays were
bit-identical. Full report: `meta_files/report_gate_off_2026-10-13.md`.

**Addendum (Rik, 2026-10-13): the gate stays on; the long-run dQ ACF leaves out each firing step and
the `hist_len` steps after it** (`gate_keep`/`autocorr_masked`, `src/ts_score.jl`, V86; applied in
`plot_paper_secs45.jl dqacf` and `baseline_extras.jl` §4). 0.5–2.6 % of LinReg1's steps go; LinReg7/DDN
unchanged. Large and middle bands unchanged; in Z/E[16,32] LinReg1's runs now decorrelate faster than
the record beyond lag ~50 (max |run − record| up to 0.25 / 0.23, was 0.18 / 0.16): the gated episodes
had added a slow component. Four-run bound in the other QoIs 0.18 → 0.22.

## 23. D6 hindcast of LinReg6 (λ = 1e-4) (2026-10-13, Snellius + laptop; Rik asked)

Question: does a small penalty keep LinReg1's hindcast skill and the stability of λ ≥ 1? Snellius job
28003020 (`run_d6_packed.sh`, gpu_a100, 10 tasks of 33–35 min), `out/D6_LinReg6` (900 members,
digest 5a45d6e591bd laptop = Snellius); seeds `member_seed(k, m)`, so paired (CRN) with D6_LinReg1/7.

| `score_d6.jl --compare`, lead-wise, 90 ICs | LinReg6 | vs LinReg1 (90 % CI) | vs LinReg7 (90 % CI) |
|---|---|---|---|
| CRPS_0.5 | 0.2229 | +0.97 % [−0.32, +2.24] | −15.2 % [−22.2, −8.9] |
| CRPS_all | 0.3875 | −0.72 % [−2.5, +1.3] | −4.9 % [−8.8, −1.1] |
| δ_0.5 | 0.4530 | +0.54 % [−0.8, +1.8] | −5.9 % [−12.8, +0.8] |
| calibrated (of 36) | 25 | −3 [−5, +1] | +20 [+10, +25] |
| diverged members | 0 | (LinReg1 3) | (LinReg7 0) |

Gate census (`gate_census.jl`, D6_LinReg6 added): 4774 of 1 080 000 forecast steps (0.44 %), 39/900
members, 27/90 ICs, first firing at lead 321, none in leads 1–200 (LinReg1: 0.42 %, 35/900, 27/90).

**Reading:** at λ = 1e-4 the hindcast cannot be told apart from LinReg1's on any score, and the
guard fires as often; the long runs are close to LinReg1's too (b −6.3 vs −7.3 %, D 0.81 vs 0.84,
ratio 1.45 vs 1.53), though gate-off 4 of 5 long runs survive (0 of 5 for LinReg1, §22). The
long-run gains of ridge appear only at λ = 1, with the loss of skill. Bias of the ensemble mean not
computed for LinReg6 (`baseline_extras.jl` masks its closures jointly; adding LinReg6 would move the
published LinReg1/7/DDN columns). Paper: Sec. 4 closing paragraph, abstract scaffold (3).

## 24. The two implementations draw common random numbers (2026-10-13, laptop; Rik: option (b))

`analysis/crn_check.jl`. LinReg1 (`LinReg`) and its exact translation into the second implementation
(`StochLSTM`, `TO_LSTM/diag/control_LinReg1`, §14), built as the D6 driver builds them: the member seed
`Xoshiro(seed)`, the warm-up replayed from the record (draws nothing).

- **A. First sampled step**, full prediction path, 12 starts on 11–97.5 TU, max over the 6 QoIs:
  same seed 1.0e-5 to 3.6e-4 sd(dQ) (the Float32 mean, as GATE 2); other seed 0.16 to 2.3 sd(dQ).
- **B. The noise sequences**, 2000 steps, each drawn exactly as the closure draws it (`draw_eta` per
  step; `sample_emission!` per step with the mean set to zero), in physical units: same seed max
  7–8e-7 sd(dQ) over all 2000 steps and 4 seeds (Float32 round-off; never desynchronizes); other seed
  median 0.09 sd(dQ) (noise sd 0.24 / 0.63 / 0.09 / 0.05 / 0.06 / 0.06 sd(dQ)).

**So the second implementation draws the same standard normals, in the same order and number per
step, as LinReg: common random numbers.** Why: both seed `Xoshiro(member_seed(k, m))` (`run_d6.jl`
516 / `d6_lib.jl` 141); `rand(rng, MvNormal)` = 6 × `randn` then the lower Cholesky factor;
`sample_emission!` = 6 × `randn` (Float64, then cast) then `D L_R`, and chol(DRD) = D chol(R);
`arch = :lstm` and the MLP draw no latent; both draw before the guard. Paper Sec. 6.1's "differs ...
in its random numbers" was an assumption (M4 notes: "paired by IC only"), never measured — it is
wrong for every planned closure. Holds as long as a closure draws exactly N_Q deviates per step from
the member stream before the guard (a latent path or the AR(2) innovation in the network path would
need checking). Teacher-forced trajectories cannot be compared beyond a few steps: on the recorded
q* the closed history has no restoring force (§7) and both blow up after ~200 steps, amplifying
round-off. Online, trajectories still separate through the Float32 mean and chaos; the control's
full hindcast measures the realized pairing.

## 25. Overdetermined Yule–Walker vs the ACF fit for the AR(2) residual (2026-10-13, laptop; Rik asked)

Offline only; nothing deployed changes. Prompted by the question of whether the paper's ACF fit
(Sec. 6, Eq. ACF fit = `ar2_ls`) is the textbook method: it is not — it is a minimum-distance fit to
the ACF. The closest textbook estimator is the overdetermined (extended) Yule–Walker method: least
squares on ρ̂(k) = φ1 ρ̂(k−1) + φ2 ρ̂(k−2), k = 1..20, linear in φ, = ordinary Yule–Walker at L = 2.

**Code.** `ar2_eyw(racf; L = 20, nonneg = false, margin = 1e-3)` in `m0c_checks.jl`: exact convex QP
(active-set enumeration) with the stationarity triangle shrunk by `margin` (the overdetermined solution
is not stationary by construction) and, with `nonneg`, the round-1 restriction φ1 ≥ 0, φ2 ≤ 0 (§16).
Builder variants `lrs_ar_variant.jl <src> 2e | 2en` → `<src>_ar2e` / `<src>_ar2en` (none built).
Tests V83 (`test_round1.jl`): = `ar2_yw` at L = 2; recovers 200 random AR(2)s from their exact ACF to
1e-8 (cf. `ar2_ls`, V81: 33 of 200 miss by > 5e-4); stationary with margin on unfittable ACFs; at or
below a 0.005-grid minimum of its own objective, free and restricted; `fit_ar(eyw = true)` wiring.
Round-1 suite: 555 pass, 5 broken (the V81 ones, unchanged).

**Comparison.** `analysis/ar2_eyw_compare.jl`, on the deployed residual of the six round-1 AR(2)
sources (scaled units, fit on 1–10 TU, ACF misfit also on 10–74 TU). `LSn` reproduces every deployed
`<src>_ar2n` φ exactly (asserted). The five source fits and their `_ar2n` were copied from the desktop
for this (`data_locations.md`). Summary over the 18 distinct coloured cells (ρ̂1 ≥ 0.2; the splices'
other rows are LinReg1's, near white, where all four fits agree to |φ| ≤ 0.02):

| | EYW vs LS (free) | EYWn vs LSn (restricted) |
|---|---|---|
| \|ρ1 of the AR − ρ̂1\|, median | **0.004** vs 0.031 | **0.007** vs 0.028 |
| \|xi_d/σ_ξ − 1\|, median (one-step calibration) | **0.031** vs 0.048; better in 14/18 | **0.036** vs 0.101; better in 17/18 |
| ACF misfit lags 1–20, 1–10 TU, median RMS | 0.043 vs **0.033** | 0.043 vs **0.033** |
| ACF misfit lags 1–20, 10–74 TU, median RMS | 0.062 vs **0.057**; better in 5/18 | 0.063 vs **0.059**; better in 5/18 |
| \|log LRV ratio AR/data\| (lags ≤ 200), median | 0.23 vs **0.16** | 0.23 vs **0.16** |

Where the restriction binds:
- LinReg7 Z[0,6]: LSn (0.838, 0), xi_d/σξ 1.169; EYWn (0.822, 0), 1.119. Free EYW keeps a
  much smaller negative pole than free LS: −0.066 vs −0.416.
- LinReg7 Z[16,32]: free EYW is already admissible, with poles 0.812 and 0.115, so EYWn = EYW
  (0.927, −0.093), xi_d/σξ 1.094 vs LSn 1.118. Its LRV ratio drops, though: 0.37 vs 0.45.
- LinReg16 Z[0,6]: 1.084 → 1.056. LinReg14 Z[0,6]: 1.007 → 1.004.

The largest changes are in the cells the restriction does not touch, all in the direction of
one-step calibration:
- LinReg16 E[7,15]: 1.137 → 0.964.
- LinReg14 E[7,15]: 1.082 → 0.978.
- LinReg7 E[16,32]: 0.838 → 0.973.
- LinReg16 E[16,32]: 0.820 → 0.964.
- LinReg7 Z[7,15]: 0.621 → 0.692. Both fits are still strongly over-dispersed one step ahead
  there: variance matching gives σ_ξ 1.4–1.6× the realized innovation.

**So EYW trades the ACF beyond lag 1, and with it part of the low-frequency power, for lag 1 and
the one-step spread.** It matches ρ1 almost exactly in every cell. It halves the restricted fit's
one-step miscalibration. It fits the ACF at lags 1–20 worse, inside and outside the fit window,
and keeps less of the long-run variance in Z[16,32] and E[16,32]: LRV ratio 0.37–0.40 vs
0.43–0.48, and 0.76–0.78 vs 0.87–0.90. In the restricted cells this is the same trade-off as
`ar2_ls_lag1` (§12b), which was not adopted. Which matters more for the hindcast, the lag-1 and
one-step spread or the low-frequency power, is not settled offline. A `2en` round would test it.
Rik's call.

## 25. The training hindcast: baselines and round 1 (2026-10-13, Snellius + laptop; Rik)

5 ICs inside the fit window (k = 5, 11, 16, 22, 28; t = 1.00–6.75 TU) x 10 members, same member seeds;
`batch_scripts/run_d6_train.sh` (jobs 28020744: LinReg1/6/7; 28026554: the nine round-1 closures;
18–19 min each on A100), output `out/D6train_<closure>`; diagnostics `analysis/train_hindcast.jl`, fans
`analysis/plot_train_fans.jl` -> `analysis/figures/train/train_fans_<closure>.pdf`.

Spread–skill pooled over ICs and leads, per QoI (Z/E[0,6], Z/E[7,15], Z/E[16,32]):

| closure | ≤ 0.5 TU | 0.5–3 TU | gate | ratio / partner (≤ 0.5 TU) |
|---|---|---|---|---|
| LinReg1 | .61 .69 .73 .73 .78 .78 | 1.30 1.30 1.24 1.24 1.22 1.22 | 0.41 % | — |
| LinReg6 | .60 .70 .70 .70 .75 .74 | 1.31 1.33 1.25 1.25 1.24 1.24 | 0 | — |
| LinReg7 | .40 .44 .39 .39 .42 .42 | .84 .81 .78 .78 .78 .78 | 0 | — |
| S1.1 LinReg7_ar2n | .73 .62 .83 .84 .87 .86 | 1.26 1.12 1.20 1.21 1.19 1.18 | 0.04 % | 1.82 1.42 2.12 2.14 2.06 2.06 (flagged) |
| S1.2a Splice1_E0x11 | .59 .55 .75 .75 .79 .78 | 1.14 1.07 1.11 1.12 1.10 1.10 | 0.01 % | .96 .80 1.02 1.02 1.00 1.00 |
| S1.2b Splice1_E0x7 | .55 .42 .72 .73 .76 .76 | 1.00 .84 .99 1.00 .98 .98 | 0 | .90 .62 .99 .99 .98 .98 |
| S1.2c Splice1_E0x8 | .54 .38 .69 .70 .74 .73 | .92 .75 .88 .89 .87 .87 | 0 | .87 .56 .94 .95 .94 .94 |
| S1.3a Splice1_E0x11_ar2n | .62 .64 .75 .75 .78 .77 | 1.18 1.13 1.17 1.17 1.15 1.15 | 0.03 % | 1.04 1.17 1.00 1.00 .99 .99 |
| S1.3b Splice1_E0x7_ar2n | .61 .64 .72 .73 .75 .75 | 1.20 1.16 1.17 1.18 1.15 1.15 | 0.07 % | 1.10 1.51 1.00 1.00 .98 .98 |
| S1.3c Splice1_E0x8_ar2n | .61 .68 .69 .69 .72 .72 | 1.15 1.08 1.11 1.12 1.09 1.09 | 0.06 % | 1.14 1.79 .99 .99 .98 .98 |
| S1.4 LinReg14_ar2n | .60 .62 .74 .74 .81 .79 | 1.24 1.22 1.16 1.17 1.16 1.15 | 0.10 % | .98 .97 .99 .98 1.03 1.03 |
| S1.5 LinReg16_ar2n | .64 .60 .78 .77 .83 .82 | 1.14 1.07 1.09 1.10 1.08 1.08 | 0 | 1.04 .94 1.08 1.06 1.11 1.10 |

No member diverged in any closure. Ensemble-mean bias at 0.5 TU −6 to −8.5 % in every closure (5 ICs:
noise-level). **Training vs held-out (LinReg1, LinReg7):** every training number lies inside the 90 %
range of random 5-IC subsets of the held-out 90 (LinReg1 ≤ 0.5 TU 0.72 vs 0.94 [0.61, 1.56]; 0.5–3 TU
1.25 vs 1.33 [1.03, 1.77]; LinReg7 0.41 vs 0.57 [0.33, 0.89]; bias at one lead ±10 points by
sampling) — no generalization gap visible at 5 ICs; LinReg1 too wide at 0.5–3 TU and LinReg7 too
narrow ≤ 0.5 TU hold in-sample. The defect rule (card amendment 7, partner-relative) flagged S1.1 for
the intended widening; Rik ran it anyway (card, Post hoc). S1.1 full hindcast: job 28033409 (packed).

## 26. Round 1, S1.1 = LinReg7 + AR(2): full hindcast and long runs (2026-10-13/15, Snellius + laptop)

Hindcast: job 28033409 (`run_d6_packed.sh`, A100, 10 tasks of 31–35 min), `out/D6_LinReg7_ar2n`
(digest 5616cb50c055 laptop = Snellius). Long runs: job 28099390 (`run_online_array.sh LinReg7_ar2n on`,
H100, 8:08–8:17 per replica), `out/TO_LRS/LinReg7_ar2n/` (desktop-built model; the laptop's own
round-off build moved to `TO_LRS/LinReg7_ar2n_laptopbuild/`), digest dfa1d64a4e21 laptop = Snellius.

- **vs LinReg1 (criterion):** CRPS_0.5 0.2338 vs 0.2208, +5.9 % [+0.0, +12.3]; CRPS_all +5.5 %
  [+2.6, +8.6]; δ₀.₅ +7.3 % [+1.0, +14.0]; calibrated 36 vs 28, +8 [+1, +13]. S fails; C fails on the
  margin (upper end +12.3 % > 10 %). Per band CRPS_0.5: better than LinReg1 in E[0,6] only (−0.010).
- **vs LinReg7 (partner):** CRPS_0.5 −11.1 % [−14.6, −7.7]; CRPS_all +0.9 % (n.r.); δ₀.₅ +0.5 % (n.r.);
  calibrated 36 vs 5, +31 [+20, +33].
- Hindcast spread–skill ≤ 0.5 TU 0.91–1.05, 0.5–3 TU 1.04–1.22; extreme ranks 0.16–0.20 (0.18
  calibrated); bias −4.2 / −6.0 % at 0.5 / 2.5 TU; 0 diverged; gate 350 of 1 080 000 steps, 14 members.
- **Long runs:** b −6.2 % [−7.3, −4.1]; D pooled 0.84 (single 0.55–1.07); ratio 1.24 (per QoI 1.31
  1.14 1.24 1.25 1.24 1.24); 5 of 5 stable; gate 0/0/25/83/7 of 39 900. **KS guard vs LinReg7: pass**
  (ranges overlap). Verdict vs LinReg1: G pass, S fail, C fail → does not improve.
- **Correction ACF in the long runs** (gated steps out): lag one record / LinReg7 / S1.1: Z[0,6] .96 /
  .43 / .93; E[0,6] .74 / .40 / .73; Z[7,15] .98 / .09 / .95; E[7,15] .99 / .09 / .98; small scales
  1.00 / .98 / 1.00, .99. The AR(2) restores the colour ridge removed.
- Paper: Sec. 7.1.1, Table `tab: res s11`, Figs. `results_s11_{fans,dqacf,longrun}.pdf`
  (`analysis/plot_results_round1.jl`).

## 27. LinReg7 + AR(1) by least squares (`LinReg7_ar1ls`), built 2026-10-15 (laptop)

`lrs_ar_variant.jl LinReg7 1ls` (new variant `ls`, `fit_ar(...; ls = true)` → `ar1_ls`; test V89).
Same mean and Σ_ξ = DRD construction as S1.1; only the AR differs. φ = 0.838 0.406 0.833 0.841 0.850
0.770 (the figure's `ar1_ls` on `train_residual`: 0.837 0.405 0.835 0.841 0.850 0.770; the two
residuals differ by the builder's per-QoI scaling and μ_η, and the ACF estimates by up to 0.002 in φ).
In Z[0,6] and Z[16,32] this is S1.1's AR (constrained AR(2) on the edge φ2 = 0): identical φ.
- Kernel power, full 6×6, as built / white: 2.72 1.95 3.23 3.30 3.05 3.06 (data 2.80 2.96 3.08 3.18
  2.72 2.74 under the §10h construction).
- Offline (teacher-forced 1–10 TU): marginal sd model / residual 0.97–1.01; one-step data innovation
  sd / σ_ξ 1.17 0.98 **0.61 0.53** 1.12 0.83 → expect over-dispersion at short leads in the middle band
  (φ ≈ 0.84 against ρ̂₁ 0.95 / 0.97: the AR(1) puts too much variance in the innovation).
- **Training hindcast** (job 28110566, A100, 17:59, `out/D6train_LinReg7_ar1ls`, 50 files; partner
  LinReg7 added to `train_hindcast.jl`'s PARTNER): 0 diverged; gate 11 of 60 000 steps (2 members).
  Spread–skill ≤ 0.5 TU 0.75 0.63 0.85 0.86 0.88 0.87 (S1.1 0.73 0.62 0.83 0.84 0.87 0.86), 0.5–3 TU
  1.26 1.12 1.19 1.20 1.17 1.17 (S1.1 1.26 1.12 1.20 1.21 1.19 1.18); extreme ranks ≤ 0.5 TU 0.17–0.29
  (S1.1 0.17–0.30); bias −8.4 / +4.2 % at 0.5 / 2.5 TU (S1.1 −8.5 / +4.5). **Indistinguishable from
  S1.1 at this sample.** The one-step middle-band over-dispersion the offline check predicts does not
  show over the first 0.5 TU (0.85 / 0.86 vs 0.83 / 0.84). Defect rule: flagged, as S1.1, for the same
  intended widening (ratio / LinReg7 1.85 1.44 2.16 2.19 2.08 2.09). Fans:
  `analysis/figures/train/train_fans_LinReg7_ar1ls.pdf`.
- Submitted 2026-10-15 (Rik: "submit both"): full hindcast job 28111209 (`run_d6_packed.sh`, A100,
  10 tasks, → `out/D6_LinReg7_ar1ls`); long runs job 28111211 (`run_online_array.sh LinReg7_ar1ls on`,
  H100, 5 replicas, → `out/TO_LRS/LinReg7_ar1ls/`). Model on Snellius: sha256 64c6c9a3… = laptop.
- **Results** (hindcast 10 tasks 31:44–34:08; long runs 8:08–8:16). `score_d6.jl --compare`, lead-wise,
  90 ICs; scoring log in the session scratchpad.
  - **vs S1.1 (AR(2), same mean, shared random numbers):** CRPS_0.5 −0.05 % [−0.23, +0.13]; CRPS_all
    −0.13 % (n.r.); δ₀.₅ +0.05 % (n.r.); calibrated 36 vs 36. **The AR order does not matter in the
    hindcast.**
  - **vs LinReg1 (criterion):** CRPS_0.5 0.2337 vs 0.2208, +5.8 % [−0.1, +12.2]; CRPS_all +5.4 %
    [+2.6, +8.3]; δ₀.₅ +7.4 % [+1.0, +14.1]; calibrated 36 vs 28, +8 [+1, +12]. S fails, C fails on the
    margin (+12.2 % > 10 %). Per band as S1.1: better than LinReg1 in E[0,6] only (−0.011).
  - **vs LinReg7 (partner):** CRPS_0.5 −11.2 % [−14.7, −7.7]; calibrated 36 vs 5, +31 [+19, +33].
  - 0 diverged; guard 780 of 1 080 000 hindcast steps (18 members, 15 ICs; S1.1 350, 14), none in the
    CRPS_0.5 window; long runs 127 of 199 500 (one run, 2 events; S1.1 115, 3 runs).
  - **Long runs:** b −6.6 % [−8.5, −5.0]; D pooled 0.90 (single 0.71–1.10); ratio 1.25 (per QoI 1.32
    1.16 1.25 1.26 1.26 1.26); 5 of 5 stable. KS guard vs LinReg7 (single 0.54–0.91): pass. S1.1: b
    −6.2 %, D 0.84 (0.55–1.07), ratio 1.24. Verdict vs LinReg1: G pass, S fail, C fail → does not improve.
  - **Correction ACF in the long runs** (gated steps out), lag one record / S1.1 / AR(1): Z[0,6] .96 /
    .93 / .93; E[0,6] .74 / .73 / .72; **Z[7,15] .98 / .95 / .89; E[7,15] .99 / .98 / .92**; small scales
    1.00 / 1.00 / 1.00, .99 / .99. The AR(1) is less persistent at lag one in the middle band, as its
    φ ≈ 0.84 predicts; max |mean − record| over lags 1–200 middle band .14 / .08 (S1.1 .14 / .03).
    Figure: `analysis/figures/train/dqacf_LinReg7_ar1_ar2.pdf`.

## 28. Step 2, LinReg1 + power-law scale (`LinReg1_pl`): training hindcast, full hindcast and long runs (2026-10-15/16, Snellius + laptop)

(§27 is `LinReg7_ar1ls`, from a parallel session.) Card
`analysis/cards/step2.md` (opened after the training hindcast; Rik saw it 2026-10-15). Artefact
`TO_LRS/LinReg1_pl` as built on 2026-10-07 (§17), re-checked with `--report`; Rik kept it although its
fit rows are steps 400–4000 and LinReg1's training rows 405–3999 (|Δβ| ≤ 0.009; card, Settings).
Runs from the Snellius checkout `conditional-density_time-series` @ `697e074f` (the branch
`step2-powerlaw-scale` differs only in comments, laptop-only builders, tests, analysis).

**Implementation review (2026-10-15, read-only agent):** no result-changing bug; units, state (q*^n,
physical), μ_η, clip (never binds in-sample; 2–3 % of 10–100 TU steps above, ~0 below) and the common
random numbers checked end to end on the real files (same RNG state after replay + gate + 400 steps;
per-QoI correlation of paired deviations ≥ 0.9999; V83 now pins this). Average scaled variance on the training states
1.000–1.005 × diag Σ (these review numbers come from the agent's own checks, not a repo script). Added to V83: the state passed through `get_next_item_timeseries` (vs scaled q*
and the previous level) and the built `LinReg1_pl` against LinReg1; `--report` compares with a
tolerance (Newton stop: |Δβ| ~ 3e-9 across machines). 413 tests pass.

**Training hindcast** (job 28110732, `out/D6train_LinReg1_pl`; §25's protocol): no divergence, guard
246 → 0 firings, spread–skill ≤ 0.5 TU .63 .73 .74 .74 .79 .78 (LinReg1 .61–.78; ratio to LinReg1
1.01–1.06, no defect), 0.5–3 TU 1.08–1.16 (LinReg1 1.22–1.30); member-steps below the training range
at 0.5–3 TU 0.6–1.0 % vs 2.0–3.4 %.

**Full hindcast** (job 28112414, packed, gpu_a100, 32–34 min per task; `out/D6_LinReg1_pl`, 900
files, digest 4f26d1b4aea1 laptop = Snellius) and **long runs** (28112415 replicas 1–3; 4–5 cancelled
at dispatch for `reason=budget`, rerun as 28112831; ~8:10 per replica on gpu_h100;
`out/TO_LRS/LinReg1_pl/`, digest eebb4d3183b7 laptop = Snellius):

- **vs LinReg1:** CRPS_0.5 0.2202 vs 0.2208, −0.3 % [−1.0, +0.5]; CRPS_all +0.5 % [−0.7, +1.9];
  δ₀.₅ −0.2 % [−0.6, +0.2]; calibrated 27 vs 28, −1 [−2, +6] (reference 35.7). None resolved.
- **vs LinReg7:** CRPS_0.5 −16.3 % [−22.9, −10.4]; CRPS_all −3.9 % [−7.1, −0.7]; δ₀.₅ −6.5 %
  [−12.4, −0.7]; calibrated +22 [+14, +29].
- Spread vs error (joint mask, `train_hindcast.jl --full`): ensemble sd LinReg1_pl / LinReg1 0.91–1.00 at
  every lead and QoI (0.93–0.94 in the middle and small scales already at lead 25); ensemble-mean
  rmse 0.99–1.01 up to lead 400, 0.95–0.98 at lead 1000. So r falls through the spread.
- r per lead a few % below LinReg1's almost everywhere: leads 50–100 0.77–0.91 (0.78–0.93), 400
  1.06–1.13 (1.14–1.24), 1000 1.33–1.43 (1.37–1.48). Lost cell: E[16,32] at lead 100 (0.80 → 0.79).
- Bias of the ensemble mean −2.8 / −5.0 % at 0.5 / 2.5 TU (LinReg1 −2.9 / −5.9). 0 diverged (LinReg1 3).
  Guard 2146 of 1 080 000 steps (0.20 %), 16 members, 15 ICs (LinReg1 0.42 %, 35, 27).
  Member-steps at leads 201–1200 with the level below its training range (the clip floor): 1.7–2.2 %
  vs LinReg1's 2.7–3.4 % (reference 0–0.3 %), about a third fewer (`train_hindcast.jl --full`).
- **Long runs:** 5 of 5 stable; b −6.1 % [−7.4, −3.2] (LinReg1 −7.3 [−9.5, −4.2]); D pooled 0.79
  (single 0.57–0.95; LinReg1 0.84, 0.59–1.01); ratio 1.36 (per QoI 1.42 1.36 1.35 1.36 1.35 1.35;
  LinReg1 1.53); guard 83 / 0 / 488 / 0 / 243 of 39 900 = 0.41 % (LinReg1 1.13 %), first firing
  at 58.9 TU in replicas 1 and 3 (shared forcing).
- **Verdict vs LinReg1:** G pass, S fail, C fail → **does not improve.** The scale buys stability
  (half the guard firings, no divergence) but neither skill nor calibration; the offline 0.48
  nats/step does not carry (memory #75, now for a fixed physical form too).
- Figures (`plot_results_round1.jl --step s2`): long-run pooled KS per QoI 0.14 0.10 0.14 0.14 0.13
  0.13 (LinReg1 0.14 0.11 0.15 0.15 0.14 0.14); two runs dive together near 59 TU (where the
  long-run guard first fires, shared forcing). Correction ACF in the long runs (gated steps + 5 out:
  157 / 0 / 715 / 0 / 435): lag one record / LinReg1_pl Z[0,6] .96 / .96, E[0,6] .74 / .76, Z[7,15]
  .98 / .98, E[7,15] .99 / .98, small scales 1.00 / 1.00; max |mean − record| 0.11 0.07 0.20 0.17
  0.18 0.16 (LinReg1 0.06 0.17 0.16 0.11 0.18 0.17): close to LinReg1's, slightly more persistent in
  Z[0,6] and the middle band.
- Paper: Sec. 7.2 (`sec:res-scale`), Table `tab: res s2`, Figs. `results_s2_{fans,traj,dqacf}.pdf`
  (`fig:res-s2-fans`, `fig:res-s2-longrun`, `fig:res-s2-dqacf`).
- **Reproduce** (from `lib/RikFlow`, `--project=analysis`; each reprints the numbers above):
  `score_d6.jl --compare <out>/D6_LinReg1_pl <out>/D6_LinReg1` (and `.../D6_LinReg7`): CRPS, δ₀.₅,
  calibrated counts, clauses; `train_hindcast.jl LinReg1 LinReg1_pl` (training hindcast, defect rule,
  spread/error split, below-range share) and `train_hindcast.jl --full LinReg1 LinReg1_pl` (full
  hindcast: spread/error split, r per lead, below-range share); `baseline_extras.jl LinReg1_pl` §1
  (bias in %); `gate_census.jl LinReg1_pl LinReg1` (guard, hindcast and long runs);
  `longrun_stats.jl LinReg1 LinReg7 LinReg1_pl` (b, D, ratio); `plot_results_round1.jl --step s2
  fans dqacf traj` (figures). Since 2026-10-16 `baseline_extras.jl` and `gate_census.jl` take
  closure names, `plot_results_round1.jl` takes `--step`, and `train_hindcast.jl` has the step-2
  section and `--full`.

## 29. Step 2 on LinReg7: S2b = LinReg7 + power-law scale, S2c = LinReg7 + AR(2) + power-law scale (2026-10-16, laptop + Snellius; Rik: "do both")

Card `analysis/cards/step2_linreg7.md` (written before any run). Methods: closures.tex §Step 2, Eq.
`eq: power law AR`. S2c scales the coloured residual, η = μ_η + s(q*) ⊙ z, z an AR(2) in unit scale.

**Code.** `time_series_methods.jl`: AR + scale no longer refused; `draw_eta` draws the AR path's ξ
(one per step) and multiplies z by f(q*); `ar_warm_residual!` pushes the realised residual ÷ f(q*).
`run_d6.jl` prints β. Builder `lrs_scale_variant.jl LinReg7 --ar2n`: the scale exactly as
`LinReg7_pl`, the AR(2) by `fit_ar(Z ./ f, 2; nonneg = true)`. V83 items added: AR + scale at β = 0 is
the AR closure bit for bit (outputs, RNG, warm state); at β ≠ 0 the innovations equal the AR closure's
to Float32 round-off (< 1e-4 sd over 290 steps; without the factor the misfit is > 1e-2) and the warm
state is the AR closure's ÷ f; the built files against LinReg7. 1012 tests pass (+5 pre-existing
`@test_broken` in `test_round1.jl`); V83 alone 306.

**Artefacts** (laptop, 2026-10-16; `--report` re-checks both exactly):
- `LinReg7_pl`: β 1.029 / 0.509 / 1.358 / 0.956 / 0.717 / 1.058, fit-window gain 0.273 nats/step (§17:
  0.273, held out 0.283); deployed draws ÷ f have covariance Σ_ε to 0.008; quintile sd pattern of the
  draws follows the data's (Z[7,15] model 0.63 .. 1.25 vs data 0.51 .. 1.28).
- `LinReg7_ar2n_pl`: the same scale keys; φ1 / φ2 on Z ÷ f .826/0, .458/−.052, 1.215/−.325,
  1.573/−.634, .873/0, .796/0 (on Z, laptop refit of S1.1's: .838/0, .451/−.047, 1.221/−.340,
  1.608/−.669, .850/0, .833/−.054; the constraint now also binds in E[16,32]). σ_ξ / sd(Z ÷ f) 0.21–0.90.
  Teacher-forced sanity: warm state = data's Z ÷ f to 1e-15; model z ACF follows the AR's; marginal sd
  model / data 0.97–1.03; one-step xi_d / σ_ξ 1.17 / 1.00 / 0.62 / 0.68 / 1.16 / 0.84 (S1.1's pattern:
  under-dispersed one step in Z[0,6] / Z[16,32], over-dispersed in the middle band).
- sha256 `LinReg.jld2`: `LinReg7_pl` 0e546b47…, `LinReg7_ar2n_pl` 8f2c9803…, equal on Snellius.

**Smoke (laptop CPU, S2c, IC 42, 1 member, 200 lead steps):** warm-up dQ bit-identical (and equal to
S1.1's member 1 there), gate 0/200, finite; the forecast differs from S1.1's member from the first
step.

**S2b training hindcast** (job 28127114, `out/D6train_LinReg7_pl`, 50 files, laptop = Snellius):
no divergence, no guard firing; spread–skill ≤ 0.5 TU .42 .45 .41 .40 .43 .43 (LinReg7 .40–.44, ratio
1.03 in every QoI: no defect), 0.5–3 TU .82–.88 (LinReg7 .78–.84). Spread / error against LinReg7
≤ 0.5 TU 1.03 / 1.00, 1–3 TU 1.02–1.04 / 0.97–0.98. Below-range member steps 0.2–0.5 % (LinReg7
0.1–0.4 %). S2c: not yet run on Snellius (needs the new sampler there).

**S2c training hindcast** (job 28361794, 2026-10-20, Snellius @ `0495dbb6`; `out/D6train_LinReg7_ar2n_pl`,
50 files, laptop = Snellius): no divergence, no guard firing (S1.1 22 steps); spread–skill ≤ 0.5 TU
.74 .63 .85 .86 .89 .88 (S1.1 .73–.87; ratio 1.01–1.03: no defect), 0.5–3 TU 1.10–1.24. Spread / error
against S1.1 ≤ 0.5 TU 1.00–1.02 / 0.99–1.00, 1–3 TU 0.99–1.01 / 1.00–1.02. Below-range member steps
1.3–1.7 % (S1.1 1.7–2.3 %). Both S2b and S2c are cleared for their full runs (card review pending).

## 30. Step-3 CNN: one-step CRPS against the one-step likelihood (2026-10-23, laptop CPU; Rik asked)

`cnn_mean_fit.jl` `RIKFLOW_CNN_LOSS=crps`: the closed-form Gaussian CRPS per QoI, summed, under a head
of marginal sds exp(bd) trained with the network (`Araw` frozen; hand-written adjoint, checked against
central differences to 4e-7 in Float32). Every fit now also prints the validation CRPS with the diagonal
of Σ refitted to the fit rows (LS 0.6158) and its own head's sd / validation rms. Everything else the
step-3 defaults (fit 1–8.2 TU, early stop on 8.2–10 TU, cap 40 000). Out: `TO_LSTM/step3/lossmatch_*`.

| loss, wd (seeds) | best update | val ½SSE (LS .2050) | val CRPS, Σ refit | val NLL, Σ refit (LS −6.95) | 10–100 TU rms / LS | own head sd / val rms |
|---|---|---|---|---|---|---|
| NLL, 0.1 (1–3) | 22–39k | .2020–.2031 | .618–.620 | −6.71…−6.77 | 1.01 1.00 1.16–1.19 1.23–1.27 1.35–1.47 1.27–1.35 | 1.11–1.12 1.10–1.11 .87–.88 .88–.89 .85 .83–.84 |
| NLL, 0.3 (1–3) | 30–37k | .2026–.2033 | .625–.628 | −6.63…−6.65 | 1.03 1.01 1.25–1.29 1.30–1.39 1.46–1.55 1.35–1.39 | 1.15 1.12 .90–.91 .92–.94 .86–.87 .86 |
| CRPS, 0.1 (1–3) | 4.9–6.6k | .2166–.2261 | .657–.668 | −4.79…−5.04 | 1.10–1.12 1.05 1.37–1.46 1.96–2.00 1.47–1.65 1.41–1.49 | .93–.98 .96–.98 .79–.86 .85–1.06 .81–1.01 .83–1.01 |
| CRPS, 0.3 (1–3) | 36–37k (cap) | .2042–.2065 | .622–.626 | −6.02…−6.19 | 1.02–1.03 1.01 1.12–1.14 1.26–1.29 1.24–1.28 1.14–1.20 | 1.04–1.05 1.04–1.05 .80–.81 .84–.86 .80 .77–.78 |

Seed 1 only, CRPS: wd 0.01 ½SSE .2482 / CRPS .712; wd 1 .2050 / .650; lr 3e-4 .2233 / .671; head
started at LS's sds .2140 / .640.

- **On validation the likelihood wins at each loss's best weight decay** (NLL 0.1, CRPS 0.3): ½SSE
  .2020–.2031 vs .2042–.2065, CRPS .618–.620 vs .622–.626 (the CRPS-trained net loses on its own
  score), NLL −6.7 vs −6.1. Neither beats LS on validation CRPS (.616). At wd 0.1 the CRPS fit stops
  early (best at ~5k) and is 6–10 % worse in ½SSE: it needs the stronger weight decay.
- **CRPS heads are narrower**: own sd / validation rms ~7–11 % below the NLL heads' at the same wd in
  every QoI (the Monte Carlo of `meta_files/lit_crps_loss_2026-10-23.md` §5 predicted 7 % for a
  residual shaped like LinReg1's). Both heads are under-dispersed out of sample except in the large
  scales.
- **10–100 TU (held out, not for selection):** CRPS at wd 0.3 extrapolates better in the middle and
  small scales, 3/3 seeds, against NLL at either wd (e.g. Z[16,32]/E[16,32] 1.24–1.28 / 1.14–1.20 vs
  1.35–1.55 / 1.27–1.39). Not from the weight decay: NLL at 0.3 is worse there than at 0.1.
- For step 3 (Σ refitted after training) this is a question about the mean only: the validation rule
  keeps the likelihood.

## 31. Step 3 offline: the network mean — MLP and CNN probes, then the CNN architecture (2026-10-22/23, laptop + desktop; Rik asked)

Paper Sec. 6 (`sec:mlp-offline`, skeleton only): fit the network mean offline and analyse its residual as
Sec. 5 does LinReg1's, before any coupled run. Branch `step3-mlp-offline` (worktrees `code_base_step3/`,
`paper_step3/`; desktop `/export/scratch2/rik/time_series_TO_step3`).

**Data, shared by every fit (`tools/step3_data.jl`).** Target dQ^n = q^n − q^{n*} from the record's levels
(column n+1 of `q` minus column n of `q_star`), **not** the recorded `rec.dQ`: the two differ by up to 0.12
sd(dQ) per step, 0.04 rms in the small scales, about ⅔ of LinReg1's whole residual there. Input: LinReg1's
regressor (h = 5) through a fixed map, `[q*^n | dQ^{n-k}, q*^{n-k} | 1 | Δq*^{n-k}]`, 97 entries, each dQ and
Δq* = q*^{n-k+1} − q*^{n-k} standardised on 1–10 TU (stored as `scaling.input_map`). Every entry of the input
and the target is rebuilt from the raw record and checked (8e-14); least squares on the input is LinReg1
exactly (1e-12). Condition number of the input on its range 2.3e4 (raw regressor 1.9e6; dQ history alone 2.1e6,
the predictor lags stay collinear). Protocol: fit on 1–8.2 TU, early stop on 8.2–10 TU (validation), batch 256,
learning rate ×0.3 after 30 validations without a new best (floor 1e-4), stop at the floor after 80 more, cap
40 000 updates; 10–100 TU is held out (scored, never used to select). Every fit is scored against least squares
fitted on the same rows; since 2026-10-22 evening also against LinReg1 (h = 5) for any h.

**MLP** (`tools/mlp_mean_fit.jl`; library `LSTMSpec` `n_layers`, `n_in`, tests V90/V91). Depth 4 (Rik),
width {16, 64, 128} × wd {0, 1e-2, 1e-1} × 3 seeds, lr 1e-2, likelihood: best 4 × 16 at wd 0.1, validation
½SSE ≈ 0.215 against LS 0.205; widths 64/128 peak at 100–300 updates. Probes (seed 1): lr 1e-3 gives ½SSE
0.2065 but 10–100 TU rms/LS 1.04 1.01 1.36 1.63 1.93 1.80; per-QoI RMSE loss 0.2169, 1.06 1.02 1.20 1.48 1.62
1.55; squared-error loss, a least-squares-seeded head and longer training worse. 11 % of the 10–100 TU states
have an input outside the 1–8.2 TU range: there the MLP is 1.8–3.2 × LS in the middle and small scales,
inside 1.2–1.3 ×: bounded tanh units do not extrapolate as a linear map does.

**CNN** (`tools/cnn_mean_fit.jl`, Lux; offline only, the closure path has no convolutional arch). The 5
history steps as a sequence, channels [q*^{n-k}, dQ^{n-k}, Δq*^{n-k}] (18), two Conv1D (kernel 2, 16 channels,
tanh), q*^n appended, Dense 64-64 (tanh), 9 190 weights. The loss decides it: likelihood ½SSE 0.204 against
0.36 (squared error) and 0.33 (per-QoI RMSE). Head started at Σ = I equals the least-squares-seeded head
within seed noise (3 seeds each) and is the default (Rik). Seed 1: within 0–10 % of LS on 10–100 TU states
inside the training range, 1.03–2.20 × outside. Lost: q* in the sequence with zero-padded dQ^n and a mask
(± appended at the end; kernels 2, 3), 32 channels, wd 0 (best at 6–7k updates; run on to 200 000 updates
without early stopping: no later improvement, the head over-fits), ReLU (He init, lr × wd grid, also with the
RMSE loss: best wd 1 + RMSE, ½SSE 0.220, 1.10 1.01 1.46 1.91 2.10 1.68).

**Architecture study** (desktop CPU; Rik: are q* increments against the idea of a CNN; kernels 3–4;
histories 10, 15; channels 16, 32; no pooling). Against LinReg1 (h = 5): validation NLL −6.95, ½SSE 0.205.

| CNN (16 ch unless noted) | wd | seeds | val NLL | val ½SSE | 10–100 TU rms / LinReg1, Z/E[0,6] Z/E[7,15] Z/E[16,32] |
|---|---|---|---|---|---|
| **h 5, k2, q* increments + plain** | **0.1** | 3 | **−6.71…−6.77** | .2023–.2030 | 1.01–1.02 1.00 1.15–1.19 1.23–1.28 1.36–1.42 1.28–1.31 |
| h 5, k2, q* plain only | 0.1 | 3 | −6.56…−6.59 | .2077–.2110 | 1.06–1.07 1.04 1.26–1.28 1.33–1.36 1.40–1.49 1.34–1.41 |
| h 5, k2, q* relative to now | 0.1 | 3 | −6.70…−6.78 | .2010–.2047 | 1.01–1.02 1.00 1.19–1.24 1.26–1.35 1.53–1.62 1.45–1.52 |
| h 5, k2 | 0.3 | 3 | −6.62…−6.65 | .2027–.2030 | 1.02–1.03 1.01 1.25–1.29 1.30–1.39 1.48–1.55 1.36–1.38 |
| h 10, k2 | 0.3 | 3 | −6.62…−6.67 | .2038–.2053 | 1.03 1.01–1.02 1.23–1.26 1.25–1.29 1.53–1.65 1.38–1.53 |
| h 10, k4 | 0.3 | 3 | −6.59…−6.67 | .2046–.2054 | 1.03–1.04 1.01 1.30–1.31 1.38–1.42 1.58–1.71 1.46–1.58 |
| h 15, k4 | 0.3 | 3 | −6.28…−6.42 | .2072–.2091 | 1.04–1.05 1.02 1.28–1.36 1.33–1.56 1.70–1.80 1.53–1.69 |
| h 10/15, any k, wd 0.1 | 0.1 | 3 | −0.2…−6.4 | .206–.36 | 1.03–1.5 1.0–1.25 1.3–2.9 1.4–4.5 1.6–3.3 1.5–3.0 |
| h 10/15, 32 ch | 0.3/1 | 1 | −1.4…−6.4 | .207–.30 | never better than 16 ch; at h 15 it over-fits within ~1 000 updates at wd 0.3 |
| any h, wd 1 or 3 (16 ch) | 1/3 | 1 | −3.1…−5.8 | .24–.50 | under-fits |

- Input (step 1): increments + plain and relative-to-now tie on validation; plain only is worse. Rik chose
  increments + plain (it extrapolates better on 10–100 TU in the small scales, which is held out: noted).
- Longer histories over-fit at wd 0.1 (best update 1k–23k against 22k–38k at h 5); at wd 0.3 they reach
  LinReg1's validation error but stay behind h 5 in the small scales. Larger kernels help at long histories
  at wd 0.1 (h 10: k4 > k3 > k2), not at their best wd. So: **h 5, k2, 16 channels, wd 0.1** stays.
- Full table, 50 seed-1 rows of h × k × channels × wd: `/export/scratch2/rik/tmp/step3_summary.txt`.
- GPU (`RIKFLOW_CNN_DEVICE=gpu`, `cuDNN` in `training/Project.toml`): reproduces the CPU fit to the last
  digit; per update ≈ CPU at batch 256, 8 × faster at full batch. 🔴 On the desktop it gave CUDA launch failures,
  an illegal address and a corrupted host→device copy (indices arriving as zeros, with no other GPU user),
  and the machine crashed on 2026-10-23 ~09:58; the six lost fits were rerun on the CPU. Use the CPU there.

**Reproduce** (from `lib/RikFlow`, `--project=training`; on the desktop wrap in `script -qfec`):
```bash
# the step-3 CNN (defaults), 3 seeds; the history length is RIKFLOW_MLP_H (step3_data.jl)
julia --startup-file=no --project=training exp_square_HIT/tools/cnn_mean_fit.jl
# one row of the study, e.g. h 10, kernel 4, wd 0.3, seed 2
RIKFLOW_MLP_H=10 RIKFLOW_CNN_K=4 RIKFLOW_CNN_WDS=0.3 RIKFLOW_CNN_SEEDS=2 RIKFLOW_CNN_OUT=step3/grid_x \
  julia --startup-file=no --project=training exp_square_HIT/tools/cnn_mean_fit.jl
# the MLP grid and its residual analysis
julia --startup-file=no --project=training exp_square_HIT/tools/mlp_mean_fit.jl
julia --startup-file=no --project=analysis analysis/mlp_residual.jl step3/MLP_h5_d4_dqinc
```

## 32. Step 3 offline: refit, loss table, weight-decay sweep and the residual vs LinReg1 (2026-10-23, desktop CPU; Rik asked)

Paper Sec. 6 written from this (paper branch `step3-mlp-offline`). `cnn_mean_fit.jl RIKFLOW_CNN_REFIT=1`:
after stage 1, the same network trained again on all of 1–10 TU for its stage-1 best number of updates
at the replayed stage-1 learning rate; `pred.jld2` holds the predictions on the whole record. One seed per
process; 48 + 6 fits, ~2 min each, 16 at a time (`/export/scratch2/rik/tmp/run_sweep.sh`).
Outputs `TO_LSTM/step3/grid_sw_<loss>_wd<wd>_s<seed>` (nll wd 0.1 and crps wd 0.3 are links to
`grid_refit_*`). Analysis: `analysis/net_sweep.jl` (table, sweep figure, range split, decomposition;
`step3/net_sweep.log`) and `analysis/net_residual.jl` (scale, shape; `step3/net_residual.log`).

**Loss table** (seed means; wd chosen by each loss's own validation value over {0, .01, .03, .1, .3, 1}):

| | wd | val ½SE | val NLL | val CRPS | 10–100 TU rms / LinReg1, Z/E[0,6] Z/E[7,15] Z/E[16,32] |
|---|---|---|---|---|---|
| LinReg1 (LS on 1–8.2 TU) | – | 0.2050 | −6.95 | 0.6158 | 1 |
| likelihood | 0.1 | 0.2027 | −6.73 | 0.6188 | 1.02 1.00 1.15 1.23 1.39 1.28 |
| CRPS | 0.3 | 0.2049 | −6.11 | 0.6232 | 1.02 1.00 1.11 1.25 1.27 1.18 |
| RMSE | 0.3 | 0.2039 | −6.10 | 0.6227 | 1.02 1.00 1.11 1.24 1.24 1.16 |

NLL/CRPS: the constant Gaussian fitted to the fit-row residuals (full Σ / per-QoI sd), as the closures
do. On 1–10 TU the refitted networks are 0–9 % WORSE than LinReg1 (likelihood ≤ 1.04, CRPS ≤ 1.09):
no offline gain from the nonlinearity anywhere.

**Colour = departure from LinReg1** (Rik: "the weight decay has a non monotone effect on the ACF").
R_net = R_LinReg1 + d, d = difference of the predictions. cor(d, R_LinReg1) ≤ 0.07 in size; d is as
persistent as dQ (small scales ρ1 0.87–0.97, long-run ratio mostly 100–155, every wd and loss), so the
residual's colour = share of d in its variance ≈ 1 − (σ_LinReg1/σ_net)² (ρ1 from the parts within 0.04
of measured, except wd 1). That share is U-shaped in wd: small wd → early stop at 3–11k updates (CRPS/RMSE
under-fit the middle band even on 1–10 TU, up to 1.41×; likelihood fits 1–10 TU but errs held out);
wd 1 → shrinkage, coloured in sample too. The smallest error has the whitest residual; no colour–error
trade-off as with ridge. Chosen wd, 10–100 TU: ρ1 0.2–0.5 mid/small, small-scale ratio 68/50
(likelihood), 46/30 (CRPS), LinReg1 1.4/1.3.

**Range split**: 6.3 % of 10–100 TU steps have some q*_j outside its 1–10 TU range; there the likelihood
CNN is 1.4–2.3× LinReg1 (inside 1.08–1.12×), these steps carry 58–82 % of its excess SSE (mid/small), its
mean there is −2.2/−1.8 × LinReg1 rms in the small scales (too large a correction). Masking them (lag
pairs dropped) the small-scale ratio falls 68/50 → 9/7 (LinReg1 1.1). CRPS: mean −1.5/−1.2, 46/30 → 6.5/4.5.

**Scale/shape** (first seed): β within 0.25 of LinReg1's; on 10–100 TU the highest-tenth spread 2.1–2.6
(likelihood) / 1.9–2.3 (CRPS) vs 1.6, bin mean there −0.9…−1.6; power-law held-out gain 0.91 / 0.79 vs
0.48 nats/step. Power-law-scaled tails on 10–100 TU 2.8–3.8× / 2.3–3.2× Gaussian (LinReg1 < 2×), skewed
negative in the small scales; Gaussian on 1–10 TU.

**Cap raised to 200 000** (Rik): the 15 fits that had reached 40 000 updates (chosen wd of each loss;
wd 1 for CRPS and RMSE) redone as `step3/grid_cap_*` (the 39 floor-stopped fits linked unchanged); all
now stop at the floor after 40.4–64.2k updates, 10 of 15 best iterates unchanged, likelihood seed 1
38.4k → 56.2k. Table: likelihood 0.2027 / −6.74 / 0.6187, 1.02 1.00 1.15 1.22 1.40 1.29; CRPS 0.2050 /
−6.11 / 0.6231, 1.02 1.00 1.12 1.25 1.26 1.18; RMSE 0.2040 / −6.08 / 0.6226, 1.02 1.00 1.11 1.25 1.23
1.15. Chosen wd unchanged; conclusions unchanged (`step3/net_sweep_cap.log`, `net_residual_cap.log`;
`NETSWEEP_PREFIX=step3/grid_cap_`). Paper Sec. 6 uses these.

Caveat: the validation window (8.2–10 TU) lies inside the training range and cannot see the
extrapolation that dominates 10–100 TU (the loss ranking reverses there).

```bash
# one sweep fit (desktop: wrap in script -qfec; OPENBLAS_NUM_THREADS=1 for 16 in parallel)
RIKFLOW_CNN_REFIT=1 RIKFLOW_CNN_LOSS=crps RIKFLOW_CNN_WDS=0.3 RIKFLOW_CNN_SEEDS=1 RIKFLOW_CNN_OUT=step3/grid_sw_crps_wd0.3_s1 \
  julia --startup-file=no --project=training exp_square_HIT/tools/cnn_mean_fit.jl
PAPER_FIG_DIR=<dir> julia --startup-file=no --project=analysis analysis/net_sweep.jl
PAPER_FIG_DIR=<dir> julia --startup-file=no --project=analysis analysis/net_residual.jl \
  likelihood=step3/grid_refit_nll_s1,step3/grid_refit_nll_s2,step3/grid_refit_nll_s3 \
  CRPS=step3/grid_refit_crps_s1,step3/grid_refit_crps_s2,step3/grid_refit_crps_s3
```

## 33. Step 3a closures on the network path: the CNN in `StochLSTM`, shared noise, configs a1-c1 (2026-10-23; Rik asked)

Rik: RMSE is the first stepping stone; likelihood / CRPS mix the mean with the covariance head
(extensions). Run list (Rik): a1 CNN-RMSE + MVG, a2 CNN-CRPS + MVG, a3 CNN-CRPS + head as trained, a3'
CNN-CRPS + learned sds with refitted correlations, b1 CNN-RMSE + AR(2), c1 CNN-RMSE + power law; Σ refitted
about ZERO; first seed, chosen wd (0.3 for both); step 4 not in this campaign. Built on the NETWORK path
(Rik: "the noise models could be shared between the paths").

**Code** (branch `step3-cnn-closure`):
- `LSTMSpec(arch = :cnn, n_conv, kernel)`; `LSTMWeights.Cv` (W1, b1, W2, b2, seq_index, q_index);
  `conv1d_tanh` / `cnn_features` / `cnn_window!` (stdlib; NNlib's flipped-kernel convolution, Lux's
  FlattenLayer order), the dense part shared with `:dense` (`dense_hidden`); `cnn_weights` converts the
  Lux parameter tree of `cnn_mean_fit.jl`; save/load carry `n_conv`, `kernel`, `Cv`. window = 1, no latent.
- `src/ts_noise.jl`: `AR_BURNIN`, `ar_stationary`, `ar_push!`, `ar_advance!`, `ar_state`, moved out of
  `time_series_methods.jl` unchanged; `LinReg`'s `ar_step!` = `ar_advance!(ar, rand(rng, xi_distr))`.
  LinReg bit-identical: 7 deployed files (white, `_pl`, `_ar2n`, `_ar2n_pl`, `_ar1ls`) x 1600 steps, old vs
  new code, bit patterns equal (scratch `linreg_bitcheck.jl`); V73 passes.
- `StochLSTM` emission options in the scaling: `ar_phi` (p ≤ 2; the emission draw is the innovation, the
  head Σ_ξ; warm start from the last p replayed steps, residual = recorded dQ in the target units − the
  network's mean, no draw; burn-in fallback) and `scale_beta/qref/qclip` (noise × f(q*), of the AR state
  when both). N_Q normals per step either way; the gate censors after the state advances.
- Tests: V92 (Lux suite: cnn_window! == the Lux CNN, save/load), V93 (spec, conv layout, rng count),
  V94 (AR = shared recursion, φ = 0 / β = 0 = white, warm start, power law, gate).

**Configs** (`exp_square_HIT/tools/cnn_closure_export.jl <run> <noise> <name>`, training project; files
`output/TO_LSTM/step3/closures/<name>/StochLSTM_seed1.jld2`, D6_MODEL = step3/closures/<name>):

| | name | network (seed 1, refit on 1-10 TU) | noise |
|---|---|---|---|
| a1 | CNN_rmse_mvg | grid_cap_rmse_wd0.3_s1 | MVG about zero |
| a2 | CNN_crps_mvg | grid_cap_crps_wd0.3_s1 | MVG about zero |
| a3 | CNN_crps_head | grid_cap_crps_wd0.3_s1 | learned sds (0.92-0.97 of the residual's), no correlation |
| a3' | CNN_crps_headcorr | grid_cap_crps_wd0.3_s1 | learned sds + refitted correlation |
| b1 | CNN_rmse_ar2n | grid_cap_rmse_wd0.3_s1 | AR(2) `fit_ar(Z, 2; nonneg)`: φ1 0.019 0.010 0.071 0.156 0.097 0.072, φ2 −0.002 / 0 |
| c1 | CNN_rmse_pl | grid_cap_rmse_wd0.3_s1 | power law `fit_scale`: β 0.52 0.55 1.62 1.48 1.23 1.32 |

Translation check (deployed StochLSTM, stochastic = false, 100-step warm-up from the record as D6, one
prediction, 300 steps over 1-100 TU, against the Lux prediction): max 8.9e-5, rms 7.5e-6 sd(dQ) for
every config -- the Float32 lag window, dQ^{n-k} = q − q* formed from it; tolerance 1e-3.

**Offline AR check** (scratch `ar_check.jl`, desktop): on 1-10 TU the CNN residual is nearly white (ρ1
≤ 0.13); the constrained AR(2) collapses to AR(1) in 5 of 6 QoIs (φ2 = 0), φ 0.01-0.16; it misses the
training ACF by up to 0.18 (E[7,15], ratio 7.7 vs AR 1.4) and the 10-100 TU colour entirely (small scales
ρ1 0.26-0.37 vs 0.07-0.10; ratio 24-41 vs 1.2). So b1 adds little colour; its AR(1) twin is redundant.

Not done: no online runs (Snellius); the long-run script deploys via RIKFLOW_M4_MODEL_DIR (any
model_index row with n_replicas = 5; the fit carries no `cfg`, so no cell check).

## 34. Input-noise training: the noise-feedback probe, LinReg1_nt and the noise-trained CNN (2026-10-26, laptop CPU; Rik asked)

Motivation (post hoc, a1's held-out fans): a1 leaves the reference from the first leads. Rik's proposal: train on
inputs carrying the closure's own noise. 🔒 Construction (claude_memory.md standing decision; `exp_square_HIT/tools/
step3_innoise.jl`, pairing asserted through the input map to 2e-16): every correction in the window carries one η,
the levels the running sum, anchored at the prediction step (q^{n*} and the target are the record's).

**Probe** (`cnn_mean_fit.jl`, RIKFLOW_CNN_PROBE=<run>): each model with the window noise of its own MVG, the same
standard normals. Gain = rms(noisy − clean mean) / sd(η), per QoI Z,E[0,6] Z,E[7,15] Z,E[16,32], 10-100 TU:

| model | rms clean / LinReg1's | noisy / clean | gain |
|---|---|---|---|
| LinReg1 | 1 | 1.31 1.32 2.57 2.48 1.39 1.59 | 0.89 0.92 2.43 2.35 1.00 1.27 |
| a1 (CNN, RMSE) | 1.02 1.00 1.12 1.27 1.24 1.16 | 1.21 1.21 2.43 2.00 1.19 1.43 | 0.73 0.73 2.45 2.11 0.79 1.16 |
| LinReg1 + noise, one pass (Σ = LinReg1's) | 1.06 1.06 1.28 1.25 1.02 1.08 | 1.09 1.08 1.47 1.50 1.07 1.16 | 0.46 0.44 1.11 1.14 0.39 0.61 |
| CNN noise-trained, round 5 (below) | 1.16 1.10 2.15 2.55 1.46 1.48 | 1.07 1.06 1.15 1.18 1.03 1.07 | 0.42 0.39 0.65 0.77 0.30 0.44 |

The feedback is large in both untrained means (middle band: the mean answers the window noise 2.4x as strongly as
the noise itself), and NOT larger in a1: it does not explain a1 < LinReg1 (with noise, a1's one-step error is
0.92-1.06 of LinReg1's). Training with the noise halves to thirds the gain at a clean-error cost -- LinReg7's
signature (worse offline, better online).

**LinReg1_nt** (`exp_square_HIT/tools/lrs_noise_variant.jl`, `output/TO_LRS/LinReg1_nt`, sha256 3bf7358d…): c' =
(X'X + N S_dx(Σ)) \ X'Y on LinReg1's own rows (405-3999; zero noise reproduces its c to 4.9e-11), Σ = cov(y − cx) +
c S_dx c' iterated to a fixed point (52 iterations, 1e-12). In-sample (1-10 TU), raw / LinReg1's clean rms: clean
1.09 1.08 1.95 2.10 1.08 1.22, sd(η) 1.23 1.17 2.59 3.21 1.15 1.38, gain 0.46 0.39 0.66 0.76 0.35 0.46 (LinReg7:
clean 1.85 1.16 7.93 11.49 1.99 2.84, gain 0.49 0.34 0.59 0.57 0.50 0.43). `--report` reproduces the file exactly.

**Noise-trained CNN** (`cnn_mean_fit.jl`, RIKFLOW_CNN_INNOISE=fixed; RMSE, wd 0.3, seed 1, cap 200k, REFIT; the
outer loop by hand, `step3/cnn_nt_rmse_wd0.3_s1_r1..r5`, round 1 from a1's MVG, round k from round k−1's
S_deploy). S_deploy sd / injected sd per round: r1 1.14 1.14 1.73 1.77 1.12 1.24; r2 1.04 1.03 1.32 1.36 1.08 1.14;
r3 1.00 0.99 1.06 1.13 0.96 0.99; r4 1.01 1.00 1.04 1.08 1.01 1.01; **r5 1.00 1.00 1.01 1.03 0.99 0.99**. Its Σ (sd
/ LS residual sd) 1.18 1.14 2.65 3.26 1.26 1.53 -- LinReg1_nt's fixed point within 0.06 in the large and middle
scales, 0.11-0.15 above it in the small scales. Refit, 10-100 TU clean rms / LinReg1: 1.15 1.10 2.16 2.53 1.46 1.46. Closure `CNN_rmse_nt`
(`cnn_closure_export.jl ... mvgnt`, deploys S_deploy; the other noise modes refuse a noise-trained run),
sha256 b97099e5…, translation check max 3.4e-5 sd(dQ).

Not done: no card rows, no methods text, no online runs. Logs: scratch `probe_*.txt`, `lrs_noise_build.txt`,
`outer_r*.txt`.

## 35. Step 3a online: the six CNN closures, full hindcast and long runs (2026-10-23/26, Snellius + laptop; Rik asked)

(§36 and §37 are reserved for the input-noise work of step 3c, from parallel sessions.) Card
`analysis/cards/step3a.md` (Rik saw it 2026-10-23; its Post hoc records the jobs, the copies and the first
scoring); closures §33; runs on gpu_a100 from Snellius @ `bd8a67d3` (a1 2026-10-23, the other five 2026-10-26).
Every number below was re-run on 2026-10-26 in the worktree `code_base_step3a_results` (branch
`step3a-results`); the commands are under "Reproduce". Seed 1, wd 0.3 for every network.

**Against LinReg1** (criterion; G against LinReg7's single-run D 0.54–0.91). None improves:

| | closure | CRPS_0.5 (90 % CI) | calibrated (LinReg1 28) | e_0.5 | single-run D: G | verdict |
|---|---|---|---|---|---|---|
| a1 | CNN (RMSE) + MVG | +25.7 % [+18.5, +34.2] | 11, −17 [−20, −6] | +20.9 % | 0.73–1.26: pass | no |
| b1 | CNN (RMSE) + AR(2) | +25.1 % [+17.9, +33.6] | 12, −16 [−18, −4] | +20.8 % | 0.76–1.11: pass | no |
| c1 | CNN (RMSE) + power law | +26.9 % [+19.6, +35.5] | 10, −18 [−20, −7] | +22.2 % | 0.82–1.31: pass | no |
| a2 | CNN (CRPS) + MVG | +28.3 % [+19.8, +37.6] | 12, −16 [−18, −5] | +23.9 % | 1.12–1.77: FAIL | no |
| a3 | CNN (CRPS) + learned head | +22.3 % [+14.2, +31.3] | 17, −11 [−13, −1] | +21.4 % | 1.37–1.54: FAIL | no |
| a3' | CNN (CRPS) + learned sds | +29.7 % [+21.0, +39.3] | 11, −17 [−19, −7] | +24.7 % | 1.20–1.54: FAIL | no |

CRPS_3 against LinReg1 +9.5 to +11.0 % (RMSE networks), +22.3 to +24.5 % (CRPS networks). No member diverges
(LinReg1 3). Own-member values (paper Table `tab: res s3a`), in the order a1 b1 c1 a2 a3 a3': CRPS_0.5 0.2776
0.2762 0.2801 0.2832 0.2700 0.2864; CRPS_3 0.4285 0.4271 0.4335 0.4776 0.4860 0.4778; e_0.5 0.551 0.550 0.557
0.564 0.553 0.568; b_0.5 / b_2.5 −2.3 / −8.3, −2.2 / −7.9, −2.6 / −9.0, −2.0 / −11.1, −1.8 / −11.0, −2.0 / −11.0 %
(LinReg1 −2.9 / −5.9); hindcast guard 0.40 0.31 0.33 0.74 0.94 0.68 % of the forecast steps (LinReg1 0.42),
55 48 50 124 161 118 members (35), none in leads 1–200. Long runs (5 of 5 stable each): b −8.8 −8.3 −9.8 −11.7
−10.9 −11.6 % (LinReg1 −7.3, LinReg7 −4.9); D 0.98 0.97 1.13 1.35 1.45 1.33 (0.84, 0.65); CRPS_100 0.448 0.441
0.455 0.504 0.507 0.496 (0.387, 0.386); e_100 0.756 0.761 0.784 0.860 0.824 0.858 (0.649); ratio 1.39 1.41 1.36
1.41 1.56 1.39 (1.53, 0.99); guard 0.50 0.83 0.77 1.12 1.74 1.10 % (1.13, 0).

**Against the matched partner** (paper Sec. `sec:criterion`: the partner in place of BOTH baselines, so G
against the partner's single-run D):

| pair | CRPS_0.5 | count | e_0.5 | CRPS_3 | G vs partner | verdict |
|---|---|---|---|---|---|---|
| b1 vs a1 (AR(2)) | −0.5 % [−0.9, −0.1] | 12 vs 11, +1 [−1, +5] | −0.1 % [−0.5, +0.2] | −0.3 % | pass | **improves** |
| c1 vs a1 (power law) | +0.9 % [+0.0, +1.9] | 10 vs 11 | +1.1 % [+0.4, +1.8] | +1.2 % | pass | no |
| a2 vs a1 (the loss) | +2.0 % [−2.4, +6.4] | 12 vs 11 | +2.5 % [−1.4, +6.3] | **+11.5 % [+7.7, +14.9]** | pass | no |
| a3 vs a2 (learned head) | −4.7 % [−8.2, −1.3] | 17 vs 12, +5 [−2, +11] | −2.0 % [−5.2, +1.2] | +1.8 % | pass (1.37–1.54 vs 1.12–1.77) | **improves** |
| a3' vs a2 (learned sds) | +1.1 % [+0.9, +1.4] | 11 vs 12 | +0.7 % [+0.5, +0.9] | +0.05 % | pass | no |
| a3 vs a3' (not a pair) | −5.7 % [−9.3, −2.4] | +6 [+0, +13] | −2.7 % [−5.9, +0.5] | +1.7 % | – | – |

The card's Post hoc first applied G against LinReg7 to the partner comparisons ("G as above") and so read a3 vs
a2 as "no". Rik, 2026-10-26: keep the paper's rule, so a3 improves on a2 (dated entry added to the card's Post hoc).

**Offline (Sec. 6) against coupled** (`train_hindcast.jl --full`, `step3a_extras.jl`):
- One-step error vs ensemble-mean error. Offline (Table `net-loss`, RMSE network, 10–100 TU) 1.02 / 1.00, 1.11 /
  1.25, 1.23 / 1.15 × LinReg1's. Coupled, a1's ensemble-mean error / LinReg1's at lead 25: 1.28 1.06 1.15 1.30 1.90
  1.61; over ≤ 0.5 TU 1.24 1.11 1.21 1.20 1.23 1.23 (Z[0,6] as far behind as the small scales); 0.5–3 TU 1.02–1.10.
  The spread stays LinReg1's (≤ 0.5 TU 0.99–1.05), so r ≤ 0.5 TU 0.70–0.87 against 0.82–0.95: calibrated cells at
  leads 25–200 5 of 24 against 22; at leads 400 and 1000 6 against 6.
- The range of the training window (an IC is "outside" if the reference leaves the q* range of 1–10 TU,
  LinReg1_pl's `scale_qclip`, within leads 1–200): 14 of 90 ICs, 12 above and 2 below. a1 there +42.1 % [+21.4,
  +65.8] (LinReg1's CRPS_0.5 there 0.313), small-scale error at lead 25 4.3 / 3.9 × LinReg1's; inside (76 ICs)
  +21.1 % [+14.5, +28.5], error over ≤ 0.5 TU 1.13–1.19 in every QoI. The outside ICs carry 0.36 of the summed
  difference. All six split alike (outside +38 to +46 %, inside +18 to +25 %, share 0.34–0.38). So the
  out-of-range error seen offline is there, strongly, but most of the coupled gap lies inside the range, where
  offline the networks are ~1.1 × LinReg1's in the middle and small scales only.
- Drift: member steps at leads 201–1200 below the training range 4.1–4.4 % (a1), 7.4–8.2 % (a2), 7.4–9.9 % (a3),
  7.0–7.9 % (a3'), 3.9–4.2 % (b1), 3.6–4.0 % (c1), against LinReg1 2.7–3.4 % and the reference 0–0.3 %.
- Colour. Offline the residual is coloured on 10–100 TU (ρ1 0.2–0.5, middle and small) but nearly white on 1–10
  TU, where the noise is fitted (§33). Long-run correction ACF (`plot_results_round1.jl --step s3a dqacf`, gated
  steps + 5 out): lag one as the record's in every QoI (a1 0.96 0.75 0.97 0.99 1.00 0.99; record 0.96 0.74 0.98
  0.99 1.00 1.00) — the white draw does not take the persistence out, unlike LinReg7's. Lag 50 record / LinReg1 /
  a1 / a2: Z[0,6] 0.31 / 0.36 / 0.47 / 0.57; Z[7,15] 0.11 / 0.25 / 0.18 / 0.38; E[7,15] 0.14 / 0.23 / 0.18 / 0.33;
  small scales 0.83–0.84 / 0.82 / 0.79 / 0.81. b1 within ~0.03 of a1 at the printed lags.
- Long-run distributions (`--step s3a traj`): pooled KS per QoI a1 0.17 0.17 0.16 0.16 0.16 0.16, a2 0.23 0.20
  0.23 0.25 0.22 0.22, a3 0.25 0.18 0.26 0.27 0.25 0.25 (LinReg1 0.14 0.11 0.15 0.15 0.14 0.14); pooled b_i of a1
  lower than LinReg1's in every QoI.

**Partner effects in the hindcast** (`train_hindcast.jl --full`, closure / partner):
- b1: spread ≤ 0.5 TU 0.99–1.02 (1.14 in E[7,15] at lead 25), error 0.99–1.00; φ1 ≤ 0.16 (§33). Guard: hindcast
  0.31 vs 0.40 %, long runs 0.83 vs 0.50 %.
- c1: spread 0.95–0.96 beyond 0.5 TU, error 1.00–1.03; below-range 3.6–4.0 vs 4.1–4.4 %; long runs D 1.13, b −9.8 %.
- a2: 1–3 TU spread 1.11–1.16, error 1.09–1.21; the CRPS network drifts low (b_2.5 −11.1 vs −8.3 %; long runs
  b −11.7 %). Not predicted offline (Table `net-loss`: RMSE and CRPS networks equal within the seeds).
- a3: deployed sds 0.96 0.97 0.92 0.94 0.93 0.93 of a2's, no correlation; the refitted covariance has corr(Z, E)
  0.93 / 0.82 / 0.86 per band, every other pair ≤ 0.10 (`step3a_extras.jl` Sec. 2; ⚠️ the card's "0.89–0.94" is
  not reproduced by the deployed files). Spread ≤ 0.5 TU 1.05–1.26, 0.5–1 TU 1.20–1.27, 1–3 TU 1.13–1.21, error
  0.98–1.00 (≤ 0.5 TU): wider, not narrower as the card expected. r ≤ 0.5 TU 0.71–1.07 (a2 0.66–0.84), 0.5–3 TU
  1.42–1.58 (1.25–1.39). Guard 0.94 % hindcast, 1.74 % long runs: the most of all closures.
- a3': spread ≤ 0.5 TU 0.97–0.98, error 1.00–1.01. So the missing correlation, not the smaller sds, widens a3.

**Training hindcast** (in-sample, 5 ICs, no clause; `train_hindcast.jl LinReg1 <six>`): no defect for any (card
Post hoc). a1's ensemble-mean error ≤ 0.5 TU 0.86–0.95 of LinReg1's, against 1.11–1.24 held out.

- Paper (branch `step3a-results`, worktree `paper_step3a_results`): Sec. 7.3 `sec:res-net` (subsections
  `sec:res-net-mean`, `sec:res-net-resid`, `sec:res-net-crps`), Table `tab: res s3a`, Figs.
  `results_s3a_{fans,traj,dqacf}.pdf` (`fig:res-s3a-fans`, `fig:res-s3a-longrun`, `fig:res-s3a-dqacf`).
- **Reproduce** (from `lib/RikFlow`, `--project=analysis`; each reprints the numbers above):
  `score_d6.jl --compare <out>/D6_<closure> <out>/D6_LinReg1` and `... <out>/D6_<partner>` (CRPS, e_0.5,
  counts, clauses); `train_hindcast.jl --full LinReg1 CNN_rmse_mvg CNN_crps_mvg CNN_crps_head CNN_crps_headcorr
  CNN_rmse_ar2n CNN_rmse_pl` (spread / error by lead against the partner, r per lead, bias, below-range share;
  the partners are its PARTNER table) and without `--full` (training hindcast); `longrun_stats.jl LinReg1 LinReg7
  ../TO_LSTM/step3/closures/<closure> ...` (b, D, ratio, CRPS_100, e_100); `gate_census.jl <closures>` (hindcast)
  and `gate_census.jl ../TO_LSTM/step3/closures/<closure> ...` (long runs); `step3a_extras.jl` (new: the range
  split and the deployed heads); `plot_results_round1.jl --step s3a [fans] [traj] [dqacf]` (new step tag;
  `hist_len_of` in `plot_paper_secs45.jl` now reads a network closure's h from `StochLSTM_seed1.jld2`, so its
  gated steps and the 5 after them are left out of the ACF as for LinReg). Logs: scratch `scores/` of the
  2026-10-26 write-up session (`score_s3a.sh`).

## 36. Input-noise training offline: the residual, the weight decay and the loss (2026-10-26, desktop CPU + laptop; Rik asked)

The offline basis for training a mean on histories that carry the closure's own noise (the locked construction,
`claude_memory.md`; `tools/step3_innoise.jl`), in the style of Sec. 6 for the clean CNN. Branch `step3-innoise-offline`
(from `step3-cnn-closure` @ 2287bdeb). Rules fixed before any result was read: selection only on the noisy validation
loss; the outer-loop stop rule (36a); written to the side-session notes (`s36_offline_noise_rules.md`) at 13:55 and
amended at 14:10, before any likelihood or CRPS fit existed.

**Code.** `cnn_mean_fit.jl`: `RIKFLOW_CNN_INNOISE=head` (likelihood and CRPS only): the injected Σ is the head's current
Σ, read before each gradient (stop-gradient), full covariance for the likelihood, sds alone for the CRPS (inject what is
deployed); validation noise = fixed standard normals × the current head's factor; the refit follows its own head;
pred.jld2 `S_deploy` = the refitted head's Σ, `S_noisy` the residual under it. `RIKFLOW_CNN_HEAD=inj`: the head starts at
the injected Σ (checked to 1e-5). `RIKFLOW_CNN_SCORE=<runs>` (post hoc, any run): validation ½SE / NLL / CRPS clean,
under the run's own noise and under one common Σ (`SCORE_COMMON`), with the constant Gaussian refitted to the fit rows
(noisy for noisy); and the refitted network along ONE noise path of its deployed Σ over the whole record
(`TO_LSTM/step3/innoise_scores/<run>.jld2`). Checks: fixed mode bit-identical to 2287bdeb (pred1, pred3, S_deploy of a
300-update smoke); SCORE reproduces each noise-trained run's own noisy validation ½SE and pred.jld2's pred3.
Analysis: `analysis/net_noise_residual.jl` (residual, colour, scale, gain), `analysis/net_noise_sweep.jl` (sweep table,
figure).

**Two residuals.** CLEAN: dQ^n − mean(x^n) on the record's own history (Secs. 5–6). DEPLOYED: along one noise path,
dQ^n − mean(x^n + dx^n), dx^n the window noise of draws η^{n−1} … η^{n−h} of a path η^m ~ N(0, Σ) i.i.d., Σ what the
closure deploys. Online a closure's history carries its own draws, so the deployed residual is the one it meets and Σ
is what it draws to model it: a noise-trained closure deploys Σ = E[Rn Rnᵀ] (self-consistent); LinReg1 and the clean
CNN deploy E[R Rᵀ] while meeting Rn. Rn = R − G, G the mean's response to its own draws (independent of the record), so
Rn's autocovariance is R's plus an MA(h − 1) part from G. One path per seed, standard normals shared by every model of a
seed; the LinRegs take seed 1's. Gain = rms(G) / sd(η) (the probe's, §34).

### 36a. The weight decay under noise (RMSE, Σ fixed at the round-5 fixed point)

`ntsw_rmse_wd<wd>_s<s>`, desktop CPU, 14 at a time, cap 200k; noisy validation scores from SCORE (Σ refitted to the noisy
fit-row residuals). Seed means (own loss: range):

| wd | own val loss (noisy) | best update | val ½SE noisy | val NLL noisy | val CRPS noisy | 1–10 TU clean rms / LinReg1, Z/E[0,6] [7,15] [16,32] | gain 10–100 TU |
|---|---|---|---|---|---|---|---|
| 0 | 1.718 (1.687–1.736) | 1.2–1.5k | .374 | −1.57 | .969 | 1.12 1.07 2.14 2.50 1.24 1.42 | .47 .39 .67 .78 .38 .52 |
| 0.01 | 1.714 | 1.2–1.5k | .373 | −1.60 | .967 | 1.12 1.07 2.14 2.50 1.24 1.42 | same |
| 0.03 | 1.707 | 1.2–1.5k | .370 | −1.66 | .963 | 1.12 1.07 2.14 2.49 1.23 1.41 | same |
| 0.1 | 1.670 | 2.2–2.5k | .360 | −1.99 | .942 | 1.12 1.07 1.99 2.27 1.21 1.35 | .44 .38 .67 .76 .35 .50 |
| **0.3** | **1.599 (1.567–1.632)** | 6.1–22.3k | .339 | **−2.60** | **.903** | 1.10 1.07 2.04 2.33 1.18 1.33 | .46 .39 .66 .77 .33 .47 |
| 1 | 1.625 | 22.5–29.3k | .338 | −1.84 | .918 | 1.13 1.09 2.09 2.35 1.37 1.60 | .46 .39 .70 .80 .36 .42 |

- **The rule picks wd 0.3, as on clean inputs** (Sec. 6). It also has the best noisy NLL and CRPS; on noisy ½SE it ties
  with wd 1. Below 0.3 every seed stops at 1.2–2.5k updates (clean RMSE: 2.2–7.2k).
- **The weight decay does not move the gain** (0.32–0.80 at every wd): the noise, not the weights, sets the response.
  Nor does it recover the middle band: clean error 2.0–2.5× LinReg1's on the training window at every wd.
- Colour on 10–100 TU (clean residual) ρ1 0.82–0.92 in the middle band at every wd; small-scale long-run ratio 33–92,
  lowest at 0.3.
- Outer loop at wd 0.3 (stop rule max |S_deploy sd / Σ sd − 1| < 0.03): seed 1's sweep fit is round 6 of §34's loop
  (0.020); seed 2 converged at round 2 (`ntol_rmse_wd0.3_s2_r2`, 0.019), seed 3 at round 3 (`ntol_rmse_wd0.3_s3_r3`,
  0.018). These three are "CNN_nt" below.

### 36b. The residual of the noise-trained means (Figs. `nt_residual_acf`, `nt_scale`)

LinReg1, LinReg1_nt (deployed file), the clean CNN (`grid_cap_rmse_wd0.3_s1..3`, a1's settings) and CNN_nt (36a, 3
seeds). Per QoI Z,E[0,6] Z,E[7,15] Z,E[16,32]; seed means; "/ LinReg1" = over LinReg1's CLEAN rms on the same steps.

| | sd(η) drawn / LinReg1 | clean 1–10 TU | clean 10–100 TU | deployed 1–10 TU | deployed sd / drawn sd | gain |
|---|---|---|---|---|---|---|
| LinReg1 | 1 | 1 | 1 | 1.34 1.36 2.64 2.58 1.42 1.62 | **1.34 1.36 2.64 2.58 1.42 1.62** | .89 .92 2.45 2.38 1.01 1.28 |
| LinReg1_nt | 1.23 1.17 2.59 3.21 1.15 1.38 | 1.09 1.08 1.95 2.10 1.08 1.22 | 1.10 1.08 1.96 2.12 1.06 1.20 | 1.22 1.17 2.55 3.15 1.14 1.36 | .99 1.00 .99 .98 .99 .99 | .46 .39 .66 .76 .35 .46 |
| CNN (clean) | 1.00 1.00 1.03 1.08 1.04 1.05 | 1.00 1.00 1.03 1.08 1.04 1.05 | 1.02 1.00 1.11 1.25 1.23 1.15 | 1.23 1.23 2.77 2.55 1.32 1.61 | 1.23 1.23 2.68 2.35 1.27 1.54 | .73 .73 2.45 2.11 .80 1.17 |
| CNN_nt | 1.22 1.16 2.68 3.44 1.23 1.49 | 1.10 1.07 2.03 2.26 1.16 1.31 | 1.16 1.10 2.23 2.71 1.48 1.46 | 1.22 1.16 2.66 3.39 1.23 1.49 | 1.00 1.00 1.00 .99 1.00 1.00 | .45 .39 .65 .75 .33 .47 |
| LinReg7 (ref.) | 1.85 1.16 7.93 11.5 1.99 2.84 | = drawn | 1.85 1.14 7.74 11.8 1.98 2.77 | 2.08 1.23 9.20 13.1 2.22 3.06 | 1.12 1.06 1.16 1.14 1.11 1.08 | .49 .33 .58 .57 .50 .44 |

- **Self-consistency.** Along a history carrying its own draws, a noise-trained mean meets the residual it draws (0.98–
  1.00). LinReg1 meets 1.3–2.6× what it draws, the clean CNN 1.2–2.7×, most in the middle band: their response to their
  own draws is the excess. Seed spread of the CNNs ≤ 0.05 in every ratio.
- **The price is the clean mean.** On the training window the noise-trained means have ~2× LinReg1's clean error in the
  middle band and 1.1–1.3× elsewhere. On 10–100 TU LinReg1_nt keeps that profile; CNN_nt adds extrapolation error in the
  small scales (1.48/1.46): outside the training range 2.23/1.89 against LinReg1_nt's 1.04/1.15 (inside 1.27/1.35 vs
  1.07/1.21; 6.3 % of the steps). The noise-trained CNN gains nothing over its linear analogue; under its own noise it
  is level in the large scales and in Z[7,15], worse in E[7,15] (3.39 vs 3.15) and the small scales.
- **LinReg7's gain at a fraction of its cost.** Ridge at λ = 1 passes on a similar share of its noise (0.33–0.58) with a
  clean error 1.2–11.5× LinReg1's; noise training reaches 0.33–0.76 with 1.1–2.3×.
- **Colour (Fig. `nt_residual_acf`).** Clean residual, 10–100 TU, ρ1: LinReg1 −0.02…0.04; LinReg1_nt 0.23–0.82; CNN
  0.04–0.35; CNN_nt 0.41–0.89 (ratio 3.6–58). The noise-trained residuals are coloured ON THE TRAINING WINDOW too (ρ1
  0.75–0.85 in the middle band, 0.23–0.47 elsewhere): a mean that discounts its history leaves the persistent part of dQ
  it no longer follows. Deployed residual, 10–100 TU, ρ1: **LinReg1 −0.07 −0.11 −0.47 −0.46 −0.34 −0.37** (ratio 0.4–1.4:
  its response to its own draws over-corrects, an anticorrelated MA part); clean CNN −0.41…0.10; LinReg1_nt 0.25–0.61
  (ratio 2.1–4.1); CNN_nt 0.41–0.69 (ratio 3.3–55). **Along its own history no mean has a white residual**: LinReg1's is
  anticorrelated at lag one, the noise-trained ones positively correlated (ρ1 0.6–0.7 in the middle band), which their
  white draw does not reproduce. LinReg1's whiteness is a property of the recorded history.
- **Scale (Fig. `nt_scale`, deployed residual, first seed).** Power-law held-out gain (nats/step, summed): LinReg1 0.05
  (its state-independent noise response swamps the scale dependence; clean 0.48), CNN 0.13 (clean 0.73), LinReg1_nt 0.16
  (clean 0.35), CNN_nt 0.40 (clean 0.61); β of the deployed residual 0.3–1.0 for the noise-trained means, 0.2–0.6 for
  LinReg1 and the CNN. CNN_nt's highest small-scale tenth on 10–100 TU: spread 2.4/1.8 × constant, bin mean −1.5/−0.9
  (too large a correction outside the range, as Sec. 6's CNNs).

### 36c. The loss under noise: RMSE, CRPS and likelihood, fixed Σ and the learned head

Same grid {0, .01, .03, .1, .3, 1} × seeds {1, 2, 3}, cap 200k, desktop CPU. Fixed Σ (`ntsw_{crps,nll}_*`, 2287bdeb): the
round-5 fixed point, the head started at Σ = I as in Sec. 6. Head (`ntswh_{crps,nll}_*`, 18014b85, worktree
`/export/scratch2/rik/time_series_TO_step3n`): the noise follows the head (stop-gradient), the head started at the
round-5 Σ (a start at I would inject noise the size of dQ itself). Weight decay of each by its own noisy validation loss
(seed mean): **0.3 for all five** (`net_noise_sweep.log`; head likelihood 0.1 a near tie, −3.236 vs −3.276). Below 0.3 the
first training stops at 1.2–6.5k updates for every loss and mode, except the head likelihood at 0.1 (12–21k). Outer loop at 0.3 (fixed Σ only): CRPS seed 1 converged in
the sweep fit (0.013), seeds 2–3 at round 2 (≤ 0.023); likelihood all seeds at round 2 (≤ 0.022) (`ntol_{crps,nll}_*_r2`).

At the chosen wd. Validation (8.2–10 TU) under the COMMON Σ (the round-5 fixed point; like for like across modes);
10–100 TU of the refitted networks at their fixed points (`net_noise_losses.log`, seed means; head modes need no loop):

| loss, noise | val ½SE | val NLL | val CRPS | clean 10–100 TU / LinReg1, Z/E [0,6] [7,15] [16,32] | outside range, small | deployed / drawn sd | deployed ρ1 middle, small | power-law gain (deployed) |
|---|---|---|---|---|---|---|---|---|
| RMSE, fixed | .339 | −2.60 | .903 | 1.16 1.10 2.23 2.71 1.48 1.46 | 2.23 1.89 | 0.99–1.00 | .65 .69, .60 .54 | 0.40 |
| CRPS, fixed | .346 | −2.57 | .909 | 1.18 1.11 2.25 2.75 1.52 1.48 | 2.32 1.92 | 1.00 | .66 .69, .62 .55 | 0.41 |
| likelihood, fixed | **.332** | **−3.18** | **.894** | 1.16 1.10 2.31 2.78 1.60 1.63 | 2.79 2.55 | 0.99–1.00 | .66 .69, .64 .62 | 0.52 |
| CRPS, head | .349 | −2.36 | .918 | 1.15 1.07 **1.95 2.51 1.39 1.40** | 2.06 1.82 | **1.00–1.05** | .61 .66, .53 .47 | 0.37 |
| likelihood, head | .335 | −3.14 | .899 | 1.16 1.10 2.31 2.85 1.66 1.66 | 2.95 2.65 | 0.98–1.00 | .66 .70, .67 .63 | 0.60 |

(The val ½SE / NLL / CRPS columns are the sweep fits, all trained at the common Σ except the head modes.)

- **On validation the likelihood wins**, as on clean inputs (Sec. 6, Table net-loss): lowest ½SE, NLL and CRPS under
  the common noise, with a fixed Σ (and level with the head). The CRPS-trained networks lose on their own score.
- **The loss hardly matters for what noise training is for.** Every variant passes on the same share of its noise
  (gain 0.31–0.76 for all five, against LinReg1's up to 2.45), is coloured alike along its own draws (ρ1 0.6–0.7 in the
  middle band), and the four that inject what they deploy as a full covariance (RMSE, CRPS, likelihood fixed; likelihood
  head) are self-consistent within 2 %.
- **The CRPS head is narrower**, as on clean inputs (Sec. 30: 7–11 %): its residual under its own noise is 1.00–1.05 × its
  head, so it injects less noise in the middle band (sd 2.27 / 3.21 × LinReg1's against 2.68–2.81 / 3.44–3.60) and keeps
  more of the clean mean there (in sample 1.80 / 2.13 against 2.03–2.14 / 2.26–2.46). It is the one variant not at its
  fixed point.
- **10–100 TU (held out, not for selection) reverses the validation ranking**, as in Sec. 6: the likelihood networks
  extrapolate worst in the small scales (outside the training range 2.8–3.0 × LinReg1's, the RMSE network 2.2 / 1.9,
  LinReg1_nt 1.0 / 1.2).
- **Head mode adds a feedback the weight decay can feed.** A wider head injects more noise, which shrinks the mean and
  widens the residual the head fits. At wd 1 the likelihood head ends 1.6 / 3.3–4.6 × LinReg1's sd (round-5 Σ 1.2 /
  2.7–3.4) and its common-noise validation ½SE is .540 (fixed Σ: .354). At the chosen wd it stays within 11 % of the
  fixed point (head / LS sd 1.24 1.17 2.87 3.73 1.25 1.52, seed 1).
- No variant passes the offline check (clean validation NLL −3.1 … −4.3 against least squares' −6.95).

### 36d. What this says, and what it does not

- The deployed residual of every untrained mean is far larger than what it draws (LinReg1 1.3–2.6 ×), and noise training
  closes that gap at ~2 × the clean error in the middle band. Neither the weight decay nor the loss changes this trade:
  it is set by the noise. A network adds nothing over the closed-form linear analogue offline, and extrapolates worse.
- Along its own draws no mean has a white residual. For the noise-trained means the colour is positive and strong (ρ1
  0.4–0.7, long-run ratio 3–80): a white draw from Σ is the wrong noise model for them, by the same argument as Sec. 5's
  for ridge. An AR fitted to the DEPLOYED residual (one noise path, or its expectation) would be the consistent choice;
  not built.
- Caveat on the premise: for a correctly specified linear model the clean fit is already consistent, and the history's
  deviations ARE its innovations; noise training then attenuates real dynamics (regression dilution). It is justified
  only insofar as the closure's own draws carry none of the information that the record's corrections carry. The
  offline evidence cannot decide this; the coupled runs of n1/n2 (§37, another session; not read here) do.
- Not done: the outer loop is per seed; the head-mode CRPS was not driven to self-consistency; no AR or power law on the
  deployed residual; the LinReg1_nt validation-window analogue (its closed form on 1–8.2 TU) for the loss table.

**Reproduce** (from `lib/RikFlow`; desktop: `/export/scratch2/rik/tmp/nt_job.sh` (main checkout, 2287bdeb) and
`nt_job_wt.sh` (worktree, 18014b85), job lists `ntsw_rmse.jobs`, `ntsw_fixed.jobs`, `ntswh.jobs`, `ntol*_r*.jobs`, logs
copied to `output/TO_LSTM/step3/ntsw_logs/`):
```bash
# one sweep fit (fixed Σ; head: RIKFLOW_CNN_INNOISE=head RIKFLOW_CNN_HEAD=inj), desktop: wrap in script -qfec
RIKFLOW_CNN_REFIT=1 RIKFLOW_CNN_MAXUPD=200000 RIKFLOW_CNN_LOSS=nll RIKFLOW_CNN_INNOISE=fixed \
  RIKFLOW_CNN_INNOISE_SIGMA=step3/cnn_nt_rmse_wd0.3_s1_r5 RIKFLOW_CNN_WDS=0.3 RIKFLOW_CNN_SEEDS=1 \
  RIKFLOW_CNN_OUT=step3/ntsw_nll_wd0.3_s1 julia --startup-file=no --project=training exp_square_HIT/tools/cnn_mean_fit.jl
# outer-loop round k+1: RIKFLOW_CNN_INNOISE_SIGMA=<round k's run of the same seed>
# scores (any runs): RIKFLOW_CNN_SCORE=<run,...> RIKFLOW_CNN_SCORE_COMMON=step3/cnn_nt_rmse_wd0.3_s1_r5 ... cnn_mean_fit.jl
PAPER_FIG_DIR=<dir> NTSWEEP_FIG=rmse/fixed,nll/fixed,nll/head julia --project=analysis analysis/net_noise_sweep.jl
PAPER_FIG_DIR=<dir> julia --project=analysis analysis/net_noise_residual.jl LinReg1=lrs:LinReg1 LinReg1_nt=lrs:LinReg1_nt \
  CNN=step3/grid_cap_rmse_wd0.3_s1,step3/grid_cap_rmse_wd0.3_s2,step3/grid_cap_rmse_wd0.3_s3 \
  CNN_nt=step3/ntsw_rmse_wd0.3_s1,step3/ntol_rmse_wd0.3_s2_r2,step3/ntol_rmse_wd0.3_s3_r3
# the loss comparison (numbers only): NETNOISE_NOFIG=1 ... net_noise_residual.jl LinReg1=lrs:LinReg1 RMSE_nt=... (36c)
```
Logs: `output/TO_LSTM/step3/net_noise_residual.log`, `net_noise_sweep.log`, `net_noise_losses.log`.

## 37. Step 3c online: LinReg1_nt and CNN_rmse_nt, the means trained with their own noise (2026-10-26, Snellius + laptop; Rik asked)

Card `analysis/cards/step3n.md` (n1 = LinReg1_nt against LinReg1, n2 = CNN_rmse_nt against a1); the closures and their
offline basis in §34 and §36. Snellius @ `2287bdeb`, gpu_a100: training hindcasts 28588678 / 28588679, n2's long-run
smoke 28588688, full hindcasts 28590706 / 28590712 (arrays 1-10), long runs 28590707–11 / 28590713–17. Everything
copied to the laptop and checked (900 files per hindcast, counts and bytes equal; the 10 long runs' sha256 equal).

**GATE 3 and the training hindcasts.** n2's 0.5 TU long-run smoke PASS; both training hindcasts 50 / 50 warm-up
bit-identical, 0 diverged, no defect (spread–skill ≤ 0.5 TU / partner's: n1 0.74–0.78, n2 0.58–0.82). Already there
the ensembles were NARROWER than the partners' (0.67–0.91 ×), the card had expected wider.

**Scores** (as Table `tab: res s3a`; hindcast 90 ICs × 10, long runs 5 × 100 TU):

| | CRPS_0.5 | CRPS_3 | e_0.5 | cal. | b_0.5 | b_2.5 | guard | b | D | D range | CRPS_100 | e_100 | SS ratio | guard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LinReg1 | 0.221 | 0.390 | 0.455 | 28 | −2.9 | −5.9 | 0.42 | −7.3 | 0.84 | 0.59–1.01 | 0.387 | 0.649 | 1.53 | 1.13 |
| n1 LinReg1_nt | 0.236 | 0.402 | 0.469 | 15 | −2.0 | −4.0 | 0.03 | −5.1 | 0.76 | 0.54–0.88 | **0.380** | 0.679 | 1.25 | 0.04 |
| LinReg7 | 0.263 | 0.408 | 0.498 | 5 | −4.0 | −5.1 | 0 | −4.9 | 0.65 | 0.54–0.91 | 0.386 | 0.691 | 0.99 | 0 |
| a1 CNN (RMSE) + MVG | 0.278 | 0.428 | 0.551 | 11 | −2.3 | −8.3 | 0.40 | −8.8 | 0.98 | 0.73–1.26 | 0.448 | 0.756 | 1.39 | 0.50 |
| n2 CNN_rmse_nt | 0.266 | 0.514 | 0.516 | 9 | −2.6 | −10.0 | 0.25 | −10.8 | 1.34 | 1.23–1.53 | 0.511 | 0.898 | 1.16 | 0.28 |

Paired (90 % IC-block bootstrap, % of the comparator): n1 vs LinReg1 CRPS_0.5 +7.0 [+2.3, +11.9], CRPS_3 +2.8
[+0.4, +5.6], e_0.5 +2.9 [−1.4, +7.2], count −13 [−19, −3], G pass (0.54–0.88 ≤ 0.91) → **does not improve**. n2 vs
LinReg1 CRPS_0.5 +20.7 [+12.7, +29.0], count −19 [−25, −8], G FAIL → does not improve. n2 vs a1 (partner, the paper's
rule) CRPS_0.5 −4.0 [−11.9, +3.4], CRPS_3 +20.0 [+14.6, +26.5], δ₀.₅ −6.9 [−13.3, −0.4], count −2 [−12, +4], G against
a1 passes → no. Not matched: n1 vs a1 CRPS_0.5 −14.9 [−23.5, −6.9]. Own-member CRPS_3 of n1 from its pairing with a1
(LinReg1 has 3 diverged members): 0.40157.

**What it shows.**
- **The feedback goes, and with it most of the spread.** n1's ensembles are 0.71–0.78 × LinReg1's at every lead
  although it draws up to 3.2 × LinReg1's sd (§34, §36): LinReg1's spread comes mostly from its mean's response to its
  own draws (gain up to 2.4). The error of n1's ensemble mean up to 0.5 TU is 0.98–1.03 × LinReg1's.
- **Calibration flips.** Up to 0.5 TU n1 is too narrow (r 0.61–0.74 against 0.82–0.95) and loses those cells; beyond
  0.5 TU, where LinReg1 is too wide (1.27–1.40), n1 is close to 1 (1.01–1.08). The count falls 28 → 15 because most
  cells are short leads.
- **Fewer excursions.** n1: guard 0.03 % of hindcast steps (LinReg1 0.42 %), 0 diverged (3), member steps below the
  training range 0.9–1.5 % (2.7–3.4 %), bias at 2.5 TU −4.0 % (−5.9 %).
- **The best long runs so far.** n1 is closer to the reference than LinReg1 in every long-run measure and has the
  lowest long-run CRPS of all closures (0.380; LinReg1 0.387, LinReg7 0.386).
- **The network gains nothing.** n2 is narrower than a1 too (0.78–0.86 × up to 1 TU, 0.87–0.96 at 2.5 TU) and more accurate up to 0.5 TU (δ₀.₅ −6.9 %),
  but drifts lower beyond (bias −10.0 % at 2.5 TU; CRPS_3 +20 %), and its long runs are worse (D 1.34, CRPS_100 0.511).
  Its out-of-range drift dominates, and §36 found the noise training adds extrapolation error in the small scales.
- **The early under-dispersion fits §36.** Along their own draws the noise-trained residuals are positively correlated
  (ρ1 0.25–0.61 for LinReg1_nt, 10–100 TU), which their white draw does not reproduce: the ensembles spread too slowly
  at short leads. An AR on the deployed residual is the consistent noise model (§36d); not built.

Reproduce (from `lib/RikFlow`, `--project=analysis`): `score_d6.jl --compare exp_square_HIT/output/D6_LinReg1_nt
exp_square_HIT/output/D6_LinReg1` (and `D6_CNN_rmse_nt` against `D6_LinReg1`, `D6_CNN_rmse_mvg`; `D6_LinReg1_nt`
against `D6_CNN_rmse_mvg` for its own CRPS_3); `train_hindcast.jl --full LinReg1 LinReg1_nt CNN_rmse_mvg CNN_rmse_nt`;
`longrun_stats.jl LinReg1 LinReg7 LinReg1_nt ../TO_LSTM/step3/closures/CNN_rmse_mvg ../TO_LSTM/step3/closures/CNN_rmse_nt`;
`gate_census.jl LinReg1_nt ../TO_LSTM/step3/closures/CNN_rmse_nt`. Logs: scratch `scores3a/*nt*` of the 2026-10-26
session.

## 38. The regularized baseline trained with its noise, and every own-draw measure held out (2026-10-30, laptop; Rik asked)

For the paper's Sec. 5.3 table (Rik: both baselines, fitted on the recorded and on the noisy history; columns the error
on the recorded history and the residual met online / drawn noise; every column on 10-100 TU).

- **LinReg7_nt** (`exp_square_HIT/output/TO_LRS/LinReg7_nt`, offline only, not deployed): `lrs_noise_variant.jl`
  extended to a ridge source, c' = (X'X + λ P + N S_dx(Σ)) \ X'Y, P = I with the bias unpenalised, λ from the source's
  `parameters.lambda` (1 for LinReg7). Checks: at λ = 0 `--report` reproduces LinReg1_nt exactly (c, Σ rel. 0);
  with no noise the ridge solve reproduces LinReg7's c to 6.3e-15 on rows 405-3999. Σ self-consistent in 15
  iterations; sd(η) / LinReg7's 1.06-1.11; max |c - c_LinReg7| / max |c_LinReg7| = 0.074. Log: `LinReg7_nt/build.log`
  (`--project=.`: the `training` env fails on the laptop, its Manifest lacks cuDNN).
- **Held-out residual met online**: `net_noise_residual.jl` prints the deployed residual sd / drawn sd on 10-100 TU
  too. Six means (log `TO_LSTM/step3/net_noise_residual_6.log`, NETNOISE_NOFIG=1); LinReg1, LinReg1_nt and the CNNs
  reprint the 2026-10-26 numbers.

10-100 TU, per QoI Z,E[0,6] Z,E[7,15] Z,E[16,32]:

| | clean error / LinReg1's | residual met online / drawn sd | gain (response / draw) |
|---|---|---|---|
| LinReg1 | 1 | 1.37 1.41 2.66 2.60 1.43 1.63 | .89 .92 2.45 2.38 1.01 1.28 |
| LinReg1_nt | 1.10 1.08 1.96 2.12 1.06 1.20 | 1.04 1.06 1.02 1.02 1.02 1.00 | .46 .39 .66 .76 .35 .46 |
| LinReg7 | 1.85 1.14 7.74 11.84 1.98 2.77 | 1.16 1.10 1.16 1.20 1.15 1.09 | .49 .33 .58 .57 .50 .44 |
| LinReg7_nt | 1.88 1.19 7.56 11.83 2.01 2.78 | 1.04 1.04 1.00 1.06 1.03 1.00 | .40 .26 .43 .44 .36 .34 |
| CNN (3 seeds) | 1.02 1.00 1.11 1.25 1.23 1.15 | 1.29 1.30 2.69 2.43 1.45 1.63 | .73 .73 2.45 2.11 .80 1.17 |
| CNN_nt (3 seeds) | 1.16 1.10 2.23 2.71 1.48 1.46 | 1.09 1.09 1.07 1.11 1.29 1.12 | .45 .39 .65 .75 .33 .47 |

- Ridge at λ = 1 already meets 1.1-1.2× what it draws (its draws are large); noise training brings it to 1.00-1.06
  at no cost in clean error (within 4 %), where LinReg1 pays ~2× in the middle band.
- Held out, the noise-trained CNN meets up to 1.29× its draws (Z[16,32]); the linear ones within 6 %.

**38b. One unit for the table (2026-10-30, laptop; Rik: "replace the second column by the error on noisy inputs
divided by the error of linreg1 without noise", then the fitted noise in the same unit).** `net_noise_residual.jl`
prints sd(η) / LinReg1's clean rms on 10-100 TU too (`sd(eta) / LinReg1 rms (10-100 TU)`); rerun of the six means
into the same log, every other number reprinted. Paper Sec. 5.3 table and step 3c's: error on the recorded history |
error on noisy inputs | fitted noise, all / LinReg1's clean rms on 10-100 TU. Noisy error / fitted noise reproduces
the column above (e.g. LinReg1 Z[7,15] 2.59 / 0.97 = 2.66).

| | error on noisy inputs / LinReg1 clean | fitted noise / LinReg1 clean |
|---|---|---|
| LinReg1 | 1.31 1.32 2.59 2.51 1.39 1.58 | 0.96 0.94 0.97 0.96 0.97 0.97 |
| LinReg1_nt | 1.22 1.16 2.56 3.15 1.13 1.35 | 1.18 1.10 2.51 3.10 1.12 1.34 |
| LinReg7 | 2.05 1.20 8.95 13.34 2.21 3.02 | 1.77 1.09 7.72 11.09 1.93 2.76 |
| LinReg7_nt | 2.04 1.23 8.38 12.97 2.14 2.95 | 1.96 1.18 8.36 12.26 2.08 2.94 |
| CNN (3 seeds) | 1.24 1.22 2.71 2.54 1.47 1.65 | 0.96 0.94 1.00 1.04 1.01 1.02 |
| CNN_nt (3 seeds) | 1.28 1.18 2.79 3.69 1.53 1.61 | 1.17 1.09 2.60 3.32 1.19 1.44 |

- The noise-trained means do not lower the error on noisy inputs (LinReg1_nt E[7,15] 3.15 against LinReg1's 2.51):
  each row's inputs carry its own, larger, fitted noise. What training buys is that the noise model fits.
- Paper tables rounded to one decimal (Rik, 2026-10-30) from the log's unrounded `table:` lines (three decimals,
  same rerun); rounding script in the session scratchpad (round half up).

**38c. Two readings made visible for the paper (2026-11-02, laptop; Rik: "Add both", story.md rule B3).**
- *Training-window hindcast* (D6train_<closure>, 5 ICs inside 1-10 TU, M = 10, own members; score_d6.jl's
  unpaired window scores, scratch `train_window_scores.jl`, which reproduces the held-out Table tab: res s3a to
  the last digit). CRPS_0.5 / e_0.5, training window || held out: LinReg1 0.263 / 0.553 || 0.221 / 0.455;
  LinReg7 0.267 / 0.584 || 0.263 / 0.498; CNN (RMSE) + MVG 0.238 / 0.486, + AR(2) 0.239 / 0.492, + pl
  0.236 / 0.477; CNN (CRPS) + MVG 0.334 / 0.656, + head 0.269 / 0.557, + learned scales 0.345 / 0.665;
  LinReg1_nt 0.272 / 0.575; CNN_rmse_nt 0.282 / 0.550. The RMSE networks beat LinReg1 in the training window
  and lose after it; the CRPS networks do not beat it there either. New paper Table tab: res s3a train.
- *Spread-skill by lead, LinReg1 against LinReg1_nt* (`plot_results_round1.jl --step s3c spread`, new
  Fig. res-s3c-spread, as Fig. base-spread): r up to 0.5 TU 0.57-0.84 against 0.78-1.07, beyond 0.85-1.19
  against 1.14-1.48, long run 1.23-1.28 against 1.49-1.59; calibrated cells 15 against 28.

**38d. Table tab: net-loss on 10-100 TU after fits on 1-10 TU (2026-11-02, laptop; Rik: "Can we also fill columns
3-8 with data based on training on 1-10 TU? Then the comparison with linreg is fairer").** The refitted networks
(`pred3` of `step3/grid_cap_*` at the chosen wd, 3 seeds; nll wd 0.1 and crps wd 0.3 s2-3 copied from the desktop)
and LinReg1 (`predls`), residuals ÷ out_scaling.sigma, scored as `cnn_mean_fit.jl` scores the validation window:
summed per-QoI RMSE (the RMSE loss), Gaussian NLL with the 1-10 TU residuals' covariance, CRPS with their sds
(scratch `net_loss_10_100.jl`, log `net_loss_10_100.log`). Seed means, RMSE / NLL / CRPS: LinReg1 1.181 / -7.11 /
0.655; likelihood 1.256 / -5.73 / 0.682; CRPS 1.239 / -5.38 / 0.678; RMSE 1.234 / -5.43 / 0.677 (NLL about zero
the same to 0.01). Per-QoI rms ratios reproduce the table's columns 6-8 exactly. On held-out data every network
loses to LinReg1 in every score, also in its own loss. The old columns 3-5 (8.2-10 TU) favoured the networks: their
early stopping and wd were chosen on that window. Check: stage-1 0.5 SSE recomputed from `pred1` on 8.2-10 TU is
0.0004-0.0006 above fits.jld2's `val_half_sse` (rows or precision; the new columns do not use it).
Target scaling (Rik asked): z-score per QoI on 1-10 TU (`:normal`), not min-max; 1-10 TU range -4.0..+4.2,
70 % within ±1; 10-100 TU -6.3..+5.4. Linear output layer, tanh hidden layers.

**38e. Does the CNN fit its training data better without weight decay? (2026-11-02, Snellius; Rik: "Without
weight decay do the CNNs fit better on 1-10 TU?", "make sure training uses the GPU on snellius").** The sweep's
wd-0 networks are early-stopped (best at 2.2-6.8k updates; refit on 1-10 TU for that many) and fit 1-10 TU no
better than LinReg1 (RMSE 1.00 0.99 1.12 1.29 1.08 1.10, `net_sweep_cap.log`). New run: RMSE loss, wd 0,
RIKFLOW_CNN_NOSTOP=1 (lr still decays on the validation plateaus, to 1e-4 by ~10k), 100k updates, seeds 1-3,
`RIKFLOW_CNN_DEVICE=gpu` (H100, three processes on one GPU, 4.9-5.0 ms per update; the 2k smoke's 37 ms was
compilation). `cnn_mean_fit.jl` now records the fit rows' (1-8.2 TU) 0.5 SSE at each validation and prints the
fit rows' rms against least squares on the same rows (`ls_fit`). `batch_scripts/run_cnn_fitrows.sh`; jobs
28844249 (smoke) and 28844250, Snellius @ 2287bdeb + the edited tool as untracked `tools/cnn_mean_fit_fitrows.jl`;
outputs `step3/fitrows_rmse_wd0_s<seed>` there. The training env there got the desktop's `training/Manifest.toml`
(cuDNN; old one `Manifest.toml.bak_2026-11-02`).

| seed | fit-row 0.5 SSE at 1k / 5k / 10k / 20k / 50k / 100k (LS 0.2370) | val loss at the same (best) | fit rows rms / LS, best iterate | last iterate (100k) |
|---|---|---|---|---|
| 1 | 0.246 / 0.205 / 0.185 / 0.170 / 0.125 / 0.071 | 1.24 / 1.23 / 1.28 / 1.38 / 1.73 / 2.15 (1.19 @ 2.2k) | 0.99 0.99 1.09 1.28 1.09 1.12 | 0.56 0.53 0.85 0.93 0.87 0.87 |
| 2 | 0.245 / 0.211 / 0.176 / 0.159 / 0.114 / 0.065 | 1.25 / 1.28 / 1.40 / 1.48 / 1.74 / 2.05 (1.21 @ 2.9k) | 0.98 0.98 1.06 1.34 1.10 1.11 | 0.54 0.50 0.84 1.01 0.88 0.90 |
| 3 | 0.243 / 0.204 / 0.181 / 0.164 / 0.115 / 0.063 | 1.24 / 1.27 / 1.33 / 1.42 / 1.74 / 2.26 (1.20 @ 2.4k) | 0.98 0.97 1.11 1.33 1.06 1.10 | 0.54 0.49 0.86 0.99 0.89 0.91 |

- **Yes, given the updates**: the training error passes least squares' by 5k updates and ends at 27-30 % of it,
  half its rms in the large scales, 0.84-1.01 in the middle and the small. The validation loss rises from 2-3k
  updates on; at 100k the 10-100 TU rms is 1.8-3.1 x least squares'. Memorisation, not structure.
- At the validation optimum (the network the protocol keeps) the network has matched least squares only in the
  large scales; in the middle and the small it is still 6-34 % above it on its own training rows. It starts to
  overfit the large scales before it has learned the middle and the small. (Interpretation: a linear path, as in
  step 4's LinReg1 + CNN, would remove the need to learn the linear part through tanh units.)

**38f. All three losses at wd 0, without early stopping, refit on 1-10 TU for all updates (2026-11-03, Snellius;
Rik: "can you add this as row", "I also want the other losses added without weightdecay").** `cnn_mean_fit.jl`
gains RIKFLOW_CNN_REFIT_UPD = last (the refit runs the whole stage-1 schedule, 100k updates). Jobs 28845486 (RMSE,
GPU, 4.9 ms/update), 28845496 (likelihood, GPU, 6.5 ms), 28845551 (CRPS on the CPU, 3.5 ms: the CRPS loss refuses
the GPU, "norm_cdf is a scalar series"); outputs `step3/fitrows_<loss>_wd0_refit_s<seed>` (copied to the laptop).
Scored with scratch `net_loss_10_100.jl` (now also the summed RMSE on 1-10 TU; log `net_loss_10_100_wd0.log`), seed
means, RMSE 1-10 TU | 10-100 TU RMSE / NLL / CRPS | per-QoI ratios:
LinReg1 1.121 | 1.181 / -7.11 / 0.655; protocol networks (wd 0.1 / 0.3 / 0.3) 1.134 / 1.135 / 1.136 | as 38d;
wd 0: likelihood 1.092 | 1.376 / -0.13 / 0.739 | 1.08 1.02 1.42 1.75 1.68 1.60; CRPS 0.765 | 2.063 / 5.08 / 1.225 |
1.70 1.62 1.80 2.56 2.26 2.01; RMSE 0.831 | 1.912 / 3.01 / 1.101 | 1.60 1.48 1.72 2.49 2.03 1.87.
- The protocol networks fit their training window slightly WORSE than least squares (1.134-1.136 against 1.121);
  without wd and early stopping all three fit it better and all three lose far more held out. The likelihood
  network memorises least (1-8.2 TU last iterate: 0.98 in the large scales, 0.87-0.89 elsewhere).
- Curves of all three: scratch `plot_fitrows_curves.jl` -> `fitrows_curves.pdf/png`.
- Paper: Table tab: net-loss rewritten on this split with the wd-0 rows (old table: paper
  sections/cut/results_netloss_2026-11-03.tex).

**38g. The table for the means trained with noise on their inputs (2026-11-03, Snellius CPU + laptop; Rik: "the same
table for these models fitted with noise on the inputs (so with and without weight decay)").** New: wd 0 without
early stopping, INNOISE = fixed at the noise sweep's Σ (`cnn_nt_rmse_wd0.3_s1_r5`, copied to Snellius), refit on
1-10 TU for all 100k updates, then the tool's SCORE pass (`batch_scripts/run_cnn_fitrows.sh` INNOISE=fixed; jobs
28858748 crps, 28858764 rmse, 28858765 nll, all on the CPU, 3.7-3.9 ms per update; outputs
`step3/fitrows_nt_<loss>_wd0_refit_s<seed>` and `innoise_scores/` copied to the laptop). wd 0.3 rows: the fixed
points of 36a/36c. Scored with scratch `net_loss_noise.jl` (net_noise_residual.jl's loaders; log
`net_loss_noise.log`): summed RMSE 1-10 TU | 10-100 TU RMSE / NLL / CRPS | per-QoI rms over LinReg1's (same block),
seed means.

| | clean inputs | own draws (one path of the deployed Σ) |
|---|---|---|
| LinReg1 | 1.121 \| 1.181 / −7.11 / 0.655 | 1.717 \| 1.763 / −3.81 / 0.990 |
| LinReg1_nt | 1.354 \| 1.425 / −4.86 / 0.792 \| 1.10 1.08 1.96 2.12 1.06 1.20 | 1.564 \| 1.636 / −3.67 / 0.915 \| .93 .88 .99 1.25 .81 .85 |
| CNN_nt likelihood, wd 0.3 | 1.416 \| 1.584 / −3.13 / 0.857 | 1.623 \| 1.782 / −2.35 / 0.979 \| .97 .89 1.12 1.49 1.19 1.11 |
| CNN_nt CRPS, wd 0.3 | 1.380 \| 1.570 / −2.74 / 0.860 | 1.592 \| 1.768 / −1.96 / 0.979 \| .98 .90 1.09 1.49 1.13 1.03 |
| CNN_nt RMSE, wd 0.3 | 1.377 \| 1.551 / −2.92 / 0.849 | 1.591 \| 1.752 / −2.11 / 0.971 \| .97 .89 1.08 1.47 1.10 1.01 |
| CNN_nt likelihood, wd 0 | 1.267 \| 2.180 / 17.3 / 1.216 \| 1.66 1.26 3.43 5.28 2.54 2.72 | 1.391 \| 2.251 / 12.4 / 1.252 |
| CNN_nt CRPS, wd 0 | 0.881 \| 3.257 / 24.5 / 2.071 \| 2.41 2.13 5.24 7.10 3.04 3.06 | 0.975 \| 3.274 / 17.2 / 2.056 |
| CNN_nt RMSE, wd 0 | 0.918 \| 3.152 / 21.1 / 1.983 \| 2.31 2.03 4.99 6.87 3.19 3.21 | 1.017 \| 3.169 / 14.8 / 1.968 |

- **Noise training is no substitute for the weight decay.** Without it and without early stopping, the noise-trained
  networks memorise as the clean ones do (1-10 TU 0.88-1.27, clean) and extrapolate worse than them (held out 2.18-3.26
  against 1.38-2.06 clean-trained, per QoI up to 7 x LinReg1's in E[7,15]). Best iterates at 1.2-3.8k updates.
- At wd 0.3 every noise-trained network loses to LinReg1_nt, its linear analogue, on clean inputs AND along its own
  draws (1.75-1.78 against 1.64), and is worse than LinReg1 along their own draws too in the middle and the small scales.
- Caveat: the wd-0 runs inject the sweep's fixed Σ, not their own (no outer loop): not self-consistent; their
  "own draws" use their S_deploy.

**38h. Step 4 offline: the CNN on a FROZEN LinReg1 (2026-11-03, Snellius CPU + laptop; Rik: "frozen but immediatly do
both baselines").** `RIKFLOW_MLP_SKIP` (step3_data.jl, cnn_mean_fit.jl): target = dQ minus the deployed LinReg's
predicted correction, standardised on its own sd; output layer zero-initialised; predictions written as skip +
network. Check fixed on the way: the mapped-input least-squares check divided by ~0 with SKIP = LinReg1 (its own
residual is orthogonal to the regressor); now relative to the target's size too. `batch_scripts/run_cnn_skip.sh`
(63 fits per base, 16 at a time, CPU): smoke 28859256 + full 28859257 (13.9 min). Weight decay by the protocol (own
validation loss, seed mean): likelihood wd 1 (5.730; 6.135 at wd 0, monotone); RMSE and CRPS: EVERY wd ties, best
iterate at update 0 for every seed (the network never improves the validation loss: the closure is LinReg1).
Scored (scratch `net_loss_10_100.jl`, now one standardisation for every row; log `net_loss_skip_LinReg1.log`),
seed means, summed RMSE 1-10 TU | 10-100 TU RMSE / NLL / CRPS | per-QoI rms / LinReg1:
LinReg1 (least squares, 1-10 TU) 1.121 | 1.181 / -7.11 / 0.655;
LinReg1 + CNN, likelihood wd 1: 1.113 | 1.185 / -7.09 / 0.657 | 1.00 x 6; RMSE and CRPS (update 0): 1.124 | 1.184 /
-6.92 / 0.657 | 1.00 x 6 (the deployed LinReg1's coefficients against the exact least-squares refit: 0.2-0.3 %);
wd 0 without early stopping: likelihood 1.000 | 1.309 / 304 / 0.735 | 1.09-1.15; CRPS 0.439 | 1.903 / 30.6 / 1.281 |
1.59-1.63; RMSE 0.391 | 1.936 / 47.1 / 1.316 | 1.58-1.66.
- On LinReg1 the network finds nothing that carries beyond the training rows: the validation optimum is the linear
  model itself; trained on, it memorises (training error to a third) and loses 9-66 % held out.

**38i. Step 4 offline: the CNN on a FROZEN LinReg7 (2026-11-03, Snellius CPU + laptop).** Job 28859259 (63 fits,
22.6 min). Weight decay by the protocol: likelihood 0.1 (-0.930), CRPS 0.3 (1.422), RMSE 0.3 (2.532), the same choices
as the plain CNN; below 0.1 every fit stops at 1.1-10k updates, at 0.1-0.3 the best iterates lie at 33-74k. Scored as
38h (log `net_loss_skip_LinReg7.log`; LinReg7 alone from `net_loss_noise.jl`'s clean block), seed means, summed RMSE
1-10 TU | 10-100 TU RMSE / NLL / CRPS | per-QoI rms / LinReg1:
LinReg7 alone 2.773 | 2.873 / 2.39 / 1.596 | 1.85 1.14 7.74 11.84 1.98 2.77;
LinReg7 + CNN, likelihood wd 0.1: 1.137 | 1.195 / -6.67 / 0.662 | 1.01 1.00 1.03 1.07 1.02 1.03;
CRPS wd 0.3: 1.141 | 1.202 / -5.62 / 0.667 | 1.01 1.00 1.08 1.12 1.05 1.07; RMSE wd 0.3: 1.139 | 1.200 / -5.64 / 0.665 |
1.01 1.00 1.06 1.13 1.05 1.06; wd 0 without early stopping: likelihood 1.104 | 1.282 / 2.14 / 0.704 | 1.04 1.02 1.35 1.59
1.09 1.13; CRPS 0.692 | 2.101 / 8.66 / 1.319 | 1.66-2.47; RMSE 0.697 | 2.028 / 7.70 / 1.264 | 1.63-2.44.
- The network rebuilds what the ridge removed: from 2.87 to 1.20 held out, within 1-13 % of LinReg1 per QoI, and closer
  to LinReg1 than the plain CNN (1.23-1.26, up to 1.27 per QoI) -- but no row beats LinReg1. Without early stopping it
  memorises as on LinReg1.
- Open: whether LinReg7 + CNN also rebuilds LinReg1's response to its own draws (Sec. 5 tab: own-draws; LinReg7's reason
  for being in the story). Needs the noise pass to perturb the skip's inputs too (SCORE with SKIP: not built).

**38j. LinReg7 + CNN along its own draws (2026-11-03, Snellius CPU + laptop; Rik: "Yes, build it for linreg 7").**
SCORE pass of the 18 LinReg7-skip runs with RIKFLOW_MLP_SKIP=LinReg7 (job 28861449, 1.3 min; `innoise_scores/skip_LinReg7_*`
copied): the network along one path of the run's deployed Σ (its clean residual on 1-10 TU about zero), the skip's
prediction clean. Scratch `net_loss_skipnoise.jl` adds the skip's own response to the same path exactly (LinReg7's
coefficients, as `load_lrs`; η = chol(Σ_raw) E, which is the tool's so .* (L E)); log `net_loss_skipnoise.log`.
Summed RMSE 10-100 TU clean | own draws; gain = rms(response) / sd(η) per QoI, 10-100 TU (response = clean minus noisy
prediction):

| | clean | own draws | gain Z/E [0,6] [7,15] [16,32] | sd(η) / LinReg1's |
|---|---|---|---|---|
| LinReg1 | 1.181 | 1.763 | .89 .92 2.45 2.38 1.01 1.28 | 1 |
| LinReg7 | 2.873 | 3.182 | .49 .33 .58 .57 .50 .44 | 1.85 1.16 7.93 11.5 1.99 2.84 |
| CNN (RMSE, wd 0.3) | 1.234 | 1.697 | .73 .73 2.45 2.11 .80 1.17 | 1.00-1.08 |
| LinReg7 + CNN, likelihood wd 0.1 | 1.195 | **1.608** | .67 .67 2.31 1.99 .69 1.02 | 1.01-1.03 |
| LinReg7 + CNN, CRPS wd 0.3 | 1.202 | 1.682 | .75 .73 2.44 2.06 .76 1.21 | 1.01-1.08 |
| LinReg7 + CNN, RMSE wd 0.3 | 1.200 | 1.675 | .73 .72 2.49 2.05 .73 1.21 | 1.01-1.09 |
| LinReg7 + CNN, wd 0 no stop (lik. / CRPS / RMSE) | 1.28 / 2.10 / 2.03 | 1.64 / 2.39 / 2.33 | lik. .70-2.19; CRPS, RMSE 1.5-2.6 | lik. ~1; CRPS, RMSE .52-1.16 |

- **Yes: rebuilding LinReg1's mean rebuilds its response to its own draws.** In the middle band the gain returns from
  LinReg7's 0.57-0.58 to 2.0-2.5 (LinReg1 2.4), as large as the plain CNN's. The skip alone answers 0.33-0.84; the
  network adds the rest.
- In the large and small scales the response stays below LinReg1's (0.67-0.75 against 0.89-0.92; 0.69-1.21 against
  1.01-1.28), and along its own draws the likelihood variant has the lowest error of all (1.61 against LinReg1's 1.76,
  the plain CNN's 1.70; per QoI 0.88-0.97 of LinReg1's). The own-draws residual is the one a closure meets online;
  whether this shows in coupled runs is open.

**38k. Step 4 under noise: the CNN on a FROZEN LinReg1_nt, trained with its noise (2026-11-03, Snellius CPU + laptop;
Rik: "LinReg1_nt skip", "Yes, continue").** Code: the skip reads the same noisy history (step3_data.jl `SKIPK`,
`skip_dy`: its exact linear response, subtracted from the target at every noisy site of cnn_mean_fit.jl: training
batches, refit, validation, post-fit noisy scores, S_deploy, SCORE; checked against the skip's own predictions to
8e-14); `INNOISE_SIGMA=lrs:<LinReg>` starts at a deployed LinReg's own Σ. Smoke 28863119: the skip alone (best at update
0) deploys 0.994-1.009 of the injected sd (LinReg1_nt is its own fixed point). Sweep 28863577 (63 fits, 16.3 min).
Weight decay by the noisy validation loss: wd 1 for all three losses (likelihood 7.219, CRPS 4.063, RMSE 7.225 seed
means; RMSE at every wd essentially update 0). At wd 1 every seed is within 2 % of its fixed point (S_deploy / injected
sd 0.981-1.009): no outer-loop round. SCORE 28864904 (consistent: reproduces the training-time noisy validation).
Scored with scratch `net_loss_skipnoise.jl` (log `net_loss_skipnt.log`): summed RMSE 10-100 TU clean | own draws | gain:
LinReg1 1.181 | 1.763 | .89 .92 2.45 2.38 1.01 1.28; LinReg1_nt 1.425 | 1.636 | .46 .39 .66 .76 .35 .46;
LinReg1_nt + CNN_nt wd 1: likelihood 1.430 | 1.639, CRPS 1.445 | 1.644, RMSE 1.433 | 1.644, gain identical to LinReg1_nt's;
wd 0 without early stopping: 1-10 TU clean 0.77-0.98 (memorised), held out 2.04-2.57 | 2.11-2.60, gain .34-.72.
- **Under noise the network adds nothing to LinReg1_nt**, as without noise it adds nothing to LinReg1 (38h). The one
  network gain remains LinReg7 + CNN along its own draws (1.608), with LinReg1's middle-band response (gain ~2).
- Noise training does not stop the memorisation without weight decay and early stopping (as 38g).

**38l. Too little data, or nothing to learn: the CNN fitted on 1-80 TU (2026-11-03, Snellius CPU + laptop; Rik: "I do
want to add train on 1-50 TU ... But I suggest we train on even more data 1-80 TU").** `RIKFLOW_MLP_TEND` (step3_data.jl:
the end of the training window; stage 1 on its first 80 %, validation on the rest, refit on all of it, HO = TEND-100
TU). `batch_scripts/run_cnn_tend.sh`; smoke 28864153, sweep 28864155 (54 fits, 29.4 min): the plain CNN, every loss x
wd {0, .01, .03, .1, .3, 1} x seeds 1-3, cap 200k. The protocol picks wd 0.03 for all three losses (1-10 TU: 0.1-0.3);
best iterates at 25-57k updates (1-10 TU at wd 0: 2-7k). Every model scored on the SAME held-out window, 80-100 TU (8000
steps; scratch `net_loss_tend.jl`, log `net_loss_tend.log`), one standardisation; summed RMSE fit | 80-100 TU RMSE /
NLL / CRPS | per QoI over least squares of the same window:
LS 1-10 TU 1.121 | 1.139 / -7.50 / 0.635; CNN 1-10 TU (lik. wd .1 / CRPS .3 / RMSE .3) 1.134-1.135 | 1.177-1.189 /
-6.12..-6.68 / 0.650-0.651 | 1.00-1.01 1.00 1.08-1.10 1.13-1.16 1.21-1.33 1.15-1.26;
LS 1-80 TU 1.174 | 1.127 / -7.54 / 0.629 (per QoI 0.99 x LS 1-10); CNN 1-80 TU (wd .03, all three) 1.177-1.179 | 1.135 /
-7.16..-7.40 / 0.633 | 1.00 1.00 1.02-1.03 1.03-1.04 1.02 1.02 (over LS 1-10: 0.99 0.99 1.01-1.02 1.02-1.04 1.00-1.01 1.01).
- **Mostly too little data, but no more than linear to learn.** Eight times the data closes most of the CNN's gap to
  least squares (middle and small scales from 8-33 % to 2-4 %; summed 3-4 % -> 0.7 %), the weight decay the protocol
  picks falls to 0.03 and the networks train ten times longer before they overfit. But the CNN still does not reach
  least squares on the same data, held out or on its own training window (1.177 against 1.174), and least squares
  itself gains only 1 % from the extra data. The structure the history carries about dQ is, at this size, linear.

**38m. Did the CNN learn the linear map? (2026-11-03, laptop; Rik: "can we check that the CNNs on 1-80 TU learned the
same linear map as linreg 1?")** In prediction space (scratch `net_linear_check.jl`, log `net_linear_check.log`): the
CNN's predictions projected on LinReg1's regressor (least squares on the run's training rows) give its linear part; the
rest is its nonlinear part. Per QoI Z/E [0,6] [7,15] [16,32], rms over least squares' residual rms on the same rows,
seed means, 80-100 TU (training window within 0.02 unless noted):
- CNN 1-80 TU (RMSE / likelihood / CRPS): CNN - LS(1-80) 0.07-0.11 in the large scales, 0.22-0.34 in the middle and
  the small; nonlinear part 0.04-0.07 / 0.17-0.23; linear part - LS(1-80) 0.05-0.07 / 0.11-0.24; linear part - LinReg1
  0.14-0.15 / 0.18-0.31; corr(CNN - LS, LS residual) 0.01-0.05 held out (0.01-0.10 on the training window).
- CNN 1-10 TU (RMSE, likelihood): CNN - LS 0.11-0.18 / 0.43-0.91 held out (0.12-0.17 / 0.26-0.50 on the training
  window): the nonlinear part grows outside the window (0.31-0.85 held out against 0.16-0.31); linear part - LS 0.09-0.12
  / 0.18-0.39; correlation with LS's residual 0.01-0.08.
- For scale: LS(1-80) - LinReg1 0.12-0.15 in every QoI.
- **Yes, nearly: with 80 TU the CNN learns the linear map of its own data**, closer to least squares on 1-80 TU than to
  LinReg1 (which least squares on 1-80 TU itself differs from by 12-15 %). What it does differently, a slightly other
  linear map and a small nonlinear part, does not predict least squares' residual (correlation <= 0.05 held out): fitting
  error, not structure. On 1-10 TU the departure is larger and its nonlinear part grows outside the training window.

**38n. The maps in the POD basis of the regressor (2026-11-03, laptop; Rik: "maybe the more sound way to compare these
is based on a pod basis?").** Scratch `net_pod_check.jl` (log `net_pod_check.log`, figure `pod_gains.pdf/png`): POD of
LinReg1's scaled regressor (bias dropped, centred) on 1-80 TU, 66 modes; modes 1-5 carry 99.97 % of its variance, λ_1/λ_66
= 2.8e12. Each map's predicted correction projected on the (uncorrelated) mode scores, so every mode's gain is
estimated on its own and the conditioning does not enter; the difference to least squares on 1-80 TU splits exactly
over the modes. Its rms over least squares' residual rms, by modes 1-5 | 6-15 | 16-35 | 36-66, per QoI Z/E [0,6] [7,15]
[16,32]:
- LinReg1 (LS on 1-10 TU): .03-.05 | .04-.06 | .05-.09 | .07-.12.
- CNN 1-80 TU (RMSE, linear part): .02-.13 | .02-.07 | .01-.04 | .04-.15.
- CNN 1-10 TU (RMSE, linear part): .05-.24 | .06-.30 | .08-.23 | .06-.30.
- LinReg1_nt: .02-.18 | .10-.32 | .23-1.17 | .13-1.41 (middle band 0.9-1.4 from mode 16 on).
- LinReg7: .09-2.40 | .37-5.74 | .42-9.60 | .08-2.77 (middle band 3.7-9.6 in modes 6-35).
- **The CNN on 1-80 TU has least squares' map in every group of modes, the poorly determined low-energy ones included**
  (as close as LinReg1, from 1-10 TU, is). Ridge (LinReg7) shrinks the middle band's gains in modes 6-35 and noise
  training (LinReg1_nt) changes them from mode 16 on: the regularisation acts on the low-energy modes that carry the
  middle band's information, and that is where both lose clean accuracy and gain noise robustness.

**38o. LinReg7 + CNN trained with its own noise, likelihood and CRPS in head mode (2026-11-03/04, Snellius CPU +
laptop; Rik: "please switch to head mode").** Frozen LinReg7 skip, INNOISE = head, HEAD = inj (the head starts at the
Σ of the clean `skip_LinReg7_nll_wd0.1_s1`); jobs 28873400/01/03 (fits, 15 min), SCORE pass 28877438; tags
`skipnth_LinReg7_<loss>_wd<w>_s<s>`; scratch `net_loss_skipnoise.jl`, log `net_loss_skipnth.log`.
- Weight decay by the seed-mean noisy validation loss: likelihood 0 4.50 | 0.01 4.31 | 0.03 3.99 | **0.1 2.63** | 0.3
  3.29 | 1 5.55; CRPS 0 1.994 | 0.01 1.992 | 0.03 1.987 | 0.1 1.971 | **0.3 1.891** | 1 1.974. Below the chosen wd the
  best iterate comes early (CRPS 900-1,900 updates, likelihood 5-8k). Self-consistency of the refitted head (residual
  under its noise, sd / head sd): likelihood wd 0.1 0.99-1.01 in every QoI; CRPS wd 0.3 1.00-1.06 (Z[16,32] 1.06).
- Summed RMSE 1-10 | 10-100 TU, NLL, CRPS, clean inputs: likelihood 1.433 | 1.528, -3.69, 0.849; CRPS 1.336 | 1.469,
  -2.44, 0.814 (LinReg1_nt 1.354 | 1.425, -4.86, 0.792; LinReg1 1.121 | 1.181; clean-trained L7 + CNN likelihood 1.137 |
  1.195). Own draws, 10-100 TU: likelihood 1.710, CRPS 1.645 (LinReg1_nt 1.636, LinReg1_nt + CNN 1.639, clean-trained
  L7 + CNN likelihood 1.608, LinReg1 1.763). wd 0, no stop: clean 1.747 / 2.390, own draws 1.850 / 2.432.
- Gain per QoI, 10-100 TU: likelihood 0.40 0.33 0.64 0.72 0.33 0.45, CRPS 0.47 0.38 0.63 0.72 0.31 0.45 (LinReg1_nt 0.46
  0.39 0.66 0.76 0.35 0.46; clean L7 + CNN 0.67 0.67 2.31 1.99 0.69 1.02); deployed sd(η) / LinReg1's 1.27 1.23 2.62 3.31
  1.18 1.43 and 1.21 1.13 2.23 3.21 1.07 1.33 (LinReg1_nt 1.23 1.17 2.58 3.21 1.15 1.38).
- **Trained with its noise, LinReg7 + CNN lands on LinReg1_nt's fixed point**: the same gain, the same deployed Σ, the
  same per-QoI pattern, but a worse clean fit (1.47-1.53 against 1.425) and no better on its own draws (1.645-1.710
  against 1.636). From the ridge start or from the least-squares start, noise training reaches the same low-gain,
  large-Σ closure, and the network adds nothing to it.
- **RMSE, fixed Σ with the outer loop (desktop CPU, `skipnt_LinReg7_rmse_wd0.3_r<k>`, wd 0.3 from round 1;
  `/export/scratch2/rik/tmp/skipnt7_rmse_loop.sh`, log `skipnt7_rmse_loop.txt`).** Max |S_deploy sd / injected sd - 1|
  per round, middle band the last to settle: r2 0.48, r3 0.25, r4 0.09, r5 0.095, r6 0.035, **r7 0.013** (stop). Best
  iterates early in every round (r7: 2,100-2,200 updates). Round 7 scored (SCORE log `skipnt_LinReg7_rmse_r7_score.log`,
  scratch log `net_loss_skipnt7_rmse.log`): clean 1.413 | 1.610, NLL -1.51, CRPS 0.892; own draws 1.801 (LinReg1_nt
  1.636, LinReg1_nt + CNN RMSE 1.644, clean-trained L7 + CNN RMSE 1.675); gain 0.45 0.38 0.62 0.69 0.30 0.47; deployed
  sd(η) / LinReg1's 1.22 1.17 2.77 3.76 1.21 1.61. The same low-gain fixed point as the head-mode runs and LinReg1_nt,
  with a larger Σ in the middle and small bands and the worst scores of the three losses, clean and on its own draws.

**38p. Step 4, the 2x2: {LinReg1, LinReg7} skip x {clean, trained with its noise} (2026-11-04, Snellius CPU +
laptop; Rik: "Yes, build it").** One scoring run (scratch `net_loss_skipnoise.jl`, log `net_loss_step4_2x2.log`; the
LinReg1-skip SCORE pass ran now, job 28888569, `skip_LinReg1_score.log`). Noise-trained LinReg1 cell = the CNN on a
frozen LinReg1_nt, trained with LinReg1_nt's Σ (fixed, already at its fixed point, 38k); noise-trained LinReg7 cell =
38o (likelihood and CRPS in head mode, RMSE fixed Σ at round 7). wd per the protocol. Seed means; summed RMSE 10-100 TU,
clean | own draws; gain and deployed sd(η) / LinReg1's in the middle band Z/E [7,15]:

| skip | training | loss | clean | own draws | gain mid Z/E | sd(η) mid Z/E |
|---|---|---|---|---|---|---|
| — | LinReg1 | | 1.181 | 1.763 | 2.45/2.38 | 1/1 |
| — | LinReg1_nt | | 1.425 | 1.636 | 0.66/0.76 | 2.58/3.21 |
| — | LinReg7 | | 2.873 | 3.182 | 0.58/0.57 | 7.93/11.49 |
| — | LinReg7_nt | | 2.895 | 3.118 | 0.43/0.44 | 8.60/12.70 |
| LinReg1 | clean | likelihood / CRPS / RMSE | 1.185 / 1.184 / 1.184 | 1.758 / 1.781 / 1.781 | 2.46-2.49/2.37-2.42 | 0.99-1.00 |
| LinReg1_nt | noise | likelihood / CRPS / RMSE | 1.430 / 1.445 / 1.433 | 1.639 / 1.644 / 1.644 | 0.64-0.66/0.74-0.76 | 2.55-2.59/3.17-3.21 |
| LinReg7 | clean | likelihood / CRPS / RMSE | 1.195 / 1.202 / 1.200 | **1.608** / 1.682 / 1.675 | 2.31-2.49/1.99-2.06 | 1.02-1.06/1.03-1.09 |
| LinReg7 | noise | likelihood / CRPS / RMSE | 1.528 / 1.469 / 1.610 | 1.710 / 1.645 / 1.801 | 0.62-0.64/0.69-0.72 | 2.23-2.77/3.21-3.76 |

- **Clean, the base decides nothing**: on LinReg1 the network stays LinReg1 (RMSE and CRPS at update 0); on LinReg7 it
  rebuilds LinReg1 (1.195-1.202 against 2.873), its gain and its Σ. Both end where least squares is.
- **Under noise, the noise decides everything**: on either base the closure lands on LinReg1_nt's fixed point (gain
  0.6-0.8 in the middle band, Σ 2.2-3.8x LinReg1's) and is no better than LinReg1_nt, clean or on its own draws
  (1.639-1.801 against 1.636); from LinReg7 it is worse clean (1.47-1.61 against 1.43).
- The one cell that beats LinReg1_nt on its own draws is the clean-trained LinReg7 + CNN, likelihood (1.608, 2 %), and
  it does so with LinReg1's high gain and small Σ, not with robustness to its noise. No cell improves on the best linear
  closure for its training: the network adds nothing that carries to 10-100 TU.
- Caveat: the noise-trained LinReg1 cell's likelihood and CRPS fits use the fixed Σ of LinReg1_nt (at its fixed point,
  38k), the LinReg7 cell's the learned head; not rerun in head mode.

**38q. Which linear closure each step-4 map ends at (2026-11-04, laptop; Rik: "show me the setups we tried and whether
they converge to linreg1 or linreg7").** Scratch `step4_converge.jl` (log `step4_converge.log`): each map's clean
predicted correction on 10-100 TU against LinReg1's, LinReg7's and LinReg1_nt's, rms(map - ref) per QoI over
rms(LinReg7 - LinReg1), and t, its coordinate on the line LinReg1 (0) -> LinReg7 (1); per band [0,6] [7,15] [16,32],
mean of Z and E, seed means.
- LinReg1_nt itself: t 0.39 / 0.10 / 0.14, distance to LinReg1 0.50 / 0.19 / 0.25 (mostly on LinReg1's side, the large
  scales least); LinReg7_nt: at LinReg7 (0.14-0.19).
- Clean, any skip, chosen wd: **at LinReg1**. On LinReg1 0.01-0.08 from it; on LinReg7 0.04-0.18 from LinReg1 and
  0.92-0.99 from LinReg7 (t 0.04-0.10 / 0.01 / 0.05): the network undoes the ridge. The CNN alone: 0.07-0.46 from
  LinReg1.
- Noise-trained on LinReg1_nt: **at LinReg1_nt** (0.03-0.11).
- Noise-trained on LinReg7: **between LinReg1_nt and LinReg7, nearer LinReg1_nt**: 0.11-0.41 from LinReg1_nt, 0.50-0.88
  from LinReg7; t 0.43-0.62 / 0.13-0.18 / 0.21-0.32, so more of LinReg7 kept than LinReg1_nt has (0.39 / 0.10 / 0.14),
  most in the large scales (likelihood t 0.62).
- wd 0 without stopping: off every linear closure (1.2-1.8 in the large band).
- No map stays at LinReg7. Two kinds of map: the clean ones take LinReg1's mean and its high gain (2.3-2.5 in the middle
  band); the noise-trained ones take a mean near LinReg1_nt's and a LinReg7-like low gain (0.62-0.76 against LinReg7's
  0.57), with far better accuracy than LinReg7 (clean 1.43-1.61 against 2.87, own draws 1.64-1.80 against 3.18).

**38r. The noise-trained LinReg1_nt cell in head mode (2026-11-04, Snellius gpu_a100 CPU + laptop; Rik: "I suggest we
do rerun this").** Removes 38p's caveat: likelihood and CRPS as the LinReg7 cell, INNOISE = head, HEAD = inj, the head
starting at LinReg1_nt's own Σ (`INNOISE_SIGMA=lrs:LinReg1_nt`); jobs 28889018 (smoke) / 19 (nll, 17 min) / 20 (crps,
19 min), SCORE 28889885; tags `skipnth_LinReg1_nt_<loss>_wd<w>_s<s>`; scratch log `net_loss_skipnth1.log`,
`step4_converge.log`.
- Smoke with 1 update (the skip alone under its head): residual sd / head sd 0.99-1.01, LinReg1_nt is self-consistent
  under the learned head as under its fixed Σ.
- Likelihood: best iterate at update 0-100 for every wd (one seed 3,200 at wd 1); seed-mean validation losses tie
  (7.183-7.188), wd 1 lowest; head 0.99-1.01. The network stays at 0: **= LinReg1_nt** (clean 1.427, own draws 1.639,
  0.01-0.06 from LinReg1_nt).
- CRPS: wd 1 (3.896; 0.3 3.911, 0 3.953); best iterates 15-28k; head 1.01-1.06. Clean 1-10 | 10-100 TU 1.318 | **1.403**,
  NLL -3.98, CRPS **0.779**; own draws **1.587**, NLL -2.81, CRPS **0.886** (LinReg1_nt 1.425 / -4.86 / 0.792 and 1.636 /
  -3.67 / 0.915; the fixed-Σ CRPS fit 1.445 and 1.644). Per QoI the gain is in Z[7,15] (clean 1.76 against 1.96 x
  LinReg1's; own draws 0.85 against 0.99). Gain the same as LinReg1_nt (0.65/0.76 middle band); the deployed (diagonal)
  Σ smaller in Z[7,15] and the small scales (sd(η) / LinReg1's 2.13 3.08, 1.04 1.26 against 2.58 3.21, 1.15 1.38).
  Its map: 0.21 / 0.08 / 0.12 from LinReg1_nt (fixed-Σ CRPS 0.11 / 0.05 / 0.07), t 0.40 / 0.09 / 0.11.
- wd 0 without stopping: likelihood 1.695 clean / 1.788 own draws, CRPS 2.200 / 2.238 (memorise; the likelihood less).
- **The 2x2's noise-trained LinReg1_nt cell, both cells now in head mode: likelihood stays LinReg1_nt; CRPS improves on
  it, the only step-4 map to do so on both clean inputs (1.403 against 1.425) and its own draws (1.587 against 1.636; the
  best own-draw score of every closure, the clean-trained LinReg7 + CNN likelihood 1.608 included), at a worse NLL
  (-3.98 against -4.86).** Part of the own-draw gain is its smaller self-consistent Σ in the middle and small bands.

### 38s. Step 3a without weight decay, coupled: closures built and submitted (2026-11-04)

Card `analysis/cards/step3a_nowd.md` (Rik: "Do run the overfitted networks now ... except the overfitted [likelihood]
one"). `cnn_closure_export.jl step3/fitrows_<loss>_wd0_refit_s1 mvg CNN_<loss>_nowd` on the desktop (local Julia
copy): residual mean / rms on 1-10 TU at most 0.06; translation check max 9.1e-5 / 9.2e-5 / 1.1e-4 sd(dQ). Partners:
CNN_rmse_mvg, CNN_crps_mvg, and CNN_rmse_nowd for the likelihood network. Snellius jobs 28900281 (training hindcast),
28900284 (long-run smoke), hindcasts 28900286 / 28900301 / 28900313, long runs 28900288-28900323. No numbers yet.

### 38t. Scores of step 2b-more and step 3a without weight decay (2026-11-06)

Cards `step2b_more.md`, `step3a_nowd.md` (Post hoc, with the tables); paper Tables `tab: res s2b`, `tab: res s3a`.
- LinReg7_nt ≈ LinReg7 coupled. The AR(2) fitted to the noisy-history residual restores the short-lead spread the noise
  training removed: LinReg1_nt + AR(2) CRPS_0.5 0.222 (LinReg1 0.221, LinReg1_nt 0.236), 27 calibrated; LinReg7_nt +
  AR(2) 0.235, **34 of 36 calibrated** (LinReg7_nt 0.267, 6). Both improve on their partners; neither on LinReg1. Their
  long runs lose the noise training's gain (D 1.00 / 0.90, CRPS_100 0.431 / 0.420 against 0.76 / 0.69, 0.380 / 0.384).
- The three CNNs without weight decay: CRPS_0.5 0.438 (RMSE) / 0.424 (CRPS) / 0.343 (likelihood), +50-98 % against their
  partners and LinReg1; in the training window 0.238 / 0.333 / 0.225 (LinReg1 0.263). The RMSE one fires the guard on
  5.4 % of hindcast and 14.3 % of long-run steps. The CRPS one is flagged by the defect rule (its partner too narrow);
  Rik, 2026-11-06: "Yes, keep it".

### 38u. Step 4 coupled: the CNN on a frozen LinReg skip, trained with its noise (2026-11-06)

Card `analysis/cards/step4.md` (closures, build, jobs, the full table and the paired differences in its Post hoc).
Code `a38aec13`: `arch = :cnn` takes `skip` (`linreg_skip_map`, `Ws` on the mapped input), exported in **Float64** (the
least-squares skip's map reaches 9.4e3 target sd; the Float32 lag window alone put LinReg1_nt 4.6e-3 sd off). Four
closures from two fits (§38o, §38r), CRPS head, each deployed with (a) the learned sds + the correlation of the residual
under its own noise and (b) the diagonal head as trained (Rik: "D1 a and b"): k1a/k1b on LinReg1_nt, k2a/k2b on LinReg7.
Built on the laptop; translation check 9.1e-7 / 2.7e-6 target sd. Training hindcast: no defect. Production submitted
before the defect rule on Rik's word. Snellius @ `cd759ad3`, gpu_a100.
- Hindcast: CRPS_0.5 0.227 / 0.231 / 0.230 / 0.237 (LinReg1 0.221, LinReg1_nt 0.236, LinReg7 0.263); CRPS_3 0.364 /
  0.365 / 0.387 / 0.388 (0.390 / 0.402 / 0.408); calibrated 13 / 15 / 12 / 12 of 36 (28 / 15 / 5); bias at 0.5 TU −0.4 /
  −0.3 / −3.2 / −3.1 %. No member diverged; guard ≤ 0.05 % of steps, none in leads 1–200.
- Verdicts: k1a vs LinReg1_nt does not improve (CRPS_0.5 −3.7 % [−8.3, +0.6]; CRPS_3 −9.4 %, e_0.5 −5.3 %, both
  resolved); **k2a vs LinReg7 improves** (CRPS_0.5 −12.4 % [−16.4, −8.5]); the b runs do not improve on the a runs (k2b
  +3.0 % [+1.0, +5.2], worse); none improves on LinReg1 (calibration −14 to −16 cells, resolved).
- **Long runs, the closest to the reference of every closure in the paper**: D 0.32 / 0.29 / 0.33 / 0.37 (ranges
  0.17–0.59; lowest before LinReg^E 0.53, LinReg7 0.65, LinReg1_nt 0.76), mean bias −3.3 / −2.6 / −3.2 / −3.4 % (−4.9 to
  −7.3 for the baselines), CRPS_100 0.369 / **0.333** / 0.375 / 0.379 (lowest before 0.360), e_100 0.655 / **0.581** /
  0.667 / 0.669 (LinReg1 0.649), ratio 1.12–1.27; guard ≤ 0.10 %. The network on the frozen linear mean model, trained
  with its noise, keeps the hindcast of step 2b and removes much of the long-run drift. One seed (the paper's rule).

## 39. EMR offline gate: a two-level residual model with a QoI term on LinReg1_nt (2026-11-11, laptop; Rik: candidate (c))

Card `analysis/cards/emr.md` (criteria fixed before the run; D-items); script `analysis/emr_offline.jl`
(`--project=.`, 3.5 min); tests V99 (`test/test_emr.jl`, 74 pass). Spec: `meta_files/lit_own_draws_2026-11-11.md` §5.4
(KCG 2015). No online closure was built.

**Model** (scaled output units). Main level LinReg1_nt, unchanged. Hidden levels
r_{m−1}^{n+1} − r_{m−1}^n = L_m [x^n; r0^n; …; r_{m−1}^n] + r_m^n, the last one white N(0, Q); x = the anomaly of the
corrected level q^n. Partner: the same without x, which is exactly the least-squares VAR(p) of r0 (a full-matrix m2).
r0 = the residual given the noisy history (white window draws, as m2), exact in the noise: every level's residual is a
filter of [x; r0], so the level-by-level least squares are filter covariances of the record's lagged covariances plus
the noise's expectation. Fit on 405–3999 (1–10 TU), judged on 4001–40000 (10–100 TU); 90 % block bootstrap (0.5 TU
blocks, levels refitted, 500 replicates). Eliminating the levels gives an ARX, r0^n = Σ_j (Φ_j r0^{n−j} + Ψ_j q^{n−j}) +
ξ; G = (I − ΣΦ)⁻¹ ΣΨ is the steady-state response of r0 to a sustained q anomaly (restoring if diag G < 0).

**Verdict: (i) FAIL, (ii) PASS, (iii) FAIL (borderline) → do not build the online part.**

| QoI | Z[0,6] | E[0,6] | Z[7,15] | E[7,15] | Z[16,32] | E[16,32] |
|---|---|---|---|---|---|---|
| (i) one-step MSE gain over the partner, % | −0.00 [−0.53, 0.06] | 0.02 [−0.53, 0.08] | −0.02 [−0.46, 0.11] | −0.08 [−0.72, 0.02] | −0.04 [−0.55, 0.07] | −0.02 [−0.42, −0.01] |
| (i) gain at 0.1 and 0.5 TU (open loop on the recorded q), % | −0.06 [−1.30, 0.17] | −0.01 [−1.27, 0.18] | −0.26 [−1.48, 0.08] | −0.35 [−2.27, −0.02] | −0.09 [−0.78, 0.00] | −0.17 [−1.03, −0.09] |
| (i) diag G | −0.0000 [−0.0008, 0.0005] | −0.0006 [−0.0021, 0.0005] | −0.0031 [−0.0059, −0.0015] | −0.0002 [−0.0024, 0.0018] | 0.0022 [−0.0068, 0.0108] | −0.0094 [−0.0194, −0.0019] |
| (ii) ρ1 of the last level (p = 2), held out | 0.030 | 0.020 | 0.005 | 0.005 | −0.001 | 0.002 |
| (ii) R² of level 2 / of a third level | 0.505 / 0.500 | 0.505 / 0.500 | 0.465 / 0.505 | 0.467 / 0.505 | 0.496 / 0.503 | 0.488 / 0.502 |
| (iii) max_l \|corr(r_2^n, q^{n+l})\|, l = −20..20, held out | 0.032 | **0.056** | **0.053** | 0.050 | 0.047 | 0.018 |
| (iv) long-run variance ratio of the drawn r0: EMR / partner / m2 | 2.35 / 2.35 / 2.31 | 2.20 / 2.19 / 2.16 | 2.73 / 2.69 / 2.51 | 3.10 / 3.09 / 2.96 | 1.58 / 1.57 / 1.69 | 1.86 / 1.83 / 1.99 |

(The 0.1 and 0.5 TU gains agree to the digits shown: past ~10 steps both forecasts are the q-driven part alone.)

- **(i) The QoI term carries nothing held out.** No QoI gains one step ahead; at 0.1–0.5 TU the term makes the
  forecast slightly worse (resolved in E[7,15], E[16,32]). diag G is negative and resolved in Z[7,15] and E[16,32], but
  it is collinearity among the six levels: at ridge 1e-2 it is −0.0004 / −0.0003 with the same zero gain. Along the
  realised anomalies the q-driven part of r0 has ≤ 0.3 % of the ξ-driven part's variance; per step its sd is 0.5–1.2 %
  of the sd of q's own one-step change.
- **Why there is nothing to learn.** LinReg1_nt's training penalty (its own window noise) does not reach q^{n−1}, q*^n or
  the bias: the noise is anchored at the prediction step. So its residual keeps the least-squares orthogonality in those
  columns, and on the fit rows corr(q^n, r0^{n+1}) = 0.000 in all six QoIs (held out ≤ 0.055, positive, i.e. not
  restoring). In-sample, the x-block can only undo the correlation with q^n that an AR re-creates through r0^n. Beyond the
  levels' two-lag reach, corr(r0^n, q^{n−l}) over l = 1…200 lies in [−0.020, 0.017] on the fit rows and
  [−0.020, 0.055] held out. The record holds no slow restoring for any hidden level to learn: the restoring the coupled
  runs would need answers the closure's own draws, which the reference does not contain.
- **(ii)** p = 2 by the stopping rule; a third level explains half its increment (KCG App. A's signature). Max |ρ_k| of
  the last level over k = 1–20, held out: 0.02–0.05, except E[7,15] 0.118.
- **(iii)** Three QoIs at or over 0.05 (cross-QoI maximum 0.056). The last level's variance follows the level
  (corr(r_2², q) 0.12–0.34 held out), which constant-Q EMR cannot carry (step 2's power law can).
- **(iv)** The EMR draws m2's low-frequency power (more in the middle band, less in the small scales). Offline it is m2
  with full matrices; its one-step error is 0.9–3.8 % below m2's in four QoIs (resolved), all of it from the partner.
- **Sensitivity** (point estimates, `--scan`): x = q*^{n+1} or dQ^n, ridge 0, 1e-4, 1e-2: p = 2 throughout, one-step
  gain over the partner within ±0.15 %.
- **(v) Added after the gate, on the literature session's request (lit note §5.5–5.6; reference only).**
  - *Level noise from the discrete Lyapunov relation* (SLICK's recipe: the last level's Q such that the hidden state's
    stationary covariance matches the data's) equals the one-step least-squares Q to three digits; it is PSD without
    projection, and one noise at the last level matches the state's covariance up to 1e-4 (full) / 1e-6 (partner) of the
    last block. Without x this is exact: the moment-form fit is Yule–Walker (tested). The drawn r0's sd is the data's on
    the fit rows (1.000–1.001) and 0.95–0.99 of it held out, under either Q; long-run variance ratios unchanged. The
    level noise changes neither the point forecasts nor the levels' residuals, so (i)–(iii) stand.
  - *Persistence of each level* (spectral radius of I + its block on r_{m−1}): level 1 0.615 [0.594, 0.631], level 2
    0.119 [0.099, 0.135]; the whole state 0.510 (partner the same to 0.01). No near-unit root (flag at 0.95; gotcha #73).
- **(vi) Clean record, KCG's own setting** (Rik, via the literature session: "Yes, rerun clean"; `--clean`): main level
  LinReg1 (λ = 0), r0 its residual on the recorded history, no window noise, no m2 (no deployed AR shares LinReg1's
  mean); split, partner, stopping rule and bootstrap as above. **Verdict unchanged: (i) FAIL, (ii) PASS, (iii) FAIL.**
  - (ii) p = 1: r0 is already white (R² of level 1 0.500–0.509, of a second 0.500; held-out ρ1 −0.019 to 0.040). One
    level is the stopping rule's minimum; it only re-reads a white r0, so no hidden memory exists to fit.
  - (i) one-step gain over the partner −0.002 to +0.002 %, none resolved; at 0.1–0.5 TU below 0.005 % in size. diag G
    within ±0.0002, nothing resolved; the q-driven share of r0's variance < 0.1 %, per step ≤ 6.3e-4 of q's own change.
  - corr(r0^n, q^{n−l}), l = 1…200: [−0.013, 0.011] on the fit rows (least squares makes r0^{n+1} orthogonal to the
    whole 5-step window), [−0.008, 0.038] held out, positive at short lags in the middle and small scales.
  - (iii) 0.029–0.069 held out (E[0,6] 0.069, Z[7,15] 0.054, E[7,15] 0.062 over 0.05); corr(r_1², q) 0.11–0.35.
  - Persistence: level 1 0.022 (bootstrap 0.035–0.100, biased upward near zero), whole state 0.022. Long-run variance
    ratio of the drawn r0 0.97–1.00 (white). Lyapunov level noise = least-squares Q.
  - Reading: with the clean mean the residual is white and orthogonal to the window, so the EMR has neither colour nor
    QoI dependence to carry; with the noise-trained mean it has colour (p = 2, as m2) but still no QoI dependence.
- **Tests (V99).** Filter algebra; `fir_cov` exact on circular data; block moments = `resid_lagcov`'s convention; the
  partner = the least-squares VAR(p); white input R² = ½ per level; the ARX regenerates a simulated EMR path exactly;
  k-step errors; Lyapunov, long-run ratio and gain against closed forms. Successive least squares does NOT recover a
  two-level generating EMR level by level when x is exogenous (level 1 misses r_1, which correlates with r0); one level
  is recovered. The gate reads the ARX the fit implies.

## 40. An "X-only" mean model, offline: the regressor without the past corrections (2026-11-11, laptop; Rik: "Yes, check it")

Card `analysis/cards/xonly.md` (criterion written before the run; the table is in its Post hoc); script
`analysis/xonly_offline.jl` (`--project=.`, 1 min); spec `meta_files/lit_own_draws_2026-11-11.md` §5.6 (Crommelin &
Edeling 2021, Gagne 2020: conditioning on the closure's own previous subgrid term is not robust). λ = 0, h = 5, LinReg1's
target, scaling and fit rows; judged on 10–100 TU; unit LinReg1's clean rms; 90 % block bootstrap as §39.

**Verdict: both variants FAIL the card's criterion (middle-band response ≤ 0.8 with an error clearly below
LinReg1_nt's) → no coupled runs.**
- **A, [q*^n; q*^{n−1…n−5}; 1]:** error 8.2 / 15.0 × LinReg1's in Z/E[7,15] (LinReg1_nt 1.96 / 2.12, LinReg7 7.7 / 11.8);
  response per unit draw 4.4 / 2.8 (LinReg1 2.46 / 2.38). Its recorded residual is strongly coloured (lag 1 up to 0.98,
  long-run variance ratio 44–88).
- **B, [q*^n; q^{n−1…n−5}; 1]:** error 1.01 / 1.03 × LinReg1's in the middle band (1.26–1.27 in the large scales);
  response 2.30 / 2.06, nearly LinReg1's. The corrected levels carry the corrections too
  (q^{n−1} − q^{n−2} = tendency + dQ^{n−1}, the tendency from q*^n), so B spans nearly LinReg1's space.
- **Reading:** the past corrections cannot be removed from our regressor without removing the skill. The configuration
  of Crommelin & Edeling (A) costs what LinReg7's ridge costs offline and responds more, not less.
- cond(X'X) 3.4e12 (LinReg1), 6.6e10 (A), 3.7e10 (B).
- The response formula √((noisy/fitted)² − 1) equals the gain for a clean-residual Σ (LinReg1, A, B). For LinReg1_nt's
  self-consistent Σ it gives 0.20; the 0.66 / 0.76 quoted for LinReg1_nt is the gain.

## 41. ARMA(2,1) noise fitted to the residual ACF over 100 lags, on LinReg7 and LinReg^E (2026-11-19/20, laptop + Snellius; Rik asked)

Card `analysis/cards/arma21.md`: decisions, expectation written before the runs, every job. Rik: "evaluate an ARMA(2,1) based
closure online on the regularized base line and the linregE mean model. Obviously it needs to be trained on the ACF over 100
lags". Per QoI (1 − φ1 B − φ2 B²) z = (1 + θ B) ξ, least squares on the residual ACF at lags 1–100 (1–10 TU), AR part under
the AR(2) rule, **θ ≤ 0, poles ≤ 0.9999, Kalman-mean warm start** (Rik's D1–D3); Σ_ξ = D R D as the AR(2)'s. Code `b658def3`
(`tools/arma_fit.jl`, `lrs_ar_variant.jl <src> 21a`, src `ar_theta`, tests V104). A1 `LinReg7_arma21` (partner
`LinReg7_ar2n`): full hindcast + 5 long runs; A2 `Splice1_E0x7_arma21` (partner `Splice1_E0x7_ar2n`): 5 long runs only (D4).

**Offline (fits as built).** LinReg7: Z[0,6], Z[16,32] and E[16,32] get a fast pole plus a slow one nearly cancelled by θ (poles
0.955/0.654, 0.966/0.669, 0.971/0.724; θ −0.90, −0.92, −0.96): max |ACF error| on lags 1–20 0.065 / 0.053 / 0.109 against the
AR(2)'s 0.156 / 0.164 / 0.082. Z[7,15] gets a near-unit pole 0.993 with θ −0.989 (lags 1–20 error 0.140 vs 0.046); E[0,6] and
E[7,15] θ = 0 (= the AR(2) on 100 lags). Kernel-weighted power / data: 0.89 0.97 0.89 0.92 1.07 0.95 (AR(2) 0.78 0.97 0.79 0.92
1.19 0.81). ⚠️ The offline check that motivated the request used local fits in the middle band; the global fit is above.
LinReg^E: white in the five λ = 0 bands (Z[0,6] a pole 0.997 cancelled by θ −0.9999, E[16,32] 0.791 / −0.783), E[0,6] the
deployed AR(2). Deployment check PASS on both (200 000 draws: ACF lags 1–100 within 0.017, variance within 1.4 %).

**Checks.** Smoke PASS (job 29475246). Training hindcast A1 (29472616): no defect (spread–skill ≤ 0.5 TU 1.02–1.13 × the
partner's).

**A1, full hindcast (job 29475569; 90 ICs × 10, policy A, no member diverged), paired:**

| A1 `LinReg7_arma21` against | CRPS_0.5 | CRPS_3 | e_0.5 | calibrated | S | C |
|---|---|---|---|---|---|---|
| partner `LinReg7_ar2n` | **+2.6 % [+0.6, +4.6], worse** | +1.2 % [+0.1, +2.4], worse | +3.2 % [+1.0, +5.2], worse | 33 vs 36, −3 [−6, +2] n.r. | fail | fail |
| LinReg1 | +8.7 % [+1.6, +15.9], worse | +6.8 % [+4.0, +9.8] | +10.1 % [+1.6, +18.6] | 33 vs 28, +5 [−1, +11] n.r. | fail | fail (upper +15.9 %) |
| LinReg7 | −8.8 % [−13.1, −4.6], better | +2.1 % n.r. | +0.6 % n.r. | 33 vs 5, +28 [+17, +32] | pass | pass |

CRPS_0.5 = 0.2399 (partner 0.2338, LinReg1 0.2208). Per band vs the partner every band is worse, most in Z[0,6] (+0.012) and
E[0,6] (+0.010; its noise is the partner's own, so this comes through the coupling). The partner against LinReg1 reproduces
§26 (+5.9 % [+0.0, +12.3], 36 vs 28). Spread / error against the partner (`train_hindcast.jl --full`): at lead 25 spread
0.91–1.00, error 0.96–1.00; over ≤ 0.5 TU spread 1.07–1.08 (E[0,6] 1.00) and error 1.02–1.06; over 0.5–3 TU spread
1.02–1.09 and error 1.01–1.03; r at lead 1000 1.24–1.29 against the partner's 1.13–1.21, so the three cells lost are
long-lead ones. Gate: 1107 of 1 080 000 forecast steps (0.10 %), 26
members, 21 ICs, first at lead 247 (partner 350, 14, 10); none in leads ≤ 200.

**Long runs (5 × 100 TU, every run stable; `longrun_stats.jl`):**

| closure | b (single runs) | D pooled (single) | ratio | CRPS_100 | e_100 | gate (long runs) |
|---|---|---|---|---|---|---|
| A1 `LinReg7_arma21` | −6.8 [−8.7, −5.2] | 0.88 (0.61–1.22) | 1.30 | 0.425 | 0.739 | 202 of 199 500 (0.10 %), 3 runs |
| `LinReg7_ar2n` | −6.2 [−7.3, −4.1] | 0.84 (0.55–1.07) | 1.24 | 0.419 | 0.736 | 115 (0.06 %), 3 runs |
| A2 `Splice1_E0x7_arma21` | −5.3 [−6.9, −2.9] | 0.60 (0.37–0.83) | 1.16 | 0.359 | 0.655 | 8 (0.004 %), 1 run |
| `Splice1_E0x7_ar2n` | −5.6 [−7.3, −3.1] | 0.62 (0.43–0.78) | 1.31 | 0.360 | 0.653 | 101 (0.05 %), 4 runs |
| LinReg7 | −4.9 [−6.4, −4.1] | 0.65 (0.54–0.91) | 0.99 | 0.386 | 0.691 | — |

KS guard: passes for both, against the partner and against LinReg7 (ranges overlap).

**Verdicts (paired, against the AR(2) partner).**
- **A1 does not improve on its partner: it is resolved worse on CRPS_0.5, CRPS_3 and e_0.5**, the calibrated count is not
  resolved (−3), and the long runs are the partner's (D 0.88 inside its range; b −6.8 vs −6.2 %, CRPS_100 0.425 vs 0.419,
  e_100 0.739 vs 0.736). Against LinReg1
  it does not improve (S, C fail); against LinReg7 it does (S, C pass), as its partner does. Expectation on the card was "no
  resolved change in CRPS_0.5": refuted, in the worse direction.
- **A2 (long runs only) equals its partner**: D 0.60 vs 0.62 inside each other's range; b −5.3 vs −5.6 %, CRPS_100 0.359 vs
  0.360, e_100 0.655 vs 0.653.
  Its long-run ratio is lower (1.16 vs 1.31; five members, descriptive) and the gate fires on fewer steps (8 vs 101).
  No hindcast was run (D4).

**Trade-off plane (CRPS_0.5 vs summed KS D; ridge front λ = 0 … 3).** A1 at (0.2399, 0.88) sits behind the front with its
partner (0.2338, 0.84): λ = 1e-4 (0.2229; D 0.81, single 0.55–0.95) and λ = 1e-2 (0.2332; 0.71, 0.56–0.94) are better on
CRPS_0.5 with D no different (0.88 inside their ranges); against λ = 0.1, 1 and 3 it is beyond (better CRPS_0.5, D inside their
ranges); against λ = 0.3 it trades (better CRPS_0.5, D 0.88 outside 0.43–0.82). On the plane A1 lies behind its own partner
(worse CRPS_0.5, D no different). A2 has no CRPS_0.5; on D it is its partner's point (beyond λ = 0 as the finalist, if its
hindcast equals the partner's as predicted; not measured).

**Reading.** Fitting 100 lags gives the noise the slow tails of the residual ACF, and the deployed noise reproduces them
exactly, but the coupled closure does not benefit: the extra low-frequency power widens the ensemble (by about 8 % from lead
~100 on) and moves its mean further from the truth, so the short-lead score is worse and the long runs do not change. On LinReg^E, whose
residual is white outside E[0,6], the ARMA changes nothing.

**Reproduce:** `lrs_ar_variant.jl LinReg7 21a` / `Splice1_E0x7 21a` (`--project=.`); `score_d6.jl --compare
exp_square_HIT/output/D6_LinReg7_arma21 <partner | analysis/output/D6_LinReg1 | exp_square_HIT/output/D6_LinReg7>`;
`train_hindcast.jl [--full] LinReg7_ar2n LinReg7_arma21`; `longrun_stats.jl LinReg7_arma21 LinReg7_ar2n Splice1_E0x7_arma21
Splice1_E0x7_ar2n LinReg7 LinReg1`; `gate_census.jl LinReg7_arma21 LinReg7_ar2n Splice1_E0x7_arma21 Splice1_E0x7_ar2n` (all
`--project=analysis`, from `lib/RikFlow`).
