# Card: the architecture search, redone (run list item 5), opened 2026-11-26

## Question

Which CNN architecture should the retrained networks use? The paper's network (h 5, two convolutions with kernel 2,
16 channels, dense 64-64) was chosen once, on the likelihood CNN mean model, from histories 10 / 15, kernels 3 / 4 and
32 channels (App. B.4). The retrains now use other losses (RMSE mean model, CRPS nonlinear term), the dQ target scaling
and the held-out stage 1, so the choice is redone before they run (Rik, 2026-11-25: "RMSE CNN + nonlinear term";
2026-11-26: "i think it is time to redo the architecture search now?", then "Yes, as proposed").

## Design (decided 2026-11-26)

- Models: the **RMSE CNN mean model** (clean history, no skip; `rmse`), and the **CRPS nonlinear term** (diagonal head,
  its own independent noise `INNOISE=head`, `HEAD=inj`, held-out stage 1, dQ scaling) on **LinReg1_nt** (`nt1`) and
  on **LinReg7** (`nt7`).
- Architectures: history h {5, 10, 15} x kernel {2, 3} x channels {16, 32} x dense width {64, 128}: 24, tagged
  `h<h>_k<K>_c<C>_d<D>`. The current one, `h5_k2_c16_d64`, is the smallest on every axis. The input form (q*, dQ and
  the predictor increments per step) and tanh stay.
- Stage A: every architecture x seeds 1-3 at the model's current wd (RMSE 0.3, nonlinear term 1): 216 fits.
- Stage B: per model the three best (seed-mean score) plus the current one, wd {0.1, 0.3, 1, 3, 10}; where an
  architecture's best wd sits at the edge of the wds it has, one more wd beyond it (0.03 or 30), once.
- Score: the stage-1 validation loss (8.2-10 TU) of the model's own objective: the RMSE; the CRPS on noisy validation
  histories (one fixed path). The 10-100 TU one-step scores are printed, not used.
- **Rule, fixed before the search:** an architecture replaces the current one only if, both at their best wd, its
  improvement paired by seed has mean > sd over the three seeds; among those that pass, the lowest seed mean; if none
  passes, the current one stays. Chosen per model.
- Reuse: the energy-score nonlinear terms (correlated versions) and the generators take the nonlinear term's
  architecture of their base: G1 and G3 from LinReg1_nt, G2 and G4 from LinReg7. The generator without L (item 7) runs
  after the search, on the chosen architecture.
- Every fit is refitted (REFIT = 1), as the protocol. Desktop, single-threaded fits, 20 at a time (another user holds
  about 9 of the 32 cores). No SBU.

## What is new in the code (uncommitted)

- A network with a longer history than its 5-lag LinReg skip: the LinReg's regressor is the leading block of the
  network's (q^{n*}, then the lag pairs from the newest) plus the bias, so its map is padded with zeros on the older
  lags. `step3_data.jl` `padlags` (used by `SKIPK`), `cnn_mean_fit.jl` `s1_linreg_pred` (the held-out skip's
  response), `cnn_closure_export.jl` (the deployed `Ws`, checked against the LinReg's own predictions as before).
- The held-out skip `<SKIP>_s1` is fitted on the stage-1 rows of h = 5. A longer history starts h - 5 steps later and
  its stage 1 ends 1 (h 10) or 2 (h 15) steps later, so the check now requires only that the refit saw no validation
  row (h = 5: the rows must match, as before).
- The deployed path reads the history length from the spec (`ts_lstm_online.jl`); nothing to change.

## Smoke (2026-11-26, 500 updates, refitted, exported, translation-checked)

`arch_smoke.sh` on the desktop: the largest architectures on every path the search and its follow-ups use.

| fit | path | export |
|---|---|---|
| rmse_h10 | RMSE CNN, h 10, k 3, 32 ch, width 128 | mvg: translation max 4.3e-05, rms 4.1e-06 target sd |
| nt7_h10 | CRPS nonlinear term on LinReg7, same architecture | mvgnt skip=LinReg7: padded Ws vs the LinReg's own correction 6.9e-14 rel.; translation max 6.6e-07, rms 9.7e-08 |
| nt1_h15 | CRPS nonlinear term on LinReg1_nt, h 15, k 2, 16 ch, 64 | mvgnt skip=LinReg1_nt: Ws 5.1e-13 rel.; translation max 2.3e-07, rms 3.9e-08 |
| gen7_h10 | energy-score generator on LinReg7, own total noise, h 10, k 3, 32 ch, 128 | gen skip=LinReg7: Ws 6.9e-14 rel.; translation (own deviates) max 1.0e-06, rms 1.0e-07 |

Every path deploys at h > 5 on a 5-lag skip. Search launched 23:23 (`pipeline_arch.sh`, detached).

First attempt: the three skip fits stopped at the held-out skip's row check (fixed above); the exports lacked the
reference data on the desktop build (copied: `analysis/data/data_track_..._qois.jld2`).

## Run record

Desktop build `/export/scratch2/rik/es_check_build`: `pipeline_arch.sh` (stage A, `select_arch.jl A`, stage B, the
extension, `select_arch.jl B`), fits under `TO_LSTM/step3/arch/<model>/<arch>_wd<w>_s<s>`, logs under `logs_arch/`,
`arch_stageB.txt`, `arch_extend.txt`, `arch_chosen.txt`.

2026-11-27: the desktop went down during stage A (the monitor lost it in the night; key and password logins refused).
No result of the search was read; it has to run again elsewhere. The scripts are kept in the notes repository
(`meta_files/scripts/arch_search/`: `pipeline_arch.sh`, `select_arch.jl`, `arch_smoke.sh`).

## On Snellius GPU nodes (2026-11-27)

Rik: no CPU partition, "maybe even using both the cpus and the GPU there", "first check if we can also train the crps
models on gpu", then "Yes, add it; use the library function of the norm_cdf" and "I am not a fan of branching the final
code implementation". The CRPS loss's Φ is now `½ erfc(−z/√2)` from SpecialFunctions on either device (CUDA maps it to
the device's own; `training/Project.toml` gains SpecialFunctions); the GPU guard for `LOSS = crps` is gone. Fits from now
on differ from earlier ones by Φ at Float32 rounding. The energy score and the generator stay CPU-only.

- Host traffic on the GPU: the RMSE CNN's data stay on the device (each update sends 256 row indices; every 100
  updates the validation loss and a training-set forward come back). The own-noise CRPS fit builds every batch on the
  host (the head copied back for its noise factor, the window noise, the noisy tensor and the skip's response, then
  the batch copied up) and the noisy validation rows every 100 updates.
- Earlier measurement (`run_cnn_skip.sh`, 2026-11-03, the small CNN): 3.5 ms per update on a CPU core, 4.9-6.5 ms on
  the A100. Device per model, never mixed within a model; the retrain then on the search's device.
- Smoke job 29718584 (`batch_scripts/run_arch_smoke.sh`, 1 GPU share): the environment and held-out skips, the Φ check,
  ms per update alone and under load (GPU 1 / 4 / 8 at a time, CPU 16 at a time) for the RMSE CNN and the CRPS term
  at the smallest and largest architecture, and four end-to-end exports. Fits on scratch (data_locations).
  FAILED after 4 min (18 cores, 1 A100, billing 128): `skip_heldout.jl LinReg1_nt` stopped at its self-check, the
  recipe reproducing LinReg1_nt's c to 2.6e-5 relative against a tolerance of 1e-8 (Σ 1.7e-12, μ 7.3e-16). LinReg1_nt
  is the λ = 0 closed form with coefficients up to ~1e4, so c carries the BLAS's rounding (the desktop's passed).
  Fallback added (uncommitted): the recipe's predictions on its own rows within 1e-6 of the largest residual sd.
  Resubmitted as job 29718900 (`skip_heldout.jl` md5 f4104d23): FAILED again, the predictions agreeing to 6.3e-6 of
  the residual sd (Σ moves only at second order about the optimum, hence its 1.7e-12). Tolerance set to 1e-4 (Rik:
  "Yes, resubmit"); job 29719006 (`skip_heldout.jl` md5 e881c06f, equal to the laptop's).
- Job 29719006, read while running (25 min in): both held-out skips written (LinReg7: c exact). Every fit of phases 2
  and 3 done, GPU CRPS included. Seconds of `fit_cnn` for 2000 updates (its first-call compilation, 20 validations
  and the post-fit scores included, so not a per-update cost):

  | fit | CPU alone | CPU, 16 at a time | GPU alone | GPU, 4 / 8 at a time |
  |---|---|---|---|---|
  | RMSE, smallest (9 190 weights) | 45 | | 86 | |
  | RMSE, largest (68 102) | 64 | | 84 | – / 98-102 |
  | CRPS on LinReg7, smallest | 51 | | 81 | |
  | CRPS on LinReg7, largest | 74 | 77-78 | 86 | 90-91 / 96-97 |

  The same seed gives the same validation loss on either device to 5 digits (CRPS 0.97575, RMSE 1.32728). Eight fits
  share one A100 at +13 % each; 16 CPU fits on 18 cores at +5 %. Φ check: the job's step failed (`m4_device` needs
  Optimisers and Zygote loaded); its CPU half, run on the login node (Rik: "dont run long jobs on the login node"), gives
  max |½ erfc(−z/√2) − norm_cdf| 6.0e-8 on [−9, 9] (Float32; 5.3e-5 relative in the far tail).
  Exports: the GPU-trained RMSE CNN at h 10 (translation 4.4e-05 max) and CRPS term on LinReg7 at h 10 (5.3e-07) pass;
  so do the CPU-trained CRPS term on LinReg1_nt at h 15 (2.2e-07) and the generator on LinReg7 at h 10 (3.0e-07).
  Job COMPLETED in 26:42.
- Timing job 29721257 (`batch_scripts/run_arch_timing.sh`, md5 8a43a5fd; Rik: "must that take so long?"): one round,
  {RMSE, CRPS on LinReg7} x {smallest, largest} x {500, 5000 updates}, 8 fits on CPU cores and the same 8 on the GPU at
  once; the cost per update is the walls' difference over 4500. Fits on scratch (`step3/arch_timing` symlink).
  COMPLETED in 3:13. Φ: max |GPU − CPU| 1.2e-7 on [−9, 9] (1 ulp).

  | ms per update (fixed s per fit) | RMSE smallest | RMSE largest | CRPS smallest | CRPS largest |
  |---|---|---|---|---|
  | CPU core (8 fits side by side) | 4.0 (39) | 13.1 (40) | 5.0 (42) | 15.6 (44) |
  | A100 (8 fits sharing it) | 5.9 (79) | 5.6 (82) | 5.1 (77) | 6.6 (79) |

  A GPU fit costs ~5-7 ms per update whatever the size (launch- and host-bound; each holds one core); a CPU fit grows
  with the network, from 4-5 to 13-16 ms. The GPU pays ~40 s more start-up per fit.
- Timing job 29722375 (`batch_scripts/run_arch_timing18.sh`, md5 a10f089b; Rik: "run one timing smoke on one gpu with
  18 fits"): 18 GPU fits at once on one A100 share (CRPS largest x 6, smallest x 4; RMSE largest x 4, smallest x 4), a
  round at 500 and one at 5000 updates; per-process CUDA soft memory limit 1.5 GiB; GPU use sampled at 100 s.
  COMPLETED in 7:18, all 36 fits done. Per update with 18 sharing: CRPS largest 25.6 ms, smallest 22.9; RMSE
  largest 26.0, smallest 25.1 (fixed ~75-80 s, as before); memory ~10 GB of 40. So the card is time-sliced past ~8
  processes: 18 fits give ~700 updates/s in all against ~1 300-1 600 with 8. Eight per GPU it is; 18 is slower per fit
  than any CPU core.
- Timing job 29723607 (Rik: "try 12 still?"; the same script with `NPER=3`, md5 bd013455): 12 GPU fits at once, 3 of
  each configuration, tags `g12_*`. COMPLETED in 6:32: 8.7-13.5 ms per update (CRPS 11.5 / 8.7, RMSE 13.5 / 13.2,
  largest / smallest), ~1 000 updates/s in all: below 8 per GPU too. **8 per GPU.**

## The search as run on Snellius (decided 2026-11-27; supersedes the desktop design above)

- Rik: "we also need to add weight decay to the search", then "do B": every architecture at wd {0.3, 1, 3}; where its
  best sits at 0.3 or 3, one wd further out (0.1 or 10), once. No separate stage B.
- Rik: "can we make the search grid somewhat sparser?", then "go with design 1": one axis at a time from the current
  network, plus one corner, 7 architectures (weights): `h5_k2_c16_d64` current (9 190), `h10_k2_c16_d64` (14 310),
  `h15_k2_c16_d64` (19 430), `h5_k3_c16_d64` (7 686), `h5_k2_c32_d64` (14 406), `h5_k2_c16_d128` (25 446),
  `h15_k3_c32_d128` (68 102). It gives each axis's own effect at the current network; channels and width together
  only through the corner.
- Models as before (rmse, nt1, nt7), 3 seeds, every fit refitted, cap 200 000 updates. The rule as before: each
  architecture at its best wd; a larger one replaces the current only if its paired gain has mean > sd over the seeds.
- Device by size: above ~15k weights the GPU (h 15, width 128, the corner), else a CPU core; both devices give the same
  validation loss to 5 digits for a seed (smoke), so mixing them within a model is harmless.
- Rik: "split it over multiple jobscripts such that each takes around 20 min": `batch_scripts/run_arch_search.sh`, an
  array job, each task one A100 share running 16 GPU fits (8 at a time) and 20 CPU fits (10 at a time), two waves,
  ~20 min at ~60k updates per fit. Grid: 81 GPU + 108 CPU fits = 6 tasks (the 6th short). The task that finds a stage
  complete runs `tools/arch_select.jl` (`grid` -> `arch/arch_extend.txt`; `choose` -> `arch/arch_chosen.txt`); the
  extension is submitted after the grid (`STAGE=ext`). Done fits are skipped, so a task that times out (`-t 0:45`) is
  resubmitted as it is. Expected ~190 + ~60 fits.
- Rik: "do we need these both: CRPS term on LinReg1_nt, CRPS term on LinReg7", then "yes, drop LinReg1_nt and add the
  check": LinReg1_nt's residual leaves little to learn (the generator screen: 0.90-0.99 of the start's validation score
  against 0.38-0.52 on LinReg7), so the nonlinear term is searched on LinReg7 only and its choice serves both bases
  (and G1-G4; App. B.4: one architecture for all networks). Grid now rmse and nt7: 54 GPU + 72 CPU fits, 4 tasks.
  `STAGE=check` (one task, 18 fits, only if nt7's choice is not the current network): on LinReg1_nt the choice and the
  current network, each at wd {0.3, 1, 3}; the choice does not hurt there if its paired excess has mean <= sd over the
  seeds (`arch_select.jl check`). `run_arch_search.sh` md5 c4dfaae1, `arch_select.jl` 82592b76. If the RMSE CNN and the
  nonlinear term choose different architectures, B.4's "all networks share" changes.
- Grid submitted 2026-11-27 12:56: array job 29725288, tasks 1-4 (Rik: "Yes, submit"); `step3/arch` a symlink to
  `/scratch-shared/<user>/arch_search/arch`. All 4 COMPLETED (32, 26, 24, 14 min), 126 of 126 fits, none
  failed. Fit times: CPU 3-14 min, GPU 3-21 min; the wd 1 and 3 fits run far longer than wd 0.3.
  Grid choice (`select_grid.log`; val = stage-1 validation loss, seed mean; best wd of {0.3, 1, 3}):

  | architecture (weights) | rmse: best wd, val | nt7: best wd, val |
  |---|---|---|
  | h5_k2_c16_d64 current (9 190) | 0.3, 1.10853 | **0.3, 0.85682** |
  | h5_k3_c16_d64 (7 686) | 0.3, 1.10831 | 0.3, 0.86317 |
  | h5_k2_c16_d128 (25 446) | **0.3, 1.10004** | 0.3, 0.87752 |
  | h5_k2_c32_d64 (14 406) | 1, 1.12568 | 1, 0.88174 |
  | h10_k2_c16_d64 (14 310) | 0.3, 1.12831 | 1, 0.88614 |
  | h15_k2_c16_d64 (19 430) | 1, 1.16172 | 1, 0.88650 |
  | h15_k3_c32_d128 (68 102) | 1, 1.12685 | 3, 0.90555 |

  Longer histories and 32 channels lose on both models. The RMSE CNN gains with width 128 (seeds 1.10077 1.09697
  1.10237 against the current 1.10831 1.10699 1.11031: paired gain 0.0075 0.0100 0.0079); the nonlinear term keeps the
  current network ahead. Seven pairs sit at wd 0.3 and get 0.1; the corner on nt7 sits at 3 and gets 10:
  `arch_extend.txt`, 8 pairs, 24 fits. The Julia soft-scope warnings in the log are harmless; `local` added
  (`arch_select.jl` md5 2a68417f).
- Extension submitted (Rik: "Yes, submit"): job 29730388, one task, 9 GPU + 15 CPU fits; its end runs `arch_select.jl
  choose` -> `arch_chosen.txt`. COMPLETED in 14:29, 150 of 150 fits. No extension beat the grid: wd 0.1
  never won, nor wd 10 for the corner, so every best wd is now inside the values tried.

## Result (2026-11-27, by the rule fixed before the search)

- **RMSE CNN mean model: `h5_k2_c16_d128` at wd 0.3** (width 128, 25 446 weights). Paired gain over the current network
  0.00754 0.01002 0.00794 per seed, mean 0.00850 > sd 0.00133: it passes. Validation RMSE 1.10004 against 1.10853
  (-0.8 %); 10-100 TU one-step rms over least squares 1.076 against 1.137 (not used to choose).
- **Nonlinear term (LinReg7): the current network `h5_k2_c16_d64` stays, at wd 0.3.** No architecture passes; kernel 3
  is next (0.86317 against 0.85682). So the check on LinReg1_nt is not needed, and the generators and the energy-score
  nonlinear terms keep the current network too.
- Consequences: the RMSE CNN changes, so its coupled rows follow (CNN mean model, + AR(2), + power-law scale †, n2;
  run list item 5); and App. B.4's "all networks share the CNN architecture" no longer holds (the
  RMSE CNN has dense width 128, every other network 64).
- Choice files and logs copied to the laptop:
  `output/TO_LSTM/step3/arch_search_snellius/` (`arch_chosen.txt`, `arch_extend.txt`, `select_{grid,choose}.log`).

## One architecture for all, and the generator (2026-11-27)

Rik: "I do want to keep 1 architecture for all networks. However, for the generator it might also be beneficial to make
the dense layers bigger. Can we also test the generator with this architecture and even with an extra dense layer",
then "yes, run it like that".
- Candidates against the current network (h 5, kernel 2, 16 channels): width 128; a third hidden dense layer (`_l3`,
  13 350 weights); both (41 958). Models: the RMSE CNN, the nonlinear term on LinReg7, and the generator G4_es_full
  (`gen`: LinReg7, own total noise A2c, energy score, M = 4; CPU only), each at wd {0.3, 1, 3} with the edge extension.
  New fits: gen at all four networks, rmse and nt7 at the two `_l3` ones (their others are in the grid).
- **Rule, fixed before the results** (`arch_select.jl common`): a candidate replaces the current network only if (1)
  its paired gain has mean > sd for at least one model, (2) no model is clearly worse (paired excess mean > sd), and
  (3) among those, it has the lowest mean over the models of its seed-mean score over the current one's. Width 128
  already fails (2) on the nonlinear term (excess 0.035 0.015 0.012, mean 0.021 > sd 0.012).
- Code (uncommitted): `RIKFLOW_CNN_NDENSE` (default 2, so every earlier fit is unchanged), saved as `ndense` and
  checked wherever a stored fit's architecture is compared; `cnn_closure_export.jl` refuses `ndense != 2` until a 3-layer
  network wins (then `RF.cnn_weights` and the spec need its layers). `cnn_mean_fit.jl` md5 6ec4320a,
  `cnn_closure_export.jl` 6f77bc60, `arch_select.jl` f347f792, `run_arch_search.sh` 92bcba18.
- Job: `STAGE=dense`, array 29733390, 4 tasks of one wave each (5 GPU + 14 CPU fits; 19 processes on 18 cores), -t 1:30
  (generator fits draw 4 samples per update, so they run 3-4x longer). Then `STAGE=dense_ext` from `arch_extend2.txt`;
  its last task runs `common` -> `arch_common.txt`.
- Array 29733390 COMPLETED (28, 22, 18, 12 min): all 72 fits done, none failed; generator fits 6-27 min (wd
  0.3 shortest). The choice step failed: a syntax error in `arch_select.jl` (`local gain = false, worse = false` is
  invalid; now `local gain, worse = false, false`, md5 9bb4caf6; every top-level expression of the file lowers in a
  local check). The fits stand; the choice reruns as `STAGE=dense --array=1` (its fits all skip): job 29736846,
  COMPLETED in 23 s. `select_grid2.log` (best wd of {0.3, 1, 3}; val = stage-1 validation score, seed mean):

  | network (h 5, kernel 2, 16 ch) | generator (energy score) | RMSE CNN | nonlinear term (CRPS) |
  |---|---|---|---|
  | current: 2 layers, width 64 | 0.3, 0.51002 | 0.3, 1.10853 | 0.3, 0.85682 |
  | 2 layers, width 128 | 1, 0.50666 | 0.3, 1.10004 | 0.3, 0.87752 |
  | 3 layers, width 64 (`_l3`) | 1, **0.49959** | 0.3, 1.10846 | 0.3, 0.85658 |
  | 3 layers, width 128 | 1, 0.50197 | 0.3, 1.10307 | 1, 0.87595 |

  (rmse and nt7 at the 2-layer networks from the grid.) The generator gains most from the third layer: 0.00593 0.01097
  0.01439 per seed over the current network (mean 0.0104, sd 0.0043; -2.0 %), while the RMSE CNN and the nonlinear term
  are unchanged by it (1.10846 against 1.10853; 0.85658 against 0.85682). Width 128 again hurts the nonlinear term. Four
  pairs sit at wd 0.3 and get 0.1 (`arch_extend2.txt`, 12 fits), the current generator among them, so the joint choice
  waits for `STAGE=dense_ext`: job 29737770 (Rik: "Yes, submit"; 3 GPU + 9 CPU fits, -t 1:00; the stale
  `select_common.log` of the failed run removed first). COMPLETED in 6 min: wd 0.1 wins nowhere, so every
  best wd is inside the values tried.

## The redo under the own target scale (2026-11-28; Rik: "no we either need to fully redo the search or skip it", then
## "redo the search with LinReg7 and LinReg1_nt")

The networks on a frozen model moved from the dQ target scaling to their frozen LinReg's own residual sd (card
stage1_retrain.md: under dQ the small scales counted ~10x less in the CRPS and ~100x in the energy score). The search
above chose the third layer on the generator's gain under dQ, so it is redone with the same design and rules in a separate
tree, `step3/arch_own`, for the networks on a frozen model on BOTH bases: the CRPS nonlinear term on LinReg7 (`nt7`) and
on LinReg1_nt (`nt1`), the generator on LinReg7 (`gen`, G4_es_full) and on LinReg1_nt (`gen1`, G3_full). The RMSE CNN has
no frozen model (target dQ, so `own` = dQ): its fits are linked from `step3/arch`, not refitted. Stages as before: grid
(nt7, nt1 at the 7 design-1 networks, wd {0.3, 1, 3}; 126 fits, 4 tasks), ext, choose (per model, reported); dense (gen,
gen1 at the four networks, nt7, nt1 at the two third-layer ones; 108 fits, 7 tasks), dense_ext, common (the joint rule over
rmse, nt7, nt1, gen, gen1). The grid and dense stages do not depend on each other and can run side by side; common waits
for both extensions. `run_arch_search.sh` (md5 a03753b6): `ARCH_TREE`, `TSCALE`, `GRID_MODELS`, `DENSE_GEN`, `DENSE_L3`,
`gen1`; `arch_select.jl` (9cca6406): `ARCH_TREE` and the model lists (`ARCH_GRID_MODELS`, `ARCH_GEN_MODELS`,
`ARCH_L3_MODELS`, `ARCH_COMMON_MODELS`); `arch_common.txt` now lists a wd per model in that order. Checked: bash -n; the
plans (grid 126 fits / 4 tasks, dense 108 / 7); the four selection modes on a synthetic five-model tree (a candidate out
when one model is clearly worse, the third layer qualifying on one model's gain).
Submitted 2026-11-28 (Rik: "Yes, submit both"): the six changed files copied to Snellius (`run_arch_search.sh` a03753b6,
`run_stage1.sh` 67553537, `arch_select.jl` 9cca6406, `stage1_select.jl` f4473f3c, `cnn_closure_export.jl` a8f46ab2,
`cnn_mean_fit.jl` 9556e8e1, a comment); `step3/arch_own` and `step3/stage1_own` linked to scratch; env `ARCH_TREE=arch_own
TSCALE=own GRID_MODELS="nt7 nt1" DENSE_GEN="gen gen1" DENSE_L3="nt7 nt1"` and the selection's `ARCH_*` lists; grid array
29780423 (4 tasks), dense array 29780424 (7 tasks), both `-t 1:00:00`; outputs `arch_own/{grid,dense}_<job>_<task>.out`.
- Both COMPLETED (2026-11-28; tasks 7-38 min), all 234 fits done, logs in `arch_own/logs` (333). **But the fits were
  written into `step3/arch`, not `arch_own`**: the script's fit call kept `RIKFLOW_CNN_OUT=step3/arch/$tag` hardcoded.
  So (a) the completion count looked in `arch_own`, found none, and no selection ran; (b) the redo's fits replaced
  the first search's (dq-scaled) fits at the same names: 81 nt7 (wd 0.3/1/3 at the 9 networks) and 36 gen (the 4
  dense networks). The first search's 15 edge-wd nt7 fits and 3 gen fits (wd 0.1) survive; its rmse fits, logs,
  selection logs and choice files are untouched. The redo's fits themselves are right: own scaling (only dq is
  announced in the log, and the redo's logs do not announce it), skip LinReg7 / LinReg1_nt as intended. The first
  stage-1 pass's links `step3/stage1/{nt7_crps,g4_full}` now point at own-scaled fits (that pass is superseded; its
  rescoring ran before the overwrite). Fix: `RIKFLOW_CNN_OUT=step3/$TREE/$tag` and `TREE` exported (script b9b8104b);
  the redo's fits to be moved into `arch_own` (same file system), then the selection rerun. Done (Rik: "Yes, fix and
  rerun"): the script copied (md5 checked); moved into `arch_own`: nt1 81, gen1 36, and the nt7 81 and gen 36 written
  on 2026-11-28 (`step3/arch` keeps its 15 nt7 and 3 gen first-search fits, none from the redo); selection jobs (all
  fits skip, the task runs the choice) grid 29782868, dense 29782869, one task each, `-t 0:30:00`, outputs
  `arch_own/sel{grid,dense}_<job>_1.out`.
- Both COMPLETED (under 1 min each). Validation loss, seed mean over 3 seeds, each network at its best wd of {0.3, 1, 3}
  (own-scaled units for nt7/nt1, so not comparable with the first search's dq numbers):
  - rmse: the first search's fits, so the same ranking as there.
  - nt7 (grid): kernel 3 1.866, current 1.887, then width 32 / width 128 / history 10 / history 15 1.97-2.00, the
    corner 2.065; (dense) 3 layers width 64 1.861, 3 layers width 128 1.945. The small networks win, several at the
    wd 0.3 edge.
  - nt1: flat, 3.90-3.93 at every network but history 15 (4.00); the spread between networks is within the seeds'
    (~0.03); best updates early (history 15: 700-1 100 updates). On LinReg1_nt the nonlinear term learns almost
    nothing, so the architecture hardly matters for it.
  - gen (G4_es_full, LinReg7): 3 layers width 64 0.984, 3 layers width 128 0.990, current 0.995, width 128 1.012;
    the seeds spread widely (3 layers width 64: 0.967-1.005).
  - gen1 (G3_full, LinReg1_nt): flat, 1.921-1.936, best updates 1 500-13 800: learns almost nothing, like nt1.
- Extensions: `arch_extend.txt` 8 pairs (the 4 rmse pairs exist from the first search, linked), so 12 new fits: nt7
  h5_k2_c16_d64, h5_k3_c16_d64 at wd 0.1, nt7 and nt1 h15_k3_c32_d128 at wd 10; `arch_extend2.txt` 4 pairs, 12 new
  fits: gen at h5_k2_c16_d64, h5_k2_c16_d128, h5_k2_c16_d64_l3 and nt7 at h5_k2_c16_d64_l3, all at wd 0.1. The joint
  choice (`common`, run by the last dense_ext task) reads nt7 at the current network, so it needs the grid's
  extension done first. Selection logs on the laptop: `output/TO_LSTM/step3/arch_own_snellius/`.
- Submitted (Rik: "Yes, submit both"), same env: ext 29783827 (1 task; its last step runs `choose`), dense_ext
  29783828 (1 task, `--dependency=afterok:29783827`; its last step runs `common`), both `-t 1:00:00`; outputs
  `arch_own/{ext,dense_ext}_<job>_1.out`.
- Both COMPLETED (13 and 7 min). No extension moved a best wd (every network keeps its best of {0.3, 1, 3}).
  Per-model choices (reported): rmse width 128 (as the first search), nt7 the current network (kernel 3 has the lower
  mean, 1.866 against 1.887, but does not pass), nt1 the corner h15_k3_c32_d128 at wd 3 (gain 0.023, sd 0.011; nt1
  learns almost nothing, the spread is 0.6 %).
- **Joint choice (the rule fixed before the results): `h5_k2_c16_d64_l3` again**, wd rmse 0.3, nt7 0.3, nt1 1, gen 0.3,
  gen1 1 (`arch_common.txt`). 3 layers width 64: nt7 GAIN +0.026 (sd 0.019), rmse, nt1, gen (+0.011, sd 0.022) and gen1
  within the seeds; mean relative score 0.9935: qualifies. Width 128: nt7 (−0.085) and gen (−0.016) clearly worse, out.
  3 layers width 128: nt7 clearly worse (−0.058), out. Against the first search the choice is the same, but its reason
  moves: there the generator gained 2.0 % (significant), here the nonlinear term on LinReg7 gains 1.4 % and the
  generator's 1.1 % is within its seeds. So `run_stage1.sh`'s ARCH (`h5_k2_c16_d64_l3`) stands.
- Reuse for stage 1's second pass: the search's recipes at the chosen network equal stage 1's under own scaling
  (`nt1` = `nt1_crps`, `nt7` = `nt7_crps`, `gen` = `g4_full`, `gen1` = `g3_full`: the same env, MAXUPD 200 000 and CPU in
  both, as in the first pass's reuse of `nt7_crps` and `g4_full`), at wd {0.3, 1, 3} x seeds 1-3, plus the
  edge extension wd 0.1 for nt7 and gen.

## Result: one architecture for all (2026-11-27, by the joint rule fixed before the results)

**`h5_k2_c16_d64_l3`: h 5, kernel 2, 16 channels, three hidden dense layers of width 64 (13 350 weights; the
generator 13 734).** Weight decay: RMSE CNN 0.3, nonlinear term 0.3, generator 1 (`arch_common.txt`).

| candidate | RMSE CNN gain per seed (mean, sd) | nonlinear term | generator | mean relative score | verdict |
|---|---|---|---|---|---|
| width 128 | +0.0085 (0.0013) GAIN | −0.0207 (0.0126) WORSE | +0.0034 (0.0052) | 1.0033 | out |
| **3 layers, width 64** | +0.0001 (0.0018) | +0.0002 (0.0050) | **+0.0104 (0.0043) GAIN** | **0.9931** | **qualifies** |
| 3 layers, width 128 | +0.0055 (0.0007) GAIN | −0.0191 (0.0038) WORSE | +0.0081 (0.0022) GAIN | 1.0005 | out |

The third layer helps the generator (energy score −2.0 %) and is neutral for the RMSE CNN and the nonlinear term
(within the seeds' spread); width 128 helps the RMSE CNN but costs the nonlinear term 2.4 %.
- The LinReg1_nt check (`STAGE=check`, due because the choice is not the current network) is skipped (Rik,
  2026-11-27: "no, skip the the LinReg1_nt check"): the networks on LinReg1_nt take the third layer untested there.
- Consequences: (1) every network gets the third layer, the RMSE CNN included, for which it is neutral offline, so its
  coupled rows still follow; (2) the export needs three hidden layers (`RF.cnn_weights`, the
  closure spec's `n_layers`, the generator's path; the deployed `dense_hidden` already loops over layers), then a
  translation check; (3) App. B.4 and Fig. `fig:cnn-architecture` describe two dense layers.
- Export for three hidden layers (Rik: "Yes, add it"; uncommitted): `src/ts_lstm.jl` `cnn_weights` reads
  `spec.n_layers` hidden layers (`layer_2` ... `layer_<L + 1>`, output `layer_<L + 2>`; for L = 2 the same arrays as
  before), `LSTMSpec` allows `n_layers >= 2` for `arch = :cnn`; `cnn_closure_export.jl` passes the fit's `ndense` as
  `n_layers` (the guard removed). New test V104 (`test/test_cnn_closure.jl`): a 3-layer CNN's `cnn_window!` is the
  layer-by-layer forward pass (rtol 1e-12), and a 2-layer spec refuses a 3-layer net. Local run of every CNN test item
  (`test_cnn_*`): 282 of 282 pass. Snellius smoke `batch_scripts/run_arch_l3_smoke.sh` (rmse, nt7, nt1, gen at the
  chosen network: fit, export, translation check): job 29740435 (Rik: "Yes, run it"; Snellius copies `ts_lstm.jl`
  dc20a77a over the committed d6c2c604, `cnn_closure_export.jl` 17b905de, the job 649ea6d9). COMPLETED in 3:44;
  all four fit, export and pass the translation check, max |deployed − Lux| / target sd: rmse 4.8e-05
  (Float32), nt7 5.4e-07, nt1 1.4e-07 (Float64, with the skip), the generator 3.0e-07 (its own deviates). **The
  three-layer network deploys on every path.** Closures `step3/closures/arch_smoke_l3_*` (Snellius home).
- Logs on the laptop:
  `output/TO_LSTM/step3/arch_search_snellius/` (`arch_common.txt`, `arch_extend2.txt`, `select_{grid2,common}.log`).
