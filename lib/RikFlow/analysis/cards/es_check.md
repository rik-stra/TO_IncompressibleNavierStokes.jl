# Card: the energy-score check (run list item 2c), and the generator without its noise branch (item 7), opened 2026-11-25

Rik, 2026-11-24: "before we apply this I want to check that the energy score actually is a worthy replacement of the
likelihood and CRPS". 2026-11-25: "Yes, start 2c" (run first, on the current architecture, before the architecture
search). Paper side: `paper_tighten/claim_maps/runs_to_complete_2026-11-20.md` items 2a-2c, 6, 7 and
`results_and_runs_2026-11-25.md`. Offline only, desktop CPU; no paper text depends on it yet.

🔒 **Once any grid number exists, nothing above "Post hoc" changes.**

- [x] Rik set the grid (2026-11-25): **"One model, full grid"**: LinReg1_nt only (the regularized baseline's nonlinear
  term gets the chosen loss in run 1), losses crps, nll, es, es_diag × weight decay {0.1, 0.3, 1, 3, 10} × seeds 1-3, every
  fit refitted: 60 stage-1 fits and 60 refits.
- [x] Item 7 deferred by Rik (2026-11-25): "For the run without L, we can only do this after / during the architecture
  search".

## Question

Trained on the fair energy score, is the nonlinear term as good as when trained on the CRPS or the likelihood, by every
score? If so, the two-loss rule (RMSE for a network that learns only the mean, energy score for one that also learns
noise; 2a) can be adopted at no cost.

## Design (decided 2026-11-25 unless marked "proposed")

- **Model.** The nonlinear term: a frozen linear model + the step-3 CNN (current architecture) + a Gaussian noise head,
  trained with its own noise in the history (head mode: the noise drawn from the current head, a stop-gradient, fresh
  draws every update; validation on one fixed path of draws, Rik 2026-11-25 "Drop it, keep one path").
- **Frozen model.** LinReg1_nt only (as k1; Rik, "One model, full grid"; its residual is the most correlated within
  the bands, so the losses differ most there).
- **Four losses, everything else equal.**
  - (a) `crps`: the closed-form Gaussian CRPS summed over the QoIs, one learned scale per QoI (k1's recipe).
  - (b) `nll`: the Gaussian likelihood with a learned full Σ.
  - (c) `es` (new): the fair energy score of 4 draws per row of mean + L ε, L lower triangular and fully learned; the
    validation loss on 16 fixed draws per row.
  - (d) `es_diag` (new): as (c) with L diagonal, one scale per QoI. (c) against (d) separates the loss from the noise
    model: (a) and (d) have the same noise model, (b) and (c) the same full one.
- **Held-out stage 1** (issue V; Rik 2026-11-20 "retrain them correctly"): stage 1 (weight decay, early stop) uses the
  frozen model's recipe refitted on 1-8.2 TU (`TO_LRS/<skip>_s1`, `tools/skip_heldout.jl`), as the generators do; its
  target, its response to the history noise and the head's start are that refit's. The refit on 1-10 TU is unchanged.
- **Target scaling** (Rik 2026-11-25, "use the dQ scaling"; item 6): the residual target divided by sd(dQ_i) on 1-10
  TU, not by its own sd.
- **Grid.** Weight decay {0.1, 0.3, 1, 3, 10}, seeds 1-3, lr 1e-3, cap 200 000 updates, refit on 1-10 TU. Weight decay
  chosen per (frozen model, loss) by the seed-mean validation loss of its own objective; a pick at the grid's edge is
  flagged. 60 fits, each with its refit (`batch_scripts` equivalent: one process per fit, 16 at a time, CPU).
- **Scores** (the tool's `ESCORE` mode), the refitted networks at the chosen weight decay, 10-100 TU, in the shared
  dQ-scaled target: per QoI and summed the RMSE of the mean, the CRPS (closed form) and the marginal NLL; the full NLL;
  the fair energy score and the variogram score (p = 0.5) from 64 draws, the same draws for every model. Each model with
  the Gaussian it deploys (diagonal for crps / es_diag, the full Σ for nll, L L' for es). Twice: on the recorded history,
  and with ONE common noise path in the history for every model (the crps model's deployed Σ at seed 1, at its chosen
  weight decay; own-noise scores reward a smaller noise, gotcha #85). Also each model's deployed sd per QoI and its correlations against the residual's.
- **Pass rule (proposed; Rik decides).** The switch costs nothing if, on the frozen model, the es network's seed-mean
  CRPS lies within the crps network's seed range or below it, and its seed-mean NLL within the nll network's seed range
  or below it. The energy and variogram scores are reported beside them.

## Item 7: the generator without its noise branch (designed; DEFERRED to the architecture search)

Rik 2026-11-25: "please try to train a generator without the Lz noise branch (we need this to defend that we use that
branch)", then "For the run without L, we can only do this after / during the architecture search": without L the
network carries all the noise, so each arm is judged at its own best architecture. Built and tested here; not run.

- Paired arms on the same seeds and build: with L (the paper's design: L at the frozen model's Cholesky factor, the
  output layer at zero) and without (`RIKFLOW_CNN_GEN_NOL = 1`: L = 0, never trained; Glorot output weights,
  `GEN_OUTINIT = random`, since a zero output gives every draw the same sample and no gradient).
- Configurations G1 (LinReg1, recorded history) and G4 (LinReg7, own noise A2c), both with the held-out stage 1, the dQ
  scaling, the fair energy score with M = 4.
- Scores (the tool's `GEN_EVAL` mode), 10-100 TU, paired by seed: the fair energy and variogram scores (64 common
  draws), the fair CRPS per QoI, the RMSE of the sample mean, the spread over the error per QoI, the samples'
  correlation against the residual's; and whether the no-L fits train (best update, validation score against start).

## What is new in the code (uncommitted)

- `exp_square_HIT/tools/step3_data.jl`: `RIKFLOW_MLP_TARGET_SCALE = own` (default) `| dq`.
- `exp_square_HIT/tools/cnn_mean_fit.jl`:
  - `RIKFLOW_CNN_LOSS = es | es_diag` (head `(; L)`, `ES_M` = 4, `ES_MVAL` = 16; the draws from their own stream, so the
    other losses' streams are untouched), with the head mode's noise, the refit and `S_deploy` working for them.
  - `RIKFLOW_CNN_STAGE1 = skip` (default) `| heldout_skip` for the head path. The refitted skip's construction
    (`s1_linreg_pred`, `SKIP_S1`) moved out of the generator block unchanged and is shared with the generator.
  - `RIKFLOW_CNN_GEN_NOL = 1` (item 7) with a guarded energy distance in that mode only, and a stop on a non-finite
    validation loss.
  - Scoring modes `RIKFLOW_CNN_ESCORE` (2c) and `RIKFLOW_CNN_GEN_EVAL` (item 7).
- Checks (V105, at run time): the energy-score loss equals the fair energy score by hand on the same draws; the draws'
  layout; a diagonal L scores the same under the full and the diagonal mask; the held-out stage-1 target equals the
  refitted skip's residual rebuilt from the record. Regression: with every new option at its default, the new tool
  reproduces the HEAD tool bit for bit in the same build (k1's CRPS recipe, its likelihood variant, and s5r's generator
  recipe: stage-1 parameters and validation curve, the refit, `pred.jld2`).

## Run record

- 2026-11-25, desktop, a build copy of the laptop's uncommitted code (HEAD `cad90949` + the changes above), the shared
  output tree linked. Regression (V105): PASS, bit for bit (k1's CRPS recipe, its likelihood variant, s5r's generator).
  Smoke, 300 updates each: all four losses on LinReg1_nt and LinReg7, the four generator arms (G1 / G4 with and without
  L): every run clean; the energy-score heads end self-consistent (residual under their noise / head sd 1.0-1.2); the
  no-L generators train (G1: validation energy score 0.855 → 0.389 in 300 updates, against 0.382 → 0.381 with L). The
  `ESCORE` mode was checked on the smoke fits.
- Timing (k1's recipe on the desktop, earlier fits `skipnthwl_k0_l0_*`): 8-10 ms per update, stage 1 stops at the floor
  after 16-23k updates (best at 8.5-15k), the refit about 1 min.
- Grid launched 2026-11-25 17:25, 16 fits at a time, one driver for the whole pipeline: the 60 fits with their refits,
  then the weight-decay choice (`select_wd.jl`), then `ESCORE` (64 common draws), then the table
  (`summarize_escore.jl`); the driver scripts and every log sit in the build copy (`logs/pipeline.log`,
  `logs/grid/`, `logs/select_wd.log`, `logs/escore.log`, `logs/summary.log`), the fits under
  `TO_LSTM/step3/es_check/`.

- 2026-11-26, **the same grid on the recorded history** (Rik: "please redo this without noise on the history, start
  from the noise-trained linear model"): `INNOISE = none`, everything else as above; the head still starts at
  LinReg1_nt's Σ (`HEAD = inj` now allowed without input noise: `head_start_sigma`, the same start as the noisy grid,
  so the history noise is the only difference), and a head trained on the recorded history writes its refitted Σ as
  `S_deploy` so that `ESCORE` scores it. Scored on the recorded history and under the noisy grid's common path
  (`step3/es_check/LinReg1_nt_crps_wd1_s1`), so both grids share the noise. Smoke (es, crps; 300 updates + `ESCORE`)
  clean. Launched 10:35 (`pipeline_clean.sh`, logs under `logs_clean/`, fits under `TO_LSTM/step3/es_check_clean/`).

## Post hoc

**Noisy-history grid (2026-11-25, `logs/summary.log`).** Chosen wd: crps 1, nll 3, es 10 (grid edge, a tie with 3:
0.49794 vs 0.49798, the network barely moves), es_diag 1. 10-100 TU, recorded history, seed mean (lower better):

| loss (noise model) | RMSE | CRPS | NLL | ES | VS |
|---|---|---|---|---|---|
| crps (diag) | 1.404 | 0.784 | −2.27 | 0.483 | 0.769 |
| es_diag (diag) | 1.404 | 0.785 | −2.21 | 0.481 | 0.766 |
| nll (full Σ) | 1.426 | 0.799 | −4.62 | 0.478 | 0.726 |
| es (full L) | 1.426 | 0.797 | −4.34 | 0.478 | 0.721 |

- The proposed pass rule fails as written (es against crps and nll: above both ranges), but it compares across noise
  models. Like for like the energy score matches: es_diag ≈ crps on all five scores; es ≈ nll on RMSE, CRPS, ES and VS,
  worse only on the NLL itself.
- The noise model decides: the full heads capture the Z/E correlation (VS −6 %, NLL) but their networks barely learn
  the mean (best updates 0-3 000; RMSE +1.6 %); the diagonal heads learn it (best 2 000-28 000). Hypothesis: the full
  heads' own-noise histories are strongly correlated, the diagonal ones are not; the recorded-history grid tests it.
- Under the common noise path (crps's diagonal Σ, unfavourable to the full heads): diag 3-5 % better on RMSE, CRPS, ES;
  es's NLL unstable (seeds 0.4-3.8), a nearly singular L along the Z−E differences.

**Recorded-history grid (2026-11-26, `logs_clean/summary.log`; pipeline done 10:52).** Chosen wd: crps 1, nll 0.3, es 1,
es_diag 1, none at the edge; every loss learns (best updates crps 16-45k, nll 10-13k, es 2-8k, es_diag 2-10k).
10-100 TU, seed mean:

| loss | recorded history: RMSE | CRPS | NLL | ES | VS | common noise: RMSE | CRPS | ES |
|---|---|---|---|---|---|---|---|---|
| crps | 1.218 | 0.676 | −3.72 | 0.436 | 0.662 | 2.63 | 1.70 | 0.878 |
| nll | **1.202** | **0.666** | **−6.90** | **0.423** | **0.630** | 2.83 | 1.86 | 0.963 |
| es | 1.251 | 0.695 | −5.44 | 0.433 | 0.653 | 2.03 | 1.23 | 0.691 |
| es_diag | 1.259 | 0.702 | −3.22 | 0.444 | 0.684 | **1.95** | **1.17** | **0.670** |

- Without history noise the likelihood wins every score; the energy-score networks learn the least mean (RMSE +3-5 %
  against nll, CRPS +4-5 %) and stop earliest. The full likelihood head now learns the mean (it did not with its
  correlated own noise), which supports the noisy grid's hypothesis for nll.
- Trained on the recorded history, every network breaks under history noise (RMSE 1.95-2.83 against 1.59-1.67 for the
  noise-trained ones; NLL 7-233): the response to own draws returns (C5). The energy-score networks break least, having
  moved least from the noise-trained frozen model.
- Possible cause of the energy score's weaker mean: its gradient is a 4-draw estimate, the CRPS and NLL ones exact, so
  it learns the mean more slowly and stops earlier. Tested below.

**Draw-count test (Rik, 2026-11-26: "yes, test more draws").** On the recorded history, where the gap is (with history
noise each energy-score loss matched its like-for-like loss, so there is no gap to explain). es and es_diag at wd 1,
retrained with `RIKFLOW_CNN_ES_M` = 16 and 64 training draws per row (validation keeps its 16 fixed draws), 3 seeds;
otherwise as the recorded-history grid. Scored in one call with the grid's four choices, clean and under the common
path. Reading: if 16 or 64 draws close the RMSE gap to crps (es_diag) and nll (es) and move the best update later, the
draw noise caused it; if not, the score itself weighs the mean weakly (one norm over the six QoIs, so a QoI whose
error is small against the whole vector gets a small gradient). Desktop: `pipeline_draws.sh`, `summarize_draws.jl`,
`logs_draws/`; fits under `TO_LSTM/step3/es_check_clean_draws/`. Cost: 8-13 min per fit at 16 draws (1.5 at 4).
The 64-draw fits were stopped at 53 min without output (Rik: "this is way to expensive"; the pairwise term makes the
cost grow about as M², an estimated 2-3 h per fit), so the test compares 4 and 16 draws only.

Result, recorded history (`logs_draws_pipeline.log`, done 13:03; 10-100 TU, seed mean [min, max], 64 common draws):

| closure | RMSE | CRPS | NLL | ES | VS | best updates |
|---|---|---|---|---|---|---|
| crps wd 1 | 1.218 | 0.676 | −3.72 | 0.436 | 0.662 | 19 200 / 16 000 / 44 700 |
| nll wd 0.3 | **1.202** | **0.666** | **−6.90** | **0.423** | **0.630** | 10 400 / 13 200 / 9 700 |
| es, 4 draws | 1.250 [1.242, 1.256] | 0.695 | −5.44 | 0.433 | 0.653 | 3 000 / 1 800 / 8 000 |
| es, 16 draws | 1.252 [1.245, 1.256] | 0.696 | −5.09 | 0.434 | 0.652 | 3 200 / 1 700 / 7 000 |
| es_diag, 4 draws | 1.259 [1.257, 1.261] | 0.702 | −3.22 | 0.444 | 0.684 | 3 000 / 2 300 / 9 500 |
| es_diag, 16 draws | 1.263 [1.257, 1.268] | 0.704 | −3.13 | 0.444 | 0.686 | 5 900 / 700 / 1 500 |

- Four times the draws changes nothing beyond the seed spread: same scores, same early stop. The draw noise in the
  gradient does not cause the energy score's weaker mean; the score itself weighs the mean weakly.
- Under the common noise path the 16-draw fits also match the 4-draw ones (es RMSE 2.07 vs 2.03, es_diag 1.93 vs 1.95).

Result, noisy history (`logs_draws_noisy/summary.log`, done about 13:25; same layout):

| closure | RMSE | CRPS | NLL | ES | VS | best updates |
|---|---|---|---|---|---|---|
| crps wd 1 | 1.404 | 0.784 | −2.27 | 0.483 | 0.769 | 28 400 / 18 200 / 17 700 |
| nll wd 3 | 1.426 | 0.799 | **−4.62** | 0.478 | 0.726 | 2 900 / 3 000 / 1 300 |
| es wd 10, 4 draws | 1.425 | 0.797 | −4.34 | 0.478 | 0.721 | 2 100 / 10 000 / 2 900 |
| es wd 10, 16 draws | 1.425 | 0.797 | −0.18 [−1.76, 2.77] | 0.478 | **0.718** | 300 / 5 100 / 4 800 |
| es_diag wd 1, 4 draws | 1.404 [1.393, 1.411] | 0.785 | −2.21 | 0.481 | 0.766 | 5 400 / 2 200 / 19 300 |
| es_diag wd 1, 16 draws | **1.400** [1.397, 1.402] | **0.782** | −2.26 | 0.480 | 0.762 | 5 500 / 17 400 / 13 700 |

- Again no change in the mean: RMSE, CRPS and ES equal within the seed spread; es_diag's seeds only tighten.
- The full head's NLL gets worse with more draws (−0.18 against −4.34; under the common noise 25.7 against 2.1), its VS
  slightly better: a sharper estimate of the Z/E correlation pushes L nearer singular along the Z−E differences (the
  instability noted for the 4-draw grid), which the NLL punishes and the energy and variogram scores barely see.
- Cost on the noisy history: 13-30 min per fit at 16 draws (1.3-3.7 at 4).
- Conclusion for 2a: more draws are not worth their cost. The energy score's weaker mean on the recorded history is
  the score's own, so it cannot be bought back with draws.

**RMSE rows (Rik, 2026-11-26: "also add the rmse loss trained ones").** LOSS = rmse on LinReg1_nt, the same grid (wd
0.1-10 x seeds 1-3, held-out stage 1, dQ scaling, refit) on both histories; wd by the same rule. A mean-only network
has no head, so: on the recorded history (INNOISE = none) it deploys the MVG of its refitted network's residual on
1-10 TU; on the noisy history it cannot follow its own head, so INNOISE = fixed at LinReg1_nt's own Σ (the head-mode
runs' start; stage 1 at the held-out refit's Σ), one pass without the outer loop, deploying the residual under that
noise. Code (`cnn_mean_fit.jl`, uncommitted): STAGE1 = heldout_skip now also takes INNOISE = fixed at
INNOISE_SIGMA = lrs:<SKIP> (`HELDOUT_FIXED`, `refit_inj_sigma`: stage 1 injects the held-out refit's Σ, the refit
the skip's); a clean mse/rmse run writes S_deploy; ESCORE takes mse/rmse runs with S_deploy. Scored in one call per
history with that grid's four choices. Desktop: `pipeline_rmse.sh` (SMOKE=1 for a short check), `select_wd_rmse.jl`
-> `chosen_rmse.txt`, `summarize_rmse.jl`, `logs_rmse/`; scores `es_check_clean/escore_rmse.jld2`,
`es_check/escore_rmse.jld2`.

**Own-noise scores (Rik, 2026-11-26: "add the scores on their own noise on history to the table, this is what they
will see online").** ESCORE now scores a third time, with each closure's own deployed Σ in the history (from the common
path's standard normals, so the common run's seed 1 scores identically: checked, crps seed 1 own = common to the last
digit). The full table, five losses x two training histories x three scorings, in one ESCORE call per history:
`score_all.sh`, `summarize_all.jl`, `logs_all/`; scores `es_check/escore_all.jld2`, `es_check_clean/escore_all.jld2`.
The table prints each closure's own noise size (deployed sd summed) beside the own-noise scores.

RMSE weight decay (`logs_rmse/select_wd.log`): recorded history wd 1 (best updates 11 700-33 000), noisy history wd 3,
neither at the edge. On the noisy history the RMSE network hardly trains at any wd (best updates 0-1 400), as es and
nll (0-3 000): all three see correlated history noise (LinReg1_nt's full Σ, or their own full head).

Result (`logs_all/summary.log`, done 14:06; 10-100 TU, seed means, 64 common draws; own sd = deployed sd summed):

| training | scored | loss (wd) | RMSE | CRPS | NLL | ES | VS | own sd |
|---|---|---|---|---|---|---|---|---|
| noise | recorded | crps (1) | **1.404** | **0.784** | −2.27 | 0.483 | 0.769 | 1.484 |
| | | es_diag (1) | **1.404** | 0.785 | −2.21 | 0.481 | 0.766 | 1.446 |
| | | es (10) | 1.425 | 0.797 | −4.34 | **0.478** | **0.721** | 1.540 |
| | | nll (3) | 1.426 | 0.799 | **−4.62** | **0.478** | 0.726 | 1.571 |
| | | rmse (3) | 1.428 | 0.800 | **−4.62** | 0.479 | 0.727 | 1.568 |
| noise | common | crps (1) | **1.592** | **0.890** | **−1.44** | **0.535** | 0.821 | |
| | | es_diag (1) | 1.596 | 0.894 | −1.34 | 0.536 | 0.825 | |
| | | es (10) | 1.666 | 0.934 | 2.07 | 0.553 | 0.823 | |
| | | nll (3) | 1.666 | 0.933 | 0.04 | 0.553 | **0.820** | |
| | | rmse (3) | 1.668 | 0.934 | 0.01 | 0.553 | 0.821 | |
| noise | own | crps (1) | 1.592 | **0.890** | −1.44 | 0.535 | 0.820 | |
| | | es_diag (1) | **1.591** | 0.891 | −1.35 | **0.533** | 0.821 | |
| | | es (10) | 1.628 | 0.910 | −3.36 | 0.534 | **0.784** | |
| | | nll (3) | 1.638 | 0.916 | **−3.66** | 0.537 | 0.787 | |
| | | rmse (3) | 1.640 | 0.917 | **−3.66** | 0.538 | 0.788 | |
| clean | recorded | crps (1) | 1.218 | 0.676 | −3.72 | 0.436 | 0.662 | 1.089 |
| | | es_diag (1) | 1.259 | 0.702 | −3.22 | 0.444 | 0.684 | 1.078 |
| | | es (1) | 1.250 | 0.695 | −5.44 | 0.433 | 0.653 | 1.133 |
| | | nll (0.3) | **1.202** | **0.666** | **−6.90** | **0.423** | **0.630** | 1.139 |
| | | rmse (1) | 1.220 | 0.677 | −6.14 | 0.428 | 0.638 | 1.142 |
| clean | common | crps (1) | 2.625 | 1.705 | 56.2 | 0.878 | 1.670 | |
| | | es_diag (1) | **1.947** | **1.175** | **7.38** | **0.669** | **0.985** | |
| | | es (1) | 2.026 | 1.233 | 17.5 | 0.691 | 1.045 | |
| | | nll (0.3) | 2.831 | 1.859 | 233.4 | 0.963 | 1.995 | |
| | | rmse (1) | 2.587 | 1.666 | 61.7 | 0.864 | 1.646 | |
| clean | own | crps (1) | 1.776 | 1.060 | 7.56 | 0.602 | 0.960 | |
| | | es_diag (1) | 1.617 | 0.938 | 0.51 | 0.567 | 0.822 | |
| | | es (1) | **1.616** | **0.935** | **−2.15** | 0.553 | **0.801** | |
| | | nll (0.3) | **1.616** | 0.938 | 0.49 | **0.549** | 0.828 | |
| | | rmse (1) | 1.651 | 0.961 | −1.07 | 0.560 | 0.837 | |

- Under their own noise the noise-trained closures split by the noise they carry: the diagonal ones (crps, es_diag)
  have the best mean (1.59), the correlated ones (es, nll, rmse) the best dependence (NLL −3.4 to −3.7, VS 0.78-0.79)
  at a 2-3 % worse mean. es is the best of the correlated three on RMSE, CRPS, ES and VS.
- The noise-trained rmse and nll closures score alike everywhere: neither network moved far from the frozen model.
- Clean-trained closures under their own noise come close to the noise-trained ones (es, nll 1.616 against 1.59),
  except crps (1.78). Their own noise is 25-30 % smaller (own sd 1.08-1.14 against 1.45-1.57), which flatters them
  here (#85); the common-noise rows show their response to a noise of the noise-trained size.

**Full heads on diagonal history noise (Rik, 2026-11-26: "There is one more option training a full head on diagonal
history noise").** The grid so far couples the head to the history noise (full head = correlated noise), so it cannot
tell whether the correlated noise or the full head costs the mean. es and nll in head mode with `RIKFLOW_CNN_INNOISE_DIAG
= 1`: the history carries only the head's sds (independent per QoI), the head keeps and deploys its full Σ. Same grid
(wd 0.1-10 x seeds 1-3), wd by the same rule, scored in one call with the noisy grid's five choices. Its "own" column
is the full deployed Σ, so it differs from the noise these closures trained with. Code (`cnn_mean_fit.jl`): `INN_DIAG`,
`diag_factor`, `inj_factor`; pred.jld2 and fits.jld2 record `innoise_diag`; `Sigma_inj` holds the diagonal noise.
Desktop: `pipeline_diagnoise.sh` (SMOKE=1), `select_wd_diag.jl` -> `chosen_diag.txt`, `summarize_diag.jl`,
`logs_diag/`; fits and `escore_all.jld2` under `TO_LSTM/step3/es_check_diagnoise/`.

Chosen wd 1 for both (interior). Best updates: es 2 200-10 200 (correlated noise: 2 100-10 000), nll 14 100-15 600
(correlated: 1 300-3 000). Result (`logs_diag/summary.log`, done 15:03; noise-trained, 10-100 TU, seed means; "dn" =
full head on diagonal history noise):

| scored | loss (wd) | RMSE | CRPS | NLL | ES | VS | own sd |
|---|---|---|---|---|---|---|---|
| recorded | crps (1) | **1.404** | **0.784** | −2.27 | 0.483 | 0.769 | 1.484 |
| | es (10) | 1.425 | 0.797 | −4.34 | 0.478 | **0.721** | 1.540 |
| | nll (3) | 1.426 | 0.799 | **−4.62** | 0.478 | 0.726 | 1.571 |
| | es dn (1) | 1.405 | 0.785 | 4.38 [−3.75, 20.6] | **0.476** | 0.723 | 1.491 |
| | nll dn (1) | 1.445 | 0.808 | −3.59 | 0.488 | 0.731 | 1.546 |
| common | crps (1) | **1.592** | **0.890** | −1.44 | 0.535 | 0.821 | |
| | es (10) | 1.666 | 0.934 | 2.07 | 0.553 | 0.823 | |
| | nll (3) | 1.666 | 0.933 | 0.04 | 0.553 | 0.820 | |
| | es dn (1) | 1.594 | 0.891 | 8.21 [−2.71, 29.9] | **0.529** | **0.803** | |
| | nll dn (1) | 1.605 | 0.896 | **−2.79** | 0.533 | **0.803** | |
| own | crps (1) | **1.592** | **0.890** | −1.44 | 0.535 | 0.820 | |
| | es (10) | 1.628 | 0.910 | −3.36 | **0.534** | **0.784** | |
| | nll (3) | 1.638 | 0.916 | **−3.66** | 0.537 | 0.787 | |
| | es dn (1) | 1.637 | 0.917 | 5.60 [−2.93, 22.6] | 0.541 | 0.789 | |
| | nll dn (1) | 1.652 | 0.924 | −2.86 | 0.543 | 0.794 | |

(es_diag and rmse as in the table above.)

- Trained on diagonal history noise, the full es head learns the mean as well as crps (1.405 recorded, 1.594 common)
  and keeps its correlation (VS 0.723 recorded; 0.803 common, the best of all closures there). So the correlated
  history noise, not the full head, cost es its mean. nll does not gain: its mean gets worse (1.445).
- Under its own full noise (what it draws online) es dn falls back to 1.637, the correlated-trained es's level (1.628).
  With nearly the same sds as crps (own sd 1.49 against 1.48), correlated noise in the history costs the mean about 3 %
  whatever the training: the cost sits in the noise itself, so it is paid online by any closure that draws correlated.
- es dn's NLL is unstable (one seed 20.6): its L is nearly singular along the Z−E differences, as es's but worse.

**Does refitting the learned head matter? (Rik, 2026-11-26: "before settling on the training strategy we need to
consider the question of refitting the learned mvg heads of the energy score trained models. One easy first question
does refitting even matter?")** The refit: the refitted network's residual on 1-10 TU under the head's own history
noise (`S_noisy`, 4 draws, stored by every head-mode run). First the Σ themselves (`compare_sigma.jl`): refit sd /
learned sd per QoI, and the within-band Z/E correlation [0,6] [7,15] [16,32], learned -> refit:

| closure | refit sd / learned sd | Z/E corr learned | Z/E corr refit | max corr diff |
|---|---|---|---|---|
| crps (diagonal) | 1.01-1.06 | 0 | 0.73 0.48 0.87 | 0.87 |
| es_diag (diagonal) | 0.96-1.23 | 0 | 0.74 0.48 0.87 | 0.86-0.87 |
| nll (full) | 0.99-1.01 | 0.88 0.75 0.91 | 0.88 0.75 0.91 | 0.01-0.02 |
| es (full) | 0.93-1.07 | 0.86-0.93, 0.75-0.81, 0.81-0.96 | 0.87-0.89, 0.76-0.79, 0.90-0.92 | 0.08-0.09 |
| nll dn (full, diag noise) | 0.99-1.01 | 0.74 0.48-0.51 0.88-0.89 | 0.73-0.74 0.49-0.52 0.89 | 0.01 |
| es dn (full, diag noise) | 0.99-1.22 | 0.71-0.74, 0.41-0.51, 0.80-0.99 | 0.73, 0.48-0.49, 0.86-0.87 | 0.07-0.13 |

- The likelihood head already is the residual's covariance (its maximum-likelihood estimate): refitting changes nothing.
- The energy-score heads learn the sds to within about 7 % (es_diag, es dn up to 23 %) and the correlation loosely and
  seed by seed (band [16,32]: 0.81-0.96 for es, 0.80-0.99 for es dn); the refit pulls every seed to the same value.
  es dn seed 3's learned 0.99 is the nearly singular L behind its unstable NLL.
- The residual's correlation depends on the history noise: 0.88/0.75/0.91 under correlated noise, 0.73/0.48/0.87 under
  diagonal noise.

Then the scores with the refitted Σ (`ESCORE_SIGMA = refit_corr`: the head's sds, the refit's correlation; `refit`: the
refit whole; own noise drawn from the same Σ): `score_refit.sh`, `summarize_refit.jl`, `logs_refit/`; scores
`es_check_diagnoise/escore_refit_corr.jld2`, `escore_refit.jld2`. Done 15:21; seed means, 10-100 TU:

| closure | Σ | recorded: RMSE | NLL | VS | common: RMSE | NLL | VS | own: RMSE | CRPS | NLL | ES | VS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| crps | head | 1.404 | −2.27 | 0.769 | 1.592 | −1.44 | 0.821 | **1.592** | **0.890** | −1.44 | 0.535 | 0.820 |
| | sds + refit corr | 1.404 | −3.78 | 0.720 | 1.592 | −2.79 | 0.802 | 1.641 | 0.919 | −2.95 | 0.542 | 0.787 |
| | refit | 1.404 | −3.76 | 0.724 | 1.592 | −2.81 | 0.801 | 1.649 | 0.923 | −2.93 | 0.543 | 0.790 |
| es_diag | head | 1.404 | −2.21 | 0.766 | 1.596 | −1.34 | 0.825 | **1.591** | 0.891 | −1.35 | **0.533** | 0.821 |
| | sds + refit corr | 1.404 | −3.75 | 0.720 | 1.596 | −2.62 | 0.808 | 1.634 | 0.916 | −2.92 | 0.539 | 0.788 |
| | refit | 1.404 | −3.76 | 0.726 | 1.596 | −2.73 | 0.803 | 1.651 | 0.925 | −2.93 | 0.544 | 0.791 |
| es | head | 1.425 | −4.34 | 0.721 | 1.666 | 2.07 | 0.823 | 1.628 | 0.910 | −3.36 | 0.534 | 0.784 |
| | sds + refit corr | 1.425 | −4.65 | 0.720 | 1.666 | 0.25 | 0.823 | 1.626 | 0.909 | −3.69 | 0.534 | **0.783** |
| | refit | 1.425 | −4.63 | 0.724 | 1.666 | 0.10 | 0.821 | 1.633 | 0.913 | −3.68 | 0.536 | 0.786 |
| nll | head | 1.426 | −4.62 | 0.726 | 1.666 | 0.04 | 0.820 | 1.638 | 0.916 | −3.66 | 0.537 | 0.787 |
| | sds + refit corr | 1.426 | −4.62 | 0.726 | 1.666 | 0.04 | 0.820 | 1.638 | 0.916 | **−3.66** | 0.537 | 0.787 |
| | refit | 1.426 | −4.62 | 0.727 | 1.666 | 0.03 | 0.821 | 1.639 | 0.916 | **−3.66** | 0.537 | 0.788 |
| es dn | head | 1.405 | 4.38 | 0.723 | 1.594 | 8.21 | 0.803 | 1.637 | 0.917 | 5.60 | 0.541 | 0.789 |
| | sds + refit corr | 1.405 | −3.76 | 0.721 | 1.594 | −2.68 | 0.803 | 1.637 | 0.916 | −2.94 | 0.541 | 0.788 |
| | refit | 1.405 | −3.74 | 0.726 | 1.594 | −2.74 | 0.802 | 1.646 | 0.921 | −2.93 | 0.543 | 0.790 |
| nll dn | head | 1.445 | −3.59 | 0.731 | 1.605 | −2.79 | 0.803 | 1.652 | 0.924 | −2.86 | 0.543 | 0.794 |
| | sds + refit corr | 1.445 | −3.59 | 0.732 | 1.605 | −2.79 | 0.803 | 1.653 | 0.924 | −2.86 | 0.543 | 0.794 |
| | refit | 1.445 | −3.59 | 0.732 | 1.605 | −2.79 | 0.803 | 1.653 | 0.924 | −2.86 | 0.543 | 0.794 |

(CRPS and ES on the recorded history and the common path move by at most 0.001 and 0.007, so they are left out.)

- Likelihood heads: refitting changes nothing.
- Energy-score full heads: refitting the correlation (keeping the learned sds) only repairs the NLL, which the learned
  correlation leaves unstable (es −4.34 -> −4.65, common 2.07 -> 0.25; es dn 4.38 -> −3.76, and its seed blow-ups go);
  the mean, CRPS, ES and VS stay. With the refitted correlation es matches nll on every score.
- Refitting the sds as well (the refit whole) is slightly worse under own noise (sds 1-5 % larger, RMSE +0.4-0.6 %).
- Diagonal heads: refitting the correlation is choosing correlated deployment. On the recorded history and the common
  path it improves NLL and VS (crps −2.27 -> −3.78, VS 0.769 -> 0.720) at no cost; under own noise the correlated draws
  cost the mean (RMSE 1.592 -> 1.641, CRPS +3 %, ES +1 %). This is the k1a / k1b question offline: k1b (independent
  draws) had the better long-run D online (0.29 against 0.32).
- Under its own noise, every closure drawing correlated noise lands at RMSE 1.63-1.65, every one drawing independent
  noise at 1.59: the deployed noise decides, not the loss, the head or the refit.

**Decisions (Rik, 2026-11-26).** Nonlinear term: CRPS main version; correlated versions energy score + refit and energy
score with a full head on diagonal own noise. Generators: "lets try both CRPS and energy score online, and lets combine
with two ways of fitting the history noise; a full mvg fit to the residual and one that only fits the diagonal", then
"Screen offline first".

**Generators' offline screen.** Twelve variants, current architecture, held-out stage 1 (`GEN_STAGE1=heldout_skip`), dQ
scaling, `SKIP_CENTER=mvg`, M = 4, wd {0.3, 1, 3, 10} x seeds 1-3, refitted:

| variant | skip | history | loss |
|---|---|---|---|
| G1_crps, G1_es | LinReg1 | recorded | fair CRPS / fair energy score |
| G2_crps, G2_es | LinReg7 | recorded | the same |
| G3_{crps,es}_{full,diag} | LinReg1_nt | own noise A2c: full, or its sds only (`GEN_HIST_DIAG=1`) | the same |
| G4_{crps,es}_{full,diag} | LinReg7 | the same | the same |

wd by the seed-mean validation score of the variant's own loss. Scored by GEN_EVAL (extended: with
`GEN_EVAL_COMMON`, also under the common path and under each generator's own noise, the full Gaussian of its average
total sample covariance, what it draws online). Gates, fixed before the grid: (1) it learns: best update > 0 and the
validation score below its start in at least 2 of 3 seeds; (2) no spurious coupling between bands: max over QoI pairs
in different bands of |corr(samples) − corr(Σ)| ≤ 0.3 on the recorded history in every seed, Σ the skip's MVG (the
start; 6 Nov: the summed CRPS coupled the bands ±0.5-0.98 where Σ has ≤ 0.09). Gate 2 first compared with the residual's
correlation; the smoke run showed that fails G3 at its start (LinReg1_nt's Σ is its noise-trained one, not the
recorded residual's), so it was changed before the grid. Variants that fail a gate do not run coupled; the rest go to
Rik with the scores. Smoke (16:16-16:19, 300 updates): both new paths run; ESCAPE CHECK injected / drawn sd 0.97-1.00
under the diagonal A2c. Grid started 16:20 (144 fits, 30 at a time), done 18:08, scored 18:31
(`logs_gen/summary.log`). Every LinReg7 variant (G2, G4) picked wd 0.3, the grid's edge; wd 0.1 added for them
(`extend_gen.sh`, 18 fits): all still pick 0.3, now interior. Other choices: wd 1.

| variant | best updates | val / start | gate 2 (vs Σ) | recorded: RMSE | CRPS | common: RMSE | CRPS | own: RMSE | CRPS | VS | spread/err | own sd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| G1_crps | 1 200-3 200 | 0.99 | FAIL (0.90-1.04) | 1.196 | 0.656 | 3.974 | 2.710 | 1.669 | 0.976 | 1.033 | 0.59 | 1.069 |
| G1_es | 200-2 300 | 0.99-1.00 | pass (0.08-0.19) | 1.192 | 0.657 | 3.974 | 2.700 | 1.732 | 1.017 | 1.025 | 0.56 | 1.072 |
| G2_crps | 26 800-42 800 | 0.38-0.39 | FAIL (0.78-0.96) | 1.228 | 0.675 | 2.668 | 1.730 | 1.928 | 1.172 | 1.099 | 0.53 | 1.099 |
| G2_es | 10 300-15 300 | 0.44 | FAIL (0.55-0.66) | 1.253 | 0.689 | 2.552 | 1.625 | 1.777 | 1.046 | 0.941 | 0.60 | 1.110 |
| G3_crps_full | 2 800-17 700 | 0.90-0.94 | FAIL (0.64-0.83) | 1.426 | 0.788 | 1.746 | 0.981 | 1.583 | 0.878 | 0.778 | 0.93 | 1.443 |
| G3_crps_diag | 1 000-3 600 | 0.91-0.93 | FAIL (0.57-0.75) | 1.427 | 0.790 | 1.608 | 0.893 | 1.651 | 0.918 | 0.804 | 0.91 | 1.496 |
| G3_es_full | 2 600-4 200 | 0.98-0.99 | pass (0.11-0.13) | 1.454 | 0.807 | 1.689 | 0.942 | 1.650 | 0.917 | 0.783 | 0.95 | 1.522 |
| G3_es_diag | 1 400-3 500 | 0.90-0.92 | pass (0.18-0.29) | 1.432 | 0.794 | 1.615 | 0.897 | 1.654 | 0.920 | 0.792 | 0.92 | 1.499 |
| G4_crps_full | 9 700-28 200 | 0.41-0.44 | FAIL (0.70-0.89) | 1.461 | 0.802 | 1.812 | 1.026 | 1.594 | 0.882 | 0.818 | 0.86 | 1.422 |
| G4_crps_diag | 24 600-27 300 | 0.46 | FAIL (0.66-0.89) | 1.490 | 0.817 | 1.661 | 0.918 | 1.690 | 0.936 | 0.860 | 0.87 | 1.504 |
| G4_es_full | 3 300-7 600 | 0.52 | FAIL (0.23-0.36) | 1.605 | 0.882 | 1.821 | 1.012 | 1.794 | 0.994 | 0.903 | 0.84 | 1.581 |
| G4_es_diag | 3 600-23 700 | 0.49-0.50 | FAIL (0.14-0.44) | 1.543 | 0.847 | 1.706 | 0.945 | 1.756 | 0.976 | 0.888 | 0.83 | 1.498 |

Gate 1 (learns): every variant passes. Gate 2 as fixed (between-band |corr(samples) − corr(Σ)| ≤ 0.3): G1_es, G3_es_full
and G3_es_diag pass; all CRPS variants fail, and so do G2_es and the G4 energy-score variants.

Post hoc (`gen_coupling.jl`): the residual itself is coupled between bands beyond Σ (LinReg1: Σ 0.09, residual
0.08-0.11 recorded; LinReg7: Σ 0.31, residual 0.17-0.47; LinReg1_nt: Σ 0.47, residual 0.25-0.45), so the residual, not
Σ, is what a calibrated generator should reproduce. Between-band |corr(samples) − corr(residual)|, recorded / own noise:
CRPS variants 0.46-1.28 everywhere (samples 0.56-0.99 between bands: the spurious coupling of 6 Nov, on every base);
energy-score variants 0.06-0.31 / 0.06-0.38, except G4_es_full seed 3 (0.44 / 0.36) and G2_es under own noise (0.63-0.79;
G2 trains on the recorded history, where it is 0.22-0.31).

- The CRPS generators couple the bands spuriously on every base, under either reference: they are out of the coupled
  runs by gate 2, whatever its reference.
- The energy-score generators reproduce the residual's coupling; G2_es and G4_es fail only the gate's Σ reference.
- Own-noise RMSE favours the CRPS full variants partly by their smaller own noise (sd sum 1.42-1.44 against 1.50-1.58).
- The recorded-history generators (G1, G2) break under history noise (common RMSE 2.55-3.97) and are under-dispersed
  under their own noise (spread/err 0.53-0.60); the own-noise ones are about calibrated (0.83-0.95).
Desktop:
`pipeline_genscreen.sh` (SMOKE=1), `select_wd_gen.jl` -> `chosen_gen.txt`, `summarize_gen.jl`, `logs_gen/`; fits and
`geneval_<skip>.jld2` under `TO_LSTM/step3/gen_screen/`.

**Coupled scope (Rik, 2026-11-26: "list all six energy-score generators for coupled runs").** G1_es, G2_es, G3_es_full,
G3_es_diag, G4_es_full and G4_es_diag go to the coupled runs, on the searched architecture, first seed;
no CRPS generator. G2_es and the G4 energy-score variants go by the post-hoc reading of gate 2 (vs the residual), not
by the gate as fixed (vs Σ).


The same on the noisy history (Rik, 2026-11-26: "also run it on the noisy history"): es at its chosen wd 10 and
es_diag at wd 1, head mode as `grid.sh`, 16 and 64 draws, 3 seeds; references the noisy grid's choices (`chosen.txt`).
Desktop: `pipeline_draws_noisy.sh`, `summarize_draws_noisy.jl`, `logs_draws_noisy/`; fits under
`TO_LSTM/step3/es_check_draws/`. Its console log went to /dev/null by a redirect slip; the scores and summary are in
`logs_draws_noisy/`.
