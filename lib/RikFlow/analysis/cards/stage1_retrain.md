# Stage 1: the offline retrains on the chosen architecture (card, opened 2026-11-27)

The run plan of 2026-11-27 (paper notes, `claim_maps/run_plan_2026-11-27.md`; decisions D1-D11 there, with Rik's
words), built. Every network on `h5_k2_c16_d64_l3` (card arch_search.md). Nothing here is run yet.

## GATE 0: what runs, with which settings

Shared by every fit: `RIKFLOW_MLP_H=5 RIKFLOW_CNN_K=2 RIKFLOW_CNN_CHS=16 RIKFLOW_CNN_D=64 RIKFLOW_CNN_NDENSE=3`,
`RIKFLOW_CNN_MAXUPD=200000 RIKFLOW_CNN_REFIT=1`, one seed per run directory, seeds 1-3, CPU (the network has 13 350
weights, below the size where a GPU fit pays; the energy-score losses are CPU-only). Weight decay {0.3, 1, 3}, plus one
step beyond a winning edge (0.1 or 10), chosen by the seed mean of the stage-1 validation loss in the fit's own loss
(D4). Run directories `TO_LSTM/step3/stage1/<recipe>/wd<w>_s<s>` (chains: `..._r<k>`, k = 1-5).

| recipe | network | settings (beyond the shared) | for |
|---|---|---|---|
| `nt1_crps`, `nt7_crps` | nonlinear term, main | `LOSS=crps TARGET_SCALE=dq STAGE1=heldout_skip INNOISE=head HEAD=inj SKIP=<b> INNOISE_SIGMA=lrs:<b>` | coupled |
| `nt1_es`, `nt7_es` | nonlinear term, correlated (i) | as main with `LOSS=es` (full head, own correlated draws) | coupled by the tie rule |
| `nt1_esdn`, `nt7_esdn` | nonlinear term, correlated (ii) | as (i) with `INNOISE_DIAG=1` (history noise: the head's sds only) | coupled by the tie rule |
| `nt1_rmse`, `nt7_rmse` | nonlinear term, the loss rule's alternative | `LOSS=rmse TARGET_SCALE=dq STAGE1=heldout_skip INNOISE=fixed`, a chain of 5 rounds: round 1 `INNOISE_SIGMA=lrs:<b>`, round k `INNOISE_SIGMA=<round k-1>`, `INNOISE_S1=heldout` | offline; coupled only by dominance |
| `rec1_crps`, `rec7_crps`, `rec1_rmse`, `rec7_rmse` | nonlinear term on the recorded history | `LOSS=crps HEAD=inj INNOISE_SIGMA=lrs:<b>` or `LOSS=rmse`; `TARGET_SCALE=dq STAGE1=heldout_skip SKIP=<b>`, b = LinReg1 / LinReg7 | Table skip-offline |
| `g1`, `g2` | generators on the recorded history | `LOSS=crps_gen SKIP_CENTER=mvg TARGET_SCALE=dq GEN_STAGE1=heldout_skip GEN_SCORE=energy GEN_HIST=recorded`, SKIP = LinReg1 / LinReg7 | coupled |
| `g3_full`, `g3_diag`, `g4_full`, `g4_diag` | generators with their own noise | as above with `GEN_HIST=owntot` (`_diag`: `GEN_HIST_DIAG=1`), SKIP = LinReg1_nt / LinReg7 | coupled by the tie rule |
| `g1_nol`, `g4_nol` | generator without L | `g1` / `g4_full` with `GEN_NOL=1 GEN_OUTINIT=random` | the no-L rule, before any coupled generator |
| `cnn_rmse` | CNN mean model, recorded history (a1) | `LOSS=rmse` | coupled |
| `cnn_crps` | its CRPS twin (deployed + MVG) | `LOSS=crps` | dominance |
| `cnn_rmse_nt` | CNN mean model with its own noise (n2) | `LOSS=rmse INNOISE=fixed`, a chain of 5 rounds: round 1 `INNOISE_SIGMA=<cnn_rmse at its chosen wd, same seed>`, round k `<round k-1>`, `INNOISE_S1=heldout`; its own weight-decay search | coupled |
| `cnn_crps_nt` | its CRPS twin | `LOSS=crps INNOISE=head HEAD=inj INNOISE_SIGMA=ls` (deployed with independent draws) | dominance |
| `cnn_rmse_wd0`, `cnn_crps_wd0` | no weight decay, never stopped | `WDS=0 NOSTOP=1 MAXUPD=100000 REFIT_UPD=last` | Table net-loss, Fig. net-fitrows |
| `tend80_rmse`, `tend80_crps` | CNN mean model on 1-80 TU | `RIKFLOW_MLP_TEND=80`, wd {0, .01, .03, .1, .3, 1} | Table net-tend |

Reused, not refitted (D5; same recipe, same code): the search's `rmse`, `nt7` and `gen` fits at `h5_k2_c16_d64_l3`, wd
{0.1, 0.3, 1, 3} where present, are `cnn_rmse`, `nt7_crps` and `g4_full` (linked into the layout above).

## New code

1. **Stage-1 residual Σ (`S_fit`).** Every stage-1 fit stores the second moment of its residual on the fit rows
   (1-8.2 TU) under the history noise it was trained with (none, the fixed Σ, the head's factor; four fixed draws), the
   stage-1 counterpart of `S_deploy` / `S_noisy`.
2. **`RIKFLOW_CNN_INNOISE_S1 = deploy | heldout`** (D3). With `INNOISE=fixed` and `INNOISE_SIGMA=<run>`, stage 1 injects
   that run's stage-1 `S_fit` (heldout) instead of its `S_deploy` (deploy, the old default, so stored fits reproduce);
   the refit injects `S_deploy` either way. Also allowed with `STAGE1=heldout_skip` (before: only `lrs:<SKIP>`).
3. **`RIKFLOW_CNN_RESCORE = <run>[,...]`** (D1, D2): scores only. Every seed's STAGE-1 network on the validation rows
   (8.2-10 TU), its stage-1 target, with the history noise of the Σ it deploys at stage 1 (diagonal head: its sds;
   full heads: the learned sds with the correlation of `S_fit`; fixed Σ and recorded-history MVG: `S_fit`), from
   SHARED standard normals (the same for every run and seed); scores: RMSE of the mean, CRPS and NLL of the deployed
   Gaussian, and the energy and variogram scores from 64 shared draws; also on the recorded history. Generators
   (`RIKFLOW_CNN_GEN_RESCORE`): the stage-1 generator's samples (64 shared draws) under its own noise (the full Gaussian
   of its average total sample covariance on the fit rows), the energy score, fair CRPS, variogram score, RMSE of the
   sample mean, the between-band coupling error against the residual, and gate 1 (best update > 0, validation below
   the start). Nothing on 10-100 TU.
4. **`tools/stage1_select.jl`**: `wd` (choice per recipe, the extension list), `rules` (best seed, the loss rule, the tie
   rule, the no-L rule, the gates) -> `stage1/decisions.txt` (the coupled closures: run, seed, export noise mode).
5. **`batch_scripts/run_stage1.sh`**: `STAGE = prep | grid | ext | rescore | select`; array tasks of 18 CPU fits on one
   GPU share; a chain runs its rounds in sequence inside one slot; done fits are skipped, so a task out of time is
   resubmitted as it is. `prep` builds `TO_LRS/LinReg1_s1` if missing and links the reused fits.

## The rules (fixed before any scoring; from the plan)

- Seed (D2): the best of three by the rescored score in the fit's own loss (RMSE, CRPS, energy score).
- Loss (D1): pairs `cnn_rmse`/`cnn_crps`, `cnn_rmse_nt`/`cnn_crps_nt`, `nt<b>_crps`/`nt<b>_rmse` per base; RMSE of the
  mean and CRPS of the deployed Gaussian (NLL reported, not used); the alternative replaces the default only if
  better on both, each by a paired seed gain mean > sd. It picks a closure (loss, training noise, deployed noise).
- Tie rule (D6): `nt<b>_es`/`nt<b>_esdn`, `g3_full`/`g3_diag`, `g4_full`/`g4_diag`; energy score, CRPS, variogram score;
  both run if any differs (paired gain mean > sd), else one: (i), full.
- No-L (Rik; D7): it works if on `g1` and `g4` it learns and its coupling error is no worse than with L (paired excess
  mean <= sd), and it is not clearly worse on the energy score, CRPS or variogram score; then all six generators are
  refitted without L before any coupled run; otherwise every generator keeps L. Gates of every generator reported.

## Build (2026-11-27, uncommitted)

- `tools/cnn_mean_fit.jl`: `stage1_sfit`, `sfit_recompute`, `run_sigma_s1`; `RIKFLOW_CNN_INNOISE_S1`; `HELDOUT_FIXED` also for a
  run as the source; `S_fit` in every stage-1 result; `innoise_s1` in fits / pred.jld2; the `RESCORE` and `GEN_RESCORE`
  modes. Every top-level expression parses and lowers (laptop; the tool cannot run there: no training inputs, no cuDNN
  in the Manifest), so the smoke is the first run.
- `tools/stage1_select.jl` (`STAGE1_DIR` reads another tree): run on a synthetic tree (laptop, JLD2 only): the edge
  extension (0.3 -> 0.1, 3 -> 10, once; "still at the edge" reported), the 1-80 TU grid, the loss rule (a switch when
  both gains pass, none when only one does), the tie rule (both / default), the no-L rule (works on one base only: keep
  L), the gates' report and the decisions file.
- `batch_scripts/run_stage1.sh`: `bash -n` clean; `PLAN=1` gives the grid as 258 jobs (231 on Snellius, where prep links
  the 27 reused fits) in 8 tasks, round robin longest first, 3-4 chains and 9 generator fits per task; the smoke as 33
  jobs in one task.
- Not built yet (stage 2, before any export): `cnn_closure_export.jl`'s `headcorrnt` reads a CRPS head (`bd`) only; the
  energy-score heads (i) / (ii) need it from L L' (the learned sds) with the correlation of `S_noisy`. The no-L generator's
  export is unchecked (it carries L = 0).

GATE 1 (Rik, 2026-11-27: "Yes, copy and submit"): the four files copied to the Snellius checkout as above (it had the
fit tool at md5 6ec4320a, the other tools as on the laptop); `step3/stage1` and `step3/stage1_smoke` linked to scratch;
prep job 29754405 (`-t 0:20`), smoke job 29754406 (`-t 0:45`, after prep). Logs: `stage1/prep_<job>.out`,
`stage1_smoke/smoke_<job>.out`, per fit `stage1_smoke/logs/`.
- Prep (45 s): `LinReg1_s1` written; the 27 reused search fits linked (`cnn_rmse`, `nt7_crps` wd {0.1, 0.3, 1, 3};
  `g4_full` wd {0.3, 1, 3}).
- Smoke (6 min): all 33 jobs done, no error in any fit log (fits 1-2 min at 300 updates, mostly compilation). The chains:
  `nt7_rmse` round 1 injects LinReg7_s1's Σ in stage 1 and round 2 round 1's stage-1 S_fit; `cnn_rmse_nt` round 1
  injects the reused `cnn_rmse`'s stage-1 S_fit (recomputed: written before S_fit), round 2 round 1's; V106 (stored
  S_fit reproduced) in both round 2s. RESCORE (`cnn_crps`, `cnn_crps_nt`, `nt7_crps`, `nt1_esdn`): V107 reproduces every
  seed's own validation loss to the printed digits; GEN_RESCORE (`g1_nol`, `g3_diag`): scores and gate 1 written.
  FAILED: the rescoring of the two chain recipes, by the job script: the call lacked the chain's noise source, which the
  tool's setup checks (`run_stage1.sh` fixed: the call carries a round of the chain as the source; md5 5ce5f76c, copied
  to Snellius). Rerun (Rik: "Yes, copy and rerun"): smoke job 29755086 (its fits are skipped, the rescoring repeats).
  COMPLETED (1 min): all eight recipes rescored, the chains (`nt7_rmse`, `cnn_rmse_nt`, round 2) included; V107 exact for
  every seed of every recipe. **GATE 1 passed.**
- 1-hour jobs (Rik, 2026-11-27: "can you split the tasks into 1 hour jobs"): `run_stage1.sh` `-t 1:00:00`; the jobs packed
  first-fit, longest first, into tasks of 18 fits at a time that end within about 50 min by an estimate per fit
  (generators 30 min, energy-score heads 25, 1-80 TU 40, no-wd 35, the rest 15); a chain's rounds 2-5 are their own stage
  (`STAGE=round ROUND=k`, one task each, after the round before). Laptop plan: the grid 8 tasks of 40-48 estimated
  minutes; a round 1 task of about 30 min (checked on a fake tree: it takes exactly the chains whose round k-1 is done).
- The chains' stop rule (Rik, 2026-11-27: "use the stop rule with a cap of 6"; the 5 rounds were n2's hand-run loop of
  §34, which reached 0.03 only at round 5; §36a's rule): a chain stops at the first round whose refit changes the
  deployed sds by less than 3 % (max |S_deploy sd / injected sd - 1| < 0.03, at the 3 decimals its log prints), or at
  round 6. Only the fixed-Σ networks iterate (`nt1_rmse`, `nt7_rmse`, `cnn_rmse_nt`): head-mode and A2c networks inject
  their own current noise while they train. `run_stage1.sh` (`converged`, `chain_done`; `STAGE=round ROUND=2..6` takes
  only the chains not stopped) and `stage1_select.jl` (`chain_final`: the round that stopped, else the chain counts as
  running) read the same printed numbers. Checked: fake logs (0.029 stops, 0.030 and a missing line continue) and the
  synthetic tree (stopped rounds 2-4 and the cap read; an unstopped last round leaves its recipe incomplete).

## Grid (submitted 2026-11-27; Rik: "Yes, submit the grid")

`run_stage1.sh` md5 5716e369 and `stage1_select.jl` md5 a51413d9 copied to Snellius. Plan there: 258 jobs, 231 to run
(the 27 reused fits skipped), 8 tasks. Grid array 29755668 (tasks 1-8); chain rounds 2-6 as 29755669, 29755670,
29755671, 29755672, 29755673, each after the one before (afterany). Outputs `stage1/grid_<job>_<task>.out`,
`stage1/round<k>_<job>.out`; the task that finds the grid done (every chain stopped) runs `stage1_select.jl wd`
(`stage1/select_wd_grid.log`, `extend.txt`, `chosen_wd.txt`).

Done 2026-11-27: grid tasks 11-25 min (20:02-20:27), rounds 2-6 8-10 min each (to 21:13); no failed fit. Fits ran
7-13 min each, far under the estimates (15-40). Chains (largest |S_deploy sd / injected sd - 1| per round):
- `nt1_rmse`: all nine stopped at round 1 (0.006-0.011): LinReg1_nt's Σ is already the fixed point.
- `nt7_rmse`: 0.47-0.52 at round 1, halving per round; stopped at round 5 (wd 3 s1, s2; wd 0.3 s3: 0.026-0.029) or round
  6 (0.016-0.023). wd 3 s3 did NOT converge: 0.185, 0.228, 0.187, 0.230 from round 3 (an oscillation), capped at 6.
- `cnn_rmse_nt` (n2): 0.71-1.06 at round 1, as the hand-run loop (0.77); at round 6 0.023-0.039: four stopped
  (0.023-0.029), five capped with 0.031-0.039 left.
`select_wd_grid.log` (seed-mean stage-1 validation): chosen inside the grid `nt1_crps` 1, `nt7_crps` 0.3, `nt1_esdn` 1,
`nt7_rmse` 1, `g1` 1, `g3_full` 1, `g3_diag` 1, `g4_full` 1, `cnn_rmse` 0.3, `tend80_rmse` 0.1, `tend80_crps` 0.03;
`extend.txt` 15 recipes: to 10 `nt1_es`, `nt1_rmse`, `rec1_crps`, `rec1_rmse`, `g1_nol`; to 0.1 `nt7_es`, `nt7_esdn`,
`rec7_crps`, `rec7_rmse`, `g2`, `g4_diag`, `g4_nol`, `cnn_crps`, `cnn_rmse_nt`, `cnn_crps_nt`. `nt1_rmse` stops at update 0
at wd 0.3 (all seeds) and 1 (two seeds): on LinReg1_nt the RMSE nonlinear term finds nothing to learn there. Extension
plan: 45 jobs (6 of them chains' round 1), 2 tasks.

Did the extended networks train? (Rik: "check if all these extensions are on networks that did actually train"; from
the logs.) Toward 0.1 all did (best update 6-51 k at wd 0.3; `nt7_es` 1.8-4 k there, 16-32 k at 1 and 3). Toward 10 only
`g1_nol` clearly (300-7 200); `nt1_es`'s mean stalls (best update 100-3 400; SSE 1.26-1.29 x LS against its start's
1.27) but its head trains. Three do not: `nt1_rmse` (best update 0 in 5 of 6 fits at wd 0.3 and 1; 300-1 100 at 3,
validation -0.3 %), `rec1_rmse` (0 in 5 of 6; 1 900-2 200 at 3, SSE / LS 0.997-1.000), `rec1_crps` (0 in 3 of 6;
300-2 100 at 3, 0.992-0.999): stronger decay only holds them nearer their LinReg start. **Dropped from the extension**
(Rik, 2026-11-27: "Drop those three"; a deviation from the edge rule, decided on the grid's results): they keep wd 3,
`stage1_select.jl` `NOEXT` (md5 8f22946b, on Snellius); `extend.txt` trimmed on Snellius (the grid's list kept as
`extend_grid.txt`). Extension plan now: 12 recipes, 36 jobs, 1 task. Submitted (Rik: "Yes, submit it"): ext 29758529;
chain rounds 2-6 with BASE=ext 29758530, 29758531, 29758533, 29758534, 29758537 (afterany chain); outputs
`stage1/ext_<job>_1.out`, `stage1/extround<k>_<job>.out`; the last to find every fit done reruns the wd choice
(`select_wd_ext.log`, final `chosen_wd.txt`).

Extension done 2026-11-27 21:34-22:09 (ext 18 min, rounds 3 min each), no failed fit. n2 at wd 0.1 stopped at round 5
(seed 1, 0.028) and 6 (0.027, 0.022). **Final weight decays** (`chosen_wd.txt`; `extend.txt` empty): `nt1_crps` 1,
`nt7_crps` 0.3, `nt1_es` 10 (still at the edge after one step: reported, not extended), `nt7_es` 0.3, `nt1_esdn` 1,
`nt7_esdn` 0.3, `nt1_rmse` 3, `nt7_rmse` 1, `rec1_crps` 3, `rec7_crps` 0.3, `rec1_rmse` 3, `rec7_rmse` 0.3, `g1` 1, `g2` 0.3,
`g3_full` 1, `g3_diag` 1, `g4_full` 1, `g4_diag` 0.3, `g1_nol` 3, `g4_nol` 0.3, `cnn_rmse` 0.3, `cnn_crps` 0.3,
`cnn_rmse_nt` 0.3, `cnn_crps_nt` 0.3, `tend80_rmse` 0.1, `tend80_crps` 0.03. Every extension toward 0.1 lost to 0.3, and
`g1_nol`'s 10 lost to 3; only `nt1_es` moved (to 10). At the chosen wd the chains: `nt1_rmse` wd 3 stopped at round 1,
`nt7_rmse` wd 1 at round 6 (0.016-0.023), n2 wd 0.3 seed 1 at round 6 (0.023), seeds 2 and 3 capped (0.039, 0.035).
Rescoring and the rules (Rik: "Yes, submit it"): job 29779319, output `stage1/rescore_<job>.out`, scores
`stage1/rescore/<recipe>.jld2`, `select_rules.log`, `decisions.txt`.

## Result of the rules (2026-11-28, job 29779319, 2 min; copied to the laptop, `step3/stage1_snellius/`)

All 20 recipes rescored; V107 exact for every seed. Under own noise, 8.2-10 TU, stage 1, shared draws:
- **Loss rule:** `cnn_rmse` stays (the CRPS twin worse: RMSE gain -0.010, CRPS -0.006). **n2 switches to `cnn_crps_nt`**: RMSE
  gain +0.086 (sd 0.035), CRPS +0.050 (sd 0.020), both pass; NLL +1.06 to +1.47 worse (not in the rule: a diagonal head).
  Its deployed sds are 1-20 % smaller (middle band 0.200 / 0.160 against 0.233-0.248 / 0.170-0.199): part of the gain is
  the smaller own noise (#85), as the plan states (the rule picks a closure). `nt1_crps` and `nt7_crps` stay (the RMSE
  alternative worse by 0.051 / 0.105 in RMSE).
- **Tie rule:** both correlated versions run on both bases (`nt1`: (ii) worse in ES and CRPS; `nt7`: (ii) better in ES,
  CRPS, VS); `g3_full` alone (no difference); `g4_full` and `g4_diag` both (ES differs: +0.008, sd 0.005).
- **Gates** (reported): gate 1 passes for every generator in every seed. Coupling error under own noise at the chosen
  seed: G1 0.22, G2 0.47, G3_full 0.25, G4_full 0.45, G4_diag 0.12 (G1 seed 3 is an outlier: own-noise ES 0.766 against
  0.55-0.57, coupling 0.58).
- **No-L:** on G1 it "works" by the rule (ES, CRPS, VS better; coupling excess +1.03, +0.96, -0.40: mean 0.53 <= sd
  0.80, so passed only through the seed spread, with-L seed 3 being an outlier); on G4 it does not (ES +0.0002, +0.0066,
  +0.0090: mean 0.0053 > sd 0.0046), though it is better there on coupling in every seed (-0.11, -0.03, -0.11). **Every
  generator keeps L.** The robust reasons (independent review, 2026-11-28; to state in App. results and Sec. 6.6, not the
  rule's arithmetic): without L the G1 generator nearly collapses band 3 (seed 1: own sd 0.0057 / 0.0020 on QoIs 5-6,
  spread/err 0.08 / 0.03; seed 2: 0.019 / 0.018; with L 0.045-0.053) and couples the bands at 1.34 / 1.18; on LinReg7 no-L
  is equal to L within about 1 %. The test is strict on no-L by construction: each "excess mean <= sd" check fails about
  11 % of the time for equal arms on three seeds, and there are eight (the reviewer's calculation).
- **decisions.txt, 13 coupled closures** (name, recipe, wd, seed, export): a1 `cnn_rmse` 0.3 s2 mvg; n2 `cnn_crps_nt` 0.3
  s1 mvgnt; nt1_main `nt1_crps` 1 s2 mvgnt; nt7_main `nt7_crps` 0.3 s2 mvgnt (a reused search fit); nt1_corr_i `nt1_es`
  10 s3, nt1_corr_ii `nt1_esdn` 1 s3, nt7_corr_i `nt7_es` 0.3 s1, nt7_corr_ii `nt7_esdn` 0.3 s2 (headcorrnt); G1 `g1` 1 s2;
  G2 `g2` 0.3 s2; G3_full `g3_full` 1 s3; G4_full `g4_full` 1 s3 (a reused search fit); G4_diag `g4_diag` 0.3 s1 (gen).
- Before stage 2: the export's `headcorrnt` for the energy-score heads (4 closures); the 13 fits (6-14 MB each) off
  scratch.
- Independent review of the results (Rik: "span a reviewer ...", 2026-11-28; read-only, re-derived every outcome from
  the raw outputs in Julia): the rules were applied as written, no mismatch; none of the 13 is wrong. Open for Rik before
  stage 2: (1) three closures barely learned in their network: G1 s2 (val CRPS 0.6168 against its start 0.6169, ES
  -0.22 %, the network 0.7-2.3 % of the sample variance, L shrunk 2-28 %: LinReg1 with a rescaled Gaussian), nt1_corr_i
  (`nt1_es` wd 10 s3: its mean never moves, only the head trains; wd 3 and 10 identical in seeds 2-3) and G3_full s3
  (ES -0.44 % clean, -1.5 % own; network <= 5 %); (2) the seed rule picks the coupling-worst seed for G3_full (0.253
  against 0.105 / 0.090; band-3 spread/err 0.69 / 0.77) and G4_full (0.445 against 0.308 / 0.355), G2 mildly. Also noted:
  ES and summed CRPS barely see band 3 (G4_full QoI 5 spread/err 0.41-0.55 in every seed); own-noise scores favour the
  narrower noise (nt1_es's seeds tie on clean ES, the narrowest head won); the (i)/(ii) contrasts mix noise with whether the
  network trained; minor card numbers corrected. Scripts: session scratchpad `review_stage1/`.
- **Target scaling changed: a second pass** (Rik, 2026-11-28: "go with A", after the review showed the energy score and
  summed CRPS barely see the small scales under the dQ scaling). With the dQ scaling the frozen models' residual sd is
  0.07-0.67 sd(dQ) across the QoIs (LinReg1 0.235 / 0.620 / ... / 0.065; LinReg7 0.436 / 0.722 / ... / 0.182), so the
  small scales count ~10x less than E[0,6] in the CRPS and ~100x in the energy score's squared distance; the old G1 (own
  scaling) put 7-14 % of its sample variance in the network in the middle and small scales, the new one 0.7-2.3 %. Every
  network on a frozen model (nonlinear terms incl. the RMSE chains, the recorded-history terms, all generators incl. no-L)
  is refitted with RIKFLOW_MLP_TARGET_SCALE = own: each QoI divided by the frozen LinReg's own residual sd, on 1-10 TU as
  the input map (Rik asked whether 1-10 TU: kept, see the run list). Tree `step3/stage1_own` (run_stage1.sh default now;
  `STAGE1_SUB=step3/stage1 TSCALE=dq` is the first pass); prep links the CNN mean models (target dQ, unchanged), their
  chains and logs from `step3/stage1`; the search's `nt7` and `gen` fits (dQ scaling) are not reused. `stage1_select.jl`
  `STAGE1_NOEXT` (default none: the second pass decides again; the first pass used the three). The first pass's decisions
  (the 13 closures, the pending questions on G1, nt1_corr_i and the seeds) are superseded. `run_stage1.sh` md5 67553537,
  `stage1_select.jl` f4473f3c (laptop; not yet on Snellius). The architecture search (nt7, gen) ran on the dQ scaling: its
  choice is kept (a caveat).
- Export built (Rik: "meanwhile build the energy-score export"; laptop, uncommitted, not yet on Snellius):
  `cnn_closure_export.jl` (md5 a8f46ab2) `headcorrnt` also for LOSS = es: the sds of the learned L L' with S_noisy's
  correlation (for (ii) under its sds-only training noise, D11), checked inline (the deployed D R D equals the learned sds
  with S_noisy's correlation to 1e-10, and S_deploy's sds to 1e-5); it prints the head's own correlation against S_noisy's.
  `run_stage1.sh` (md5 a31d3930) `STAGE=export`: every line of `decisions.txt` -> `step3/closures/stage1_<name>`, 13 in
  parallel, the translation check of each in its log (refuses if decisions.txt asks for the no-L refits). Checked: parses
  and lowers; a dry run with `echo` gives the 13 commands, run dirs and noise modes as decisions.txt lists them. n2's
  switch to `cnn_crps_nt` is exported with `mvgnt` (its refitted CRPS head, independent draws), already supported.

## Second pass, own scaling (`step3/stage1_own`, set up 2026-11-28)

- The architecture search's redo chose the same network, `h5_k2_c16_d64_l3` (card `arch_search.md`), so ARCH stays.
- Reuse (Rik: "Yes, set it up"): `run_stage1.sh` prep (md5 815da9a4) links, besides the CNN mean models from the first
  pass, the redo's fits of four recipes at the chosen network, with their logs under stage 1's names: `nt1_crps` <-
  `arch_own/nt1`, `nt7_crps` <- `nt7`, `g3_full` <- `gen1`, `g4_full` <- `gen` (the same env: own scaling, held-out
  stage 1, MAXUPD 200 000, CPU). Not reusable: the first pass's networks on a frozen model (dQ scaling; with an RMSE
  loss too, as the scaling weights the QoIs in the summed squared error); the pre-November own-scaled fits (two dense
  layers, no held-out stage 1).
- Prep ran on Snellius (links only; `LinReg{1,1_nt,7}_s1` exist, so no Julia): cnn_rmse 12, cnn_crps 12, cnn_rmse_nt 71
  (every chain round), cnn_crps_nt 12, cnn_rmse_wd0 3, cnn_crps_wd0 3, tend80_rmse 18, tend80_crps 18; nt1_crps 9,
  nt7_crps 12 (incl. wd 0.1), g3_full 9, g4_full 12 (incl. wd 0.1); 179 logs; no dangling link.
- Grid plan: 258 jobs, 144 not done (16 recipes x 9: g1, g2, g3_diag, g4_diag, g1_nol, g4_nol, nt1_es, nt7_es,
  nt1_esdn, nt7_esdn, rec1_crps, rec7_crps, rec1_rmse, rec7_rmse, and round 1 of the nt1_rmse / nt7_rmse chains), 4
  tasks of 1 hour.
- Submitted (Rik: "Yes, submit"): grid 29785721 (array 1-4); rounds 2-6 29785722-29785726 (array 1 each, each
  `afterany` the one before); outputs `stage1_own/{grid_<job>_<task>,round<k>_<job>}.out`. The task that finds the grid
  and every chain done runs `stage1_select.jl wd` (extend.txt, chosen_wd.txt).
- Done 2026-11-28: grid tasks 19-36 min (to 14:34), rounds 2-6 8-10 min each (to ~15:20); all COMPLETED, no missing fit,
  no error. Laptop copies: `exp_square_HIT/output/TO_LSTM/step3/stage1_own_snellius/`. Chains (largest |S_deploy sd /
  injected sd - 1|):
  - `nt1_rmse`: all nine stopped at round 1 (0.005-0.010), as in the first pass.
  - `nt7_rmse`: 0.44-0.50 at round 1 (QoI 3-4 slowest), roughly halving per round; stopped at round 5 (wd 0.3 s3, wd 3
    s1, s2: 0.024-0.029) or capped at 6 with 0.017-0.022 left. wd 3 s3 again does NOT converge: QoIs 5-6 alternate
    1.20 / 0.83 from round 3 (a 2-cycle), capped. Not the chosen wd.
- `select_wd_grid.log` (seed-mean stage-1 validation; not comparable with the first pass's numbers, other units).
  Chosen inside the grid: `nt1_crps` 1, `nt7_crps` 0.3, `nt1_es` 1, `nt1_rmse` 1, `nt7_rmse` 1, `g3_full` 1, `g4_full`
  0.3 (first pass 1); the CNN mean models and tend80 as before (reused). `extend.txt` 13 recipes: to 0.1 `nt7_es`,
  `nt1_esdn`, `nt7_esdn`, `rec1_crps`, `rec7_crps`, `rec7_rmse`, `g2`, `g3_diag`, `g4_diag`, `g4_nol`; to 10 `rec1_rmse`,
  `g1`, `g1_nol`. No chain is in it (no BASE=ext rounds needed).
- Do the extended networks train? (the first pass's check, best update per seed at the edge wd, from the log.) Toward 0.1
  all but one: `nt7_es` 5.8-10 k, `nt1_esdn` 2.6-6.3 k, `g3_diag` 1.9-2.6 k, the rest 10-60 k. `rec1_crps` does not:
  best update 0 in all nine fits, the same validation 3.49697 at every wd and seed (the network stays at its LinReg1
  start; its "edge" is the tie broken by the first wd). Toward 10: `g1` trains at wd 3 (6.6-58 k; 0-800 at 0.3), `g1_nol`
  (0.9-26 k); `rec1_rmse` does not (0-100 at 0.3 and 1, 0.1-2 k at 3; validation equal to 0.005 %). On LinReg1 / 1_nt the
  RMSE and CRPS heads (`rec1_*`, `nt1_rmse`) again find nothing to learn; `nt1_es` and `nt1_crps` stop early at wd 0.3
  (100-2 200).
- **`rec1_crps`, `rec1_rmse` dropped from the extension** (Rik, 2026-11-28: "Yes, drop and submit"; as in the first pass,
  a deviation from the edge rule decided on the grid's results): they keep the grid's best (`rec1_crps` 0.3, the tie;
  `rec1_rmse` 3) via `STAGE1_NOEXT=rec1_crps,rec1_rmse` in the ext job's environment; `extend.txt` trimmed on Snellius
  (the grid's list kept as `extend_grid.txt`). Plan: 11 recipes, 33 fits, 2 tasks. Submitted: ext 29788720 (array 1-2),
  outputs `stage1_own/ext_<job>_<task>.out`; the task that finds every ext fit done reruns the wd choice
  (`select_wd_ext.log`, final `chosen_wd.txt`). No chain rounds (no chain extended).
- Extension done 2026-11-28 15:47-15:58 (task 1 11 min, task 2 3 min), no failed fit. Every extension lost: toward 0.1
  each recipe stops early (best update 1.2-3.1 k) and scores worse than at 0.3 (by 1.5-19 %); toward 10 `g1` does not
  train (best update 0) and `g1_nol` loses (+3 %). **Final weight decays** (`chosen_wd.txt`, 26 recipes; `extend.txt`
  empty): `nt1_crps` 1, `nt7_crps` 0.3, `nt1_es` 1, `nt7_es` 0.3, `nt1_esdn` 0.3, `nt7_esdn` 0.3, `nt1_rmse` 1, `nt7_rmse`
  1, `rec1_crps` 0.3 (NOEXT, the tie), `rec7_crps` 0.3, `rec1_rmse` 3 (NOEXT), `rec7_rmse` 0.3, `g1` 3, `g2` 0.3, `g3_full`
  1, `g3_diag` 0.3, `g4_full` 0.3, `g4_diag` 0.3, `g1_nol` 3, `g4_nol` 0.3, `cnn_rmse` 0.3, `cnn_crps` 0.3, `cnn_rmse_nt`
  0.3, `cnn_crps_nt` 0.3, `tend80_rmse` 0.1, `tend80_crps` 0.03. Against the first pass: `nt1_es` 1 (was 10), `nt1_esdn`
  0.3 (1), `nt1_rmse` 1 (3), `g1` 3 (1), `g3_diag` 0.3 (1), `g4_full` 0.3 (1); the others unchanged. At the chosen wd the
  chains: `nt1_rmse` wd 1 stopped at round 1; `nt7_rmse` wd 1 capped at round 6 (0.018-0.021 left, under 3 %).
- Rescoring and the rules (Rik: "Yes, submit"): job 29792612 (array 1), output `stage1_own/rescore_<job>.out`, scores
  `stage1_own/rescore/<recipe>.jld2`, `select_rules.log`, `decisions.txt`.

### Result of the rules, second pass (2026-11-28, job 29792612, 2 min; laptop copies `step3/stage1_own_snellius/`)

All 20 recipes rescored; V107 exact for every seed; gate 1 passes for every generator in every seed. Under own noise,
8.2-10 TU, stage 1, shared draws:
- **Loss rule:** as in the first pass (the CNN mean models are the same fits): `cnn_rmse` stays, n2 switches to
  `cnn_crps_nt`; `nt1_crps` and `nt7_crps` stay (the RMSE alternative worse by 0.28 / 0.30 in RMSE, 0.16 / 0.17 in CRPS).
- **Tie rule:** both correlated versions on both bases (`nt1`: (ii) worse in ES, CRPS, VS; `nt7`: (ii) better in all
  three), as before. `g3_full` and `g3_diag` both (first pass: full alone; diag worse in all three scores, every seed:
  ES +0.04-0.07). `g4_full` alone (first pass: both; mixed signs).
- **Seeds:** `nt1_crps` 1, `nt7_crps` 3, `nt1_es` 3, `nt7_es` 1, `nt1_esdn` 2, `nt7_esdn` 2, `g1` 1, `g2` 2, `g3_full` 1,
  `g3_diag` 1, `g4_full` 1, `cnn_rmse` 2, `cnn_crps_nt` 1. Coupling error under own noise at the chosen seed: G1 0.36 (the
  worst of 0.36 / 0.31 / 0.15), G2 0.29, G3_full 0.14, G3_diag 0.14, G4_full 0.08 (first pass: 0.22, 0.47, 0.25, -, 0.45).
- **Band 3 is now seen:** G4_full clean spread/err on QoIs 5-6 0.95-0.97 in every seed (first pass QoI 5 0.41-0.55),
  under own noise 0.84-0.92; G3_full 0.90-1.03 / 0.86-0.92. Under own noise G1 (QoIs 3-4: 0.37-0.44) and G2 (QoI 3
  0.32-0.38, QoI 6 0.48-0.62) are underdispersed.
- **No-L WORKS on both bases** (D7, the plan's rule: "all six generators are refitted without L before the coupled
  runs"). G1: no-L better under own noise in every seed (ES -0.21 to -0.32, i.e. -8 %; CRPS -8 to -10 %; VS -10 to
  -13 %), coupling excess -0.07, -0.09, +0.14. G4: equal within the seed spread (ES +0.056, -0.008, -0.024; coupling
  excess +0.07, -0.09, -0.14). The first pass's robust reason against no-L is gone: without L the G1 generator no longer
  collapses band 3 (clean spread/err QoIs 5-6 0.79-0.90, with L 0.87-0.91; own 0.56-0.68 / 0.56-0.66). Not in the rule
  (it reads own-noise scores): with the recorded history G1's no-L is equal on ES (+0.0-0.7 %) and worse on VS (+12 %).
- **decisions.txt:** the eight non-generator closures (a1 `cnn_rmse` 0.3 s2 mvg; n2 `cnn_crps_nt` 0.3 s1 mvgnt; nt1_main
  `nt1_crps` 1 s1; nt7_main `nt7_crps` 0.3 s3 (mvgnt); nt1_corr_i `nt1_es` 1 s3; nt1_corr_ii `nt1_esdn` 0.3 s2; nt7_corr_i
  `nt7_es` 0.3 s1; nt7_corr_ii `nt7_esdn` 0.3 s2 (headcorrnt)); the five generator lines (G1 `g1` 3 s1, G2 `g2` 0.3 s2,
  G3_full `g3_full` 1 s1, G3_diag `g3_diag` 0.3 s1, G4_full `g4_full` 0.3 s1) are with L and pending the no-L refits
  ("# NO-L WORKS"); `STAGE=export` refuses while that line is there. Not built: recipes for the no-L refits of G2,
  G3_full, G3_diag, G4_diag (G1 and G4_full have theirs, `g1_nol` wd 3, `g4_nol` wd 0.3); the rules on the no-L
  versions (seed, tie rule); the no-L generator's export is unchecked (L = 0).
- **Does no-L pass because it is better, or because the with-L fits got worse?** (Rik, 2026-11-28.) Both passes on one
  scale: per-QoI CRPS in dQ-scaled units (the second pass's own-scaled scores times sd(D) / sd(dQ) of its skip on 1-10
  TU: LinReg1 0.235 / 0.620 / 0.092 / 0.053 / 0.059 / 0.065, LinReg7 0.436 / 0.722 / 0.729 / 0.591 / 0.117 / 0.182,
  LinReg1_nt 0.257 / 0.669 / 0.179 / 0.109 / 0.063 / 0.079), spread/err and the coupling error (scale-free); seed means
  at each pass's chosen wd. ES and VS do not convert (multivariate). Script: session scratchpad `nol_check/compare.jl`.
  - The with-L fits did NOT get worse: summed clean CRPS second / first pass G1 0.993, G2 0.969, G3_full 0.991, G3_diag
    1.002, G4_full 0.968, G4_diag 0.962; the gain is band 3 (G4_full 0.71, G1 0.97), clean band-3 spread/err up (G4_full
    0.71 -> 0.95, G1 0.76 -> 0.89). One loss: G4_full bands 1-2 +1.6-1.9 % clean (own noise band 2 +8 %). Under own
    noise G1 with L 0.887 of the first pass (that pass had an outlier seed).
  - G1: no-L is really better under own noise, against both with-L fits: 0.921 of the second pass's, 0.817 of the
    first's, in every band (0.90-0.93); with the recorded history equal (1.003, 0.997). It no longer collapses band 3
    (clean spread/err 0.27 -> 0.84; coupling 0.74 -> 0.10 clean, 0.90 -> 0.27 own); its own-noise CRPS is as in the first
    pass (1.009).
  - G4: no-L is NOT better, it ties: 1.016 (clean) / 1.008 (own) of the second pass's with-L, every band 1-2 % worse,
    within the seed spread (paired clean CRPS in own units +0.108, +0.000, -0.037); better on coupling (0.17 vs 0.25 clean,
    0.12 vs 0.18 own). Against the first pass's with-L 0.984 / 0.993 (band 3 0.72 / 0.75, bands 1-2 2-9 % worse). It
    passes the rule as "no worse", helped by the second pass's wider with-L seed spread (summed own CRPS sd 0.025 against
    0.011): the first pass failed on a consistent ES excess of +0.0002 / +0.0066 / +0.0090 (mean 0.0053 > sd 0.0046), the
    second's +0.056 / -0.008 / -0.024 (mean 0.008 < sd 0.042).
- No-L refits built (Rik: "Yes, full grid"; laptop and Snellius, uncommitted). `run_stage1.sh` (md5 95a30b7c): recipes
  `g2_nol` (g2 + NOL), `g3_nol` (g3_full + NOL), `g3_diag_nol`, `g4_diag_nol` (`GEN_NOL=1 GEN_OUTINIT=random`, otherwise
  as their with-L recipe), in WDR and RESCORED; `STAGE1_NOEXT` defaults to `rec1_crps,rec1_rmse` in this tree (so a
  later wd choice keeps Rik's drop). `stage1_select.jl` (f50cd054): the four in the wd choice; once all four are rescored
  the rules take the generators' seeds and the tie rule (`g3_nol`/`g3_diag_nol`, `g4_nol`/`g4_diag_nol`) on the no-L
  versions and decisions.txt lists G1-G4 as no-L recipes, without the "NO-L WORKS" line (else as before). Tested on
  copies of the rescoring (session scratchpad `nol_check/`): without the refits it reproduces today's decisions.txt
  exactly; with stand-ins it lists the six no-L generators. `cnn_closure_export.jl` (b0ce2d7e): a gen export with L = 0
  checks fits.jld2's `nol` and says so (before: a NaN in the printed correlation); the translation check is unchanged and
  runs at the export. Grid plan: 294 jobs, 36 not done (the four x wd {0.3, 1, 3} x 3 seeds), 2 tasks.
- Submitted (Rik: "Yes, submit"): no-L grid 29794026 (array 1-2), outputs `stage1_own/nolgrid_<job>_<task>.out`. The
  task that finds every grid fit done reruns `stage1_select.jl wd` (overwrites `select_wd_grid.log`, `extend.txt`,
  `chosen_wd.txt`; the earlier ones are in the laptop copies); then, if needed, STAGE=ext for the four, and STAGE=rescore.
- No-L grid done 2026-11-28 17:46-18:21 (task 1 30 min, task 2 33 min), 36 fits, none failed (laptop copies
  `step3/stage1_own_snellius/nolgrid/`). The 26 earlier choices are unchanged. Seed-mean validation (own loss), best of
  the grid against the with-L recipe at its chosen wd: `g2_nol` 0.7465 at 0.3 (g2 0.7435, +0.4 %), `g3_nol` 1.8146 at 3
  (g3_full 1.9212, -5.5 %), `g3_diag_nol` 1.8756 at 3 (g3_diag 1.9037, -1.5 %), `g4_diag_nol` 0.9533 at 0.3 (g4_diag
  0.9398, +1.4 %); for reference `g1_nol` +0.1 %, `g4_nol` +0.8 % against g1, g4_full. **All four at the edge**
  (`extend.txt`: `g2_nol`, `g4_diag_nol` to 0.1; `g3_nol`, `g3_diag_nol` to 10). Do they train? `g2_nol` 21-47 k,
  `g4_diag_nol` 8.9-48 k: yes. `g3_nol` stops at update 100 in all nine fits, `g3_diag_nol` in seven of nine (4.2 k,
  7.2 k at 0.3): one validation step after the random output start, then validation worsens; the gain with wd (0.3 -> 3:
  -1.6 % / -0.7 %) is the weight decay shrinking that start within 100 updates, not regularised training. Not the rec1
  case (best update 0, the same validation at every wd): here validation moves with wd and beats the with-L g3 recipes
  (which also stop early: 200-4 500, 1.5-2.6 k). Extension plan (PLAN=1): 12 fits, 1 task.
- **`g3_nol`, `g3_diag_nol` dropped from the extension** (Rik, 2026-11-28: "Extend g2/g4 only"; a deviation from the edge
  rule decided on the grid's results, as for rec1): they keep the grid's best, wd 3. `run_stage1.sh` (md5 1f5376ba,
  laptop = Snellius) now defaults `STAGE1_NOEXT` to `rec1_crps,rec1_rmse,g3_nol,g3_diag_nol` in this tree; `extend.txt`
  trimmed on Snellius to `g2_nol`, `g4_diag_nol` (to 0.1), the grid's list kept as `extend_nolgrid.txt`. Submitted: ext
  29795695 (array 1, 6 fits), output `stage1_own/nolext_<job>_<task>.out`; the task reruns the wd choice
  (`select_wd_ext.log` overwritten, the earlier one in the laptop copies; `chosen_wd.txt` should then hold 30 recipes).
- Extension done 2026-11-28 19:12-19:19 (7 min), no failed fit (laptop copies `step3/stage1_own_snellius/nolgrid/`).
  Both lost, as every toward-0.1 extension in this pass: `g2_nol` 0.8405 at 0.1 (+12.6 % on 0.3), `g4_diag_nol` 1.0218
  (+7.2 %), each stopping early (1.8-3.2 k). **Final no-L weight decays:** `g1_nol` 3, `g2_nol` 0.3, `g3_nol` 3 (NOEXT),
  `g3_diag_nol` 3 (NOEXT), `g4_nol` 0.3, `g4_diag_nol` 0.3, each the with-L recipe's wd except `g3_nol` (g3_full 1) and
  `g3_diag_nol` (g3_diag 0.3). `chosen_wd.txt` 30 recipes, the 26 earlier ones unchanged; `extend.txt` empty.
- Rescoring and the rules with the no-L refits (Rik: "Yes, submit"): job 29795837 (array 1; `run_stage1.sh` 1f5376ba,
  `stage1_select.jl` f50cd054), output `stage1_own/rescore_<job>.out`; it rescores all 24 recipes and overwrites
  `rescore/*.jld2`, `logs/rescore_*.log`, `select_rules.log`, `decisions.txt` (the earlier ones in the laptop copies).

### Result of the rules with the no-L generators (2026-11-28, job 29795837, 2.5 min; laptop copies `step3/stage1_own_snellius/nolgrid/`)

All 24 recipes rescored, V107 exact, gate 1 passes in every seed. The 20 earlier recipes reproduce exactly
(`select_rules.log` differs from the earlier one only by the added lines and column width).
- **Seeds (no-L):** `g1_nol` 1, `g2_nol` 2, `g3_nol` 1, `g3_diag_nol` 1, `g4_nol` 2, `g4_diag_nol` 2.
- **Tie rule on the no-L versions:** `g3_nol`/`g3_diag_nol` both, on VS alone (-0.0011, -0.0012, -0.0057: mean 0.0027 >
  sd 0.0026; ES and CRPS within ±0.006); `g4_nol`/`g4_diag_nol` both (diag better in ES, CRPS and VS in every seed).
- **decisions.txt (14 closures):** the eight non-generator closures as before; G1 `g1_nol` 3 s1, G2 `g2_nol` 0.3 s2,
  G3_full `g3_nol` 3 s1, G3_diag `g3_diag_nol` 3 s1, G4_full `g4_nol` 0.3 s2, G4_diag `g4_diag_nol` 0.3 s2 (all `gen`),
  no "NO-L WORKS" line: STAGE=export can run.
- **No-L against with L, per generator** (seed means, own units, same skip and scaling; script session scratchpad
  `nol_check/peek_nol.jl`), own noise | clean (recorded history):
  - G1: better (CRPS -8 %, ES -9 %, VS -10 %) | equal on CRPS and ES, VS +12 %; coupling 0.27 vs 0.27 | 0.10 vs 0.16.
  - G2: ties (CRPS -4 %, ES -3 %, within 1 sd) | +0.6 %; band-2 spread/err 0.37 vs 0.42 | 0.77 vs 1.03; coupling 0.42 vs
    0.50 | 0.36 vs 0.24.
  - G3_full / G3_diag: better on every score (CRPS -5 % / -7 %, ES -5 % / -8 %, VS -4 % / -7 %) | -4 % / -3 %, but
    underdispersed in bands 2-3 (spread/err 0.71-0.72 vs 0.88-0.94 | 0.77-0.87 vs 0.96-1.24) and the coupling error
    doubles (0.28 / 0.29 vs 0.13 / 0.14 | 0.35 / 0.37 vs 0.17 / 0.25). The two no-L G3 are the same closure in effect
    (scores equal to 0.001; both stop at update 100, so the history choice is never learned).
  - G4_full: ties (+0.8 % CRPS) | +1.3 %; coupling better 0.12 vs 0.18 | 0.17 vs 0.25.
  - G4_diag: slightly worse (CRPS +1.5 %, ES +1.4 %, VS +3 %, about 1-2 sd) | +1.6 %; coupling equal.
  The proper scores prefer no-L G3 while its cross-band coupling is twice as wrong: the scores' weak sensitivity to
  correlation (the energy score's) shows up here.
- Export: a closure is ~160 KB (`StochLSTM_seed1.jld2`); the 1.4 GB closure dirs on Snellius are stage 2's five
  `data_online_tsim100.0_replica<k>.jld2` (276 MB each, 1.34 GiB per closure). 14 coupled closures would add ~19 GiB
  to home; home may go up to its 210 GiB hard limit (Rik, 2026-11-28), ~11 GiB free at 99.47 % of 200: room for about 8
  closures, so most of the stage-2 output must go to scratch.
- Export of the 14 closures (Rik: "Yes, export all 14"): job 29796282 (array 1; `run_stage1.sh` 1f5376ba,
  `cnn_closure_export.jl` b0ce2d7e), output `stage1_own/export_<job>.out`, logs `stage1_own/logs/export_<name>.log`,
  closures `step3/closures/stage1_<name>` (none existed before).
- Export done 2026-11-28 19:53-19:54 (50 s): all 14 exported, every translation check passes (a1, n2 Float32: max 9.8e-05
  / 4.5e-05 of the target sd; the nt closures Float64 <= 4.6e-06; the generators Float64, 10-100 TU with the fit's own
  deviates, <= 2.8e-06); each generator's log says "L = 0: a generator without L". 137-201 KB per closure. Copies on the
  laptop: closures in `step3/closures/stage1_*`, the job output and `logs/export_*.log` in
  `step3/stage1_own_snellius/nolgrid/`. Still to do before the scratch purge (~11 Dec): the 14 selected fits (6-14 MB
  each; the whole `stage1_own` tree is 3.7 GB). Stage 2 has no batch script yet.
- The 14 selected fits copied off scratch (Rik: "Yes, go ahead"): laptop `step3/stage1_own_snellius/fits/<recipe>/wd<w>_s<s>`
  (fits.jld2 + pred.jld2; 6 MB each, the generators 14 MB; 128 MB).

## Stage 2 (built 2026-11-28; laptop and Snellius, uncommitted)

As step 5 ran its closures (`step5_skips.md`, "Runs"). `batch_scripts/run_stage2.sh` (new; LF md5 cc0d13bc), a submitter
run with bash on the login node (sbatch calls only): from `decisions.txt`, one smoke job for all closures
(`smoke_online_lstm.sh`, 0.5 TU), the training hindcast (`run_d6_train_lstm.sh`, array 1-14), and per closure, chained
`afterok` on the smoke and its training-hindcast task, the packed hindcast (`run_d6_packed.sh`, 10 tasks,
`output/D6_stage1_<name>`) and five long runs (`run_online.sh lstm 2 <r>`, into the closure's directory). Every job 1 h
at most (smoke 30 min, hindcast tasks 1 h, long runs 30 min); job ids to `output/TO_LSTM/step3/stage2/jobs.txt`, logs
beside it. `STAGE2_ONLY` runs a subset; it refuses outputs already present; `PLAN=1` lists the 86 submissions (1 smoke,
14 training-hindcast tasks, 140 hindcast tasks, 70 long runs) and submits nothing.
- **Seeds:** the export writes `StochLSTM_seed<s>.jld2` at the stage-1 seed (eight closures have seed 2 or 3), and the
  wrappers assumed seed 1. The drivers already take any seed (`RIKFLOW_DEPLOY_SEED`, or the file as `D6_MODEL`), and
  the random numbers do not depend on it (member seeds `member_seed(k, m)`, replica seeds `Xoshiro(seeds.to + i + 2)`).
  `run_stage2.sh` passes decisions.txt's seed (hindcast: the file; long runs: `RIKFLOW_DEPLOY_SEED`) and requires one
  `StochLSTM_seed` file per closure. `smoke_online_lstm.sh` (56cc79f5), `run_d6_train_lstm.sh` (4d91c960) and
  `tools/smoke_online_check.jl` (0899129b) now take a fit dir holding `StochLSTM_seed1.jld2` (as before) or a single
  `StochLSTM_seed<s>.jld2` (deployed as seed s). Tested on the laptop copies: the rule gives 2 / 3 / 1 for `stage1_a1`
  / `stage1_nt7_main` / `stage1_G1` and 1 for an old closure; `resolve_lstm_model` on the seed-2 file gives seed 2
  and the same name as the directory form; `PLAN=1` locally and on Snellius (the three wrappers there were equal to
  git HEAD before the sync).
- Storage: the long runs (~1.3 GiB per closure) do not fit on home for 14 closures; plan: the 14 closure directories
  to scratch with symlinks in their place before submitting, the hindcasts (~180 MB per closure) on home.
- **Two independent reviews of the plan** (Rik, 2026-11-28: "span 2 tourough review agents that check this plan";
  read-only, laptop copies; scripts in the session scratchpad `review_stage2_A/`, `review_stage2_B/`). Nothing submitted.
  - Whole plan (A): the rules re-derived from the 24 rescore files match select_rules.log and decisions.txt exactly
    (seeds 24/24, loss 4/4, tie 6/6, no-L both bases); every export matches its decision line (run, seed, wd, noise,
    skip; no chain); deployed = scored for every kind (mvg: S0 = S_fit; mvgnt + CRPS head: the refitted diagonal head;
    headcorrnt: learned sds with S_noisy's correlation, the rescore's own-noise history uses that Σ; own target scaling
    checked end to end); the stage-2 plumbing and the seed handling correct. To fix: no storage guard in
    `run_stage2.sh`; the defect rule has no partners for `stage1_*` (`analysis/train_hindcast.jl`: only divergence is
    flagged) and the partners' training hindcasts are not on the laptop, while production starts `afterok` before the
    rule is read; one smoke job for all 14 blocks everything on a single failure and a resubmission is then refused.
    Stale: `run_d6_packed.sh` ("must be the seed-1 FILE"), `run_d6.jl` (median seed); analysis code reading
    `StochLSTM_seed1.jld2` (`plot_paper_secs45.jl` `hist_len_of`, `step3a_extras.jl`) misreads the eight closures at
    seed 2 / 3.
  - Generators (B): **the no-L G3 is an early snapshot of a random start.** Under owntot the injected factor is
    refreshed only at validations (`cnn_mean_fit.jl` 1584, refit 1688), so the first 100 updates ran with the random
    start's covariance (sd ~0.16-0.37 against the deployed own sd 0.79-0.95); the validation is best at update 100 and
    never returns (`g3_nol` s1: 1.813 at 100, 1.855 at 200, 1.86-1.94 to the stop at 8 100; `g3_diag_nol` 1.875, then
    1.93-2.01; checked here from fits.jld2), while `g4_nol` trains to 39 800 and `g1_nol` to 4 900. Its better own-noise
    scores come with 20-35 % less own noise in bands 2-3; own-draws error / noise 1.18-1.34 (LinReg1_nt + MVG 0.98-1.00).
    `g3_nol` and `g3_diag_nol` are the same network (seed 1, same start, 0.4-1.2 % apart per layer; own-draws response
    and noise equal to 3 decimals). G1 without L is LinReg1 plus noise that locks Z and E in each band (three noise
    correlation eigenvalues <= 0.001; Z-E spread / err 0.10-0.17: the clean VS +12 %); part of its own-noise gain comes
    from the anchored history noise never exciting the Z-E mode. Gate 1 and D7's "learns" are empty for no-L (the start
    is random); against skip + MVG (clean CRPS) all six gain: G1 -0.85 %, G2 -60 %, G3 -5.9 %, G4 -50 % / -53 %. Expected
    online: G4_full / G4_diag calibrated (own-draws error / noise 0.95-1.12) and genuinely different; G1, G2 about twice
    too narrow in band 2 (as step 5's C5). L = 0 deployment correct (no Cholesky of L anywhere online; the export's check
    covers forward pass, skip, scaling and draw count, not the history feedback, which is the shared path).
- **The owntot refresh is a mistake; fix built** (Rik, 2026-11-28: "refit them with trainin gnoise resampled every epoch";
  "if this changes the training we will need to refit all noise trained networks"). `cnn_mean_fit.jl` (uncommitted):
  `RIKFLOW_CNN_GEN_TOT_REFRESH=epoch` also refreshes the owntot factor at every epoch's start (stage 1 and refit; default
  `val` unchanged bit for bit), recorded as `tot_refresh` in fits.jld2. Which training it changes: only GEN_HIST =
  owntot, i.e. `g3_full`, `g3_diag`, `g4_full`, `g4_diag` (with L: the factor lagged up to 100 updates behind L and the
  network) and `g3_nol`, `g3_diag_nol`, `g4_nol`, `g4_diag_nol`. Not affected: INNOISE = head (`nt*_crps`, `nt*_es`,
  `nt*_esdn`) reads the head's current factor at every batch (`inj_factor(ps, Linj)`); GEN_HIST = own reads the current L
  at every batch; INNOISE = fixed (`nt*_rmse` chains, `cnn_rmse_nt`) is fixed by design; `g1`, `g2` (and `_nol`) use the
  recorded history. A code review for other mistakes of this kind is running before the refit set is fixed.
- **Code review (C) for mistakes of this kind** (Rik: "span a review agent to catch other of these mistakes"; read-only;
  scratchpad `review_code_C/`). The epoch refresh is correct (every batch not needed; ≤ 10 updates of lag after the
  first epochs) but not wired into `run_stage1.sh`, and `fit1` would silently reuse the old fits (it skips a run dir with
  pred.jld2): new recipe names and a `tot_refresh` check in GEN_RESCORE are needed. Main new finding: **the early stop and
  the wd choice are scored under the model's own current noise** (`fit_gen` `val_data` with `Linj[]` refreshed before
  each validation; INNOISE = head `val_eta(p)` with the current head), so iterates and wds are compared at different
  noise levels and a narrower spread scores better almost regardless of skill on LinReg1_nt (memory gotcha #85: "CRPS
  under own noise rewards shrinking the noise ... early stop on a paired criterion", 2026-11-13; the ESCORE tool keeps a
  common-noise score for this reason, RESCORE / GEN_RESCORE and the stage-1 rules read own noise only). `g3_nol` s1:
  validation 2.170 at the start, 1.8125 at 100, then 1.855-1.906, its own sd already 0.70-0.95 at 100; its own-noise
  penalty (own - clean ES) 0.230-0.238 against `g3_full`'s 0.268-0.294, the size of its rise: consistent with the spread
  growing, not with overfitting; so the epoch refresh alone is unlikely to move G3's stop. Affects the owntot generators
  (G3 strongly, G4 weakly) and the INNOISE = head recipes (`nt*_crps`, `nt*_es`, `nt*_esdn`; `nt1_es` / `nt1_esdn` best
  at 2 500 / 2 600). Also: the tie rule's `|mean| > sd` on three seeds says "both" for identical arms with probability
  1 - sqrt(3/5) = 22.5 % per score (23-53 % over ES, CRPS, VS), how `g3_nol` / `g3_diag_nol` both passed; gate 1 is not
  like for like for any owntot generator (val0 under the start's noise). Checked correct: fresh draws per batch (head,
  own), the refit's lr replay, stage 1 vs refit (starts, targets, noise responses, chain injections, RNG), history
  construction, scalings, the ES / CRPS gradients, rescored vs deployed noise per kind, the online generator path.
- **Decision (Rik, 2026-11-29):** "validationloss should equal the training loss on the validation set" and the training
  loss should have the noise-trained LinReg's minimum, as it does now (the noise is the model's own, a constant to the
  gradient: the LinReg's fixed-point iteration done continuously). The mistake is the early stop comparing validation
  values at different noise levels; fix: **paired early stopping**. "once we switch to paired early stopping the one level
  up comparisons could stay as they are. It is not unfair to reward a narrow noise distribution because it helps
  prediction (given this narrow noise distribution is a fixed point)": the wd, seed, tie and no-L rules stay on own-noise
  scores; reported beside them, own-noise spread / err per selected fit (≈ 1 at a fixed point).

## Refit with paired early stopping (built 2026-11-29; laptop, uncommitted)

- `cnn_mean_fit.jl` (LF md5 bf90c435; was 9556e8e1): `RIKFLOW_CNN_VAL_PAIRED=1`: at each validation the best-so-far
  parameters are scored under the current iterate's noise too (`fit_cnn`, INNOISE = head: `vloss_at(best, ps)` with
  `ps`'s head; `fit_gen`, GEN_HIST = own / owntot: `vloss(best)` after the refresh), and the current iterate replaces them
  only if lower there; patience and lr decay count the same comparison; `hist.valb` keeps the paired value; the stored
  validation loss is the best iterate's own-noise one. Default off: unchanged bit for bit; with a fixed or no noise the
  criteria coincide. Plus `GEN_TOT_REFRESH=epoch` (above); both recorded in fits.jld2 (`val_paired`, `tot_refresh`), and
  GEN_RESCORE refuses a fit whose settings differ from its recipe's. Parse-checked (the tool does not load on the laptop).
- `run_stage1.sh` (md5 05fdbb8f; was 1f5376ba): tree `step3/stage1_paired` (`STAGE1_SUB`). PREFIT, refitted with
  `VAL_PAIRED=1` (owntot also `GEN_TOT_REFRESH=epoch`): `nt1_crps`, `nt7_crps`, `nt1_es`, `nt7_es`, `nt1_esdn`,
  `nt7_esdn`, `cnn_crps_nt` (INNOISE = head; n2's recipe), `g3_full`, `g3_diag`, `g4_full`, `g4_diag`, `g3_nol`,
  `g3_diag_nol`, `g4_nol`, `g4_diag_nol` (15 recipes, 135 grid fits). `STAGE=prep` links every other recipe from
  `step3/stage1_own` (all wd, seeds, chain rounds, logs); NOEXT `rec1_*` only. `STAGE1_ONLY="<rc>:<wd>:<seed> ..."`
  restricts a stage to a test. Tested locally: the recipes get the flags (PREFIT only), PLAN with the smoke filter.
- Plan: (1) smoke `g3_nol` wd 3 s1 and `nt1_es` wd 1 s1 in the new tree (one task), read `hist.val` / `hist.valb` and the
  best update; (2) prep + grid of the 15; then the wd choice, extension, rescore, rules, export, stage 2.
- Note: the architecture search (`step3/arch_own`) chose the network with the same own-noise early stop for its nt and
  generator searches; not redone (a comparison between fits).
- Smoke submitted (Rik: "Yes, submit the smoke"): both files synced to Snellius (LF md5s as above; Snellius had the
  pre-edit 9556e8e1 / 1f5376ba), tree `step3/stage1_paired` -> scratch; job 29814935 (array 1; `STAGE1_SUB=step3/stage1_paired
  STAGE1_ONLY="g3_nol:3:1 nt1_es:1:1" STAGE=grid`), output `stage1_paired/smoke_<job>_1.out`.
- **Smoke result** (2026-11-29 12:05-12:17, 12 min; laptop copies `step3/stage1_paired_snellius/`, the old nt1_es wd1 s1
  fit in `stage1_own_snellius/fits/nt1_es/wd1_s1_old/`):
  - `g3_nol` wd 3 s1: **best update 10 100** (was 100), stop at 18 100 (was 8 100), lr decays at 13 200 / 16 200 (were
    3 200 / 6 200); own-noise validation 1.8651 (was 1.8125, scored under its narrower early noise; `g3_full` with L
    1.9116). At update 100 the start, rescored under the current noise, is at 2.462 (its own-noise value 2.170), so the
    old best was the noise level, not the network. Own-noise sd / error 0.996 0.992 0.772 0.848 0.844 0.894 (old no-L
    bands 2-3 ~0.70-0.74; with L 0.86-0.97): band 2 still narrow, so not fully at the fixed point there; injected / drawn
    sd 1.00; OWNCHECK -6.9 % ES against its start; the refit (10 100 updates) on 10-100 TU: error of the mean / LinReg1_nt's
    1.00-1.02, sd / error 0.82-1.19.
  - `nt1_es` wd 1 s1: identical to the old fit up to update 3 200, where the paired criterion decays the lr earlier (3 200
    against 5 700); best update 9 400 in both, validation 1.9040 against 1.9033 (+0.04 %); refit self-consistent
    (residual under its noise / head sd 1.006-1.051). The head starts at the noise-trained LinReg's Σ, near the fixed
    point, so the moving target barely matters; the generators' random start is where it decided everything.
- Grid of the paired tree (Rik: "Yes, submit"). `run_stage1.sh` (md5 d5df0c79, laptop = Snellius): the first array
  task to start freezes the packing (`logs/tasks_<stage>_<job>.txt`, created by an atomic hard link; tested), since a
  task starting later could find fits done and pack differently. Plan: 135 jobs, 133 not done (the smoke's two done), 5
  tasks. Submitted: prep 29816669 (array 1, links the 17 other recipes from `stage1_own`), grid 29816671 (array 1-5,
  `afterok` on prep), outputs `stage1_paired/{prep,grid}_<job>_<task>.out`; the task that finds every grid fit done runs
  the wd choice (`select_wd_grid.log`, `extend.txt`, `chosen_wd.txt`).
- Grid done 2026-11-29 13:57-14:57: prep linked the 17 recipes (no failure); 132 of the 133 fits done, none failed;
  task 2 hit the 1-hour limit with `g4_full` wd 3 s1 still running (killed, no output), so the wd choice has not run.
  The paired G4 fits run long: `g4_full` 43-58 min, `g4_diag` 29-44 min, `g4_nol` 7-43 min, `g4_diag_nol` 11-56 min (they
  stop 8 000 updates after a later best, and the epoch refresh adds ~12 %). Early read (seed-mean own-noise validation,
  best updates): G3 no-L now trains (best 400-23 600, was 100 in all 18), validation higher (`g3_nol` wd 3 1.858, was
  1.815: the old values were scored at a narrower noise), still below G3 with L (`g3_full` wd 1 1.942, `g3_diag` 0.3
  1.915); `g3_full` stops at 0-200 in 5 of 9 fits (with L its network adds almost nothing at equal noise); `nt1_es`
  seeds 2-3 stop at 0-100 (were 4 300 / 2 500; wd 1 1.967, was 1.944): its old gain was mostly the head shrinking;
  `cnn_crps_nt` at wd 1 / 3 trains to 20-43 k (was 0.5-0.8 k), wd 0.3 unchanged; the LinReg7 recipes and `nt1_crps`,
  `nt1_esdn` barely change.
- **`g4_full` wd 3 seed 1 skipped** (Rik, 2026-11-29: "Yes, skip it"; a deviation decided on the grid's results): it
  cannot change the choice. `g4_full` seed means wd 0.3 0.9910 (0.9785, 0.9782, 1.0162), wd 1 1.0036; wd 3 seeds 2-3
  1.2157, 1.1020, so wd 3 would need seed 1 at 0.655; every G4 fit is >= 0.937 (at wd 3 >= 1.06), the old fit of this
  seed 1.2166. `STAGE1_SKIP` ("<rc>:<wd>:<seed> ..."; default `g4_full:3:1` in the paired tree): dropped from every
  stage's job list (`run_stage1.sh` md5 c4612388), and the wd choice counts that wd with its other seeds, the log
  marking it (`stage1_select.jl` LF md5 bf2636f2; tested: only the paired tree skips). The grid is then complete (293
  jobs, 0 not done); job 29821657 (array 1, nothing to fit) runs the wd choice, output `stage1_paired/wdgrid_<job>_1.out`.
- wd choice of the paired tree (job 29821657, 1 min; laptop copies `step3/stage1_paired_snellius/`). Chosen inside the
  grid: `nt1_crps` 1, `nt1_es` 1, `nt7_es` 1 (was 0.3), `nt1_esdn` 1 (was 0.3), `g3_full` 1, `g3_diag_nol` 1 (was 3 by
  NOEXT), the 17 linked recipes as before. `extend.txt` 9 recipes: to 0.1 `nt7_crps`, `nt7_esdn`, `cnn_crps_nt`,
  `g3_diag`, `g4_full`, `g4_diag`, `g4_nol`, `g4_diag_nol`; to 10 `g3_nol` (wd 3 1.858, wd 1 1.881). `nt1_es` at wd 1:
  seed 1 trains (9 400, 1.904), seeds 2-3 stay at their start (100 / 0, 1.994 / 2.002). The `g4_full` wd 3 line marks
  the skipped seed. Extension plan: 27 fits, 2 tasks.
- **Only the two G3 extensions** (Rik, 2026-11-29: "run only the two G3 extensions"; after "we never found improvement
  with the extension so far"): 0 of 15 extensions won in the second pass and the no-L refits (the first pass's nt1_es to
  10 was a tie, 0.49816 against 0.49821). Not extended (NOEXT, their grid best kept, wd 0.3): `nt7_crps`, `nt7_esdn`,
  `cnn_crps_nt`, `g4_full`, `g4_diag`, `g4_nol`, `g4_diag_nol` -- their wd-0.1 fits in `stage1_own` lost by 11, 9, 5, 6,
  8, 6, 7 %, and LinReg7 / CNN fits barely change with paired early stopping. Extended: `g3_diag` to 0.1 (old margin
  0.7 %, and the G3 fits changed most) and `g3_nol` to 10 (validation falls with wd: 1.911, 1.881, 1.858; never tried).
  `run_stage1.sh` (md5 17f94f92) NOEXT default in the paired tree; `stage1_select.jl` (LF a363d5cf) prints "not extended
  (NOEXT; the reason in run_stage1.sh)"; `extend.txt` trimmed on Snellius (the grid's list kept as `extend_grid.txt`).
  Submitted: ext 29823997 (array 1, 6 fits), output `stage1_paired/ext_<job>_1.out`; the task reruns the wd choice
  (`select_wd_ext.log`, final `chosen_wd.txt`).
- Extension done 2026-11-29 15:54-16:06 (13 min), no failed fit. Both lost: `g3_diag` 0.1 1.9290 against 0.3 1.9145
  (+0.8 %), `g3_nol` 10 1.8786 against 3 1.8578 (+1.1 %): 0 of 17 extensions won since the second pass. **Final weight
  decays of the paired tree** (`chosen_wd.txt`, 30 recipes, `extend.txt` empty): `nt1_crps` 1, `nt7_crps` 0.3 (NOEXT),
  `nt1_es` 1, `nt7_es` 1 (was 0.3), `nt1_esdn` 1 (was 0.3), `nt7_esdn` 0.3 (NOEXT), `cnn_crps_nt` 0.3 (NOEXT), `g3_full`
  1, `g3_diag` 0.3, `g4_full` 0.3 (NOEXT), `g4_diag` 0.3 (NOEXT), `g3_nol` 3, `g3_diag_nol` 1 (was 3), `g4_nol` 0.3
  (NOEXT), `g4_diag_nol` 0.3 (NOEXT); the linked recipes as in `stage1_own`.
- Rescoring and the rules on the paired tree (Rik, 2026-11-30: "submit the rescore on snellius and rules on snellius"):
  job 29870174 (array 1; `run_stage1.sh` 17f94f92, `stage1_select.jl` a363d5cf, `cnn_mean_fit.jl` bf90c435), output
  `stage1_paired/rescore_<job>.out`, scores `stage1_paired/rescore/<recipe>.jld2`, `select_rules.log`, `decisions.txt`.

### Result of the rules, paired tree (2026-11-30, job 29870174, 2.5 min; laptop copies `step3/stage1_paired_snellius/`)

All 24 recipes rescored; the generator rescore accepted every fit's settings; V107 max |diff| 1e-5 over 30 lines; gate 1
passes in all 36 generator seeds. The linked recipes reproduce `stage1_own` exactly (their seed lines identical).
- **Loss rule:** unchanged (cnn_rmse stays; n2 `cnn_crps_nt`; nt crps stays). **Tie rule:** both on both nt bases; G3
  with L both; G4 with L `g4_full` alone; no-L G3 both (`g3_diag_nol` worse under own noise: ES +0.08 to +0.13, now
  genuinely different networks), no-L G4 both. **No-L works** on both bases again (G4: coupling excess negative in every
  seed; ES +0.033, -0.012, -0.009).
- **decisions.txt (14):** a1 `cnn_rmse` 0.3 s2; n2 `cnn_crps_nt` 0.3 s1; nt1_main `nt1_crps` 1 s1; nt7_main `nt7_crps` 0.3
  s3; nt1_corr_i `nt1_es` 1 s1 (was s3; the only seed of three that trains at wd 1); nt1_corr_ii `nt1_esdn` 1 s1 (was 0.3
  s2); nt7_corr_i `nt7_es` 1 s2 (was 0.3 s1); nt7_corr_ii `nt7_esdn` 0.3 s2; G1 `g1_nol` 3 s1; G2 `g2_nol` 0.3 s2;
  G3_full `g3_nol` 3 s1; G3_diag `g3_diag_nol` 1 s3 (was 3 s1); G4_full `g4_nol` 0.3 s2; G4_diag `g4_diag_nol` 0.3 s1
  (was s2).
- **Fixed-point check** (own-noise spread / error per QoI at the chosen seed; script session scratchpad
  `nol_check/peek_paired.jl`): G3_full 1.01 0.99 0.76 0.87 0.85 0.90; G3_diag 1.04 1.03 0.86 0.91 0.84 0.88; G4_full 1.04
  1.03 0.94 0.89 0.93 0.91; G4_diag 1.04 1.05 0.90 0.90 0.88 0.93: near their fixed point, G3_full narrowest in QoI 3.
  G1 (0.45-0.75) and G2 (0.37-0.87) train on the recorded history, so the check does not apply; under own noise they
  stay underdispersed in band 2 (as step 5's C5).
- **No-L against with L, paired** (seed means, own | clean): G3_full own CRPS 3.865 against 4.033 (-4 %), ES -5 %; clean
  equal (3.409 / 3.418); coupling still worse (own 0.264 against 0.133). G3_diag: own CRPS -1 %, coupling equal (0.123 /
  0.118). G4: equal everywhere (own CRPS 2.010 / 2.004, 1.960 / 1.959).
- **The `stage1_own` exports archived** (Rik, 2026-11-30: "Archive old, keep names"): the 14 `closures/stage1_<name>`
  renamed `closures/stage1own_<name>` on Snellius and on the laptop (one `StochLSTM_seed<s>.jld2` each, no run outputs;
  nothing deleted); the paired tree exports under `stage1_<name>`. `run_stage2.sh` (LF md5 470cd94e, synced) now reads
  `step3/stage1_paired/decisions.txt` by default. Export plan: one task (STAGE=export, `STAGE1_SUB=step3/stage1_paired`).
- Export submitted (Rik: "Yes, submit"): job 29870926 (array 1; `cnn_closure_export.jl` b0ce2d7e), 14 closures to
  `closures/stage1_<name>`, output `stage1_paired/export_<job>.out`, logs `stage1_paired/logs/export_<name>.log`.
- Export done 2026-11-30 13:11-13:12 (53 s): all 14 exported, each from its decisions.txt line (recipe, wd, seed, noise,
  skip; the seed also in the file name); every translation check passes (a1, n2 Float32: 9.8e-05 / 4.5e-05 of the
  target sd; nt Float64 <= 3.8e-06; generators Float64 <= 1.8e-06); all six generator logs say L = 0. Laptop copies:
  closures `step3/closures/stage1_*`, the job output and export logs, and the 14 selected fits (128 MB, off scratch) in
  `step3/stage1_paired_snellius/{,logs/,fits/}`. a1, G1, G2 are the same fits as the archived `stage1own_` closures.

## Stage 2, reworked (2026-11-30)

Rik: "stage 2 goes on snellius"; the training hindcasts dropped ("drop them, only keep the smoke test": the paper's
scores come from the full hindcast and the long runs; they served only the defect rule and the working appendix); "what
could save a lot of budget is to first run the longruns and only the full hindcasts if the longruns are not too bad".
`run_stage2.sh` (LF md5 db0c05a7, synced): `STAGE2_PHASE=longrun` (default): per closure one smoke job (0.5 TU) and five
long runs chained `afterok` on it (a failed smoke holds that closure only); refuses a closure directory that is not a
symlink (to scratch; `STAGE2_HOME_OK=1` lifts it), an existing smoke output or long runs. `STAGE2_PHASE=hindcast` with
`STAGE2_ONLY` (required): the packed hindcast of those closures, refused unless all five long runs are there. Tested
locally (both phases, refusals) and `PLAN=1` on Snellius: 14 smokes, 70 long runs.
- Which closures get the full hindcast is decided on the long runs, relatively (Rik, 2026-11-30: "the not too bad is
  about their differences (we might just only run the best ones)"); no fixed threshold.
- Long-run phase submitted (Rik: "Yes, submit"): the 14 closure directories moved to
  `/scratch-shared/<user>/stage2_closures/` with symlinks in their place (nothing deleted; laptop copies exist); smokes
  29871742 (a1), 29871750 (n2), 29871771 (nt1_main), 29871779 (nt7_main), 29871787 (nt1_corr_i), 29871799
  (nt1_corr_ii), 29871809 (nt7_corr_i), 29871817 (nt7_corr_ii), 29871828 (G1), 29871838 (G2), 29871844 (G3_full),
  29871850 (G3_diag), 29871858 (G4_full), 29871864 (G4_diag), each followed by its five long runs (`afterok`); every id
  in `output/TO_LSTM/step3/stage2/jobs.txt`, logs `stage2/{smoke,long}_<name>_*.out`.
- All 14 smokes passed. Long run `nt7_corr_ii` replica 1 (29871818) failed on its node after 1:48 without writing a log
  (exit 1); its other replicas ran normally. Resubmitted after the others were mostly through (Rik: "resubmit that failed
  run now"): 29872912 (`run_online.sh lstm 2 1`, `RIKFLOW_DEPLOY_SEED=2`, the same closure directory).
- Long-run phase done 2026-11-30 (checked 14:31): all 14 closures have five replicas (70 long runs; 84 jobs completed,
  the one node failure above rerun); every run reached 40 000 steps, no error in any log. 19 GiB on scratch
  (`stage2_closures/`).
- Long-run statistics computed on Snellius (Rik: "Compute on Snellius"): job 29873917 (gpu_a100, 30 min limit), output
  `stage2/longrun_stats_<job>.out`: `analysis/longrun_stats.jl` (D pooled and per run, bias, spread-skill, CRPS_100,
  e_100, stable runs) and `analysis/gate_census.jl` (guard share) on the 14 closures (`../TO_LSTM/step3/closures/stage1_<name>`).
  The baselines' long runs are no longer on Snellius; their values are Table 6's.
- Stripped copies for the laptop (Rik: "strip the snapshots on snellius and then copy over the data to the laptop"):
  `strip_fields.jl` rewrites a file in place (the velocity snapshots would be gone), so job 29874066 copies the 70
  replicas to `/scratch-shared/<user>/stage2_stripped/stage1_<name>/` and strips the copies (bit-for-bit check of every
  kept field); the originals with snapshots stay on scratch until its purge. Output `stage2/strip_<job>.out`.
- **Long-run statistics** (job 29873917, 3.4 min; `stage2/longrun_stats_<job>.out`; every closure 5 of 5 runs stable):
  summed KS D pooled (single-run range), mean bias b (%), spread-skill ratio, long-run CRPS, guard share of the steps:
  nt1_main 0.35 (0.23-0.56), -2.3, 1.16, 0.379, 0.00 %; nt7_main 0.43 (0.33-0.68), -4.0, 1.16, 0.376, 0.06 %; G4_diag
  0.43 (0.40-0.50), -3.6, 1.09, 0.357, 0.14 %; G1 0.44 (0.34-0.67), -4.5, 1.22, 0.400, 0.52 %; G3_full 0.48
  (0.35-0.67), -2.6, 1.02, 0.387, 0.00 %; nt1_corr_ii 0.56 (0.39-0.80), -4.5, 1.29, 0.399, 0.74 %; nt1_corr_i 0.57
  (0.47-0.68), -3.0, 1.27, 0.431, 0.51 %; nt7_corr_ii 0.58 (0.42-0.72), -6.4, 1.26, 0.377, 0.38 %; G3_diag 0.70
  (0.58-0.87), -6.2, 1.27, 0.397, 0.31 %; G2 0.78 (0.67-0.93), -6.0, 1.26, 0.444, 0.21 %; G4_full 0.99 (0.92-1.10), -8.6,
  1.24, 0.446, 0.18 %; n2 1.00 (0.77-1.28), -9.8, 1.47, 0.447, 2.28 %; nt7_corr_i 1.53 (1.37-1.74), -13.5, 1.23, 0.620,
  3.38 %; **a1 2.78 (2.65-2.89), -20.9, 1.36, 1.348, 22.4 %** (the old CNN mean model: 0.98, -8.8, guard 0.50 %).
  References (Table 6): lambda = 0 0.84 (0.59-1.01), lambda = 1 0.65, LinReg1_nt 0.76, the old nonlinear term 0.29-0.37,
  the old generator on lambda = 0 0.48.
- Stripping done (29874066, 6.5 min): 70 copies stripped and verified, 19.8 GB freed, 387 MB left. Copied to the laptop:
  `step3/closures/stage1_<name>/data_online_tsim100.0_replica<r>.jld2` (no velocity snapshots, 386 MB); stage-2 job
  logs, `jobs.txt`, the statistics and strip outputs in `step3/stage2_snellius/`. The originals with snapshots stay on
  scratch (`stage2_closures/`) until its purge.
- Snapshots kept for energy spectra (2026-12-04, Rik: "Yes, strip them"): the originals of `stage1_{nt1_main,
  nt7_main, G1, G3_full, G4_diag, rec7_crps}` (five long runs with velocity snapshots each, 8.1 GiB) copied from scratch
  into the cluster's home tree at `step3/closures/stage1_<name>/` (byte-compared; the old links to scratch renamed
  `stage1_<name>.scratchlink`). To make room, the long runs of the older network closures in the home tree (139 files:
  the step-3 `CNN_*_nowd`, the step-4/5 closures, the k1a variants, `k1_head_pl`, the M4-era StochLSTM runs, the R2
  control) were stripped of their snapshots with `strip_fields.jl` (QoI series kept). One job, 5 min: 139 stripped
  (38.9 GB freed), the six copied byte-equal. The stripped runs are also on the laptop (sha256 equal).
- **The CNN mean model trained with the CRPS on the recorded history, coupled too** (Rik, 2026-11-30: "i think we need an
  coupled run of the crps clean trained CNN as well"; a1's CRPS twin, which the loss rule did not pick): `cnn_crps` wd 0.3
  seed 2 (its rescored best), deployed as a1 is, MVG (the run plan's "alternative CRPS + MVG"), closure
  `closures/stage1_a1_crps` (moved to scratch, symlinked, by the export job). Jobs: export 29876316, smoke 29876319
  (`afterok`), long runs 29876320-29876325 (`afterok` on the smoke); in `stage2/jobs.txt`.
  Done: export translation check 9.6e-05 (Float32); smoke PASS; five runs of 40 000 steps (11.0-11.3 min). Statistics
  (job 29879639): **D 1.28 (1.16-1.44), b -10.8 %, spread-skill 1.45, long-run CRPS 0.518, guard 1.48 %**, 5 of 5 stable
  (a1, RMSE: 2.78, -20.9 %, 22.4 %; n2: 1.00, -9.8 %, 2.28 %). Stripped runs and the closure on the laptop
  (`closures/stage1_a1_crps/`), logs in `stage2_snellius/`.
- **Display names** (Rik, 2026-11-30: "display names now"): `nt*_corr_i` -> `nt*_corr_full`, `nt*_corr_ii` ->
  `nt*_corr_diag`; the suffix names the history noise in training (full: correlated draws; diag: the sds only), as for
  `G3/G4_full` / `_diag`; "corr" marks the full head deployed with correlated noise (main: diagonal head, independent
  draws). Same axis online on LinReg7 in both families: correlated training history much worse (nonlinear term D 1.53
  against 0.58, generator 0.99 against 0.43); on LinReg1_nt neutral (0.57 / 0.56) or better for the generator (0.48 /
  0.70). The artefacts (decisions.txt, `closures/stage1_nt*_corr_i/ii`, logs) keep the old names until the hindcasts
  are done.
- **Refitted against learned correlation in the deployed noise of the `_corr` closures** (Rik, 2026-11-30: "we might
  need to verify if this is indeed a good idea or that we better keep the learned ones"). They deploy the learned sds
  with the correlation of `S_noisy` (the refitted network's 1-10 TU residual under the history noise it trained with);
  the energy-score head learned its own full L L'. From the export logs (`stage1_paired_snellius/logs/export_*.log`),
  max |learned correlation - refitted correlation| over all pairs: nt1_corr_full 0.023, nt1_corr_diag 0.032,
  nt7_corr_full 0.010, nt7_corr_diag 0.010, against correlations up to 0.83-0.91; learned sd / residual sd 0.95-1.00.
  The two choices deploy nearly the same Σ, so the choice cannot explain nt7_corr_full's long runs (D 1.53); no online
  test needed.
- **The nonlinear term on the recorded history, coupled** (Rik, 2026-11-30: "I also miss the clean trained nonlinear
  terms"; "train and deploy rec7_crps and rec7_es"; rec1_* not, their networks never left the LinReg1 start). New
  recipe `rec7_es`: as `rec7_crps` with `LOSS=es` (full head, no history noise), in WDR and PREFIT of the paired tree;
  `rec7_crps` and `rec7_es` rescored (deploy `head` / `headcorr`) and their seeds printed by `stage1_select.jl`
  (decisions.txt unchanged: the rules do not cover them); export `head` (learned sds, independent draws) / `headcorr`
  (learned sds with the correlation of the MVG refit; `cnn_closure_export.jl` now reads an energy-score head's sds from
  L L'). `run_stage1.sh` 086361d0, `stage1_select.jl` 08bee81a, `cnn_closure_export.jl` 39a1377f (LF, synced,
  uncommitted). Grid of `rec7_es` (wd {0.3, 1, 3} x 3 seeds): job 29881907 (array 1), output
  `stage1_paired/grid_rec7es_<job>_1.out`; the task reruns the wd choice.
- The same pair on the noise-trained lambda = 0 model (Rik, 2026-11-30: "also do this for the noise trained linreg1"):
  `rec1nt_crps`, `rec1nt_es` (as `rec7_crps` / `rec7_es` with SKIP and the head's start LinReg1_nt), in WDR, PREFIT and
  RESCORED, rescored with `head` / `headcorr`. `run_stage1.sh` f059ce46, `stage1_select.jl` 53355114 (LF, synced).
  Grid (18 fits): job 29882029 (array 1, `STAGE1_ONLY` = its 18 fits, so it cannot pack rec7_es's; 29881907 runs the
  script version stored at its submission, without rec1nt), output `stage1_paired/grid_rec1nt_<job>_1.out`; whichever
  of the two finishes last runs the wd choice over the whole tree.
- Grids done 2026-11-30 16:09-16:23 (rec7_es 14 min, rec1nt 10 min), 27 fits, none failed; the wd choice reran at
  16:23. `rec7_crps` 0.3 (as before); `rec7_es`: 0.3 0.7538, 1 0.7938, 3 0.9911, best updates 35-38 k at 0.3: at the edge,
  `extend.txt` = `rec7_es 0.1`; `rec1nt_crps` 1 (0.3 2.8100, 1 2.7274, 3 2.8764; 33-54 k updates at wd 1) and `rec1nt_es`
  1 (1.3532, 1.3263, 1.3943; 33-41 k): both train on LinReg1_nt, unlike rec1_* on LinReg1 (best update 0).
- `rec7_es` not extended (Rik, 2026-11-30: "Yes, skip and rescore"; rec7_crps's own wd-0.1 fits lost by 19 %): added
  to the paired tree's NOEXT default (`run_stage1.sh` 67bb9c33, synced); `extend.txt` kept as `extend_rec.txt`. Jobs:
  wd choice 29884692 (a grid task with nothing to fit), then rescore + rules 29884693 (`afterok`), outputs
  `stage1_paired/wdrec_<job>_1.out`, `rescore_<job>.out`.
- The wd choice done (`chosen_wd.txt` 33 recipes, `extend.txt` empty). The four rec closures chained behind the queued
  rescore (Rik, 2026-11-30: "we could just chain the export and long runs now"), by `stage2/rec_chain.sh` (on Snellius,
  in the output tree): per recipe an export (`afterok` on the rescore; the seed is the one the rescore's seed rule prints
  in `select_rules.log`; `rec*_crps` exported `head`, `rec*_es` `headcorr`, `skip=LinReg7` / `LinReg1_nt`; the closure
  `closures/stage1_<recipe>` moved to scratch and symlinked), a smoke (`afterok` on the export) and five long runs
  (`afterok` on the smoke; `RIKFLOW_DEPLOY_SEED` read off the exported file). Jobs: rec7_crps export 29886697, smoke
  29886698, long 29886699-29886704; rec7_es 29886705, 29886707, 29886708-29886713; rec1nt_crps 29886714, 29886715,
  29886717-29886721; rec1nt_es 29886723, 29886724, 29886725-29886732; all in `stage2/jobs.txt`.
- **Full hindcasts submitted** (Rik, 2026-11-30: "I think we need hindcasts for all"; "also submit the hindcast runs we
  settled on"; "dont submit the 4 rec hindcasts yet"): `run_stage2.sh STAGE2_PHASE=hindcast` for the 14 of
  decisions.txt, each an array of 10 tasks: a1 29886801, n2 29886810, nt1_main 29886811, nt7_main 29886816, nt1_corr_full
  29886817, nt1_corr_diag 29886818, nt7_corr_full 29886825, nt7_corr_diag 29886826, G1 29886827, G2 29886828, G3_full
  29886829, G3_diag 29886830, G4_full 29886831, G4_diag 29886833; a1_crps 29886842 (`run_d6_packed.sh` directly, seed 2).
  Outputs `output/D6_stage1_<name>/` (home), logs `stage2/d6_<name>_<job>_<task>.out`. The rec hindcasts are held;
  `stage2/rec_d6.sh` (on Snellius, not run) would chain them after their long runs.
- All done by 2026-12-01 (179 jobs completed, none failed). Rescore 29884693: 28 recipes, decisions.txt unchanged (md5
  2973e52c); the rec seeds by the seed rule: `rec7_crps` wd 0.3 seed 3, `rec7_es` 0.3 seed 2, `rec1nt_crps` 1 seed 1,
  `rec1nt_es` 1 seed 1 (the stage-1 validation preview had seed 1 for all four). Their exports pass the translation check
  (Float64, on the skip); `rec7_es`'s learned correlation differs from the MVG's by up to 0.082, `rec1nt_es`'s by 0.015;
  smokes PASS; 5 of 5 long runs each reached 40 000 steps. Hindcasts: 900 of 900 members for each of the 15 closures
  (`output/D6_stage1_<name>/`, ~2.6 GB on home).
- **Hindcasts scored** (2026-12-01, laptop: the 15 copied to `exp_square_HIT/output/D6_stage1_<name>/`, `score_d6.jl
  --compare <closure> analysis/output/D6_LinReg1`; logs and the table in the session scratchpad `hindcast_scores/`; no
  diverged member in any closure). CRPS_0.5 | Delta vs lambda = 0 (%) [90 % CI] | calibrated cells | e_0.5 | CRPS_3:
  a1 0.335 | +51.8 [+43.0, +61.6] | 9 | 0.629 | 0.941; a1_crps 0.262 | +18.6 [+11.7, +26.1] | 19 | 0.524 | 0.486; n2
  0.268 | +21.3 [+12.1, +31.8] | 9 | 0.524 | 0.437; nt1_main 0.236 | +7.0 [+2.3, +11.9] | 14 | 0.454 | 0.380;
  nt1_corr_full 0.240 | +8.8 [+3.9, +13.5] | 7 | 0.465 | 0.415; nt1_corr_diag 0.239 | +8.4 [+2.6, +14.2] | 8 | 0.461 |
  0.402; nt7_main 0.232 | +5.2 [-0.5, +10.5] | 12 | 0.442 | 0.392; nt7_corr_full 0.270 | +22.4 [+14.7, +30.9] | 6 |
  0.538 | 0.582; nt7_corr_diag 0.239 | +8.3 [+3.6, +13.0] | 10 | 0.463 | 0.386; G1 0.249 | +12.8 [+5.2, +20.8] | 12 |
  0.490 | 0.397; G2 0.262 | +18.7 [+9.9, +28.6] | 8 | 0.536 | 0.454; G3_full 0.249 | +12.9 [+7.9, +17.9] | 6 | 0.472 |
  0.418; G3_diag 0.260 | +17.7 [+9.5, +26.5] | 8 | 0.497 | 0.428; G4_full 0.265 | +20.2 [+12.7, +27.2] | 10 | 0.501 |
  0.465; G4_diag 0.245 | +10.9 [+1.9, +20.0] | 7 | 0.476 | 0.361. lambda = 0: 0.221, 28 cells, e_0.5 0.455, CRPS_3 0.390.
  In the trade-off plane (CRPS_0.5 against D) beyond the ridge front: nt1_main, nt7_main, G4_diag, G1, G3_full,
  nt1_corr_full, nt1_corr_diag, nt7_corr_diag; behind: G3_diag, G2, G4_full, n2, a1_crps, nt7_corr_full, a1.
- **Long runs of the nonlinear term on the recorded history** (job 29929079, 3.4 min; 5 of 5 stable each): D (range) |
  b (%) | spread-skill | long-run CRPS | guard (%): rec7_crps 1.62 (1.47-1.95) | -17.3 | 1.27 | 0.644 | 8.87; rec7_es
  2.39 (2.24-2.54) | -20.1 | 1.44 | 0.970 | 15.89; rec1nt_crps 0.90 (0.77-1.13) | -7.3 | 1.33 | 0.431 | 0.31; rec1nt_es
  0.95 (0.79-1.10) | -7.6 | 1.24 | 0.398 | 0.01. Against their noise-trained twins (nt7_main 0.43, nt7_corr_full 1.53,
  nt1_main 0.35, nt1_corr_full 0.57): training with the closure's own noise is what makes the nonlinear term work
  online; on the recorded history both LinReg7 versions collapse toward a1's behaviour (guard 9-16 %), the LinReg1_nt
  ones land near lambda = 0 (0.84) / LinReg1_nt (0.76). Stripped runs (5.66 GB freed on the copies), closures and logs
  on the laptop (`closures/stage1_rec*`, `stage2_snellius/`).
  What rec7_crps's long runs do (2026-12-03, for Fig. res-s4-longrun's third column; scratch scripts drift_check.jl and
  episodes.jl, five runs pooled, against nt7_main): no drift, the mean over 10 TU blocks is -9 to -12 % in the first
  block and -8 to -26 % after, without a trend; the bias is repeated collapses, not a shifted bulk. Above the
  reference's 5th percentile its mean equals the reference's (0.99-1.02 per QoI); 14-23 % of the time is below half the
  reference mean (reference 0-1.4 %; nt7_main 1.0-4.7 %), in 19-30 episodes per run and QoI (an entry below the
  reference's 1st percentile, episodes split by >= 0.5 TU above it; nt7_main 3-20, shallower). The whole spectrum drops
  together (of the steps with Z[16,32] below its reference p1, 88 % have Z[0,6] below its p5), deepest in the small
  scales (lowest 1 TU mean 0.10-0.17 of the reference mean at [16,32], 0.23-0.30 at [0,6]; reference 0.62-0.76), and
  recovers each time, overshooting the reference's range (pooled sd 1.6-2.0 x the reference's).
- Hindcast of `rec1nt_crps` only (Rik, 2026-12-01: "yes, submit the rec1nt_crps hindcast"; the other three rec
  hindcasts not run): to see what own-noise training costs or gains at short leads, paired against nt1_main (same frozen
  model, loss and head; only the training history noise differs; both stable online). Job 29930335 (array 1-10, seed 1),
  output `output/D6_stage1_rec1nt_crps/`; then `score_d6.jl --compare` against D6_LinReg1 and against D6_stage1_nt1_main.
  Result (own members, the clean release's scores/hindcast.jl; 0 diverged): CRPS_0.5 0.225, +2.0 [-3.5, +7.4] % against
  lambda = 0; 26 calibrated cells; e_0.5 0.456; CRPS_3 0.405. Paired against nt1_main: CRPS_0.5 -4.7 [-9.2, -0.3] %,
  calibrated cells +12 [+3, +18], CRPS_3 +6.5 [+2.7, +10.1] %. Trained on the recorded history the term is better at
  short leads and calibration but worse at 3 TU and in the long runs (D 0.90 against 0.35): own-noise training trades
  short-lead skill for the coupled behaviour. Row "noise-trained + CNN term" (no own-noise mark) in tab: summary.
- Hindcast of `rec7_crps` (Rik, 2026-12-07, via the Sec. 7 reading session: "do ask the main session to run the hindcast
  of the regularized mean model with clean history training", then here "Yes, rec7_crps only"; for a Table 6 row):
  job 30323248 (array 1-10, `run_d6_packed.sh`, D6_MODEL `closures/stage1_rec7_crps/StochLSTM_seed3.jld2`, the closure
  in home since 2026-12-04), output `output/D6_stage1_rec7_crps/`, logs `stage2/d6_rec7_crps_<job>_<task>.out`, line
  in `stage2/jobs.txt`. All 10 tasks completed (30-40 min each), 900 members, 0 diverged; copied to the laptop.
  Scored on own members with the clean release's `scores/hindcast.jl` as of 9ee060cd (the version that scored Table 6;
  it reproduces nt7_main's row exactly): CRPS_0.5 0.24484, Delta vs lambda = 0 +10.9 % [+4.1, +17.9], calibrated 22 of
  36 (lambda = 0: 28), e_0.5 0.49605, CRPS_3 0.54830, b_0.5 -5.1 %, b_2.5 -17.4 %. Against nt7_main: CRPS_0.5 +5.4 %
  [-0.9, +12.1], CRPS_3 +0.156 and e_0.5 +0.054 (both resolved worse), calibrated +11 [+3, +19]. Sec. 3.5's front rule:
  its CRPS_0.5 lies between lambda = 1e-2 (LinReg2, 0.23317, pooled D 0.71193) and 0.1 (LinReg11, 0.24646, 0.69405);
  the front D there, 0.69623, is below its whole single-run range (pooled 1.62181, runs 1.47309-1.94973): clearly
  behind, and LinReg2 alone beats it on both axes. Sent to the read-through session for Table 6.
- **The other seeds of the own-noise generators, coupled** (Rik, 2026-12-01: "Do you think we will learn more from
  running also the other seeds coupled?", then "Yes, set it up", "Yes, submit"): is the full / diag inconsistency
  (G3_full D 0.48 vs G3_diag 0.70; G4_full 0.99 vs G4_diag 0.43; the D ranges of the five runs do not overlap, so the
  differences are between networks) seed variance or the recipe? Offline the three seeds of each recipe are within
  0.8-3.7 % of each other (select_rules.log: g4_nol 0.987-1.024, g3_nol 1.838-1.873, g3_diag_nol 1.956-1.974,
  g4_diag_nol 0.982-0.990). The two seeds not deployed, at the recipe's chosen wd (so wd stays a confound between
  G3_full wd 3 and G3_diag wd 1): G3_full_s2/_s3, G3_diag_s1/_s2, G4_full_s1/_s3, G4_diag_s2/_s3. Chain script
  `step3/stage2/seeds_chain.sh` (as rec_chain.sh): per network an export (closure moved to scratch and linked), a smoke
  and five long runs; jobs 29937725-29937811 (stage2/jobs.txt). Long runs only; hindcasts only if they show something.
  All 8 exports pass the translation check (max |deployed - Lux| / target sd <= 1.9e-6), all 8 smokes pass. First
  long-run statistics (job 29938521, `stage2_snellius/longrun_stats_seeds1_29938521.out`; 5 of 5 stable each), D
  (range) | b (%) | SS | guard (%): G3_full s1 (deployed) 0.48 (0.35-0.67) | -2.6 | 1.02 | 0; s2 0.65 (0.56-0.80) |
  -4.1 | 1.14 | 0; s3 0.53 (0.54-0.58) | -4.1 | 1.12 | 0. G3_diag s3 (deployed) 0.70 (0.58-0.87) | -6.2 | 1.27 |
  0.31; s1 0.61 (0.43-0.77) | -5.2 | 1.20 | 0.28. On LinReg° the D gap between full and diag (0.48 vs 0.70) is within
  the seed spread (full 0.48-0.65, diag 0.61-0.70 so far), while b, SS and the guard separate them in every seed (full
  never fires the guard). The other five (job 29939829, `stage2_snellius/longrun_stats_seeds2_29939829.out`; 5 of 5
  stable each): G3_diag s2 0.48 (0.46-0.62) | -0.2 | 1.30 | 0.07; G4_full s2 (deployed) 0.99 (0.92-1.10) | -8.6 | 1.24 |
  0.18; s1 1.25 (1.10-1.39) | -9.7 | 1.23 | 0.35; s3 2.89 (2.72-3.02) | -31.7 | 0.60 | 5.70; G4_diag s1 (deployed) 0.43
  (0.40-0.50) | -3.6 | 1.09 | 0.14; s2 2.25 (1.96-2.72) | -24.4 | 0.83 | 5.13; s3 0.42 (0.28-0.62) | -3.5 | 1.18 | 0.
  **Verdict:** the full / diag inconsistency is seed variance. On LinReg° every seed of both recipes is good (D
  0.48-0.70, b -0.2 to -6.2 %); only the guard separates them (full 0 in all three seeds, diag 0.07-0.31 %). On
  lambda = 1 the seed decides: one seed of each recipe collapses (D 2.25 / 2.89, b -24 / -32 %, SS < 1, guard ~5 %,
  like the CNN mean model on the RMSE); diag has two good seeds (0.42, 0.43), full none below 0.99. Offline the seeds
  were within 0.8-3.7 % of each other, and neither the own-noise loss nor the stage-1 coupling diagnostic ranks the
  collapsed seeds (g4_nol s3: worst loss and highest coupling 0.256; g4_diag_nol s2: middle loss, lowest coupling
  0.120). Generators on LinReg° are robust to the seed, on lambda = 1 they are not.
- **Tie-back to Sec. 5** (2026-12-03, for the read-through session; Rik: "tied back to the 3 points ... appendix
  plots", "Lag one only"; `analysis/tieback_figs.jl`, laptop data only). (a) dQ ACF in the long runs (five runs, gate
  firings + h masked, first 100 steps skipped), lag one per QoI Z/E[0,6], [7,15], [16,32]: record +0.96 +0.74 +0.98
  +0.99 +1.00 +1.00; lambda = 0 +0.91 +0.57 +0.96 +0.98 +0.99 +0.98 (run 4's alternating burst: E[0,6] -0.20, the
  other four +0.76); G1 +0.94 +0.76 +0.99 +0.99 +1.00 +1.00; lambda = 1 +0.43 +0.40 +0.09 +0.09 +0.98 +0.94; lambda =
  1 + AR(2) +0.93 +0.73 +0.95 +0.98 +1.00 +0.99; LinReg1_nt +0.92 +0.50 +0.96 +0.98 +1.00 +0.99; nt1_main +0.93 +0.35
  +0.95 +0.97 +1.00 +0.99. No closure has a negative lag one of dQ. (b) The generators' spread against the level (the
  deployed fits' pred.jld2, paired tree; 10-100 TU of the recorded history; tenths of q*/q_ref with 1-10 TU edges;
  over the frozen model's residual sd on 1-10 TU), highest / lowest tenth: G3_full 1.00 in every QoI (flat); G1 1.01
  (band 1), 1.43-1.57 (bands 2-3); G2 0.94-1.09 (bands 1-2), 1.41-1.71 (band 3); G4_diag 1.14-1.83; against the
  frozen residual 1.41-3.93, the power law 1.40-3.77 and the error of the samples' mean 1.40-3.50. On lambda = 1 the
  generator's mean takes most of LinReg7's residual in band 2 (error of the mean 0.06-0.24 of the constant, samples'
  sd 0.10-0.11 for G2: too wide at low levels, too narrow at high). Redrawn the same day as the spread-skill ratio per
  tenth (samples' sd / rms error of their mean; Rik: a view without the power law, "Yes, redraw"; the first version is
  `tieback_figs.jl scale_levels`), lowest -> highest tenth per QoI: G1 1.07 0.99 1.18 1.12 1.39 1.41 -> 0.72 0.72 0.52
  0.52 0.59 0.59; G3_full 1.25 1.12 2.02 2.05 1.66 1.76 -> 0.81 0.78 0.72 0.82 0.53 0.60; G2 1.03 1.02 1.19 2.04 1.41
  1.21 -> 0.75 0.75 0.42 0.58 0.70 0.60; G4_diag 0.99 1.03 1.65 1.29 1.27 1.37 -> 0.75 0.82 0.81 0.74 0.73 0.64. With
  constant noise (the frozen model's deployed MVG sd / its mean's rms error): LinReg1 1.19 1.10 2.37 2.25 2.19 2.24 ->
  0.79 0.78 0.60 0.61 0.61 0.62; LinReg1_nt 1.36 1.20 2.55 2.65 2.21 2.29 -> 0.87 0.83 0.85 1.01 0.68 0.74; LinReg7
  1.39 1.14 1.77 1.54 1.70 1.85 -> 0.69 0.78 0.70 0.67 0.67 0.69. Every generator falls with the level as constant
  noise does: too wide at low levels, too narrow at high.
  Third version, the same day (Rik: "You could do this on online runs by taking history from them and then sampling
  different noise", "Add both in the same plot, also offline just plot the sread and not the ratio"): the samples' sd
  per tenth, each line over its value at q*/q_ref = 1, offline and ONLINE (`exp_square_HIT/tools/gen_online_spread.jl`:
  the exported generator on its five long runs, every 10th step after 100, history rebuilt as q*^m = q^{m+1} - dQ^m,
  32 draws; check: the runs' dQ standardised by the samples has rms 1.02-1.06, mean within 0.03, all four). Growth
  highest / lowest tenth, offline | online | target (the baseline's residual): G1 1.01-1.57 | 1.01-1.70 | 1.41-3.93;
  G3_full 1.00 | 1.00 | as G1's; G2 0.94-1.71 | 0.92-1.84 | 1.46-2.64; G4_diag 1.14-1.83 | 1.20-2.08 | as G2's. Online
  equals offline within 0.25 (larger, never smaller): the conclusion holds on the closures' own runs.
- **dQ ACF split in two** (2026-12-04, Rik: "Yes, without AR(1)"; `tieback_figs.jl acf`): linear closures
  (figs/tieback_dq_acf.pdf) and networks (figs/tieback_dq_acf_net.pdf). Lag one per QoI Z/E[0,6] Z/E[7,15] Z/E[16,32]:
  record +0.96 +0.74 +0.98 +0.99 +1.00 +1.00; lambda = 0 +0.91 +0.57 +0.96 +0.98 +0.99 +0.98; lambda = 1 +0.43 +0.40
  +0.09 +0.09 +0.98 +0.94; lambda = 1 + AR(2) +0.93 +0.73 +0.95 +0.98 +1.00 +0.99; LinReg^E +0.96 +0.41 +0.98 +0.99
  +1.00 +1.00; LinReg^E + AR(2) +0.96 +0.72 +0.98 +0.99 +1.00 +1.00; LinReg1_nt +0.92 +0.50 +0.96 +0.98 +1.00 +0.99;
  nt1_main +0.93 +0.35 +0.95 +0.97 +1.00 +0.99; nt7_main +0.93 +0.47 +0.96 +0.98 +1.00 +0.99; G1 +0.94 +0.76 +0.99 +0.99
  +1.00 +1.00; G3_full +0.92 +0.53 +0.97 +0.99 +1.00 +1.00.
- **Fig. net-fitrows regenerated** (2026-12-03, `analysis/fitrows_fig.jl`, the fetched cnn_rmse_wd0 / cnn_crps_wd0,
  three-layer network): best update 2000 (RMSE) / 2500-2800 (CRPS); validation there 1.205-1.239 / 0.762-0.779 against
  least squares 1.099 / 0.617, at 100k 2.49-2.60 / 1.91-2.22; fit rows below least squares from 1200-1600 updates, at
  100k 0.024-0.038 against 0.2370.
  With the chosen weight decay added (2026-12-07, Rik: "[add lines for training with weight decay and early stopping?]",
  "Yes, send it"): the search fits `cnn_rmse/wd0.3_s{1,2,3}`, `cnn_crps/wd0.3_s{1,2,3}` (same fit rows, `ls_sse`
  checked), each stopped by the rule (learning rate at its floor, 8000 updates without improvement) after 39.4-49.3k
  updates, best at 31.4-41.3k. Validation: falls to the end, minimum to last +0.1 to +0.7 %; minimum 1.106-1.112 (RMSE)
  / 0.620-0.623 (CRPS), 0.6-1.2 % above least squares. Fit rows: at least squares' level, lowest 0.2345-0.2378 (RMSE) /
  0.2323-0.2379 (CRPS) against 0.2370, i.e. 0.980-1.004 of it: three of six fits end up to 2 % below it.
- **Table net-loss rebuilt on the search fits** (2026-12-07, Rik: "the networks fitted on 1-8.2 / validation score and
  RMSE / for both table and fig", "Yes, drop them"; `analysis/netloss_table.jl`): each network at its best validation
  iterate (`pred1`), seed means; LinReg refitted on the fit rows (the pipeline reproduces the deployed LinReg1 / LinReg7
  to 1e-11 on their own rows 405-3999). Loss units (the run's own target sd; 1-80 / 1-10 TU sd ratio 0.98-1.05). Fit
  RMSE | val RMSE | val CRPS (Gaussian, sd: the head for CRPS-trained nets, else the fit-row residual sd).
  1-8.2 / 8.2-10 TU: LinReg lambda = 0 1.130 | 1.099 | 0.617; lambda = 1 3.012 | 2.947 | 1.658; CNN RMSE wd 0.3 1.140 |
  1.109 | 0.623; CNN CRPS wd 0.3 1.140 | 1.108 | 0.622; wd 0 best iterate: RMSE 1.157 | 1.218 | 0.685, CRPS 1.139 |
  1.342 | 0.772; wd 0 at 100k (from `last`; the other validation score not stored): RMSE 0.534 | 2.537 | --, CRPS 0.475
  | -- | 2.062. 1-64 / 64-80 TU: LinReg lambda = 0 1.143 | 1.205 | 0.666; lambda = 1 1.831 | 1.926 | 1.069; CNN RMSE wd
  0.1 1.151 | 1.218 | 0.673; CNN CRPS wd 0.03 1.144 | 1.219 | 0.673. No seed passes least squares on validation in
  either block (within 0.7-1.3 %); on the fit rows all 1-10 TU seeds are above it, one 1-80 TU seed 0.1 % below.
  Recomputed from `pred1`, the stored validation losses reproduce to 1e-3 (Float32 training).
- **Fig. net-fitrows, left panel in the training loss** (2026-12-07, Rik: "crps training loss for the crps trained models
  and rmse training loss for the rmse trained models", "Yes, rerun them; check if you can do this on the desktop"): the
  twelve 1-10 TU fits rerun on the desktop (build `fitrows_build`, laptop code, `run_fitrows.sh`, 12 in parallel on CPU,
  5-12 min) with the new `RIKFLOW_CNN_FITLOG = 1` (`cnn_mean_fit.jl`: `hist.fit_loss`, the loss on all fit rows, and
  `hist.fit_rms` per QoI, at every validation; no random numbers, outside the gradient). Output
  `step3/fitrows_rerun/<recipe>/wd<w>_s<s>` (desktop shared output; laptop `step3/fitrows_rerun_desktop`, with logs).
  They reproduce the Snellius fits: hist.val and hist.fit within 3e-6 relative over every curve, the same best update,
  stop and update count; the summed fit-row rms at the best iterate equals Table net-loss's fit column. Training loss
  at the best iterate over least squares on the same rows (RMSE 1.1296, CRPS 0.6293 with its fit-row residual sd): wd
  0.3 RMSE 1.007-1.011, CRPS 1.004-1.009 (lowest 1.000-1.010); wd 0 at its best 1.017-1.031 / 1.057-1.081, at 100k
  0.45-0.48 / 0.37-0.39 of it.
- **App. C tables** (2026-12-03, the appendix session; Rik: "Apply all five"). (a) Table skip-offline from the exported
  closures (coupled seeds), `exp_square_HIT/tools/term_owndraws.jl` (new; three paths of each closure's own draws,
  common random numbers, 10-100 TU; per QoI Z/E per band, over LinReg1's recorded-history rms): recorded | noisy |
  fitted noise. LinReg1_nt 1.1/1.1 2.0/2.1 1.1/1.2 | 1.2/1.2 2.6/3.2 1.1/1.3 | 1.2/1.1 2.5/3.1 1.1/1.3 and LinReg7
  1.9/1.1 7.7/11.8 2.0/2.8 | 2.0/1.2 8.9/13.4 2.2/3.0 | 1.8/1.1 7.7/11.1 1.9/2.8 (the check: Table own-draws within
  0.1, path noise); nt1_main 1.1/1.1 1.8/2.2 1.0/1.2 | 1.2/1.1 2.2/3.1 1.1/1.3 | 1.2/1.1 2.1/3.0 1.0/1.2; rec1nt_crps
  1.0/1.0 1.1/1.1 1.0/1.0 | 1.2/1.2 3.4/2.6 1.3/1.9 | 0.9/0.9 1.0/1.0 0.9/0.9; nt7_main 1.1/1.1 1.9/2.6 1.1/1.3 |
  1.3/1.1 2.3/3.5 1.1/1.4 | 1.2/1.1 2.2/3.1 1.0/1.3; rec7_crps 1.0/1.0 1.1/1.1 1.0/1.0 | 1.3/1.2 3.9/2.8 1.4/2.3 |
  0.9/0.9 0.9/1.0 0.9/0.9. Trained on the recorded history the term reaches lambda = 0's error there but meets 3-4x
  its noise in the middle band on its own draws (as LinReg1: 2.6/2.5 against 1.0); trained with its own noise the
  error on the noisy history matches the fitted noise. (b) Table nc-val from the paired tree's rescores (seed means at
  the chosen wd, 8.2-10 TU, under own noise, M = 64; RMSE and CRPS summed over the QoIs, checked): best update | RMSE |
  CRPS: cnn_rmse_nt 6200-21300 | 1.608 | 0.909; cnn_crps_nt 33200-42000 | 1.522 | 0.859; nt1_rmse 0-5800 | 7.314 |
  4.105; nt1_crps 15400-20500 | 7.034 | 3.952; nt7_rmse 26500-33600 | 3.640 | 2.053; nt7_crps 40800-65400 | 3.337 |
  1.880. rec1_crps (stage1_own, clean): best update 0, CRPS 3.497, RMSE 6.283 (the start, LinReg1's); rec1_rmse wd 3:
  best update 100-2000, RMSE 6.282 (start 6.283); its CRPS not on the laptop.
  (c) Table net-loss + net-tend merged (Rik, 2026-12-03: "Yes, fetch them"): pred.jld2 + fits.jld2 of the paired tree's
  cnn_rmse / cnn_crps wd 0.3, cnn_rmse_wd0 / cnn_crps_wd0, tend80_rmse wd 0.1, tend80_crps wd 0.03, seeds 1-3 (36 files,
  113 MB, laptop `step3/stage1_paired_snellius/netloss_fetch/`). Scored as results_LSTMS.md 38d-38f / 38l (scratch
  net_loss.jl: one standardisation, sd(dQ) on 1-10 TU; summed per-QoI RMSE; CRPS of a per-QoI Gaussian fitted to the
  training window's residuals), seed means; fitted on | wd | RMSE training window | 10-100 TU RMSE / CRPS | 80-100 TU
  RMSE / CRPS: LinReg lambda = 0 1-10 | -- | 1.121 | 1.181 / 0.655 | 1.139 / 0.635 (the old values exactly); LinReg
  lambda = 0 1-80 | -- | 1.174 | -- | 1.127 / 0.629 (old exactly); LinReg lambda = 1 1-10 | 2.776 | 2.873 / 1.596 |
  2.761 / 1.541; CNN RMSE 1-10 | 0.3 | 1.136 | 1.244 / 0.681 | 1.185 / 0.653; CNN CRPS 1-10 | 0.3 | 1.134 | 1.248 /
  0.681 | 1.188 / 0.653; CNN RMSE 1-10 | 0, never stopped | 0.694 | 2.389 / 1.470 | 2.146 / 1.344; CNN CRPS 1-10 | 0,
  never stopped | 0.622 | 2.489 / 1.573 | 2.277 / 1.457; CNN RMSE 1-80 | 0.1 | 1.186 | -- | 1.139 / 0.635; CNN CRPS
  1-80 | 0.03 | 1.176 | -- | 1.136 / 0.633. The old conclusions hold for the three-layer network.
- **The generators in Table skip-offline** (2026-12-08, the read-through session; Rik: "Yes, both", to revise 7.6's
  opening on G1 and rest Table skip-offline on a float). Offline first (session scratchpad `g1_trains.jl` / `.log`, the
  paired tree's selected fits): G1 = `g1_nol` wd 3 s1 (no L, random start; the 2026-11-28 review's "G1 s2" was the
  superseded first pass), best update 4 900 of 12 900; on 8.2-10 TU against its start (skip refitted on 1-8.2 TU + its
  MVG, g = 0, same draws) CRPS 3.4761 vs 3.5059 (-0.85 %), ES 1.6629 vs 1.6725 (-0.58 %); error of the mean / in-sample
  LinReg1's 1.02-1.04 (no gain in the mean); sd (rms, 10-100 TU, deployed refit) 0.92 0.93 0.81 0.78 0.91 0.88 of
  lambda = 0's constant sd, CV across rows 0.12 / 0.17-0.19, Z-E correlation per band >= 0.999 (Sigma 0.91-0.94). G2 =
  `g2_nol` wd 0.3 s2, best 36 100: CRPS -59.7 %, ES -56.4 %, error of the mean 0.12-0.87 of LinReg7's. G1 is lambda = 0's
  mean with a reshaped noise. Then the table rows: `term_owndraws.jl` (md5 5bf2ce42, uncommitted) got a generator branch
  (mean of 64 draws, common random numbers on every history; a path's noise one sample minus that mean; noise column the
  rms of that over the rows), three paths, 10-100 TU, per QoI over LinReg1's recorded-history rms; logs session scratchpad
  `owndraws_G{1,2}.log` (7.6 / 7.9 min). The skip rows reproduce the table (LinReg1 exactly; LinReg7 8.9/13.4 vs 9.0/13.3,
  path noise). Recorded | noisy | fitted noise: G1 1.0/1.0 1.0/1.0 1.0/1.0 | 1.2/1.2 1.9/1.9 1.3/1.4 | 0.9/0.9 0.8/0.8
  0.9/0.9; G2 1.0/1.0 1.1/1.2 1.0/1.1 | 1.2/1.2 1.9/2.4 1.2/1.3 | 0.9/0.9 0.8/1.2 1.0/0.9.
- **The own-noise generators on lambda = 0, G5** (Rik, 2026-12-08, via the read-through session: "the generator on the
  plain lambda = 0 mean model (LinReg1, unregularized baseline), trained with its own noise, in two versions like
  G3/G4"; then here "Yes, no extension"). Table 6 has lambda = 1 + generator trained both ways (G2, G4) but on lambda = 0
  only G1; G3 sits on LinReg°. Recipes `g5_nol` (G5_full) and `g5_diag_nol` (G5_diag): `g3_nol` / `g3_diag_nol` with SKIP
  = LinReg1, in their own tree `step3/stage1_g5` (home, not scratch), fitted as the paired tree's PREFIT (paired early
  stopping, epoch refresh), wd {0.3, 1, 3} x seeds 1-3, no extension (NOEXT), the same rescoring and seed rule; the rules
  in that tree: seeds, the tie rule (reported; both run) and the gates -> its decisions.txt (`G5_full`, `G5_diag`, gen,
  skip=LinReg1). `run_stage1.sh` (LF md5 69e1543f; G5TREE), `stage1_select.jl` (6b6e147c; G5), both uncommitted,
  tested on a synthetic tree (wd choice with and without an edge, rules, the chain's seed reads); the paired tree's
  plan unchanged (320 jobs, 0 not done on Snellius). On Snellius the fit tool is bf90c435 (= HEAD, the G3/G4 build); the
  old scripts kept as `run_stage1.sh.bak_67bb9c33`, `stage1_select.jl.bak_53355114`. Chain `stage2/g5_chain.sh` (laptop
  copy `step3/stage2_snellius/g5_chain.sh`, md5 daa96aa7): grid (one task, 18 fits) -> rescore + rules -> per version
  and seed (all three: Table 7) export, smoke and five long runs (closures `closures/stage1_G5_{full,diag}_s<s>`, on
  scratch and linked) -> the packed hindcast of each version's chosen seed (decisions.txt),
  `output/D6_stage1_G5_{full,diag}` (array 1-10, afterok on the version's three exports, so it starts before the long
  runs) -> stripped copies of the 30 long runs (`stage2_stripped/`).
  - **First chain wrong, cancelled** (grid 30379724 ... strip 30380101; Rik: "Yes, cancel and redo"): `run_stage1.sh`
    (4d462146) did not export G5TREE to the parallel fit jobs (`bash -c run_job`), so `recipe_env` failed its tree test
    ("unary operator expected", 18 times in the grid output, twice in the rescore) and every fit ran without
    `VAL_PAIRED=1` and `GEN_TOT_REFRESH=epoch` (log: `GEN_TOT_REFRESH = :val`; G3's: `:epoch`), i.e. as `stage1_own`'s
    G3 no-L fits: best update 0 in 17 of 18 fits (`g5_nol` wd 0.3 s3: 11 200), gate 1 failing for both chosen seeds
    (s2), own-noise sd / error 0.09-0.26. Its hindcasts had started (afterok on the exports only) and were cancelled
    after 2-9 min with the long runs (none started), the smoke and the strip. Outputs renamed, nothing deleted:
    `step3/stage1_g5_nopaired`, `closures/stage1_G5_*_nopaired` (and on scratch), `output/D6_stage1_G5_*_nopaired`,
    `output/smoke_online/stage1_G5_*_nopaired`; a line in `stage2/jobs.txt`. Fixed: G5TREE in the export line (69e1543f);
    tested through the real `xargs` path with a stub julia printing its env: all 18 grid fits and both rescores get
    `VAL_PAIRED=1 GEN_TOT_REFRESH=epoch`, as do the paired tree's g3_nol / g4_diag_nol.
  - **Second chain** (2026-12-08): grid 30384179, rescore 30384180; G5_full s1 export 30384182 / smoke 30384184 / long
    30384185-89, s2 30384190 / 30384192 / 30384193-98, s3 30384199 / 30384200 / 30384201-05, hindcast 30384208; G5_diag
    s1 30384209 / 30384210 / 30384211-15, s2 30384217 / 30384218 / 30384219-23, s3 30384224 / 30384225 / 30384226-30,
    hindcast 30384231; strip 30384232. All in `stage2/jobs.txt`. The two hindcasts cancelled before they started (Rik:
    "Yes, hold them", then, user holds being refused on the cluster, "just cancel them and we will submit them"): they
    are resubmitted once stage 1 is checked (gate 1, best updates of the chosen seeds).
  - **Own-noise training diverges on lambda = 0** (grid 30384179, first 6 of 18 fits, 2026-12-08 14:17-14:23; the fits
    now with `GEN_TOT_REFRESH = :epoch`, no tree-test error): every `g5_diag_nol` fit at wd 1 and 3 trains (best update
    5 500-9 600 / 1 100-1 600) but its own-noise validation ends at 257-277 / 96-102 against 2.78-2.91 at the start,
    already ~100 at 1 000 updates. wd 3 s2: OWNCHECK CRPS +2906 %, energy +2991 % against its start (FAIL); error of the
    mean under own noise 24-27 x the start's; on the recorded history the samples' sd / error of their mean 7.3-9.7 and the
    error of the mean 1.8-2.1 x LinReg1's; injected / drawn noise sd 1.5-1.65; refit, 10-100 TU, error of the sample mean
    2.5-3.4 x LinReg1's, sd / error 4.5-4.8. The loop has no fixed point here: the generator widens, its noise enters the
    history, LinReg1 amplifies it (its noisy-history error, Table skip-offline), and the own-noise loss rewards widening
    further. On LinReg° the same recipe converges (`g3_diag_nol` wd 1 s3: OWNCHECK -5.75 %, sd / error 0.86-1.05).
    Everything after stage 1 cancelled before it started (Rik: "Yes, cancel after stage 1"): exports, smokes, the 30
    long runs and the strip (30384182-30384232); grid and rescore kept, so the offline result is complete.
  - **The grid hit its 1-hour limit** (30384179, 14:11-15:11, TIMEOUT; the rescore 30384180 cancelled by its
    dependency): 11 of 18 fits done; killed with no output: `g5_nol` wd 0.3 s1-3, wd 1 s1-3, `g5_diag_nol` wd 0.3 s3
    (each ran >= 60 min). Own-noise validation (start) of the done fits: `g5_nol` wd 3 14.28 (3.02), 13.48 (2.74),
    13.81 (3.08), best updates 38-60 k, ~5 x the start, wd 3 s2 OWNCHECK CRPS +248 % (FAIL), error of the mean under own
    noise 2.1-4.9 x the start's, sd / error 0.33-0.90, refit 10-100 TU error of the mean 1.4-4.0 x LinReg1's, sd / error
    1.7-2.4; `g5_diag_nol` wd 0.3 s1 3.26 (2.84), s2 618 (2.78); wd 1 and 3 as above (96-277). One fit recovers late:
    `g5_diag_nol` wd 0.3 s1 blows up first (val 312 at 1 k, 576 at 10 k, 102 at 50 k) and settles at 78 600 near a
    self-consistent noise (own-noise sd / error 0.93-0.99, OWNCHECK CRPS -5.4 % PASS, energy +1.6 %), with a mean worse
    than LinReg1's (error of the mean 1.1-2.5 x, band 2 2.0 / 2.5), still above its start on validation (+15 %).
    **Stopped here** (Rik, 2026-12-08: "No, stop here"; the 7 killed fits would need > 1 h): no rerun, no rescore, no
    seed choice, nothing coupled. G5's result is offline only: the 11 finished fits, every one above its start.
- **The other seeds of the generators on the recorded history, coupled** (Rik, 2026-12-08, via the read-through
  session: "long runs of the other two training seeds of the generators trained on the recorded history (G1 on lambda =
  0, G2 on lambda = 1), to see whether their seed spread is smaller than that of the own-noise generators"; here "Yes,
  submit"; for Table 7, no hindcast). As seeds_chain.sh for G3/G4: `stage2/seeds_rec_chain.sh` (laptop copy
  `step3/stage2_snellius/seeds_rec_chain.sh`, md5 cc60355d), the fits of the paired tree at decisions.txt's wd, export
  gen with the recipe's skip, closures `closures/stage1_G{1,2}_s<s>` (scratch, linked). G1 (`g1_nol` wd 3, deployed s1)
  s2: export 30386950, smoke 30386951, long 30386952-56; s3: 30386957, 30386958, 30386959-63. G2 (`g2_nol` wd 0.3,
  deployed s2) s1: 30386964, 30386965, 30386968-72; s3: 30386974, 30386975, 30386977-86. Strip 30386987 (after the 20).
  Reviewed by an agent (dry run with a stub sbatch, every wrap checked): no defect that changes the runs. Same code as
  the deployed G1/G2 runs: the cluster checkout is still at b658def3 (their smokes' `code` line), its one local change
  (`src/ts_lstm.jl`, md5 dc20a77a = the laptop's) dates from 2026-11-27, before them.
  Done 2026-12-08: 4 exports and smokes pass; 20 long runs of 40 000 steps (G2 s3 replica 3, 30386982, requeued by the
  system after 2 min on its node, reran fine); strip 30386987 (20 files, 28 MB per closure). Laptop copies
  `step3/closures/stage1_G{1,2}_s<s>/` (stripped runs, sha256 equal; the exported StochLSTM_seed<s>.jld2), logs in
  `step3/stage2_snellius/`. Statistics on the laptop (`longrun_stats.jl`, `gate_census.jl`; logs session scratchpad
  `lrs_g12_seeds.log`, `gate_g12_seeds.log`; the deployed seeds reproduce Table 7 exactly). D (range) | b (%) | SS |
  long-run CRPS | guard (%), 5 of 5 stable each: **G1** s1 (deployed) 0.44 (0.34-0.67) | -4.5 | 1.22 | 0.400 | 0.52;
  s2 2.20 (1.93-2.43) | -23.0 | 0.98 | 0.805 | 7.51; s3 0.45 (0.28-0.63) | +2.4 | 0.99 | 0.392 | 0. **G2** s2 (deployed)
  0.78 (0.67-0.93) | -6.0 | 1.26 | 0.444 | 0.21; s1 0.58 (0.47-0.72) | -4.9 | 1.54 | 0.377 | 1.63; s3 1.89 (1.59-2.02) |
  -11.2 | 1.57 | 0.728 | 1.00. **Verdict:** training on the recorded history does not narrow the seed spread. On
  lambda = 0 one seed collapses (G1 s2: b -23 %, SS < 1, guard 7.5 %, as G4's collapsed seeds), the other two are as
  good as the deployed one; on lambda = 1 one seed is clearly worse (G2 s3 1.89, b -11 %, SS 1.57: no collapse) and
  one better than the deployed (s1 0.58). Offline the seeds were within 1.6 % (G1: 2.714 / 2.757 / 2.756, the
  collapsing s2 with the lowest coupling error 0.222) and 7.6 % (G2: 1.028 / 0.979 / 1.054, s3 the worst); the seed
  rule's score again does not rank the collapse. Only the generators on LinReg° (G3) are robust to the seed.
- **The other seeds of the nonlinear-term closures, coupled** (Rik, 2026-12-09, via the read-through session: "the best
  nonlinear term closures", as for G1/G2; here "Core + corr, submit"). `stage2/seeds_more_chain.sh` (laptop copy
  `step3/stage2_snellius/seeds_more_chain.sh`, md5 bc8d29dc; general: `<name>:<seed>` arguments, recipe, wd, export noise
  and skip read from decisions.txt, every check before any submission, also on the scratch and smoke names; dry-run
  with a stub sbatch: 29 jobs for the core four, refusals of a deployed seed, an unknown name and a missing fit; cluster
  code b658def3 as before). Closures `closures/stage1_<name>_s<s>` under decisions.txt's names (`nt*_corr_i` = `_full`,
  `_ii` = `_diag`). Jobs (export, smoke, five long runs): nt1_main s2 30422515-21, s3 30422522-29; nt7_main s1
  30422530-36, s2 30422537-43; nt1_corr_i s2 30422544-50, s3 30422551-57; nt1_corr_ii s2 30422558-64, s3 30422565-71;
  nt7_corr_i s1 30422572-80, s3 30422581-87; nt7_corr_ii s1 30422588-94, s3 30422595-609; strip 30422610 (after all
  60). Offline (select_rules.log, the seed rule's own-loss score at the chosen wd): nt1_crps 3.94106 / 3.95831 /
  3.95689 (s1 deployed), nt7_crps 1.88856 / 1.88516 / 1.86704 (s3), nt1_es 1.94472 / 1.96943 / 1.97994 (s1; seeds 2-3
  at their start, best update 100 / 0), nt1_esdn 1.98207 / 1.99346 / 1.99938 (s1), nt7_es 1.02176 / 1.02155 / 1.02306
  (s2), nt7_esdn 0.98032 / 0.97617 / 0.97708 (s2).
  Done 2026-12-09: 12 exports (translation check <= 3.4e-6; nt1_corr_i s3 6.2e-12: its network is exactly zero, s2
  5.5e-8 after its 100 updates), 12 smokes PASS, 60 long runs of 40 000 steps, strip 30422610 (60 files). Laptop
  copies `step3/closures/stage1_<name>_s<s>/` (stripped, sha256 equal; the StochLSTM file), logs in
  `step3/stage2_snellius/`. Statistics on the laptop (session scratchpad `lrs_nt_seeds.log`, `gate_nt_seeds.log`; every
  deployed seed reproduces Table 6 exactly). D (range) | b (%) | SS | guard (%), 5 of 5 stable everywhere:
  nt1_main s1 (deployed) 0.35 (0.23-0.56) | -2.3 | 1.16 | 0.00; s2 0.47 (0.37-0.59) | -2.1 | 1.31 | 0.00; s3 0.40
  (0.33-0.50) | -1.7 | 1.28 | 0.01. nt7_main s3 (deployed) 0.43 (0.33-0.68) | -4.0 | 1.16 | 0.06; s1 0.32 (0.25-0.51) |
  -2.8 | 1.24 | 0.08; s2 0.28 (0.28-0.35) | -1.9 | 1.11 | 0. nt1_corr_full (`nt1_corr_i`) s1 (deployed) 0.57 (0.47-0.68)
  | -3.0 | 1.27 | 0.51; s2 (never left its start) 0.67 (0.48-0.79) | -4.1 | 1.27 | 0.05; s3 (start) 0.66 (0.35-0.83) |
  -4.0 | 1.26 | 0. nt1_corr_diag (`_ii`) s1 (deployed) 0.56 (0.39-0.80) | -4.5 | 1.29 | 0.74; s2 0.55 (0.47-0.75) | -2.9
  | 1.27 | 0.03; s3 0.23 (0.22-0.44) | -0.9 | 1.18 | 0.19. nt7_corr_full (`nt7_corr_i`) s2 (deployed) 1.53 (1.37-1.74) |
  -13.5 | 1.23 | 3.38; s1 1.09 (0.77-1.37) | -9.6 | 1.37 | 3.00; s3 0.72 (0.56-0.88) | -6.5 | 1.03 | 0.00.
  nt7_corr_diag (`_ii`) s2 (deployed) 0.58 (0.42-0.72) | -6.4 | 1.26 | 0.38; s1 0.50 (0.36-0.69) | -3.6 | 1.09 | 0; s3
  1.21 (1.00-1.45) | -11.9 | 1.15 | 1.29. **Verdict:** the main nonlinear terms (diagonal head, independent draws) are
  robust to the seed, like G3 and unlike the generators on lambda = 0 / 1: nt1_main 0.35-0.47, nt7_main 0.28-0.43, no
  seed above b -4 % or guard 0.1 %; on nt7_main the deployed seed is the worst of three (the seed rule's best offline).
  The correlated-draw variants spread more: nt7_corr_full 0.72-1.53, nt7_corr_diag 0.50-1.21 (s3 b -12 %), every seed
  of both behind nt7_main's worst; on LinReg° they overlap with nt1_main (nt1_corr_diag 0.23-0.56, its s3 the best
  nonlinear term of all; nt1_corr_full's trained s1 0.57, its two untrained seeds 0.66-0.67, i.e. LinReg° with
  correlated draws, against LinReg°'s 0.76 with independent ones).
- **The other seeds of the nonlinear terms on the recorded history, coupled** (Rik, 2026-12-09, via the read-through
  session: "the other seeds of the nonlinear terms trained on the recorded history, to complete Table 7"; here "Yes,
  submit"; not rec1_*, never coupled). `seeds_more_chain.sh` (md5 c0897604) now reads `SEEDS_DEC` (another file in
  decisions.txt's format) for closures the rules do not cover: `stage2/rec_decisions.txt` (md5 db2fe846; `rec1nt_crps
  rec1nt_crps 1 1 head skip=LinReg1_nt`, `rec7_crps rec7_crps 0.3 3 head skip=LinReg7`, as rec_chain.sh exported
  them); dry-run with a stub sbatch (refusals of a missing file and the deployed seed; 29 jobs). Offline (select_rules.log,
  seed rule's CRPS at the chosen wd): rec1nt_crps 5.03508 / 5.08450 / 5.06403 (s1 deployed), rec7_crps 2.48772 / 2.45404
  / 2.44673 (s3); every seed trained (best updates rec1nt_crps wd 1 50 800 / 54 300 / 33 400, rec7_crps wd 0.3 44 600 /
  49 300 / 41 400). Jobs (export, smoke, five long runs): rec1nt_crps s2 30426588-613, s3 30426617-24; rec7_crps s1
  30426625-31, s2 30426632-39; strip 30426640.
  Done 2026-12-09: 4 exports (translation check <= 6.4e-6), 4 smokes PASS, 20 long runs of 40 000 steps, strip (20
  files). Laptop copies `step3/closures/stage1_rec{1nt,7}_crps_s<s>/` (stripped, sha256 equal), logs in
  `step3/stage2_snellius/`; statistics on the laptop (session scratchpad `lrs_rec_seeds.log`, `gate_rec_seeds.log`; the
  deployed seeds reproduce Table 6 exactly). D (range) | b (%) | SS | guard (%), 5 of 5 stable each: rec1nt_crps s1
  (deployed) 0.90 (0.77-1.13) | -7.3 | 1.33 | 0.31; s2 1.22 (1.12-1.44) | -3.0 | 1.33 | 0.77; s3 1.08 (0.95-1.28) |
  -6.5 | 1.35 | 0.39. rec7_crps s3 (deployed) 1.62 (1.47-1.95) | -17.3 | 1.27 | 8.87; s1 1.20 (1.07-1.32) | -10.6 | 1.28
  | 0.51; s2 2.04 (1.85-2.25) | -17.3 | 1.39 | 11.15. **Verdict:** trained on the recorded history the nonlinear term is
  worse online in every seed on both frozen models: rec1nt_crps 0.90-1.22 against nt1_main's 0.35-0.47, rec7_crps
  1.20-2.04 against nt7_main's 0.28-0.43; own-noise training wins seed by seed. On LinReg° the deployed seed is the
  best of three; on lambda = 1 two of three seeds collapse toward a1 (b -17 %, guard 9-11 %). Long-run statistics on the laptop (`longrun_stats.jl`
    there reproduces G3_full's 0.48 (0.35-0.67), -2.6, 1.02, 0.387 exactly).
- **Table nc-val on Table net-loss's scale** (2026-12-17/18, review round; Rik's layout, relayed: every row in (a)
  Table net-loss's units on the recorded history and (b) the network's own loss, RMSE and CRPS each; with the RMSE twin of
  `rec1nt_crps`). New: recipe `rec1nt_rmse` (`LOSS=rmse`, recorded history, SKIP LinReg1_nt; in PREFIT and WDR; the wd
  choice knows it; not extended, Rik, 2026-12-18: "we do not extend the weightdecay grid for rec1nt_rmse");
  `STAGE1_RESCORE_ONLY` (STAGE = rescore of the named recipes only, no rules, decisions.txt untouched); the rescoring
  writes `skip_alone` (the frozen model refitted on the fit rows, a term of zero, recorded history, CRPS with its
  fit-row residual sd); `analysis/ncval_table.jl` (every row from the rescore files: per-QoI scores times so / so_dQ, so_dQ
  the CNN mean's target sd, i.e. dQ's sd over 1-10 TU within 0.2 % -- not over the fit rows, 5.5 % off). The rows trained
  with their own noise, from the laptop's paired-tree rescore files, (a) RMSE / CRPS | (b) RMSE / CRPS: cnn_rmse_nt 1.389
  / 0.787 | 1.608 / 0.909; cnn_crps_nt 1.322 / 0.747 | 1.522 / 0.859; nt1_rmse 1.332 / 0.756 | 7.314 / 4.105; nt1_crps
  1.300 / 0.735 | 7.034 / 3.952; nt7_rmse 1.419 / 0.806 | 3.640 / 2.053; nt7_crps 1.321 / 0.747 | 3.337 / 1.880 (the old
  table's values in (b), exactly).
- **Scratch purge** (found 2026-12-18): the paired tree on scratch has lost its rescore files, logs and most fits (left:
  chosen_wd.txt, decisions.txt and 38 fits.jld2, among them rec7_crps s1, s2 and rec1nt_crps s2, s3); the laptop's 24
  rescore files (job 29870174, no rec recipe) are the only ones left. The five recipes on the recorded history refitted at
  their chosen wd with rec1nt_rmse's grid, in a new tree in home, `step3/stage1_ncval` (`STAGE1_SUB`; fitted as PREFIT;
  `run_stage1.sh` 5197b2d8, `stage1_select.jl` ecef0ca5, `cnn_mean_fit.jl` 3baa6a2f, LF, synced, the old ones kept as
  `.bak_<md5>`; Rik, 2026-12-18: "Yes, submit it"): job 30714865 (array 1, 24 fits by `STAGE1_ONLY`), output
  `stage1_ncval/grid_<job>_1.out`. Check: the refits must reproduce the stored validation losses and best updates
  (`select_wd_ext.log` of the second pass; card above): rec1_crps wd 0.3 3.49697 in every seed at update 0; rec1_rmse wd 3
  6.28266 / 6.28080 / 6.28285 at 1300 / 100 / 2000; rec7_rmse wd 0.3 2.51545 / 2.51936 / 2.51955 at 31 900 / 42 300 /
  49 300; rec7_crps wd 0.3 1.40627 / 1.40774 / 1.41115 at 44 600 / 49 300 / 41 400; rec1nt_crps wd 1 seed mean 2.7274 at
  50 800 / 54 300 / 33 400.
  Done 2026-12-18 in 11 min, 24 of 24: every refit reproduces its stored validation loss (to the 4 decimals printed) and
  best update. rec1nt_rmse (validation RMSE loss per seed; best updates): wd 0.3 4.9305 / 4.9596 / 4.9609 (mean 4.9503;
  20 100 / 20 200 / 12 400), **1** 4.8842 / 4.8829 / 4.8864 (mean 4.8845; 39 400 / 49 400 / 41 100), 3 5.1562 / 5.1462
  / 5.1488 (mean 5.1504): wd 1, inside the grid. `stage1_ncval/chosen_wd.txt` written by hand (the wd choice over this
  tree would skip the five single-wd recipes): rec1nt_rmse 1 and the five chosen wd above. Rescore of the six
  (`STAGE1_RESCORE_ONLY`): job 30715246, output `stage1_ncval/rescore_<job>_1.out`, scores `stage1_ncval/rescore/<recipe>.jld2`.
  Done 2026-12-18 (1 min): V107 exact for all 18 seeds; the own-noise CRPS of rec7_crps (2.48772 / 2.45404 / 2.44673) and
  rec1nt_crps (5.03508 / 5.08450 / 5.06403) equal the purged rescore's (above). Laptop copy
  `step3/stage1_ncval_snellius/` (rescore files md5-equal, logs, fits.jld2, the job outputs). **Table nc-val**
  (`analysis/ncval_table.jl`; seed means; (a) Table net-loss's units, recorded history, RMSE / CRPS | (b) own loss RMSE /
  CRPS | best update | wd): cnn_rmse_nt 1.389 / 0.787 | 1.608 / 0.909 | 6200-21300 | 0.3; cnn_crps_nt 1.322 / 0.747 |
  1.522 / 0.859 | 33200-42000 | 0.3; rec1_rmse 1.098 / 0.616 | 6.282 / 3.496 | 100-2000 | 3; rec1_crps 1.098 / 0.616 |
  6.283 / 3.497 | 0 | 0.3; rec1nt_rmse 1.118 / 0.628 | 4.884 / 2.726 | 39400-49400 | 1; rec1nt_crps 1.116 / 0.626 |
  4.880 / 2.727 | 33400-54300 | 1; nt1_rmse 1.332 / 0.756 | 7.314 / 4.105 | 0-5800 | 1; nt1_crps 1.300 / 0.735 | 7.034 /
  3.952 | 15400-20500 | 1; rec7_rmse 1.096 / 0.616 | 2.518 / 1.410 | 31900-49300 | 0.3; rec7_crps 1.095 / 0.615 | 2.516 /
  1.408 | 41400-49300 | 0.3; nt7_rmse 1.419 / 0.806 | 3.640 / 2.053 | 26500-33600 | 1; nt7_crps 1.321 / 0.747 | 3.337 /
  1.880 | 40800-65400 | 0.3. The frozen models alone (refitted on the fit rows as the terms' stage 1, (a)): LinReg1
  1.098 / 0.616, LinReg1_nt 1.333 / 0.748, LinReg7 2.879 / 1.620. Checks: LinReg1 alone equals Table net-loss's lambda =
  0 refit on the same rows exactly (1.09787 / 0.61583); Table net-loss scores 720 validation rows (record columns
  3281-4000), the stage-1 rescoring 719 (to 3999): 1.0991 / 0.6166 there. lambda = 1: Table net-loss's refit
  standardises q on the fitted window, the terms' frozen model (`skip_heldout.jl`) keeps the deployed LinReg7's scaling,
  and a ridge fit depends on it: 2.946 / 1.658 on the 719 rows against 2.879 / 1.620. On the recorded history the
  lambda = 1 + CNN term is the only network below lambda = 0 (1.095-1.096 against 1.098).
- **Table net-loss and Fig. net-fitrows on the fits' own validation rows** (2026-12-18, Rik: "lets make this the same for
  both"): `netloss_table.jl` (`split_rows`) and `fitrows_fig.jl` (`ls_reference`) ran the rows to record column n = b, whose
  target q^{n+1} lies past the window: one validation row more than the networks were validated on (720 / 6320 against
  719 / 6319). Now n <= b - 1: the networks' recomputed validation losses equal their stored ones within 2.7e-7 (before
  9.9e-4, put down to Float32 training; the check is now 1e-5), and Fig. net-fitrows' least squares equals the fits' stored
  `ls_sse` / `ls_crps` (0.2050 / 0.6158). Table net-loss, 1-8.2 / 8.2-10 TU (fit | val RMSE | val CRPS): LinReg lambda = 0
  1.130 | 1.098 | 0.616; lambda = 1 3.012 | 2.946 | 1.658; CNN RMSE wd 0.3 1.140 | 1.108 | 0.622; CNN CRPS wd 0.3 1.140 |
  1.107 | 0.621; wd 0 best iterate RMSE 1.157 | 1.217 | 0.685, CRPS 1.139 | 1.342 | 0.772 (no seed passes least squares,
  0.6-1.3 % above at wd 0.3); 1-64.2 / 64.2-80 TU unchanged at three decimals (LinReg lambda = 0 1.143 | 1.205 | 0.666,
  lambda = 1 1.831 | 1.926 | 1.069, CNN RMSE 1.151 | 1.218 | 0.673, CNN CRPS 1.144 | 1.219 | 0.673). Fig. net-fitrows
  regenerated (`analysis/figures/paper/net_fitrows_curves.pdf`).
- **Table net-loss's lambda = 1 rows in the deployed scaling** (2026-12-18, review round: "Rescore Table C.1's lambda = 1
  row with the deployed scaling"): `netloss_table.jl` refits both LinReg rows in the deployed LinReg1 / LinReg7's scaling
  (`:normal` on q over 1-10 TU), as `skip_heldout.jl` refits the terms' frozen models; before, `:normal` on the fitted
  window. Fit | val RMSE | val CRPS: lambda = 1, 1-8.2 / 8.2-10 TU 2.939 | 2.879 | 1.620 (before 3.012 | 2.946 | 1.658;
  now the terms' frozen LinReg7 of Table nc-val exactly, 2.8792 / 1.6199); 1-64.2 / 64.2-80 TU 1.854 | 1.950 | 1.082
  (before 1.831 | 1.926 | 1.069). lambda = 0 unchanged in both blocks (least squares; checked to 1e-9). The bold and
  "no seed passes least squares" unchanged; Fig. net-fitrows (least squares only) unaffected.

## Checks

- V106: `S_fit` of a fit with INNOISE = fixed, recomputed by RESCORE from the stored network, equals the stored one.
- V107: RESCORE with a fit's OWN validation path reproduces its stored validation loss (RMSE / CRPS losses).
- V108: a chain round's stage-1 injected Σ is its predecessor's `S_fit`, its refit's the predecessor's `S_deploy`.
- Smoke on Snellius before the grid (GATE 1): one short fit per recipe kind, a 2-round chain, RESCORE of each, the
  selection on the smoke outputs.
