# Card: ARMA(2,1) noise on the regularized baseline and on LinReg^E, fitted to the residual ACF over 100 lags, opened 2026-11-19

Rik, 2026-11-19: "evaluate an ARMA(2,1) based closure online on the regularized base line and the linregE mean model.
Obviously it needs to be trained on the ACF over 100 lags". Not in the paper's plan; no paper text written.

⚠️ **Motivated post hoc.** Proposed after an offline check (2026-11-19, LinReg7's residual only) found that the
deployed AR(2) (φ1 ≥ 0, φ2 ≤ 0, ACF lags 1–20) misses the slow tails of Z[0,6] and Z[16,32], and that an ARMA(2,1)
fitted to the ACF at lags 1–100 follows them (max |ACF error| on lags 1–20 0.064 / 0.053 vs the AR(2)'s 0.157 / 0.163).
Every coupled score of both partners exists.

🔒 **Once any full-hindcast number of these closures exists, nothing above "Post hoc" changes.**

- [x] Rik decided D1–D4 on the evidence below (2026-11-19, the session's question dialog), each as proposed except D4:
  **D1 θ ≤ 0; D2 the Kalman conditional mean; D3 the bound 0.9999 (the fit as specified); D4 A2 long runs only** (no
  hindcast of A2: its hindcast is predicted to equal the partner's).
- [ ] Rik has seen the card before the full runs.

## Closures

| run | closure (artefact `TO_LRS/<name>`) | the one change | matched partner | sha256 of `LinReg.jld2` |
|---|---|---|---|---|
| A1 | `LinReg7_arma21` | LinReg7's AR(2) noise replaced by a per-QoI ARMA(2,1) fitted on ACF lags 1–100 | `LinReg7_ar2n` (`D6_LinReg7_ar2n`, its 5 long runs; reused) | — |
| A2 | `Splice1_E0x7_arma21` | the same on LinReg^E (λ = 1 on E[0,6] only); **long runs only (D4)** | `Splice1_E0x7_ar2n` (the finalist; its 5 long runs; reused) | — |

Also against LinReg1 (criterion) and, for the KS guard, LinReg7. The mean model is the partner's, byte for byte
(the builder copies `LinReg.jld2` and adds keys). Against the partner two things change together: the MA term and the
fitted lags (100 instead of 20). The AR(2) refitted on lags 1–100 is printed beside each fit to separate them offline
(it is within 0.05 of the deployed φ in every band of both sources, within 0.02 outside LinReg7's middle band).

## Model (scaled units)

q^n = scale_out(c [x^n; 1] + η^n), η^n = μ + z^n, per QoI

    z^n = φ1 z^{n-1} + φ2 z^{n-2} + ξ^n + θ ξ^{n-1},   ξ^n ~ N(0, Σ_ξ)   (Φ, θ diagonal),

one ξ draw per step from the member's stream, as the AR(2) closure (common random numbers with the partner hold: the
draw is the same call at the same point).

- **Fit** (`exp_square_HIT/tools/arma_fit.jl`, `arma21_ls`): per QoI, least squares on the residual ACF at lags 1–100,
  the source's own residual on 1–10 TU (steps 400–4000; as every AR fit). AR part under the AR(2) rule (φ1 ≥ 0,
  φ2 ≤ 0, stationary, poles ≤ the bound of D3); θ in the range of D1. Global search: two grids (φ at 0.02; real pole
  pairs at 0.02, dense near the unit circle; θ dense near ±1), then Nelder–Mead from the 20 best grid points and from
  the AR(2) fitted on the same lags (θ = 0), so the fit is never worse than it.
- **Σ_ξ = D R D**: R the lag-0 correlation of the innovations filtered from the residual (D2's filter, steps past the
  first 100), D matching the ARMA's marginal variance to var(z): σ_ξ² = var(z) / γ0(φ, θ). As the AR(2)'s Σ_ξ.
- **Deployment** (`src/time_series_methods.jl`, `src/ts_noise.jl`): key `ar_theta` (absent: the AR code path,
  unchanged bit for bit). Warm start per D2. The gate zeroes dQ and still advances the state, as for the AR(2).
- With θ ≤ 0 and real poles the ARMA(2,1) is the sum of two AR(1)s exactly when the MA zero −θ lies between the poles
  (§18's "A1A1", fitted there on 20 lags); the LinReg7 fits in Z[0,6], Z[16,32], E[16,32] are of that kind.

## Decisions for Rik

Evidence (session notes `arma21_design_evidence.log`, `arma21_warmstart_check.log`): the GLOBAL least-squares fit on
ACF lags 1–100 for each θ box (`arma21_ls`), fit on 1–10 TU and scored also on 10–100 TU (held out). ⚠️ The offline
check that motivated this card used local fits in the middle band: its θ → +1 in Z[7,15] is not the least-squares
optimum (below). Its Z[0,6], Z[16,32] and E[16,32] fits are the global ones, in every box.

Per band, LinReg7 (max |ACF error| lags 1–20 on 1–10 | 10–100 TU; long-run variance model / residual on 1–10 | 10–100
TU; kernel-weighted power model / data; one-step dispersion, 1 = calibrated, < 1 under-dispersed):

| band | fit (θ ≤ 0 box) | ACF err 1–20 | LRV | kernel power | one-step | the deployed AR(2) |
|---|---|---|---|---|---|---|
| Z[0,6] | poles 0.955, 0.654; θ −0.899 | 0.065 \| 0.052 | 1.74 \| 0.74 | 0.89 | 1.08 | 0.156 \| 0.140; 1.08 \| 0.46; 0.77; 0.75 |
| E[0,6] | = the deployed AR(2) (θ 0) | 0.034 \| 0.024 | 1.05 \| 0.64 | 0.97 | 1.04 | same |
| Z[7,15] | poles 0.993, 0.812; θ −0.989 | 0.140 \| 0.159 | 1.74 \| 1.25 | 0.89 | 2.87 | 0.046 \| 0.089; 0.85 \| 0.61; 0.79; 2.69 |
| E[7,15] | AR(2) on lags 1–100 (θ 0) | 0.013 \| 0.101 | 0.99 \| 0.35 | 0.92 | 2.17 | 0.019 \| 0.107; 0.99 \| 0.35; 0.92; 2.00 |
| Z[16,32] | poles 0.966, 0.669; θ −0.922 | 0.053 \| 0.062 | 0.76 \| 0.83 | 1.07 | 1.26 | 0.164 \| 0.163; 0.45 \| 0.50; 1.19; 0.83 |
| E[16,32] | poles 0.971, 0.724; θ −0.959 | 0.109 \| 0.107 | 1.30 \| 0.68 | 0.95 | 1.62 | 0.082 \| 0.125; 0.87 \| 0.45; 0.81; 1.47 |

- **D1 — θ's range.** With θ free the fit is the same as with θ ≤ 0 in every band of both sources except E[0,6]
  (θ +0.14: same ACF error to 0.005) and LinReg7's E[7,15], where θ goes to +1 for a 0.4 % smaller SSE. θ = +1 removes
  the noise's step-to-step power and makes the closure one-step under-dispersed 100× in variance there (dispersion
  0.01; θ = 0: 2.2), and its warm start then fails (D2).
  - **(a) θ ≤ 0 (proposed).** The MA zero stays on the positive real axis, where it pairs with a pole to make a fast
    decay plus a slow tail (with real poles and −θ between them the ARMA(2,1) is two AR(1)s summed, §18's "A1A1").
  - (b) free (|θ| < 1).
- **D2 — warm start.** The first draw needs ξ^n, which the record does not give.
  - **(a) Kalman conditional mean (proposed):** over the 95 replayed steps with a full history, per QoI, the mean of
    ξ^n given the realised residuals (no `rng`; equal to the inverse filter once converged; bounded as |θ| → 1).
  - (b) inverse filter from ξ = 0; (c) ξ^n = 0.
  - Test (LinReg7, 10–100 TU, ICs every 25 steps, 95-step warm-up; forecast MSE / var(z) at leads 1, 5, 25): (c) makes
    the lead-5 forecast worse than no information (2.3 / 2.7 / 3.2 in Z[0,6] / Z[16,32] / E[16,32]); (a) = (b) where
    the filter has converged (Z[0,6] 0.38 / 0.75 / 1.05, the AR(2)'s 0.38 / 0.76 / 1.07). With θ ≈ +1 (D1 b) the one-step
    error is 11 × the model's variance under (a), 33 × under (b). LinReg^E's Z[0,6] (θ −0.9999, below) is the one band
    where (b) does not converge in 95 steps; (a) leaves v = 0.011 there.
- **D3 — the pole bound.** The 100-lag fit puts a near-unit, nearly cancelled slow pole into LinReg7's Z[7,15] (0.993
  with θ −0.989) and LinReg^E's Z[0,6] (0.997 with θ −0.9999): it trades the short lags for the tail. In Z[7,15] it
  worsens the ACF on lags 1–20 (0.140 vs 0.046; held out 0.159 vs 0.089) and raises the kernel-weighted power toward the
  data's (0.89 vs 0.79) and the long-run variance past it (1.25 of the held-out residual's vs 0.61). A bound of 0.98
  does not remove it there (the pole moves to 0.980, ACF error 0.145, long-run variance 1.01); it changes only LinReg^E's
  Z[0,6] (pole 0.56, long-run variance 0.52 vs 0.22 of the held-out residual's; the white partner 0.53).
  - **(a) 0.9999, the fit as specified (proposed).**
  - (b) 0.98.
- **D4 — LinReg^E.** Its residual is white in the five λ = 0 bands (the deployed AR(2) has |φ| ≤ 0.003 there): the
  ARMA there is white or a near-cancelled pair (Z[0,6] above, E[16,32] pole 0.791 with θ −0.783), and E[0,6] is the
  deployed AR(2). Kernel-weighted power within 0.07 of the partner's in every band. **Expected: A2 ≈ its partner.**
  - **(a) run A2 as A1 (proposed; Rik asked for both):** the expectation is recorded here first.
  - (b) long runs only; (c) offline only, one sentence.

## Offline (Stage 1, built 2026-11-19 on the laptop, `--project=.`, at D1–D3; log `TO_LRS/<name>/build.log`)

`lrs_ar_variant.jl LinReg7 21a`, `lrs_ar_variant.jl Splice1_E0x7 21a`. sha256 of `LinReg.jld2`: A1 `ed693f06…ce6413`,
A2 `2b1ca071…eadba3`. Source keys identical (asserted), + `ar_phi`, `ar_theta`, `ar_sigma_xi`, `ar_provenance`.

- **A1 `LinReg7_arma21`**: the fits of the table above (D1–D3 as proposed). Innovation lag-0 correlation −0.46 … 0.82.
  Full 6×6 kernel, as built, ARMA(Σ_ξ) / white(Σ): 2.75 1.80 3.41 3.56 3.22 3.22 (data / white 2.82 2.97 3.10 3.20 2.74
  2.76; the AR(2) refit on the laptop 2.66 1.88 3.23 3.31 3.05 3.06).
- **A2 `Splice1_E0x7_arma21`**: Z[0,6] pole 0.9967, θ −0.9999 (at the bound; nearly cancelled, ACF ≈ 0 at every lag);
  E[0,6] the deployed AR(2) (0.4512, −0.0468); Z[7,15], E[7,15], Z[16,32] white to |θ| ≤ 0.009 (pole ≈ 0); E[16,32] pole
  0.791, θ −0.783. Full 6×6 kernel ARMA / white 2.14 2.25 2.09 2.09 2.10 2.10 (data / white 2.38 2.38 2.26 2.26 2.25 2.25).
- **Deployment check, both PASS** (`deploy_check_arma`; `RikFlow.LinReg` on the new file, warm-started on the 100 rows
  before step 400, then 200 000 `draw_eta` draws): warm-start state = `arma_filter` to 1.1e-12 / 2.1e-12 (σ_ξ units),
  v identical; v left after the replay A1 ≤ 3.1e-3 (Z[7,15]), A2 0.011 (Z[0,6], θ at −0.9999), else < 4e-5; drawn ACF
  vs fitted on lags 1–100 max |Δ| ≤ 0.017 (A1) / 0.006 (A2); variance / var(z) 0.991–1.014; the draws' innovations
  (the recursion inverted from the warm state) have R to 0.0045 and σ_ξ² to 0.5 %.
- Tests V104 (`test/test_linreg_arma.jl`) 118 pass; with V73, V83, the LSTM-online and hist-noise suites 635 pass
  (laptop, Julia 1.12.7).

## Expected (before any coupled number; at the proposed D1–D3)

- **A1 vs LinReg7_ar2n:** four bands change. The ARMA puts more low-frequency power into Z[0,6], Z[7,15] and E[16,32]
  (kernel-weighted power 0.89 / 0.89 / 0.95 of the data's vs the AR(2)'s 0.77 / 0.79 / 0.81) and less into Z[16,32]
  (1.07 vs 1.19); its long-run variance moves toward the 10–100 TU residual's in Z[0,6] (0.74 vs 0.46 of it), Z[16,32]
  (0.83 vs 0.50) and E[16,32] (0.68 vs 0.45), and past it in Z[7,15] (1.25 vs 0.61). The one-step dispersion in Z[0,6] /
  Z[16,32] goes from 0.75 / 0.83 to 1.08 / 1.26. **Expected verdict vs the partner: no resolved change in CRPS_0.5;
  calibrated count the same or higher at long leads; long-run D within the partner's single-run range (0.55–1.07),
  possibly wider long runs in the large scales. Vs LinReg1: does not improve (as the partner: S fails, C fails on its
  margin).**
- **A2 vs Splice1_E0x7_ar2n:** see D4: no resolved change in any score. Vs LinReg1: as the partner.
- Trade-off plane: both stay where their partners are (LinReg7_ar2n: CRPS_0.5 0.234, D 0.84; Splice1_E0x7_ar2n:
  0.215, 0.62, beyond λ = 0).

## Criterion (paper Sec. 3.7; policy A, lead-wise, K = 90, M = 10; long runs 5 × 100 TU)

- G: KS guard (fails only when all 5 single-run summed KS lie above all 5 of the comparator's).
- S: CRPS_0.5 paired % CI upper < 0. C: calibrated-cell count difference CI > 0 and CRPS_0.5 CI upper < +10 %.
- Verdict: IMPROVES iff G and (S or C); against the partner (it replaces both baselines) and against LinReg1.
- Reported, no clause: CRPS_all, e_0.5, bias, long-run spread–skill, divergences, guard firings (gate census).
- Trade-off plane: CRPS_0.5 against the summed KS distance D. The ridge front runs λ = 0 to 3; λ = 10 lies behind it.
  "Beyond" a ridge setting = better on one axis and no worse on the other; for D a difference counts only when the
  pooled D lies outside that setting's single-run range.
- Not fitted against coupled runs: no offset, no noise knob.

## Runs (the LinReg path, `D6_CLOSURE=lrs`; as round 1)

- Build (laptop, `--project=.`): `julia --startup-file=no --project=. exp_square_HIT/tools/lrs_ar_variant.jl LinReg7 21a`,
  then `Splice1_E0x7 21a`; copy both folders to Snellius (sha256).
- Code: Snellius pulls this commit (src change: the `ar_theta` path).
- Smoke, per closure (pipeline only, never quoted): `D6_MODEL=$PWD/output/TO_LRS/<name>/LinReg.jld2 D6_SMOKE_LEAD=20
  julia --project tools/smoke_d6.jl` in a 10-minute gpu_a100 allocation.
- Training hindcast of A1 and the defect rule against the partner, checked before production:
  `sbatch --array=1 batch_scripts/run_d6_train.sh LinReg7_arma21`; `train_hindcast.jl` (PARTNER lines added).
- Production, gpu_a100 (A1 hindcast and long runs; A2 long runs only): `D6_OUT=$PWD/output/D6_<name> D6_CLOSURE=lrs D6_MODEL=$PWD/output/TO_LRS/<name>/LinReg.jld2
  sbatch batch_scripts/run_d6_packed.sh`; long runs `sbatch -t 00:30:00 batch_scripts/run_online.sh lrsdeploy <name> <r>`,
  r = 1…5.
- Scoring: `score_d6.jl --compare out/D6_<name> out/D6_<partner>` and against `D6_LinReg1` / `D6_LinReg7`;
  `longrun_stats.jl <name> <partner> LinReg7`; `gate_census.jl <name> <partner>`.

## Build and tests

- `exp_square_HIT/tools/arma_fit.jl` (new, stdlib only): the ARMA(2,1) ACF in closed form, the fit, the warm-start
  filter, the one-step dispersion. `lrs_ar_variant.jl`: variant `21a` (`build_arma`), `--dry` (fit and check into a
  temporary folder), the deployment check `deploy_check_arma` (warm start equal to the filter; 200 000 deployed draws
  reproduce the fitted ACF on lags 1–100 within 0.03, var(z) within 3 %, the innovations' R and σ_ξ within 1 %).
- `src/ts_noise.jl` (`ar_advance!` adds θ ξ^{n−1} for a state with `theta`), `src/time_series_methods.jl`
  (`load_ar_residual` reads `ar_theta`; the warm start filters ξ; the fallback zeroes it).
- Tests **V104** (`test/test_linreg_arma.jl`): θ = 0 is the AR file bit for bit (dQ, state, RNG; warm start and
  fallback); draws reproduce the ACF, variance and Σ_ξ; the warm start equals the filter, converged the inverse
  filter; the first step; the gate; malformed `ar_theta` refused; the fit (closed form vs Lyapunov and simulation,
  exact-ACF recovery, the box, the candidates).

## Post hoc

- **2026-11-19, code and artefacts** (Rik: "You commit + push"; "Yes, go ahead" for Snellius): code committed `b658def3`
  (the seven ARMA files) and pushed. Snellius checkout fast-forwarded from `6bf53ed8` to `b658def3`. Its four modified tracked files
  (`4_setup_search.jl`, `d6_lib.jl`, `run_d6.jl`, `src/time_series_methods.jl`) were byte-identical to committed versions and were reset first.
  Its untracked `run_d6_train_hn.sh`, which differs from the committed one only in a comment, was moved aside as `….local_2026-11-11`.
  Both artefact folders copied; sha256 of `LinReg.jld2` and `parameters.jld2` equal on the laptop and Snellius.
- **2026-11-19, submitted** (Rik: "Yes, run them"; "dont chain, just start both"), gpu_a100 at `b658def3`: smoke of both closures
  `tools/smoke_d6.jl` (`D6_CLOSURE=lrs`, `D6_SMOKE_LEAD=20`) **job 29472579**; A1 training hindcast
  `run_d6_train.sh LinReg7_arma21` **job 29472616** (first submitted as 29472580 chained on the smoke; cancelled before it ran
  and resubmitted unchained). ⚠️ Snellius home at 98.0 % of its quota before submission: production needs space first.
- **2026-11-19, smoke PASS (job 29475246)**, both closures: keys, shapes, finiteness, no velocity fields, warm-up dQ
  bit-identical, gate 0/20, `ou_advance` wired through. (The first attempt, 29472579, stopped at once because the
  throwaway `output/D6_smoke` held a LinReg1 member from September. That folder was moved aside as `D6_smoke_old_LinReg1`, and
  each closure's smoke now has its own folder `D6_smoke_<name>`.) Cosmetic: `run_d6.jl` prints "AR(2) residual, phi = …"
  without θ. The file's θ is used, as V104 and the deployment check show.
- **2026-11-19, A1 training hindcast (job 29472616): no defect.** 50 of 50 members, 18:40, 19.9 s/member; copied to the
  laptop with the partner's `D6train_LinReg7_ar2n` (Rik: "Yes, copy them"; sha256 of all 100 files equal).
  `train_hindcast.jl LinReg7_ar2n LinReg7_arma21`: no member diverged; gate 63 of 60 000 forecast steps in 2 members
  (partner 22 in 1). Spread–skill ≤ 0.5 TU, ARMA vs partner: 0.83 / 0.73 (Z[0,6]), 0.63 / 0.62, 0.92 / 0.83, 0.93 / 0.84,
  0.94 / 0.87, 0.93 / 0.86; ratio to the partner 1.13 1.02 1.10 1.11 1.08 1.08 (defect only beyond a factor 2). 0.5–3 TU 1.12–1.34
  (partner 1.12–1.26). Spread / partner's ≤ 0.5 TU 1.08 (0.99 in E[0,6]), error / partner's 0.96–1.00; bias at 2.5 TU
  +2.6 % (partner +4.5 %). In-sample, never quoted. (The script's below-range table then stopped on a missing
  `LinReg1_pl` model on the laptop; not part of the rule.)
- **2026-11-19, production submitted** (Rik: "Submit now"; Snellius home 98.0 % of quota at submission), gpu_a100 at `b658def3`:
  A1 full packed hindcast `D6_OUT=$PWD/output/D6_LinReg7_arma21 D6_CLOSURE=lrs D6_MODEL=…/LinReg7_arma21/LinReg.jld2 sbatch
  batch_scripts/run_d6_packed.sh` → **job 29475569** (10 tasks); long runs `sbatch -t 00:30:00 batch_scripts/run_online.sh
  lrsdeploy <name> <r>`, r = 1…5: A1 **29475571–29475575**, A2 **29475577, 29475579–29475582**.
- **2026-11-20, all production jobs COMPLETED** (hindcast tasks 31–35 min, long runs 11–12 min, every log "Finished after 40000
  time steps", no errors). Copied to the laptop (Rik: "Yes, copy all"): `out/D6_LinReg7_arma21`, the partner's
  `out/D6_LinReg7_ar2n` (900 files each) and the ten long runs; sha256 equal per file (1810 files). The long runs were then
  stripped of their velocity fields (`strip_fields.jl`, 2.83 GB freed). Snellius home at 99.5 % after the runs.
- **2026-11-20, SCORED** (`results_LSTMS.md` §41; logs in the session scratchpad):
  - **A1 vs LinReg7_ar2n: does not improve; resolved WORSE**: CRPS_0.5 +2.6 % [+0.6, +4.6], CRPS_3 +1.2 % [+0.1, +2.4], e_0.5
    +3.2 % [+1.0, +5.2]; calibrated 33 vs 36 (−3 [−6, +2], n.r.); long runs the partner's (D 0.88, 0.61–1.22, vs 0.84,
    0.55–1.07; b −6.8 vs −6.2 %; CRPS_100 0.425 vs 0.419). Against the expectation above ("no resolved change in
    CRPS_0.5"): refuted, in the worse direction. Over ≤ 0.5 TU spread 7–8 % wider (E[0,6] 0.3 %) and mean error 2–6 % larger; r at lead 1000
    1.24–1.29 vs 1.13–1.21.
  - A1 vs LinReg1: does not improve (+8.7 % [+1.6, +15.9]; 33 vs 28 n.r.). Vs LinReg7: improves (−8.8 %, 33 vs 5), as the
    partner. KS guard passes (vs partner, vs LinReg7).
  - **A2 (long runs only) = its partner**: D 0.60 (0.37–0.83) vs 0.62 (0.43–0.78), b −5.3 vs −5.6 %, CRPS_100 0.359 vs 0.360;
    ratio 1.16 vs 1.31; gate 8 vs 101 of 199 500 steps. As expected.
  - Trade-off plane: A1 (0.2399, D 0.88) behind the front and behind its partner; A2 on D at its partner's point (its
    CRPS_0.5 not measured).
