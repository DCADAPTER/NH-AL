# ABSVR-SSIS on the shared Rastrigin problem

Source: `citations/P33 ABSVR-SSIS.pdf`, Wang et al., *Computer Methods in Applied Mechanics and Engineering* 450 (2026), 118606, DOI 10.1016/j.cma.2025.118606.

These are **adaptations for comparison**, not verified reproductions of the paper. P33 has no Rastrigin example and uses epsilon-insensitive squared-loss BSVR. `ABSVR-SSIS-Epsilon.yaml` uses that loss; `ABSVR-SSIS-LS.yaml` retains the earlier least-squares comparison. The final probability is estimated by importance sampling; subset simulation explores the failure region and does not multiply conditional probabilities.

| Setting | P33 | `ABSVR-SSIS-Epsilon.yaml` | `ABSVR-SSIS-LS.yaml` |
| --- | --- | --- | --- |
| Problem | Six examples, including four-branch; no Rastrigin | Two-dimensional Rastrigin, independent standard normal | Same |
| BSVR loss | Epsilon-insensitive squared | Epsilon-insensitive squared | Least squares |
| Initial design | LHS, `max(12,2d)` | 10-point optimal normal LHD, matching AK-MCS-U | 12-point optimal normal LHD |
| Intermediate probability | `p0 = 0.001` | Same | Same |
| Candidates per level | `100000` | 60000; first-level coordinates use AK-MCS-U's adaptive RNG stream | 100000 |
| Repeated runs | 10 | 100, with AK-MCS-U's base and design seeds | 100 with separate seeds |
| IS size | Not fixed in algorithm | 60000 | Same |
| Initial distribution | Problem-specific | Untruncated standard normal | Same |
| Intermediate stop | Three recent relative prediction errors below `epsilon_tol1`; no numerical value stated | 0.05, implementation choice | Same |
| Final stop | Chebyshev maximum error <=0.001, or three stable estimates (<0.005) and maximum error <=0.1 | Same numerical thresholds | Same |
| Selection | U, FNEIF, H, with pseudo-refit rewards | Same three learning functions and pseudo-refit rewards; reward evaluated on at most 2000 candidates | Same |
| KDE | Botev diffusion KDE | Gaussian KDE with at most 512 centers and 5% normal defensive component | Same |
| High dimension | FORM-assisted reduction when `d>10` | Refused during validation; Rastrigin has `d=2` | Same |
| True-call cap | No universal cap | 600 operational cap; capped results report `converged: false` | Same |

The code keeps the roles separate: `metamodels.bayesian_svr` fits BSVR; `g` evaluates the true limit state; `adaptive_ssis` scores and allocates candidates; `sampling_ssis` performs conditional MCMC and weighted KDE importance sampling; `stop.SSIS` applies the hierarchy. `run_ssis.py` coordinates one or more repetitions and writes `g_calls.jsonl`, `selection.jsonl`, `evaluation.jsonl`, and `summary.json` for each run.

P33 names FNEIF and H but does not print their equations. `adaptive_ssis.py` now uses the folded-normal FNEIF equation cited from Shi et al. (2020) and reproduced in [Wang et al., Eq. 47](https://www.researchgate.net/publication/368494962_An_Efficient_and_Versatile_Kriging-Based_Active_Learning_Method_For_Structural_Reliability_Analysis), and evaluates H as the Gaussian entropy integral over the limit-state interval `threshold +/- 2*sigma` from Lv et al. (2015). The former density-weighted-error and binary-sign-entropy criteria were proxies and are no longer selected. This corrects the learning-function formulas only; the candidate subset used for pseudo-refit rewards and the KDE remain the adaptations shown above.

Each new `evaluation.jsonl` learning row records `training_log`, `model_snapshot`, population and failure counts, fitting/evaluation times, and stop details. At level 1, `pf_surrogate` is ordinary MC on the original normal population. At later conditional levels it is null because their failure fractions are not unconditional probabilities; `conditional_failure_fraction` remains available. The final `phase: final_is` row records the weighted IS estimate and its standard error. `selection.jsonl` also records the chosen candidate's prediction variance and selection time. Runs started before this logging change retain their original rows; those missing fit times and model logs cannot be recovered from the saved JSONL alone.

Check the config without evaluating the true function:

```powershell
.venv\Scripts\python run_ssis.py --config configs/ABSVR-SSIS-LS.yaml --check-config
.venv\Scripts\python run_ssis.py --config configs/ABSVR-SSIS-Epsilon.yaml --check-config
```

Run the 100 repetitions:

```powershell
.venv\Scripts\python run_ssis.py --config configs/ABSVR-SSIS-LS.yaml
.venv\Scripts\python run_ssis.py --config configs/ABSVR-SSIS-Epsilon.yaml
```

The runner requires a new output directory and currently provides the reference SSIS path. It does not implement the project's `--paired` NH comparison or resume. The epsilon model optimizes hyperparameters with Powell and uses the faster L-BFGS-B solver only when its active-set MAP solve fails. The SSIS epsilon config matches AK-MCS-U's initial coordinates and first candidate pool, but conditional MCMC and IS remain essential to SSIS. A 100-repetition run can be costly because it repeatedly fits BSVR and pseudo-refits the portfolio. Small automated runs check execution and file output; they do not validate the published numerical results.

The epsilon configurations allow 1500 Powell evidence evaluations per fit. Their shared inner MAP solver allows 1000 damped active-set steps, then up to 10000 and 50000 L-BFGS-B iterations if needed; certified fits stop earlier.
