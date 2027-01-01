# PLAN-FLUCTCHECK-2027-01-01: pre-registered machine checks of THEORY-FLUCT-2027-01-01

MV2, Munim, Inc. Frozen 2027-01-01 around 16:30 UTC in run folder 20270101T153210Z-mathematics, before the job was
filed and before any of the code had run. The public commit follows MV2's review, and the job may finish first.
The file's run-folder timestamp is the freeze time. The work was done by AI agents working in MV2's
name. Licence: CC BY 4.0 (text), Apache-2.0 (code in `fluct/`).

Job: `fluctcheck-v1` (`fluct/job_fluct.py`, `fluct/fluct.py`, `fluct/test_fluct.py`). It runs on CPU only and
commits nothing. Its output is `results-fluct.json` plus one `VERDICT` line.

## What the job does
1. **Unit tests** (inside the job). These cover kernel normalisation, the exact Gaussian tilt identity on any grid,
   consistency of the rate routines, the Liouville rate for diffusion, the Gaussian-habitat formulas at constant
   speed, and Lemma S on a discretised two-patch example.
2. **Certificates CE1 and CE2** (Theorem D). Rigorous two-sided bounds via Lemma S, in floating point with margins
   of at least 0.1 in log-rate, plus the discretised rates.
3. **Diffusion sweep** (Theorem A). Four habitats (single patch, two patches, quadratic, asymmetric quadratic),
   `c̄ ∈ {0, .5, 1}`, amplitude `{.5, 1, 2}`, half-period `{.1, .5, 2}`, and square or skewed waveforms: 216 cases.
   Exact matrix exponentials of the finite-difference generator (h ≈ 0.05). A violation is
   `Λ_fluct − Λ(c̄) > 5e-4`. The discrete scheme satisfies Theorem A only up to O(h²), so a smaller threshold would
   test the scheme rather than the theorem. For the quadratic habitat the numerical
   difference is compared with Theorem E's lag formula.
4. **IDE Gaussian formulas** (Theorem E, yearly model). Constant speed, two-year alternation, i.i.d. two-point
   shifts and Bouhours–Lewis jitter (20,000 years).
5. **IDE sweep** (Theorems B, C and D, plus open question 1). Seven kernels (Gaussian, Laplace, logistic and
   uniform are log-concave; Cauchy, Student-t3 and bimodal are not). Twelve habitats (four patches, two tents and
   three Gaussians are log-concave; three two-patch habitats are not). Four mean speeds. Two-year and three-year
   alternations and jitter: 2,688 comparisons. A flagged case (`Λ_fluct − Λ(c̄) > tol`) is recomputed at 2× and 4×
   resolution. It is **persistent** only if it stays above tolerance at all three and does not shrink below half.

## Predictions (probabilities frozen now)
| id | prediction | p |
|---|---|---|
| P1 | `TESTS OK` | 0.70 |
| P2 | CE1 `RESCUE_CERTIFIED`, const_upper in [−0.46, −0.44], fluct_lower in [0.43, 0.46] | 0.95 |
| P3 | CE2 `RESCUE_CERTIFIED`, const_upper in [−0.125, −0.110], fluct_lower in [0.095, 0.110] | 0.90 |
| P4 | `thmA_viol=0` (diffusion: no case above the mean-speed rate) | 0.93 |
| P5 | `thmB_viol=0` (Gaussian kernel, every habitat including two patches) | 0.93 |
| P6 | `thmC_viol=0` (log-concave kernel × log-concave habitat) | 0.88 |
| P7 | `exact_rd=PASS` and `exact_ide=PASS` | 0.80 |
| P8 | `fat_help ≥ 1` and `fat_big_help ≥ 1` (fat-tailed or bimodal kernels, rescue possible on habitats that are not tiny) | 0.75 |
| P9 | `laplace_2p_help ≥ 1` (D2 survives at moderate patch widths) | 0.70 |
| P10 | `uniform_viol=0` | 0.80 |

Open question 1 gets no prediction: which other log-concave kernels (logistic, uniform) allow help on two patches.

## Grading rules (frozen)
* A persistent violation in P4, P5 or P6 means: **stop**. Examine the case before anything is published. Either
  the theorem's hypotheses or the code is wrong, and we say so.
* If P2–P6 all hold, the theory note plus `results-fluct.json` go to MV2 as one commit. An article may be proposed
  on the characterisation (Theorem C + D) and the exact penalty (E). It will state that no human expert has checked
  the proofs.
* If `TESTS FAILED`, read the failure, fix it, and re-file as `-v2`. The sweep results of a failed-tests run are
  reported but not graded.
* Brier score over P1–P10 is reported as calibration.
