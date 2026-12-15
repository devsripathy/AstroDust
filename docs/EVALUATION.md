# Statistical Evaluation and Calibration — AstroDust-Spec

> **Scope disclaimer:** All quantitative benchmarks reported in this document were measured on **synthetic PAH-like spectra** (`origin="synthetic"`). They serve as algorithmic calibration and falsification sanity checks, **not** empirical validation on real astronomical observations. Furthermore, **empirical $p$-values and FDR $q$-values are frequentist tail probabilities under $H_0$, not posterior probabilities of molecular identity**.

---

## 1. Null Uniformity Under $H_0$ (Same-Generator & Independent-Generator)

### 1.1 Same-Generator Null Uniformity (`N_null=2000`, `N_eval=2000`)

- **Seeds:** Null generation `seed=1001` (`N_null=2000`, $p_{\min} = 1/2001 \approx 4.998\times 10^{-4}$); independent evaluation `seed=4040` (`N_eval=2000` `block_shuffle` nulls of `pah_cation_compact_synth`, evaluated with `VectorMatcher("cosine")`).
- **Kolmogorov-Smirnov test vs. $\text{Uniform}(0, 1)$:** `KS = 0.0209`, `p = 0.3438`.
- **Empirical FPR ($\pm 95\%$ CI):** `alpha=0.01: 0.0090 ± 0.0041`, `alpha=0.05: 0.0450 ± 0.0091`, `alpha=0.10: 0.0970 ± 0.0130`.

### 1.2 Independent-Generator Uniformity (`cosine` & `shift_broaden`)

Evaluation inputs drawn from an **independent out-of-family generator** (`seed=8181`, random multi-Lorentzian/Gaussian spectra with random centers in $[3.4, 19.0]\ \mu\text{m}$, widths in $[0.08, 0.45]\ \mu\text{m}$, exponential amplitudes — not `block_shuffle`), calibrated per query against query-matched `synthetic_peaks` nulls (`seed=3000+idx`, including full shift/broadening grid search for `shift_broaden`):

| Matcher | Eval $N$ | Null $N$ | KS Stat | KS $p$-val | FPR @ `0.01` | FPR @ `0.05` | FPR @ `0.10` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `VectorMatcher("cosine")` | `400` | `300` | `0.0625` | `0.0838` | `0.0075 ± 0.0085` | `0.0575 ± 0.0228` | `0.1100 ± 0.0307` |
| `ShiftBroadenMatcher` | `200` | `200` | `0.0568` | `0.5194` | `0.0050 ± 0.0098` | `0.0550 ± 0.0316` | `0.1000 ± 0.0416` |

---

## 2. Multiplicity Feasibility & Hard FDR Control (`N=200` Trials)

Under Benjamini-Yekutieli (`by`) across $M$ library references at level $\alpha$, rank-1 rejection requires:
$$p_{\min} = \frac{1}{1 + N_{\text{null}}} \le \frac{\alpha}{M \cdot H_M}, \qquad H_M = \sum_{j=1}^M \frac{1}{j}$$
At $M=30, N_{\text{null}}=300, \alpha=0.05$, `check_multiplicity_feasibility` flags `is_feasible = False` ($p_{\min} = 0.00332 > \text{thr}_1 = 0.00042$; requires $N_{\text{null}} \ge 2396$), emitting a `UserWarning` in both `calibrate_match_results` and the `astrodust` CLI.

### 2.1 Case 1: 3 Weak Signals ($\text{SNR}=3$) + 27 $H_0$ Nulls ($M=30$, `N=200` trials, `seed=7070`)

| Method | $q=0.05$ Realised FDR | $q=0.05$ TPR | $q=0.10$ Realised FDR | $q=0.10$ TPR |
| :--- | :---: | :---: | :---: | :---: |
| `baseline_BH_300` | `0.0315 ± 0.0130` | `0.6017 ± 0.0576` | `0.0845 ± 0.0201` | `0.8750 ± 0.0326` |
| `baseline_BY_300` *(unfeasible)* | `0.0000 ± 0.0000` | **`0.0000 ± 0.0000`** | `0.0107 ± 0.0082` | `0.0333 ± 0.0245` |
| Fix A: `scaled_BY_2500` | **`0.0125 ± 0.0119`** | `0.4683 ± 0.0518` | `0.0196 ± 0.0108` | `0.6217 ± 0.0496` |
| Fix B: `GPD_BY_300` | **`0.0294 ± 0.0179`** | **`0.6017 ± 0.0485`** | `0.0319 ± 0.0157` | `0.7000 ± 0.0458` |
| Fix B (BH): `GPD_BH_300` | `0.0537 ± 0.0172` | `0.8317 ± 0.0368` | `0.0980 ± 0.0211` | `0.9367 ± 0.0219` |
| Fix C: `maxStat_300` *(Westfall-Young)* | **`0.0208 ± 0.0144`** | `0.5550 ± 0.0452` | `0.0267 ± 0.0134` | `0.7450 ± 0.0396` |

### 2.2 Case 2: Shared-Band PAH Distractors in Pool (`3 weak true + 7 PAH distractors + 20 nulls`)

When 7 non-target PAHs sharing canonical $3.3/6.2/7.7/11.2\ \mu\text{m}$ bands sit inside the hypothesis pool, all $H_0$-based multiplicity methods reject shared-band distractors (`q=0.05`: `FDR = 0.5359–0.7869` across all fixes). Random-shape $H_0$ p-values answer *"is this better than random spectral shape?"*, **not** *"is candidate 1 distinguishable from near-isomer candidate 2?"* — necessitating the margin test below.

---

## 3. Near-Isomer Confusion & Top-1 vs. Top-2 Margin Test (`54`-Entry Stress Library)

Evaluated over $N=40$ off-grid shifted noisy queries per SNR (`seed = 500 + SNR`, `block_shuffle n_null=99`) on the 54-entry near-isomer stress library ($>0.95$ cosine pairs). Fine grid (`dx = 0.02 um`, `shift_step = 0.01 um`, `shift_max = 0.06 um`, query shift in $[-0.02, +0.02]\ \mu\text{m}$) with `compute_top1_margin_test` (`alpha=0.05`, `n_boot=200`):

| SNR | Matcher | Pre True Top-1 | Pre **False Top-1** | Post True Top-1 | Post **False Top-1** | Abstain Rate |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `3.0` | `cosine` | `0.53` | `0.47` | `0.03` | **`0.00`** | `0.97` |
| `3.0` | `shift_broaden` | `0.65` | `0.35` | `0.03` | **`0.00`** | `0.97` |
| `10.0` | `cosine` | `0.42` | `0.57` | `0.07` | `0.15` | `0.78` |
| `10.0` | `shift_broaden` | `0.93` | `0.07` | `0.20` | **`0.00`** | `0.80` |
| `20.0` | `cosine` | `0.72` | `0.28` | `0.33` | `0.10` | `0.57` |
| `20.0` | `shift_broaden` | `0.97` | `0.03` | **`0.53`** | **`0.00`** | `0.47` |

*(On a coarser `dx=0.05 um` grid with shifts $\pm 0.04\ \mu\text{m}$, grid mismatch vs. $\pm 0.025\ \mu\text{m}$ isomers elevated `shift_broaden` pre-margin false top-1 to `0.70` and post-margin to `0.28` at SNR=20, confirming grid step $\le 0.01\ \mu\text{m}$ is required when sub-band shifts exist.)*

---

## 4. Null-Model Default Justification (`N=60` Diverse Observations)

Evaluated with `ShiftBroadenMatcher` across `N=60` observations (`20` borderline pink-noisy NGC 7023 probes at SNR=1.5, `20` shifted white-noisy Orion Bar probes at SNR=1.5, and `20` independent random multi-peak spectra; `seed=9090`, `n_null=399` per model):

| Null Model | Median $q_{95}$ Score | Median Top-1 $p$ | Median Top-1 $q_{\text{BY}}$ | Rejected ($q_{\text{BY}} \le 0.05$) | Rejected ($q_{\text{BH}} \le 0.05$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `random_shift` | `0.3315` | `0.00250` | `0.03675` | `36 / 60 (60.0%)` | `37 / 60 (61.7%)` |
| `block_shuffle` | `0.3057` | `0.00625` | `0.07963` | `24 / 60 (40.0%)` | `33 / 60 (55.0%)` |
| **`synthetic_peaks` (Default)** | **`0.5131`** | **`0.24125`** | **`1.00000`** | **`1 / 60 (1.7%)`** | **`1 / 60 (1.7%)`** |

**Conclusion:** `block_shuffle` and `random_shift` reject `40%–60%` of noisy borderline/non-matching spectra under `ShiftBroadenMatcher`, whereas `synthetic_peaks` matches observed peak statistics and bounds spurious rejections to `1.7%`.

---

## 5. Held-Out Calibration (`ECE`, Brier, Reliability Diagram)

Because p-values are not posterior probabilities ($1-p$ gave `Brier=0.1596, ECE=0.2392`), `ScoreProbabilityCalibrator` maps scores via held-out calibration (`seed=1200/2200`, `N=300`, 300 bootstrap resamples `seed=88`):
- `isotonic`: `Brier = 0.0104`, `ECE = 0.0150` (95% CI `[0.0056, 0.0250]`)
- `platt`: `Brier = 0.0342`, `ECE = 0.1263` (95% CI `[0.1134, 0.1431]`)

---

## 6. Peak Deconvolution Default Profile Confirmation

Default in [fit.py](file:///c:/Users/91984/Documents/dev.Sri/Proj/src/astrodust_spec/peaks/fit.py) and [configs/default.yaml](file:///c:/Users/91984/Documents/dev.Sri/Proj/configs/default.yaml) is **`voigt`** (`min_delta_bic=10.0`, `min_component_separation=max(3*dx, 0.45*K1_fwhm)`): `0/30` false splits on Gaussian peaks, `0/30` on asymmetric PAH peaks with `split_lorentzian`, and `100%` doublet resolution at `0.75 * FWHM` (`SNR=20, 1:1`).
