# Statistical Evaluation and Calibration — AstroDust-Spec

> **Scope disclaimer:** All quantitative benchmarks reported in this document were measured on **synthetic PAH-like spectra** (`origin="synthetic"`). They serve as algorithmic calibration and falsification sanity checks, **not** empirical validation on real astronomical observations. Furthermore, **empirical $p$-values and FDR $q$-values are frequentist tail probabilities under $H_0$, not posterior probabilities of molecular identity**.

---

## 1. Null Uniformity Under $H_0$ (`N_null=2000`, `N_eval=2000`)

- **Seeds:** Null generation `seed=1001` (`N_null=2000`, $p_{\min} = 1/2001 \approx 4.998\times 10^{-4}$); independent evaluation `seed=4040` (`N_eval=2000` `block_shuffle` nulls of `pah_cation_compact_synth`, evaluated with `VectorMatcher("cosine")`).
- **Kolmogorov-Smirnov test vs. $\text{Uniform}(0, 1)$:** `KS = 0.0209`, `p = 0.3438` (consistent with uniform $p$-values under $H_0$).

| Nominal $\alpha$ | Empirical FPR ($\pm 95\%$ CI) |
| :---: | :---: |
| `0.01` | `0.0090 ± 0.0041` |
| `0.05` | `0.0450 ± 0.0091` |
| `0.10` | `0.0970 ± 0.0130` |

---

## 2. Hard-Setting Power Curve & Isomer Confusion (`54`-Entry Stress Library)

Earlier single-reference tests (`[target]` alone) gave `power = 1.00` at $\text{SNR} \ge 3$ because no near-isomer competitors were present. When evaluating against the 54-entry stress library (`seed=42`, containing near-isomers with $>0.95$ cosine similarity) over $N=40$ perturbed queries per SNR (`seed = 500 + SNR`, uniform shifts in $[-0.04, +0.04]\ \mu\text{m}$, `n_null=199` per query with `seed = 1001 + trial`):

| SNR | `cosine` $P(p\le 0.05)$ | `cosine` True Top-1 & $p\le 0.05$ | `cosine` False Top-1 & $p\le 0.05$ | `shift_broaden` $P(p\le 0.05)$ | `shift_broaden` True Top-1 & $p\le 0.05$ | `shift_broaden` False Top-1 & $p\le 0.05$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.0` | `1.00` | `0.00` | `0.33` | `1.00` | `0.05` | `0.33` |
| `2.0` | `1.00` | `0.07` | `0.90` | `1.00` | `0.12` | `0.88` |
| `3.0` | `1.00` | `0.07` | `0.93` | `1.00` | `0.23` | `0.78` |
| `5.0` | `1.00` | `0.07` | `0.93` | `1.00` | `0.28` | `0.72` |
| `10.0` | `1.00` | `0.23` | `0.78` | `1.00` | `0.50` | `0.50` |

**Takeaway:** A significant $p$-value ($p \le 0.05$) rejects the *random-shape* null hypothesis $H_0$, **not** competing near-isomers (`50–93%` false top-1 with $p \le 0.05$!). At $\text{SNR}=20$ with off-grid shifts, `shift_broaden` achieves `Top-1 = 0.600 ± 0.220` (`Top-3 = 1.000`, `MRR = 0.800 ± 0.110`).

---

## 3. False Discovery Rate Control (`N=200` Trials, Weak Signals + Correlated False References)

Evaluated over `200` trials (`eval_seed=7070`, `null_seed=1001+trial`, `n_null=300`) with 3 weak true variants ($\text{SNR} = 3.0$), 7 correlated false PAH references (sharing partial band structure), and 20 random `block_shuffle` nulls:

| Nominal $q$ | BH Realised FDR | BH TPR | BY Realised FDR (Default) | BY TPR |
| :---: | :---: | :---: | :---: | :---: |
| `0.05` | `0.2210` *(exceeds nominal)* | `1.000` | **`0.0000`** | `0.000` *(bounded by $p_{\min}=1/301$)* |
| `0.10` | `0.3731` *(exceeds nominal)* | `1.000` | **`0.1482`** | `0.550` |

**Default recommendation (`fdr_method="by"`):** Benjamini-Yekutieli (`by`) is the default because PAH libraries contain correlated near-isomers where Benjamini-Hochberg (`bh`) assumes independence/PRDS and strongly exceeds nominal FDR (`0.221` at `q=0.05`). Both `q_value_by_raw` and `q_value_bh_raw` are always reported. Note that no $p$-value against a random-shape null prevents rejections on partially overlapping non-target PAHs without a domain-matched isomer null.

---

## 4. Reliability Diagrams, ECE (with 95% Bootstrap CIs), and Brier Score

Because frequentist $p$-values are not posterior probabilities ($1 - p$ gave `Brier=0.1596, ECE=0.2392` on balanced synthetic trials), `ScoreProbabilityCalibrator` maps similarity scores to calibrated posterior probabilities on a training split (`seed=1200`, `N=300`) and evaluates on a held-out split (`seed=2200`, `N=300`, `300` bootstrap resamples `seed=88`):

- **`isotonic`:** `Brier = 0.0104`, `ECE = 0.0150` (95% CI `[0.0056, 0.0250]`)
- **`platt`:** `Brier = 0.0342`, `ECE = 0.1263` (95% CI `[0.1134, 0.1431]`)

| Bin | Range | Count (`isotonic`) | Mean Confidence | Empirical Accuracy | Count (`platt`) | Mean Confidence | Empirical Accuracy |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `[0.0, 0.2)` | `143` | `0.001` | `0.000` | `119` | `0.102` | `0.000` |
| `1` | `[0.2, 0.4)` | `1` | `0.313` | `0.000` | `25` | `0.272` | `0.000` |
| `2` | `[0.4, 0.6)` | `4` | `0.495` | `0.000` | `17` | `0.498` | `0.647` |
| `3` | `[0.6, 0.8)` | `0` | `0.700` | `0.000` | `26` | `0.706` | `1.000` |
| `4` | `[0.8, 1.0]` | `152` | `0.974` | `0.987` | `113` | `0.923` | `1.000` |

---

## 5. Null Model Comparison & Default Selection

Tested on a borderline degraded NGC 7023-like probe (`35%` signal + `65%` noise, `seed=555`, top score `0.6194` via `ShiftBroadenMatcher`, `N_null=2000`, `seed=1001`):

| Null Model | `q95` Null Score (NGC 7023) | Borderline Top `p` | Borderline Top `q_by` | Decisions (`q_by <= 0.05`) |
| :--- | :---: | :---: | :---: | :---: |
| `random_shift` | `0.3851` | `0.00050` | `0.00147` | `5 / 6` |
| `block_shuffle` | `0.4439` | `0.00050` | `0.00147` | `5 / 6` |
| **`synthetic_peaks` (Default)** | **`0.5177`** | **`0.01499`** *(30x larger)* | **`0.07346`** | **`0 / 6`** |

**Default justification:** `synthetic_peaks` is the default in `calibrate_match_results` because it is the most conservative against peak-dense chance alignments on borderline noisy observations (`0/6` false rejections vs `5/6` under `block_shuffle`/`random_shift`). `block_shuffle` remains available for exact $H_0$ uniformity tests and fast large-$N$ sweeps.

---

## 6. Peak Deconvolution Default Profile Confirmation

The default peak-fit profile in [fit.py](file:///c:/Users/91984/Documents/dev.Sri/Proj/src/astrodust_spec/peaks/fit.py) and [configs/default.yaml](file:///c:/Users/91984/Documents/dev.Sri/Proj/configs/default.yaml) is **`voigt`** (not `lorentzian`-only), combined with `min_delta_bic=10.0` and `min_component_separation = max(3*dx, 0.45*K1_fwhm)`.

- **Gaussian peak (`seed=200`, `N=30`):** `0/30 (0%)` false splits with default `voigt` (vs. `30/30` if forced to `lorentzian`-only at `SNR~174`).
- **Asymmetric red-winged PAH peak (`seed=200`, `N=30`):** `30/30 (100%)` false splits with symmetric `voigt` $\to$ **`0/30 (0%)`** when selecting asymmetric `profile="split_lorentzian"`.
- **True doublet resolution (`SNR=20, 1:1`):** `0.75 * FWHM` remains `100%` resolved (`0.50 * FWHM` is filtered out by the `0.45 * K1_fwhm` separation guard).
