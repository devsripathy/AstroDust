# Known Limitations and Scope Boundaries

> **Status:** Living document initialized in Step 1. Quantitative ablation limits, calibration residuals, and astronomical benchmark caveats will be expanded in Step 8.

## 1. Validated Physical Regime (Emission Only)

The matchers, peak deconvolution defaults, functional-group priors, and bundled validation benchmarks in **AstroDust-Spec** are currently validated **exclusively on mid-infrared PAH emission features ($3\text{--}20\ \mu\text{m}$)**, benchmarked against synthetic mixtures and published PAH emission trends in **NGC 7023** and the **Orion Bar**. Although the core `Spectrum` model (`spectral_kind: emission | absorbance | transmission`) and YAML configuration (`regime: pah_emission | ice_absorption`) are regime-agnostic by design, **no interstellar ice absorption benchmark (e.g., LIDA ices or YSO absorption spectra) has been validated yet**, and matching performance on solid-state ice absorption profiles remains untested.

## 2. Baseline Subtraction Failure Regimes & Per-Regime Guide

- **Silicate $9.7\ \mu\text{m}$ absorption troughs (`arpls` $\lambda=5\times 10^6$):** On held-out synthetic continua (`seed=101`), `arpls` ($\lambda=5\times 10^6$) performs reliably on smooth thermal and sinusoidal continua (`RMSE = 0.0245–0.0344`, band-ratio errors `1.9–2.6%`), but **degrades severely on spectra containing a sharp $9.7\ \mu\text{m}$ silicate absorption dip** (`RMSE = 0.1318`, integrated PAH flux error `48.9%`, band-ratio errors `20.0%` for `6.2/7.7` and `29.6%` for `11.2/12.7`). High stiffness ($\lambda = 5\times 10^6$) oversmooths the $\sim 1.1\ \mu\text{m}$ negative absorption trough and asymmetric reweighting treats absorption differently from emission.
- **Lorentzian wing absorption into continuum:** Any smooth envelope baseline absorbs overlapping $1/\Delta\lambda^2$ Lorentzian band wings across inter-band regions ($\sim 13.5\%$ integrated flux underestimate on Lorentzian suites vs. $0.17\%$ on Gaussian suites). Band-flux ratios (`6.2/7.7`, `11.2/12.7`) partially cancel this bias (`1.9–2.6%` on smooth continua), though narrow-vs.-broad `band_ratio` normalisations remain sensitive to $\lambda$.

**Per-regime baseline selection guide:**
- *General mid-IR PAH emission (smooth thermal or sinusoidal continuum drift):* **`arpls` (`lam=5e6`)** (lowest RMSE `0.0188–0.0245` across smooth & drifting continua).
- *Steep convex-downward thermal dust continua (power-law/blackbody tails without troughs):* **`rubberband`** (`RMSE = 0.0215`, `6.2/7.7` ratio err `0.1%`) or **`polynomial`** (`deg=3`, `RMSE = 0.0331`).
- *Silicate $9.7\ \mu\text{m}$ / $18\ \mu\text{m}$ absorption-dominated spectra:* **Do not rely on single-pass `arpls`/`polynomial`/`rubberband`**; mask $8.5\text{--}12.0\ \mu\text{m}$ during continuum fitting, reduce $\lambda$, or model dust extinction explicitly (PAHFIT-style).

## 3. Peak Deconvolution Under Line-Shape Misspecification

- **BIC over-splitting on asymmetric or misspecified profiles:** In controlled misspecification experiments ($N=40$ noise trials at $\text{SNR} \sim 30$), fitting a **single asymmetric peak** with symmetric Voigt profiles or a **single Gaussian** with Lorentzian-only profiles caused BIC to falsely select $K \ge 2$ components in **100% (40/40)** of trials. Therefore, multi-component BIC splits on astronomical bands (which exhibit intrinsic anharmonic red wings) must not be interpreted as physical proof of multiple distinct carriers without accounting for profile asymmetry.

## 4. Planned Coverage (To Be Completed Post-Validation)

- Gas-phase / 0 K DFT harmonic vs. hot UV-pumped astronomical fluorescence cascade differences.
- Anharmonic band redshifts, red-winged asymmetry, and temperature-dependent broadening.
- Database coverage bias (PAHdb size/charge/heteroatom distribution vs. astrophysical populations).
- Isomeric and structural degeneracy (similarity scores quantify statistical compatibility, never unique molecular identification).
