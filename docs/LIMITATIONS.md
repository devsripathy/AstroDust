# Known Limitations and Scope Boundaries

> **Status:** Living document initialized in Step 1. Quantitative ablation limits, calibration residuals, and astronomical benchmark caveats will be expanded in Step 8.

## 1. Validated Physical Regime (Emission Only)

The matchers, peak deconvolution defaults, functional-group priors, and bundled validation benchmarks in **AstroDust-Spec** are currently validated **exclusively on mid-infrared PAH emission features ($3\text{--}20\ \mu\text{m}$)**, benchmarked against synthetic mixtures and published PAH emission trends in **NGC 7023** and the **Orion Bar**. Although the core `Spectrum` model (`spectral_kind: emission | absorbance | transmission`) and YAML configuration (`regime: pah_emission | ice_absorption`) are regime-agnostic by design, **no interstellar ice absorption benchmark (e.g., LIDA ices or YSO absorption spectra) has been validated yet**, and matching performance on solid-state ice absorption profiles remains untested.

## 2. Baseline Subtraction Failure Regimes

- **Silicate $9.7\ \mu\text{m}$ absorption troughs (`arpls` $\lambda=5\times 10^6$):** On held-out synthetic continua (`seed=101`), `arpls` ($\lambda=5\times 10^6$) performs reliably on smooth thermal and sinusoidal continua (`RMSE = 0.0245–0.0344`), but **degrades severely on spectra containing a sharp $9.7\ \mu\text{m}$ silicate absorption dip** (`RMSE = 0.1318`, integrated PAH flux error `48.9%`). High stiffness ($\lambda = 5\times 10^6$) oversmooths the $\sim 1.1\ \mu\text{m}$ negative absorption trough and asymmetric reweighting treats absorption differently from emission. Spectra with strong silicate extinction must mask the $9.7\ \mu\text{m}$ region, reduce $\lambda$, or model dust extinction explicitly.
- **Lorentzian wing absorption into continuum:** Any smooth envelope baseline absorbs overlapping $1/\Delta\lambda^2$ Lorentzian band wings across inter-band regions ($\sim 13.5\%$ integrated flux underestimate on Lorentzian suites vs. $0.17\%$ on Gaussian suites), affecting absolute band-flux and narrow-vs.-broad `band_ratio` normalisations.

## 3. Planned Coverage (To Be Completed Post-Validation)

- Gas-phase / 0 K DFT harmonic vs. hot UV-pumped astronomical fluorescence cascade differences.
- Anharmonic band redshifts, red-winged asymmetry, and temperature-dependent broadening.
- Database coverage bias (PAHdb size/charge/heteroatom distribution vs. astrophysical populations).
- Isomeric and structural degeneracy (similarity scores quantify statistical compatibility, never unique molecular identification).
