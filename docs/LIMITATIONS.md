# Known Limitations and Scope Boundaries

> **Status:** Living document initialized in Step 1. Quantitative ablation limits, calibration residuals, and astronomical benchmark caveats will be expanded in Step 8.

## 1. Validated Physical Regime (Emission Only)

The matchers, peak deconvolution defaults, functional-group priors, and bundled validation benchmarks in **AstroDust-Spec** are currently validated **exclusively on mid-infrared PAH emission features ($3\text{--}20\ \mu\text{m}$)**, benchmarked against synthetic mixtures and published PAH emission trends in **NGC 7023** and the **Orion Bar**. Although the core `Spectrum` model (`spectral_kind: emission | absorbance | transmission`) and YAML configuration (`regime: pah_emission | ice_absorption`) are regime-agnostic by design, **no interstellar ice absorption benchmark (e.g., LIDA ices or YSO absorption spectra) has been validated yet**, and matching performance on solid-state ice absorption profiles remains untested.

## 2. Planned Coverage (To Be Completed Post-Validation)

- Gas-phase / 0 K DFT harmonic vs. hot UV-pumped astronomical fluorescence cascade differences.
- Anharmonic band redshifts, red-winged asymmetry, and temperature-dependent broadening.
- Database coverage bias (PAHdb size/charge/heteroatom distribution vs. astrophysical populations).
- Isomeric and structural degeneracy (similarity scores quantify statistical compatibility, never unique molecular identification).
