# Methodology and First Principles — AstroDust-Spec

**AstroDust-Spec** is a reproducible computational astrochemistry framework for comparing laboratory/theoretical infrared spectra of organic molecules (prioritising mid-IR PAH emission across $3\text{--}20\ \mu\text{m}$, while keeping the architecture regime-agnostic for future interstellar ice absorption studies) against astronomical observations (ISO-SWS, Spitzer-IRS, JWST).

---

## 1. First Principles

All software design, mathematical choices, and validation experiments in AstroDust-Spec are governed by three non-negotiable principles:

1. **A spectral match is statistical evidence, never a bare identification.**
   A raw similarity score (e.g., $\cos\theta = 0.91$) is meaningless without context. Infrared spectra of large carbonaceous molecules share overlapping vibrational manifolds (C–H stretching, C–C stretching, C–H bending), creating severe spectral degeneracy. AstroDust-Spec must therefore report **calibrated evidence**: empirical $p$-values against explicit null distributions, false-discovery-rate (FDR) controlled $q$-values across candidate libraries, shift/broadening diagnostics, matched vs. unmatched strong bands, and mixture coefficient uncertainties. The framework never outputs a bare *"this is molecule X"* claim.

2. **Laboratory spectra and astronomical spectra live in different physical regimes.**
   Laboratory absorption/matrix-isolation measurements and DFT harmonic stick spectra differ systematically from astronomical UV-pumped infrared fluorescence cascades (and from solid-state interstellar ices):
   - **Anharmonicity and temperature:** Hot astronomical PAHs undergo mode-dependent anharmonic redshifts ($\Delta\tilde{\nu} \approx -10\text{ to }-30\ \text{cm}^{-1}$, or $\Delta\lambda \approx +0.03\text{ to }+0.25\ \mu\text{m}$) and asymmetric red-winged broadening ($\text{FWHM} \sim 10\text{--}30\ \text{cm}^{-1}$) relative to $0\ \text{K}$ harmonic calculations or cold rare-gas matrices.
   - **Charge and dehydrogenation state:** Astronomical PAH populations span neutral, cationic, and anionic species with varying hydrogenation and edge structures (solo, duo, trio, quartet C–H out-of-plane modes).
   - **Instrumental resolution and continuum:** ISO-SWS, Spitzer-IRS, and JWST span resolving powers $R \sim 60\text{--}3000$ superposed on dust continua and atomic/molecular emission lines.
   Consequently, matching algorithms must tolerate bounded systematic shifts and band broadening, explicitly report the inferred $(\Delta x, \sigma_{\text{broad}})$ parameters, and penalise unphysically large shifts.

3. **Every claim must be backed by an experiment that could have falsified it.**
   No preprocessing step, peak finder, similarity metric, or calibration curve is accepted on intuition:
   - *Unit & resampling claims* are tested via analytical conservation properties (exact integrated flux invariance across non-uniform grids and $\text{cm}^{-1} \leftrightarrow \mu\text{m}$ Jacobian round-trips).
   - *Denoising & baseline choices* are selected by measuring SNR improvement against peak-amplitude, centroid, and FWHM distortion on planted-signal benchmarks.
   - *Matching & mixture claims* are tested by self-matching, known-ground-truth synthetic mixtures, and adversarial distractor/near-isomer sweeps.
   - *Robustness claims* are established by perturbing SNR, resolving power $R$, wavelength drift, continuum slope, and spectral coverage until each method's accuracy crosses a defined failure threshold (breaking point).
   - *Astrophysical plausibility* is checked against published mid-IR PAH populations and band-class trends in **NGC 7023** and the **Orion Bar**.

---

## 2. Regime-Agnostic Data Model and Unit Physics

To support mid-IR PAH emission (`regime: pah_emission`, `spectral_kind: emission`) now and interstellar ice absorption (`regime: ice_absorption`, `spectral_kind: absorbance` or `transmission`) later without refactoring, every spectrum carries explicit metadata:

- `spectral_kind`: `"emission"` (radiometric flux density or specific intensity), `"absorbance"` (optical depth $\tau$ or $\log_{10}$ absorbance), or `"transmission"`.
- `regime`: `"pah_emission"` (default) or `"ice_absorption"`.
- Explicit `astropy.units` for both the spectral axis (`um` or `cm^-1`) and intensity axis.

### 2.1 Spectral Axis and Jacobian Transformation

Wavelength $\lambda$ in $\mu\text{m}$ and wavenumber $\tilde{\nu}$ in $\text{cm}^{-1}$ satisfy:
$$\tilde{\nu} = \frac{10^4}{\lambda}, \qquad \left|\frac{d\tilde{\nu}}{d\lambda}\right| = \frac{10^4}{\lambda^2} = \frac{\tilde{\nu}^2}{10^4}.$$

For **flux density** (`spectral_kind == "emission"`), energy conservation across an infinitesimal bin requires:
$$F_\lambda(\lambda)\,d\lambda = F_\nu(\nu)\,d\nu = F_{\tilde{\nu}}(\tilde{\nu})\,d\tilde{\nu}.$$
Therefore, converting between $F_\lambda$ (e.g., $\text{W}\,\text{m}^{-2}\,\mu\text{m}^{-1}$) and $F_{\tilde{\nu}}$ ($\text{W}\,\text{m}^{-2}\,(\text{cm}^{-1})^{-1}$) applies the Jacobian factor:
$$F_{\tilde{\nu}}(\tilde{\nu}) = F_\lambda(\lambda)\,\frac{\lambda^2}{10^4}, \qquad F_\lambda(\lambda) = F_{\tilde{\nu}}(\tilde{\nu})\,\frac{10^4}{\lambda^2},$$
and converting between $F_\nu$ (e.g., $\text{Jy} = 10^{-26}\,\text{W}\,\text{m}^{-2}\,\text{Hz}^{-1}$) and $F_\lambda$ uses $F_\lambda = F_\nu \cdot c / \lambda^2$.

In contrast, **dimensionless absorbance / optical depth** (`spectral_kind == "absorbance"`) and **dimensionless transmission** are point-wise intensive quantities ($\tau(\lambda) = \tau(\tilde{\nu})$); axis re-indexing reverses axis order without multiplying by a Jacobian. Failing to distinguish flux density from absorbance introduces $O(\lambda^2)$ distortion across $3\text{--}20\ \mu\text{m}$ (a factor of $\sim 44\times$ tilt between $3\ \mu\text{m}$ and $20\ \mu\text{m}$).

**Discrete quadrature note:** Continuous flux conservation $\int F_\lambda\,d\lambda \equiv \int F_{\tilde{\nu}}\,d\tilde{\nu} \equiv \int F_\nu\,d\nu$ holds analytically. When comparing discrete trapezoidal integrals (`np.trapezoid`) across $\lambda \leftrightarrow \tilde{\nu} = 10^4/\lambda$, the nonlinear reciprocal coordinate mapping induces a second-order quadrature discrepancy $O((\Delta\lambda/\lambda)^2)$ (measured at $\sim 2\times 10^{-4}$ for $N=600$ points, $\sim 2\times 10^{-6}$ for $N=2400$, and $\sim 5\times 10^{-8}$ for $N=9600$), whereas the linear mapping $\tilde{\nu} \leftrightarrow \nu = c\tilde{\nu}$ agrees to machine precision ($\sim 10^{-15}$).

### 2.2 Conservative Flux-Preserving Resampling

Naive spline or linear interpolation does not conserve integrated band flux when rebinning between unequal or coarser grids (e.g., laboratory $0.5\ \text{cm}^{-1}$ resolution to Spitzer/ISO grids). AstroDust-Spec uses exact piecewise-constant bin-overlap integration (analogous to `spectres`) over bin edges $[x_{j-1/2}, x_{j+1/2}]$:
$$y_{\text{out}, i} = \sum_j w_{ij}\,y_{\text{in}, j}, \qquad w_{ij} = \frac{\text{overlap}(B_{\text{out}, i}, B_{\text{in}, j})}{|B_{\text{out}, i}|}.$$
When per-channel $1\sigma$ uncertainties $\sigma_{\text{in}, j}$ are present (assumed uncorrelated across input channels), output variances propagate analytically:
$$\sigma_{\text{out}, i}^2 = \sum_j w_{ij}^2\,\sigma_{\text{in}, j}^2.$$

---

## 3. Preprocessing and Uncertainty Propagation

All preprocessing steps are implemented as composable, JSON/YAML-serialisable transforms that log their exact parameters and propagate uncertainties:
1. **Artefact masking** (e.g., telluric $\text{CO}_2/\text{H}_2\text{O}$ windows, instrument order-overlap gaps, or strong narrow atomic fine-structure lines such as $[\text{Ne II}]\ 12.81\ \mu\text{m}$ and $[\text{S III}]\ 18.71\ \mu\text{m}$ when isolating broad PAH bands).
2. **Conservative resampling** onto a common canonical grid (default: $3.0\text{--}20.0\ \mu\text{m}$ for `pah_emission`).
3. **Continuum / baseline subtraction:** Asymmetrically Reweighted Penalized Least Squares (**arPLS**) and Adaptive Iteratively Reweighted Penalized Least Squares (**AirPLS**) compared quantitatively against polynomial and convex-hull rubber-band baselines.
   - *Lorentzian pseudo-continuum effect:* Because mid-IR PAH emission bands follow broad Lorentzian/Drude-like wings ($1/\Delta\lambda^2$ decay), adjacent band wings overlap to create a non-zero inter-band pedestal ($\sim 0.014$ in our normalized synthetic benchmark). Any envelope-hugging baseline (`arpls`, `polynomial`) absorbs this wing pedestal into the continuum, producing a $\sim 13\text{--}14\%$ integrated flux underestimate on Lorentzian bands (versus $0.17\%$ on identical-FWHM Gaussian bands). Consequently, `band_ratio` normalisation between narrow ($3.3\ \mu\text{m}$) and broad ($7.7\ \mu\text{m}$) complexes depends systematically on baseline stiffness $\lambda$.
4. **Denoising:** Savitzky-Golay polynomial filtering (`savgol`, `window=7, polyorder=3`) vs. Discrete Wavelet Transform (DWT / Stationary Wavelet Transform SWT) soft thresholding, chosen using a falsifiable **SNR-vs.-peak-distortion benchmark** gated on both peak height attenuation ($\le 10\%$) and FWHM width broadening ($\le 20\%$) rather than fixed defaults.
   - *Default & gate provenance:* `savgol` (`window=7, polyorder=3`) is the zero-dependency linear default (`1.681x` SNR gain, `3.28%` height bias, `16.17%` width broadening, `0.0068 um` position bias, exact analytic variance propagation); when optional `PyWavelets` is installed, translation-invariant `swt` with `sym4` is also available. The $10\%$ height-bias gate was set *a priori* to preserve PAH band ratios within typical observational calibration uncertainty; the $20\%$ width-broadening gate was added *post-hoc* after observing that narrow $0.08\ \mu\text{m}$ bands (4 channels wide at $\Delta\lambda=0.02\ \mu\text{m}$) suffer $\sim 16\text{--}25\%$ apparent broadening under smoothing.
   - *Broadening coupling to matching:* Smoothing filters broaden narrow features. Therefore, inferred broadening $\sigma_b^*$ in Step 5 shift/broadening matching reflects *combined* astrophysical + denoising broadening unless `preprocess.denoise.skip_for_matching: true` is set (or the Savitzky-Golay kernel's effective Gaussian width $\sigma_{\text{denoise}}$ is subtracted in quadrature); the ablation suite (Step 7) explicitly compares matching with and without denoising.
5. **Normalisation:** Integrated area ($\int y\,dx = 1$), peak maximum ($\max y = 1$), or anchor band-ratio normalisation.

Linear operations propagate variances analytically ($\Sigma_{\text{out}} = J \Sigma_{\text{in}} J^\top$); iterative/nonlinear steps (arPLS, AirPLS, DWT thresholding, band-ratio normalisation) support seeded Monte Carlo uncertainty propagation over perturbed draws.

---

## 4. Peak Detection and Band Deconvolution

Because PAH emission blends multiple aromatic C–C and C–H bands (e.g., the $7.7\ \mu\text{m}$ complex and $11.0/11.2\ \mu\text{m}$ shoulder):
- **Detection** combines three complementary detectors: (a) `scipy.signal.find_peaks` with prominence/height scaled to a local Median Absolute Deviation (MAD) noise estimate, (b) smoothed second-derivative minima, and (c) Continuous Wavelet Transform (CWT) ridge detection. The pipeline reports an explicit **cross-method agreement score** for every candidate feature.
- **Deconvolution** models overlapping bands in contiguous windows as sums of **Lorentzian**, **Gaussian**, or **Voigt** profiles using `lmfit`, selecting the number of components $K$ by minimising $\text{BIC}$ (with $\text{AIC}$ reported alongside). Each fitted component reports centroid, FWHM, integrated area, $1\sigma$ covariance uncertainty, local S/N, and reduced $\chi_\nu^2$.

---

## 5. Matching Algorithms and Physical Priors

Every matcher implements a common interface returning a structured `MatchResult` containing raw score, library rank, optimal shift $\Delta x$, broadening width $\sigma_b$, matched/unmatched strong bands, empirical $p$-value, and FDR $q$-value:

1. **Direct Vector Metrics (vectorised):** Cosine similarity, Pearson correlation, and Spectral Angle Mapper ($\text{SAM} = \arccos(\hat{u}\cdot\hat{v})$) on preprocessed, masked, common-grid spectra.
2. **Peak-Set Matching:** Optimal one-to-one assignment between observed and reference peak lists via the Hungarian algorithm (`linear_sum_assignment`) within a physical position tolerance, weighted by band intensity and penalised for unmatched strong reference or observed bands.
3. **Shift- and Broadening-Tolerant Matching:** Joint search over global shift $\Delta x \in [-\Delta_{\max}, +\Delta_{\max}]$ and Gaussian/Lorentzian broadening kernel width $\sigma_b \in \Sigma_{\text{grid}}$, returning the maximum penalised similarity:
   $$S_{\text{adj}} = \max_{\Delta x,\, \sigma_b}\left[ S\!\left(y_{\text{obs}},\, (K_{\sigma_b} * y_{\text{ref}})(\cdot - \Delta x)\right) - \lambda_{\text{shift}} \left(\frac{\Delta x}{\Delta_{\text{scale}}}\right)^2 - \lambda_{\text{broad}} \left(\frac{\sigma_b}{\sigma_{\text{scale}}}\right)^2 \right].$$
   Here:
   - $S(\cdot,\cdot)$ is the base aligned similarity (cosine similarity by default, or Pearson correlation);
   - $K_{\sigma_b}$ is an area-normalised Gaussian (default) or Lorentzian convolution kernel of width $\sigma_b$ ($\mu\text{m}$ or $\text{cm}^{-1}$);
   - $\Delta_{\max}$ bounds the maximum allowed physical shift (default $0.25\ \mu\text{m}$ for mid-IR PAH emission, preventing cross-band misassignment such as aligning $6.2\ \mu\text{m}$ onto $7.7\ \mu\text{m}$);
   - $\Delta_{\text{scale}}$ (default $0.25\ \mu\text{m}$) and $\sigma_{\text{scale}}$ (default $0.15\ \mu\text{m}$) set the characteristic anharmonic shift and broadening scales;
   - $\lambda_{\text{shift}} \ge 0$ (default $5\times 10^{-4}$) and $\lambda_{\text{broad}} \ge 0$ (default $10^{-5}$) act as light tie-breaking regularisers against unphysical large shifts/over-smoothing without overwhelming the $10^{-4}\text{--}10^{-2}$ cosine gain of aligning $0.05\text{--}0.10\ \mu\text{m}$ anharmonic shifts on broad ($0.2\text{--}0.4\ \mu\text{m}$) PAH bands. Both the unpenalised overlap $S_{\text{raw}}$ and penalised score $S_{\text{adj}}$, along with $(\Delta x^*, \sigma_b^*)$, are reported.
4. **Constrained Dynamic Time Warping (DTW):** DTW constrained by a Sakoe-Chiba band so local anharmonic shifts are accommodated without unphysical cross-band warping (e.g., warping $6.2\ \mu\text{m}$ onto $7.7\ \mu\text{m}$ is forbidden).
5. **Mixture Decomposition:** Non-Negative Least Squares with $L_1$ sparsity ($\min_{w \ge 0} \|y_{\text{obs}} - R w\|_2^2 + \alpha \|w\|_1$) to model astronomical PAH emission as a superposition of neutral/ionised library constituents, with block/residual bootstrap confidence intervals on weights $w_i$ and an optional Bayesian `emcee` posterior sampler.
6. **Experimental Learned Embedding (Baseline Only):** A lightweight 1D convolutional/autoencoder embedding cosine baseline, explicitly flagged `experimental=True` and never used as the sole arbiter.

### 5.1 Functional-Group Consistency Prior (PAH Emission)

We encode canonical mid-IR PAH vibrational windows—aromatic C–H stretch ($\sim 3.3\ \mu\text{m}$), aliphatic sidegroup C–H ($\sim 3.4\ \mu\text{m}$), C–C stretch ($\sim 6.2\ \mu\text{m}$), blended C–C / C–H in-plane ($\sim 7.7\ \mu\text{m}$), C–H in-plane bend ($\sim 8.6\ \mu\text{m}$), and out-of-plane C–H bending solo/duo/trio/quartet modes ($\sim 11.2, 12.0, 12.7, 13.6\ \mu\text{m}$)—as a **soft physical consistency prior**. Both the raw metric score and the prior-adjusted score are always reported separately so researchers can audit physical consistency without hiding spectral mismatches.

---

## 6. Score Calibration and Robustness Falsification

### 6.1 Null Distributions and False-Discovery Control

Raw similarity scores depend strongly on band density, spectral coverage, and continuum residuals. Because no single randomisation captures all sources of spurious similarity, we construct the null ensemble $H_0$ from **three complementary null generators**, each targeting a distinct false-match mechanism:

1. **Block-Shuffled Null (`block_shuffle`):** Partitions the spectrum into contiguous blocks of width $\sim$ typical band FWHM and randomly permutes the blocks.
   - *Preserves:* marginal flux distribution, local channel-to-channel autocorrelation, continuum/noise texture, and total spectral power.
   - *Destroys:* global vibrational band positions.
   - *Reason:* Tests whether the observed match exceeds chance alignment of spectra that share the same smoothness and amplitude statistics (naive element-wise shuffling destroys autocorrelation and produces unrealistically low null scores for smooth curves).
2. **Random Band-Shift Null (`random_shift`):** Shifts candidate reference spectra (or detected band sets) by large random offsets $\Delta x_{\text{null}}$ drawn outside the physical anharmonic window (circularly wrapped or bounded inside the observed domain).
   - *Preserves:* exact laboratory band shapes, relative band-to-band spacing, and peak intensities of real molecules.
   - *Destroys:* physical functional-group wavelength alignment with the astronomical bands.
   - *Reason:* Controls for coincidental overlap between broad multi-band templates and dense emission spectra, directly testing whether alignment at the physical PAH wavelengths matters.
3. **Peak-Statistics-Matched Synthetic Null (`synthetic_peaks`):** Generates random multi-peak spectra matching the reference library's empirical peak count, FWHM distribution, amplitude distribution, and noise floor, placed at random valid positions across the spectral range.
   - *Preserves:* band sparsity/density, feature widths, and total integrated energy.
   - *Destroys:* chemically correlated vibrational patterns.
   - *Reason:* Controls for score inflation caused by broad or peak-dense templates (which can achieve high cosine/NNLS overlap purely by covering a large fraction of the spectral axis).

An empirical one-sided $p$-value is computed against the null ensemble with the Phipson–Smyth finite-sample correction:
  $$p = \frac{1 + \#\{s_{\text{null}} \ge s_{\text{obs}}\}}{1 + N_{\text{null}}}.$$
- Across a reference library of size $M$, $p$-values are adjusted using **Benjamini–Hochberg FDR** to yield $q$-values, and calibration quality is quantified via reliability diagrams and Expected Calibration Error (ECE).

### 6.2 Robustness Perturbation Sweeps

All matchers are evaluated across seeded perturbation grids (Gaussian + $1/f$ correlated noise, resolving power degradation $R = 3000 \to 50$, linear/nonlinear wavelength drift, continuum slope/baseline drift, masked spectral windows, and library scaling with near-isomer distractors). Performance is tracked with Top-1/Top-$k$ accuracy, Mean Reciprocal Rank (MRR), ROC-AUC, ECE, and score stability, identifying the explicit **breaking point** where each matcher fails.
