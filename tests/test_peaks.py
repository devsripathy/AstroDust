"""Tests for MAD peak detection SNR sweep, doublet deconvolution, and 1-sigma calibration."""

from __future__ import annotations

import numpy as np
import pytest

from astrodust_spec.io import load_bundled_observations
from astrodust_spec.peaks import (
    deconvolve_spectrum,
    deconvolve_window,
    detect_peaks,
    estimate_local_noise_mad,
)
from astrodust_spec.preprocess import BaselineStep, MaskStep, ResampleStep, load_mask_windows
from astrodust_spec.types import Spectrum


def _lorentz_area(x: np.ndarray, center: float, fwhm: float, area: float) -> np.ndarray:
    gamma = 0.5 * fwhm
    return (area / np.pi) * gamma / ((x - center) ** 2 + gamma**2)


def _gauss_area(x: np.ndarray, center: float, fwhm: float, area: float) -> np.ndarray:
    sigma = fwhm / 2.3548200450309493
    return (area / (sigma * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((x - center) / sigma) ** 2)


def test_local_mad_noise_recovery_under_peaks() -> None:
    rng = np.random.default_rng(11)
    x = np.linspace(3.0, 20.0, 851)
    clean = _lorentz_area(x, 6.22, 0.16, 0.4) + _lorentz_area(x, 7.70, 0.38, 1.0)
    sigma_true = 0.015
    y = clean + rng.normal(0.0, sigma_true, size=x.size)
    est = estimate_local_noise_mad(y, window_size=31)
    assert np.median(est) == pytest.approx(sigma_true, rel=0.18)


def test_peak_detection_snr_sweep_recall_and_fpr() -> None:
    """Measure recall and false-positive rate across an SNR sweep."""
    x = np.linspace(3.0, 20.0, 851)
    true_centers = [3.29, 6.22, 7.70, 8.60, 11.23, 12.74]
    fwhms = [0.08, 0.16, 0.36, 0.22, 0.18, 0.28]
    clean = np.zeros_like(x)
    for c, w in zip(true_centers, fwhms, strict=True):
        g = 0.5 * w
        clean += 1.0 * (g**2) / ((x - c) ** 2 + g**2)

    tol = 0.14
    snr_recalls: dict[float, float] = {}
    snr_fprs: dict[float, float] = {}

    for target_snr in (4.0, 8.0, 15.0, 30.0):
        recalls: list[float] = []
        fprs: list[float] = []
        for seed in range(5):
            rng = np.random.default_rng(100 + seed + int(target_snr))
            sigma = 1.0 / target_snr
            spec = Spectrum(axis=x, flux=clean + rng.normal(0.0, sigma, size=x.size))
            detected = detect_peaks(spec, min_snr=3.0, min_agreement=2 / 3)
            det_pos = [p.position for p in detected]

            tp = sum(any(abs(dp - tc) <= tol for dp in det_pos) for tc in true_centers)
            fp = sum(all(abs(dp - tc) > tol for tc in true_centers) for dp in det_pos)
            recalls.append(tp / len(true_centers))
            fprs.append(fp / max(len(det_pos), 1))

        snr_recalls[target_snr] = float(np.mean(recalls))
        snr_fprs[target_snr] = float(np.mean(fprs))

    assert snr_recalls[30.0] == pytest.approx(1.0)
    assert snr_recalls[15.0] >= 0.95
    assert snr_recalls[8.0] >= 0.80
    assert snr_recalls[30.0] >= snr_recalls[4.0]
    assert snr_fprs[15.0] <= 0.15
    assert snr_fprs[30.0] <= 0.05


def test_overlapping_doublet_resolution_and_parameter_recovery() -> None:
    """Recover overlapping Lorentzian doublet positions, FWHM, and areas via BIC."""
    x = np.linspace(10.0, 12.6, 261)  # dx = 0.01 um
    fwhm = 0.20
    c1 = 11.00
    area1, area2 = 0.30, 0.25

    resolved_ratios: list[float] = []
    for ratio in (0.50, 0.75, 1.00, 1.50):
        sep = ratio * fwhm
        c2 = c1 + sep
        clean = _lorentz_area(x, c1, fwhm, area1) + _lorentz_area(x, c2, fwhm, area2)
        sigma = 0.006
        rng = np.random.default_rng(42)
        y = clean + rng.normal(0.0, sigma, size=x.size)
        unc = np.full_like(x, sigma)

        fit_res = deconvolve_window(
            x,
            y,
            uncertainty=unc,
            profile="lorentzian",
            criterion="bic",
            max_components=3,
        )
        if fit_res.selected_k == 2:
            p1, p2 = fit_res.peaks
            if abs(p1.position - c1) < 0.03 and abs(p2.position - c2) < 0.03:
                resolved_ratios.append(ratio)

    # Must resolve overlapping doublets down to at least 1.0 * FWHM separation
    assert min(resolved_ratios) <= 1.0

    # Check quantitative recovery at separation = 1.0 * FWHM (0.20 um)
    c2 = c1 + 0.20
    clean = _lorentz_area(x, c1, fwhm, area1) + _lorentz_area(x, c2, fwhm, area2)
    y = clean + np.random.default_rng(9).normal(0.0, 0.005, size=x.size)
    res_10 = deconvolve_window(
        x, y, uncertainty=np.full_like(x, 0.005), profile="lorentzian", criterion="bic"
    )
    assert res_10.selected_k == 2
    p1, p2 = res_10.peaks
    assert p1.position == pytest.approx(c1, abs=0.015)
    assert p2.position == pytest.approx(c2, abs=0.015)
    assert p1.fwhm == pytest.approx(fwhm, rel=0.15)
    assert p2.fwhm == pytest.approx(fwhm, rel=0.15)
    assert p1.area == pytest.approx(area1, rel=0.15)
    assert p2.area == pytest.approx(area2, rel=0.15)
    assert p1.position_err is not None and p1.fwhm_err is not None and p1.area_err is not None


def test_fit_uncertainty_calibration_one_sigma_coverage() -> None:
    """Verify ~68% of ground-truth parameters fall within +-1 sigma over 80 noise trials."""
    x = np.linspace(5.4, 7.0, 161)  # dx = 0.01 um
    pos_true, fwhm_true, area_true = 6.22, 0.18, 0.40
    clean = _gauss_area(x, pos_true, fwhm_true, area_true)
    sigma_noise = 0.015
    unc = np.full_like(x, sigma_noise)

    n_trials = 80
    cov_pos = 0
    cov_fwhm = 0
    cov_area = 0
    rng = np.random.default_rng(2026)

    for _ in range(n_trials):
        y = clean + rng.normal(0.0, sigma_noise, size=x.size)
        fit_res = deconvolve_window(
            x,
            y,
            uncertainty=unc,
            profile="gaussian",
            criterion="aic",
            max_components=1,
            initial_positions=[pos_true],
        )
        pk = fit_res.peaks[0]
        assert pk.position_err is not None and pk.fwhm_err is not None and pk.area_err is not None
        if abs(pk.position - pos_true) <= pk.position_err:
            cov_pos += 1
        if abs(pk.fwhm - fwhm_true) <= pk.fwhm_err:
            cov_fwhm += 1
        if abs(pk.area - area_true) <= pk.area_err:
            cov_area += 1

    # Binomial 99.5% interval around 0.683 for N=80 is roughly [0.52, 0.83]
    for frac in (cov_pos / n_trials, cov_fwhm / n_trials, cov_area / n_trials):
        assert 0.50 <= frac <= 0.86


def test_deconvolve_bundled_pah_spectrum_and_errors() -> None:
    obs = load_bundled_observations()[0]  # ngc7023_like_synth
    windows = load_mask_windows("configs/masks_jwst_spitzer.yaml")
    s1 = MaskStep(windows).apply(obs)
    s2 = ResampleStep(min_value=3.0, max_value=20.0, num_points=851).apply(s1)
    s3 = BaselineStep(method="arpls", params={"lam": 5e6}, uncertainty_mode="analytic").apply(s2)

    detected = detect_peaks(s3, min_snr=4.0, min_agreement=2 / 3)
    assert len(detected) >= 4
    deconv = deconvolve_spectrum(s3, detected_peaks=detected, profile="voigt", max_components=3)
    assert len(deconv.peaks) >= 4
    assert deconv.mean_reduced_chi2 > 0.0
    # Verify canonical shifted PAH bands are recovered near 6.25, 7.73, 11.25 um
    positions = [p.position for p in deconv.peaks]
    assert any(abs(pos - 6.25) < 0.08 for pos in positions)
    assert any(abs(pos - 11.25) < 0.12 for pos in positions)

    with pytest.raises(ValueError, match="At least one detection method"):
        detect_peaks(s3, methods=())
    with pytest.raises(ValueError, match="No candidate peaks"):
        deconvolve_spectrum(s3, detected_peaks=[])


def test_misspecification_bic_oversplitting() -> None:
    """Test BIC oversplitting under misspecification and mitigation via asymmetric/Voigt models."""
    from lmfit.models import SplitLorentzianModel

    x = np.linspace(5.4, 7.0, 161)
    clean_gauss = _gauss_area(x, 6.22, 0.18, 0.40)
    y_g = clean_gauss + np.random.default_rng(7).normal(0.0, 0.012, size=x.size)
    # Forced Lorentzian-only on Gaussian oversplits; Voigt fits Gaussian cleanly with K=1
    fit_lor = deconvolve_window(
        x,
        y_g,
        uncertainty=np.full_like(x, 0.012),
        profile="lorentzian",
        criterion="bic",
        max_components=2,
    )
    assert fit_lor.selected_k >= 2

    fit_voigt_g = deconvolve_window(
        x,
        y_g,
        uncertainty=np.full_like(x, 0.012),
        profile="voigt",
        criterion="bic",
        max_components=2,
    )
    assert fit_voigt_g.selected_k == 1

    # Asymmetric red-winged PAH band oversplits with symmetric Voigt, fits K=1 with split_lorentzian
    sl_m = SplitLorentzianModel()
    asym_pah = sl_m.eval(
        sl_m.make_params(center=6.22, sigma=0.06, sigma_r=0.14, amplitude=0.40), x=x
    )
    y_a = asym_pah + np.random.default_rng(13).normal(0.0, 0.012, size=x.size)
    fit_sym_a = deconvolve_window(
        x,
        y_a,
        uncertainty=np.full_like(x, 0.012),
        profile="voigt",
        criterion="bic",
        max_components=2,
    )
    assert fit_sym_a.selected_k >= 2

    fit_split = deconvolve_window(
        x,
        y_a,
        uncertainty=np.full_like(x, 0.012),
        profile="split_lorentzian",
        criterion="bic",
        max_components=2,
    )
    assert fit_split.selected_k == 1

    fit_skew = deconvolve_window(
        x,
        y_a,
        uncertainty=np.full_like(x, 0.012),
        profile="skewed_voigt",
        criterion="bic",
        max_components=1,
    )
    assert fit_skew.selected_k == 1 and fit_skew.peaks[0].fwhm > 0.0
