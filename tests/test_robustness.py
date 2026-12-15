"""Tests for Step 7 robustness perturbations, determinism, and breaking-point runner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import roc_auc_score

from astrodust_spec.evaluation.calibration import calibrated_ece
from astrodust_spec.io.sample_data import load_bundled_sample_library
from astrodust_spec.matching.peak_set import PeakSetMatcher
from astrodust_spec.matching.shift_broaden import ShiftBroadenMatcher
from astrodust_spec.matching.vector import VectorMatcher
from astrodust_spec.preprocess import BaselineStep, DenoiseStep, PreprocessPipeline, ResampleStep
from astrodust_spec.robustness import (
    RobustnessSweepConfig,
    add_baseline_drift,
    add_pink_noise,
    add_white_noise,
    apply_wavelength_drift,
    degrade_resolution,
    derive_trial_seed,
    identify_breaking_point,
    mask_spectral_coverage,
    run_robustness_sweep,
    scale_library_with_distractors,
)
from astrodust_spec.types import Spectrum


def _make_gaussian_spectrum(
    *,
    center: float = 10.0,
    fwhm: float = 0.20,
    amp: float = 2.0,
    n_pts: int = 801,
    x_min: float = 3.0,
    x_max: float = 19.0,
    resolving_power: float | None = None,
) -> Spectrum:
    axis = np.linspace(x_min, x_max, n_pts, dtype=np.float64)
    sigma = fwhm / 2.3548200450309493
    flux = amp * np.exp(-0.5 * ((axis - center) / sigma) ** 2)
    unc = np.full_like(axis, 0.01)
    meta = {"resolving_power": resolving_power} if resolving_power is not None else {}
    return Spectrum(
        axis=axis,
        flux=flux,
        axis_unit="um",
        flux_unit="W / (m2 * um)",
        spectral_kind="emission",
        regime="pah_emission",
        uncertainty=unc,
        name="test_gaussian",
        metadata=meta,
    )


def _bin_widths(axis: np.ndarray) -> np.ndarray:
    dx = np.empty_like(axis)
    dx[1:-1] = 0.5 * (axis[2:] - axis[:-2])
    dx[0] = axis[1] - axis[0]
    dx[-1] = axis[-1] - axis[-2]
    return dx


def _empirical_fwhm(axis: np.ndarray, flux: np.ndarray) -> float:
    half = 0.5 * float(np.max(flux))
    above = np.where(flux >= half)[0]
    return float(axis[above[-1]] - axis[above[0]])


def test_white_noise_preserves_snr_and_updates_uncertainty() -> None:
    spec = _make_gaussian_spectrum(amp=4.0, n_pts=4001)
    rng = np.random.default_rng(123)
    noisy = add_white_noise(spec, snr=20.0, rng=rng)
    diff = noisy.flux - spec.flux
    expected_sigma = 4.0 / 20.0
    assert abs(float(np.mean(diff))) < 0.02
    assert abs(float(np.std(diff)) - expected_sigma) < 0.01
    assert noisy.uncertainty is not None
    expected_unc = float(np.hypot(0.01, expected_sigma))
    assert np.allclose(noisy.uncertainty, expected_unc)
    with pytest.raises(ValueError, match="strictly positive"):
        add_white_noise(spec, snr=0.0, rng=rng)


def test_pink_noise_preserves_rms_and_has_positive_autocorrelation() -> None:
    spec = _make_gaussian_spectrum(amp=5.0, n_pts=2048)
    rng = np.random.default_rng(99)
    pink = add_pink_noise(spec, snr=10.0, alpha=1.0, rng=rng)
    diff = pink.flux - spec.flux
    expected_rms = float(np.max(spec.flux)) / 10.0
    assert abs(float(np.mean(diff))) < 1e-12
    assert abs(float(np.std(diff)) - expected_rms) < 1e-11
    # Lag-1 autocorrelation of 1/f noise must be strongly positive
    ac1 = float(np.corrcoef(diff[:-1], diff[1:])[0, 1])
    assert ac1 > 0.4


def test_degrade_resolution_conserves_flux_and_accounts_for_current_r() -> None:
    spec_nyq = _make_gaussian_spectrum(center=10.0, fwhm=0.04, amp=3.0, n_pts=1601)
    noop_nyq = degrade_resolution(spec_nyq, target_r=1000.0)
    assert np.allclose(noop_nyq.flux, spec_nyq.flux)
    assert noop_nyq.metadata["resolving_power"] < 1000.0

    spec = _make_gaussian_spectrum(
        center=10.0, fwhm=0.04, amp=3.0, n_pts=1601, resolving_power=5000.0
    )
    dx = _bin_widths(spec.axis)
    flux_in = float(np.sum(spec.flux * dx))

    # No-op when target_r exceeds resolving_power
    noop = degrade_resolution(spec, target_r=1e6)
    assert np.allclose(noop.flux, spec.flux)

    broadened_fwhms: list[float] = []
    for target_r in (1000.0, 300.0, 100.0, 50.0):
        deg = degrade_resolution(spec, target_r=target_r)
        flux_out = float(np.sum(deg.flux * dx))
        assert abs(flux_out - flux_in) / flux_in < 1e-12
        assert deg.metadata["resolving_power"] == pytest.approx(target_r)
        broadened_fwhms.append(_empirical_fwhm(deg.axis, deg.flux))

    # Monotonic broadening as resolving power decreases
    assert broadened_fwhms == sorted(broadened_fwhms)
    assert broadened_fwhms[-1] > broadened_fwhms[0] * 3.0

    # Two-step degradation R=1000 -> R=300 must match single-step R=300 (quadrature kernel)
    step1 = degrade_resolution(spec, target_r=1000.0, current_r=2000.0)
    step2 = degrade_resolution(step1, target_r=300.0)
    direct = degrade_resolution(spec, target_r=300.0, current_r=2000.0)
    rel_l2 = float(np.linalg.norm(step2.flux - direct.flux) / np.linalg.norm(direct.flux))
    assert rel_l2 < 0.01


def test_wavelength_drift_and_baseline_drift_invariants() -> None:
    spec = _make_gaussian_spectrum(center=8.0, fwhm=0.3, n_pts=1601)
    shifted = apply_wavelength_drift(spec, offset_um=0.25)
    peak_x = float(shifted.axis[int(np.argmax(shifted.flux))])
    assert abs(peak_x - 8.25) <= 0.02

    drifted = add_baseline_drift(spec, slope_frac=0.5, curvature_frac=0.2, offset_frac=0.1)
    diff = drifted.flux - spec.flux
    assert abs(float(diff[0]) - 0.2) < 1e-12  # offset_frac * amp(2.0)
    assert abs(float(diff[-1]) - 1.6) < 1e-12  # (0.1 + 0.5 + 0.2) * 2.0


def test_missing_windows_and_library_scaling() -> None:
    spec = _make_gaussian_spectrum(n_pts=400)
    rng = np.random.default_rng(7)
    masked = mask_spectral_coverage(spec, missing_fraction=0.3, rng=rng, n_windows=3)
    assert masked.mask is not None
    assert masked.mask.dtype == bool
    retained = float(np.mean(masked.mask))
    assert 0.55 <= retained <= 0.90

    base = load_bundled_sample_library()
    resampler_425 = ResampleStep(min_value=3.0, max_value=20.0, num_points=425)
    base_res = [resampler_425.apply(s) for s in base]
    scaled = scale_library_with_distractors(
        base_res, target_size=24, near_isomer_fraction=1.0, seed=11
    )
    assert len(scaled) == 24
    # Near-isomers added beyond len(base_res) must have high cosine similarity to base PAHs
    base_normed = [s.flux / np.linalg.norm(s.flux) for s in base_res]
    iso_cosines = [
        max(float(np.dot(d.flux / np.linalg.norm(d.flux), b)) for b in base_normed)
        for d in scaled[len(base_res) :]
    ]
    assert min(iso_cosines) > 0.92
    assert all(d.provenance is not None and d.provenance.origin == "synthetic" for d in scaled)


def test_runner_determinism_1_vs_4_workers_and_shift_broaden_nulls() -> None:
    raw_lib = load_bundled_sample_library()
    resampler_341 = ResampleStep(min_value=3.0, max_value=20.0, num_points=341)
    lib = [resampler_341.apply(s) for s in raw_lib]
    matchers = [
        VectorMatcher("cosine"),
        PeakSetMatcher(),
        ShiftBroadenMatcher(shift_max=0.15, broaden_grid=(0.0, 0.04, 0.08)),
    ]
    cfg_1 = RobustnessSweepConfig(
        perturbation="white_noise",
        levels=(20.0, 5.0, 1.5),
        n_seeds=6,
        base_seed=42,
        n_null=29,
        n_workers=1,
        executor_type="thread",
        n_bootstrap_ci=50,
    )
    cfg_4_thread = RobustnessSweepConfig(
        perturbation="white_noise",
        levels=(20.0, 5.0, 1.5),
        n_seeds=6,
        base_seed=42,
        n_null=29,
        n_workers=4,
        executor_type="thread",
        n_bootstrap_ci=50,
    )
    cfg_4_proc = RobustnessSweepConfig(
        perturbation="white_noise",
        levels=(20.0, 5.0, 1.5),
        n_seeds=6,
        base_seed=42,
        n_null=29,
        n_workers=2,
        executor_type="process",
        n_bootstrap_ci=50,
    )

    rep1 = run_robustness_sweep(lib, matchers, cfg_1, target_indices=[0, 1])
    rep4 = run_robustness_sweep(lib, matchers, cfg_4_thread, target_indices=[0, 1])
    rep_proc = run_robustness_sweep(
        lib, [VectorMatcher("cosine")], cfg_4_proc, target_indices=[0, 1]
    )

    df1 = rep1.to_dataframe()
    df4 = rep4.to_dataframe()
    s1 = rep1.summary_dataframe()
    s4 = rep4.summary_dataframe()

    pd.testing.assert_frame_equal(df1, df4)
    pd.testing.assert_frame_equal(s1, s4)

    df1_cos = df1[df1["method"] == "cosine"].reset_index(drop=True)
    pd.testing.assert_frame_equal(df1_cos, rep_proc.to_dataframe())

    expected_lbl = "SYNTHETIC_SANITY_CHECK_ONLY (not real-world validation)"
    assert (s1["data_origin_label"] == expected_lbl).all()
    assert (
        (s1["top1_ci95_low"] <= s1["top1_mean"]) & (s1["top1_mean"] <= s1["top1_ci95_high"])
    ).all()
    assert len(rep1.breaking_points) == len(matchers)
    assert derive_trial_seed(42, "white_noise", 10.0, 0) != derive_trial_seed(
        42, "white_noise", 10.0, 1
    )

    # Custom threshold breaking-point verification
    bp_cos = identify_breaking_point(
        rep1.summaries, method="cosine", perturbation="white_noise", threshold=0.95
    )
    assert bp_cos.threshold == pytest.approx(0.95)


def test_robustness_yaml_config_loads() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "robustness_sweep.yaml"
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert data["runner"]["n_seeds"] >= 100
    assert "white_noise" in data["sweeps"]
    assert "resolution" in data["sweeps"]


@pytest.mark.parametrize(
    ("pert", "levels"),
    [
        ("pink_noise", (20.0, 5.0)),
        ("resolution", (300.0, 100.0)),
        ("wavelength_offset", (0.0, 0.15)),
        ("nonlinear_drift", (0.0, 0.20)),
        ("baseline_drift", (0.0, 1.5)),
        ("missing_windows", (0.0, 0.40)),
        ("library_scaling", (6.0, 12.0)),
    ],
)
def test_runner_all_perturbation_modes_and_validation_guards(
    pert: str, levels: tuple[float, ...]
) -> None:
    raw_lib = load_bundled_sample_library()
    resampler = ResampleStep(min_value=3.0, max_value=20.0, num_points=250)
    lib = [resampler.apply(s) for s in raw_lib]
    for s in lib:
        s.metadata["resolving_power"] = 3000.0

    cfg = RobustnessSweepConfig(
        perturbation=pert,  # type: ignore[arg-type]
        levels=levels,
        n_seeds=3,
        base_seed=7,
        n_null=9,
        n_workers=1,
        n_bootstrap_ci=20,
    )
    rep = run_robustness_sweep(lib, [VectorMatcher("cosine")], cfg, target_indices=[0, 1])
    assert len(rep.records) == 6
    assert len(rep.summaries) == 2

    with pytest.raises(ValueError, match="n_seeds"):
        run_robustness_sweep(
            lib,
            [VectorMatcher("cosine")],
            RobustnessSweepConfig(perturbation="white_noise", levels=(10.0,), n_seeds=0),
        )
    with pytest.raises(ValueError, match="No summary rows"):
        identify_breaking_point(rep.summaries, method="missing_method", perturbation=pert)


def test_calibrated_ece_shift_diagnostics_and_isomer_distractor_gap() -> None:
    rng = np.random.default_rng(123)
    sc = np.concatenate([rng.normal(0.75, 0.15, 120), rng.normal(0.55, 0.15, 120)])
    lb = np.array([1] * 120 + [0] * 120)
    ece = calibrated_ece(sc, lb, n_bins=5, test_frac=0.3, seed=0)
    assert 0.0 < ece < 0.25
    assert roc_auc_score(lb, sc) == pytest.approx(1.0 - roc_auc_score(lb, -sc))

    lib = [
        ResampleStep(min_value=3.0, max_value=20.0, num_points=250).apply(s)
        for s in load_bundled_sample_library()
    ]
    sb = ShiftBroadenMatcher(shift_max=0.20, broaden_grid=(0.0, 0.05))
    rep_shift = run_robustness_sweep(
        lib,
        [sb],
        RobustnessSweepConfig(
            perturbation="wavelength_offset",
            levels=(0.0, 0.15),
            n_seeds=6,
            n_null=19,
            near_isomer_distractors=12,
        ),
        target_indices=[0, 1],
    )
    assert rep_shift.summaries[1].med_abs_shift_um >= 0.05
    assert "delta_um" in sb.match(lib[0], lib)[0].details
    assert "prior_penalty" in sb.match(lib[0], lib)[0].details
    assert len(rep_shift.breaking_points) == 1
    assert hasattr(rep_shift.breaking_points[0], "stab_breaking_level")
    assert hasattr(rep_shift.breaking_points[0], "relative_breaking_level")

    # Pipeline-on baseline_drift test: arPLS + SavGol rescues cosine accuracy on sloped continuum
    pipe_arpls = PreprocessPipeline(
        [
            BaselineStep(method="arpls", params={"lam": 1e6}, uncertainty_mode="analytic"),
            DenoiseStep(method="savgol", savgol_window=7, savgol_polyorder=3),
        ]
    )
    rep_pipe = run_robustness_sweep(
        lib,
        [VectorMatcher("cosine", include_band_diagnostics=False)],
        RobustnessSweepConfig(
            perturbation="baseline_drift",
            levels=(0.0, 2.0),
            n_seeds=6,
            n_null=19,
            n_workers=1,
        ),
        target_indices=[0, 1],
        preprocess_pipeline=pipe_arpls,
    )
    row1 = rep_pipe.summaries[1]
    assert row1.top1_mean >= 0.80
    assert row1.null_fpr_pre_ci95_low <= row1.null_fpr_pre_ci95_high

