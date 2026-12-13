"""Tests for preprocessing pipeline, flux conservation, benchmarks, and MC vs analytic errors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from astrodust_spec.config import load_config
from astrodust_spec.io import load_bundled_observations
from astrodust_spec.preprocess import (
    BaselineStep,
    DenoiseStep,
    MaskStep,
    NormalizeStep,
    PreprocessPipeline,
    ResampleStep,
    benchmark_baselines,
    benchmark_baselines_heldout,
    benchmark_denoisers,
    compute_bin_edges,
    conservative_rebin,
    denoise_savgol,
    denoise_wavelet,
    estimate_baseline,
    load_mask_windows,
)
from astrodust_spec.types import Spectrum


def test_conservative_rebin_piecewise_constant_machine_precision() -> None:
    """Integrated flux must be conserved to machine precision on piecewise-constant inputs."""
    in_edges = np.array([3.0, 3.4, 4.1, 5.5, 6.2, 8.0, 11.3, 14.8, 20.0], dtype=np.float64)
    in_centers = 0.5 * (in_edges[:-1] + in_edges[1:])
    in_widths = np.diff(in_edges)
    in_flux = np.array([0.4, 1.8, 0.2, 2.5, 3.1, 1.2, 2.9, 0.6], dtype=np.float64)
    expected_integral = float(np.sum(in_flux * in_widths))

    # Non-uniform finer output grid spanning the exact same domain [3.0, 20.0]
    rng = np.random.default_rng(7)
    internal = np.sort(rng.uniform(3.05, 19.95, size=75))
    out_edges = np.concatenate([[3.0], internal, [20.0]])
    out_centers = 0.5 * (out_edges[:-1] + out_edges[1:])
    out_widths = np.diff(out_edges)

    out_flux, out_unc, out_mask = conservative_rebin(
        in_centers,
        in_flux,
        out_centers,
        in_edges=in_edges,
        out_edges=out_edges,
    )
    assert np.all(out_mask)
    assert out_unc is None
    rebinned_integral = float(np.sum(out_flux * out_widths))
    assert rebinned_integral == pytest.approx(expected_integral, rel=1e-14, abs=1e-14)

    # Also test coarser non-uniform output grid
    coarse_edges = np.array([3.0, 5.1, 9.7, 13.2, 20.0], dtype=np.float64)
    coarse_centers = 0.5 * (coarse_edges[:-1] + coarse_edges[1:])
    coarse_flux, _, coarse_mask = conservative_rebin(
        in_centers,
        in_flux,
        coarse_centers,
        in_edges=in_edges,
        out_edges=coarse_edges,
    )
    assert np.all(coarse_mask)
    assert float(np.sum(coarse_flux * np.diff(coarse_edges))) == pytest.approx(
        expected_integral, rel=1e-14, abs=1e-14
    )


def test_analytic_vs_mc_uncertainty_agreement_on_linear_steps() -> None:
    """Verify Monte Carlo std agrees with exact analytic propagation on linear steps."""
    rng = np.random.default_rng(123)
    x_in = np.linspace(3.0, 12.0, 120)
    y_in = 1.5 * np.exp(-0.5 * ((x_in - 6.2) / 0.25) ** 2) + 0.4
    sig_in = np.linspace(0.02, 0.06, 120)

    # 1. Conservative resampling (linear operator)
    x_out = np.linspace(3.2, 11.8, 45)
    _, analytic_rebin_err, _ = conservative_rebin(x_in, y_in, x_out, in_uncertainty=sig_in)
    assert analytic_rebin_err is not None

    n_mc = 2500
    rebin_draws = np.empty((n_mc, x_out.size), dtype=np.float64)
    for k in range(n_mc):
        y_draw = y_in + rng.normal(0.0, sig_in)
        rebin_draws[k], _, _ = conservative_rebin(x_in, y_draw, x_out)
    mc_rebin_err = np.std(rebin_draws, axis=0, ddof=1)
    assert np.allclose(mc_rebin_err, analytic_rebin_err, rtol=0.08)

    # 2. Savitzky-Golay denoising (linear operator, including edge channels)
    _, analytic_sg_err = denoise_savgol(
        y_in, window_length=7, polyorder=3, uncertainty=sig_in
    )
    assert analytic_sg_err is not None
    sg_draws = np.empty((n_mc, x_in.size), dtype=np.float64)
    for k in range(n_mc):
        y_draw = y_in + rng.normal(0.0, sig_in)
        sg_draws[k], _ = denoise_savgol(y_draw, window_length=7, polyorder=3)
    mc_sg_err = np.std(sg_draws, axis=0, ddof=1)
    assert np.allclose(mc_sg_err, analytic_sg_err, rtol=0.08)

    # 3. Area normalization (linearized delta-method vs MC at high S/N)
    spec_norm = Spectrum(axis=x_in, flux=y_in, uncertainty=sig_in * 0.2)
    step_an = NormalizeStep(method="area", uncertainty_mode="analytic")
    step_mc = NormalizeStep(method="area", uncertainty_mode="mc", n_mc=1500)
    res_an = step_an.apply(spec_norm)
    res_mc = step_mc.apply(spec_norm, rng=np.random.default_rng(77))
    assert res_an.uncertainty is not None and res_mc.uncertainty is not None
    assert np.allclose(res_mc.uncertainty, res_an.uncertainty, rtol=0.10)


def test_resample_edge_cases_and_errors() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        compute_bin_edges(np.array([1.0]))
    with pytest.raises(ValueError, match="strictly increasing"):
        compute_bin_edges(np.array([2.0, 1.0, 3.0]))

    # Descending input axis + uncovered output bin masking
    x_desc = np.array([10.0, 8.0, 6.0, 4.0])
    y_desc = np.array([1.0, 2.0, 3.0, 4.0])
    out_x = np.array([1.0, 2.5, 5.0, 7.0, 9.0, 13.0, 16.0])
    out_y, _, out_mask = conservative_rebin(x_desc, y_desc, out_x)
    assert not out_mask[0] and out_y[0] == 0.0
    assert not out_mask[-1] and out_y[-1] == 0.0
    assert np.all(out_mask[2:5])


def test_baseline_methods_and_evidence_benchmark() -> None:
    bench = benchmark_baselines(seed=42)
    by_method = {b.method: b for b in bench}
    assert set(by_method) == {"arpls", "airpls", "polynomial", "rubberband"}
    # Tuned arPLS achieves lowest baseline RMSE on the multi-continuum PAH benchmark
    assert by_method["arpls"].baseline_rmse < 0.025
    assert by_method["arpls"].baseline_rmse <= by_method["polynomial"].baseline_rmse

    # Held-out benchmark (seed=101) including 9.7 um silicate dip & steep slope
    held = benchmark_baselines_heldout(seed=101)
    sil_arpls = [
        r for r in held if r.continuum_name == "silicate_9p7_dip" and r.method == "arpls"
    ][0]
    sin_arpls = [
        r for r in held if r.continuum_name == "sinusoidal_drift" and r.method == "arpls"
    ][0]
    assert sin_arpls.baseline_rmse < 0.035
    assert sil_arpls.baseline_rmse > 0.10  # documented failure regime on sharp 9.7 um dip

    x = np.linspace(3.0, 20.0, 200)
    y = 0.2 + 0.02 * x + np.exp(-0.5 * ((x - 7.7) / 0.3) ** 2)
    for m in ("arpls", "airpls", "polynomial", "rubberband"):
        est = estimate_baseline(x, y, method=m)  # type: ignore[arg-type]
        assert est.shape == y.shape
        assert np.all(np.isfinite(est))

    with pytest.raises(ValueError, match="Unsupported baseline"):
        estimate_baseline(x, y, method="unknown")  # type: ignore[arg-type]

    spec = Spectrum(axis=x, flux=y, uncertainty=np.full_like(x, 0.01))
    b_step = BaselineStep(method="arpls", uncertainty_mode="mc", n_mc=15)
    out = b_step.apply(spec, rng=np.random.default_rng(1))
    assert out.uncertainty is not None and np.all(out.uncertainty > 0)
    assert out.processing_history[-1]["method"] == "arpls"


def test_denoise_methods_benchmark_and_pywt_error(monkeypatch: pytest.MonkeyPatch) -> None:
    bench = benchmark_denoisers(seed=42, savgol_window=7, savgol_polyorder=3)
    by_m = {b.method: b for b in bench}
    assert by_m["savgol"].snr_gain > 1.3
    assert by_m["savgol"].passed_distortion_gate
    assert by_m["savgol"].width_broadening_pct <= 20.0
    assert by_m["savgol"].height_bias_pct < by_m["wavelet"].height_bias_pct

    x = np.linspace(3.0, 20.0, 200)
    y = np.exp(-0.5 * ((x - 6.2) / 0.2) ** 2) + np.random.default_rng(5).normal(0, 0.03, 200)
    # Pure-NumPy haar fallback works even when pywt is unavailable
    y_wav = denoise_wavelet(y, wavelet="haar", level=3)
    assert y_wav.shape == y.shape

    # Requesting a pywt-only wavelet without PyWavelets raises informative ImportError
    import builtins

    real_import = builtins.__import__

    def _no_pywt(name: str, *args: object, **kwargs: object) -> object:
        if name == "pywt":
            raise ImportError("mocked missing pywt")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", _no_pywt)
    with pytest.raises(ImportError, match="PyWavelets is required"):
        denoise_wavelet(y, wavelet="db4")

    spec = Spectrum(axis=x, flux=y, uncertainty=np.full_like(x, 0.03))
    step = DenoiseStep(method="auto_benchmark", savgol_window=7, savgol_polyorder=3)
    out = step.apply(spec)
    assert out.processing_history[-1]["chosen_method"] == "savgol"
    assert out.processing_history[-1]["benchmark"] is not None


@pytest.mark.optional_deps
def test_denoise_pywavelets_sym4_benchmark() -> None:
    pytest.importorskip("pywt")
    bench_sym4 = benchmark_denoisers(seed=42, wavelet="sym4", wavelet_level=3)
    w_sym4 = [b for b in bench_sym4 if b.method == "wavelet"][0]
    assert w_sym4.snr_gain > 2.0
    assert w_sym4.passed_distortion_gate  # sym4 passes both height <=10% and width <=20%

    bench_swt = benchmark_denoisers(
        seed=42, wavelet="sym4", wavelet_level=3, wavelet_transform="swt"
    )
    w_swt = [b for b in bench_swt if b.method == "wavelet"][0]
    assert w_swt.snr_gain > 2.5
    assert w_swt.position_bias_um < w_sym4.position_bias_um  # SWT eliminates shift bias


def test_mask_normalize_and_composable_pipeline(tmp_path: Path) -> None:
    windows = load_mask_windows("configs/masks_jwst_spitzer.yaml")
    assert any(w.name == "ne_ii_12p81" and w.enabled for w in windows)
    assert any(w.name == "telluric_co2_ground_only" and not w.enabled for w in windows)

    obs = load_bundled_observations()[0]  # ngc7023_like_synth
    cfg = load_config("configs/default.yaml")
    pipeline = PreprocessPipeline.from_config(cfg)
    processed = pipeline.run(obs, seed=42)

    assert processed.axis.size == cfg.grid.num_points
    assert processed.flux_unit == ""
    assert processed.mask is not None
    # [Ne II] 12.81 um masked out
    ne_ii_idx = np.argmin(np.abs(processed.axis - 12.81))
    assert not processed.mask[ne_ii_idx]
    assert "pipeline_config_hash" in processed.metadata
    assert len(processed.processing_history) >= 5

    # YAML serialization round-trip preserves hash and exact output
    yaml_path = tmp_path / "pipeline.yaml"
    pipeline.to_yaml(yaml_path)
    reloaded = PreprocessPipeline.from_yaml(yaml_path)
    assert reloaded.config_hash() == pipeline.config_hash()
    processed_2 = reloaded.run(obs, seed=42)
    assert np.allclose(processed_2.flux, processed.flux)

    # Test max and band_ratio normalizations + toggle disabled step
    norm_max = NormalizeStep(method="max").apply(processed)
    assert norm_max.flux[norm_max.mask].max() == pytest.approx(1.0)
    assert norm_max.uncertainty is not None
    norm_br = NormalizeStep(method="band_ratio", band_window=(7.4, 8.05)).apply(obs)
    assert norm_br.processing_history[-1]["scale_factor"] > 0

    # Disabled step passthroughs & error paths
    assert np.allclose(BaselineStep(enabled=False).apply(obs).flux, obs.flux)
    assert np.allclose(DenoiseStep(enabled=False).apply(obs).flux, obs.flux)
    assert np.allclose(NormalizeStep(enabled=False).apply(obs).flux, obs.flux)
    assert np.allclose(
        DenoiseStep(method="wavelet", n_mc=5).apply(obs).flux,
        denoise_wavelet(obs.flux),
    )
    sg_mc = DenoiseStep(method="savgol", savgol_window=7, uncertainty_mode="mc", n_mc=5)
    assert np.allclose(sg_mc.apply(obs).flux, denoise_savgol(obs.flux, window_length=7)[0])

    disabled_mask = MaskStep(windows=[(3.0, 19.9)], enabled=False).apply(obs)
    assert np.all(disabled_mask.mask)
    with pytest.raises(ValueError, match="almost all spectral channels"):
        MaskStep(windows=[(0.0, 100.0)], enabled=True).apply(obs)
    with pytest.raises(ValueError, match="Unsupported normalize"):
        NormalizeStep(method="median")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="band_window"):
        NormalizeStep(method="band_ratio", band_window=(8.0, 7.0))
    res_disabled = ResampleStep(enabled=False).apply(obs)
    assert np.allclose(res_disabled.flux, obs.flux)

    # Pipeline dict error paths & skip_for_matching ablation toggle
    cfg.preprocess["denoise"]["skip_for_matching"] = True
    match_pipe = PreprocessPipeline.from_config(cfg, for_matching=True)
    den_steps = [s for s in match_pipe.steps if s.step_name == "denoise"]
    assert len(den_steps) == 1 and not den_steps[0].enabled
    with pytest.raises(ValueError, match="Unknown preprocessing step"):
        PreprocessPipeline.from_dict({"steps": [{"step": "nonexistent"}]})
