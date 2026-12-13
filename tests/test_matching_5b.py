"""Tests for Step 5b matchers: Sakoe-Chiba DTW, L1-NNLS mixture, neural baseline, and harness."""

from __future__ import annotations

import builtins

import numpy as np
import pytest

from astrodust_spec.io import load_bundled_sample_library
from astrodust_spec.matching import (
    MixtureMatcher,
    NeuralEmbeddingMatcher,
    PeakSetMatcher,
    ReferenceLibraryCache,
    SakoeChibaDTWMatcher,
    ShiftBroadenMatcher,
    VectorMatcher,
    compare_matchers,
    format_comparison_table,
    generate_synthetic_stress_library,
)
from astrodust_spec.matching.dtw import sakoe_chiba_dtw
from astrodust_spec.types import Spectrum


def test_sakoe_chiba_dtw_shift_and_band_constraint() -> None:
    refs = load_bundled_sample_library()
    target = refs[0]  # pah_neutral_compact_synth
    x = target.axis

    # Self-match gives distance ~0, score ~1, p_value=None
    matcher = SakoeChibaDTWMatcher(sakoe_chiba_radius=12)
    res_self = matcher.match(target, refs)
    assert res_self[0].reference_name == target.name
    assert res_self[0].raw_score == pytest.approx(0.0, abs=1e-9)
    assert res_self[0].calibrated_score == pytest.approx(1.0, abs=1e-9)
    assert res_self[0].p_value is None

    # Shifted spectrum (+0.08 um = 4 channels) aligns within radius=12
    shifted_y = np.interp(x - 0.08, x, target.flux, left=0.0, right=0.0)
    q_shifted = Spectrum(axis=x, flux=shifted_y, name="shifted_probe")
    res_sh = matcher.match(q_shifted, refs)
    assert res_sh[0].reference_name == target.name
    assert res_sh[0].shift == pytest.approx(0.08, abs=0.05)

    # Sakoe-Chiba band constraint: narrow spike at index 10 vs index 40
    ax_s = np.linspace(0.0, 5.0, 60)
    a = np.zeros(60)
    b = np.zeros(60)
    a[10] = 1.0
    b[40] = 1.0
    d_tight, _ = sakoe_chiba_dtw(a, b, ax_s, radius=5)
    d_wide, _ = sakoe_chiba_dtw(a, b, ax_s, radius=35)
    assert d_tight > d_wide
    assert d_wide == pytest.approx(0.0, abs=1e-9)


def test_mixture_snr_sweep_and_collinear_references() -> None:
    refs = load_bundled_sample_library()
    x = refs[0].axis
    # Construct unit-L2-normalized ground truth mixture of 3 components
    w_true = np.array([0.30, 0.55, 0.15, 0.0, 0.0, 0.0], dtype=np.float64)
    col_units = np.column_stack(
        [r.flux / np.linalg.norm(r.flux) for r in refs]
    )
    clean_mix = col_units @ w_true

    # Well-conditioned library condition number + coefficient error across SNR sweep
    snr_errors: dict[float, float] = {}
    matcher = MixtureMatcher(l1_alpha=0.005, n_bootstrap=40, seed=42)
    for snr in (10.0, 20.0, 50.0):
        sigma = float(np.max(clean_mix)) / snr
        noise = np.random.default_rng(77).normal(0.0, sigma, size=x.size)
        y = np.clip(clean_mix + noise, 0.0, None)
        q = Spectrum(axis=x, flux=y, uncertainty=np.full_like(x, sigma), name=f"mix_snr_{snr}")
        fit = matcher.fit_mixture(q, refs)
        assert fit.condition_number < 20.0
        mae = float(np.mean(np.abs(fit.normalized_weights - w_true)))
        snr_errors[snr] = mae
        assert fit.match_results[0].p_value is None

    assert snr_errors[50.0] < 0.02
    assert snr_errors[20.0] < 0.03
    assert snr_errors[50.0] <= snr_errors[10.0]

    # Near-collinear library test: duplicate ref[2] (pah_cation_compact_synth) with 1% mix
    w_true_pah = np.array([0.0, 0.15, 0.55, 0.0, 0.30, 0.0], dtype=np.float64)
    clean_pah = col_units @ w_true_pah
    near_dup_flux = refs[2].flux * 0.99 + refs[3].flux * 0.01
    near_dup = Spectrum(
        axis=x,
        flux=near_dup_flux,
        name="pah_cation_near_isomer",
        provenance=refs[2].provenance,
    )
    collinear_lib = [*refs, near_dup]
    noise_20 = np.random.default_rng(77).normal(0.0, float(np.max(clean_pah)) / 20.0, size=x.size)
    y_20 = clean_pah + noise_20
    q_20 = Spectrum(axis=x, flux=y_20, name="mix_collinear")
    fit_col = matcher.fit_mixture(q_20, collinear_lib)
    # Condition number spikes when near-collinear isomer is present, and bootstrap std grows
    assert fit_col.condition_number > 100.0
    assert fit_col.r2_score > 0.88
    assert max(fit_col.weight_std[2], fit_col.weight_std[-1]) > 0.05
    # Combined weight of ref[2] and its near-isomer still recovers ~0.55
    combined_cation = fit_col.normalized_weights[2] + fit_col.normalized_weights[-1]
    assert combined_cation == pytest.approx(0.55, abs=0.08)

    # Missing emcee error path
    with pytest.raises(ImportError, match="emcee is required"):
        MixtureMatcher(use_bayes=True).fit_mixture(q_20, refs)


def test_neural_experimental_and_common_comparison_harness() -> None:
    refs = load_bundled_sample_library()
    x = refs[0].axis

    # Deterministic seeded experimental matcher
    n1 = NeuralEmbeddingMatcher(latent_dim=10, seed=42, max_iter=150)
    n2 = NeuralEmbeddingMatcher(latent_dim=10, seed=42, max_iter=150)
    res1 = n1.match(refs[1], refs)
    res2 = n2.match(refs[1], refs)
    assert res1[0].experimental is True
    assert res1[0].p_value is None
    assert res1[0].reference_name == refs[1].name
    assert res1[0].calibrated_score == pytest.approx(res2[0].calibrated_score, rel=1e-12)

    # Missing PyTorch error path when backend="torch"
    real_import = builtins.__import__

    def _no_torch(name: str, *args: object, **kwargs: object) -> object:
        if name == "torch" or name.startswith("torch."):
            raise ImportError("mocked missing torch")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    old_import = builtins.__import__
    try:
        builtins.__import__ = _no_torch  # type: ignore[assignment]
        with pytest.raises(ImportError, match="PyTorch is required"):
            NeuralEmbeddingMatcher(backend="torch").match(refs[0], refs)
    finally:
        builtins.__import__ = old_import  # type: ignore[assignment]

    # Common comparison harness across all matchers on slightly shifted noisy queries
    rng = np.random.default_rng(12)
    queries: list[tuple[Spectrum, str]] = []
    for ref in refs:
        sh = 0.04
        y_sh = np.interp(x - sh, x, ref.flux, left=0.0, right=0.0)
        y_q = np.clip(y_sh + rng.normal(0.0, 0.015, size=x.size), 0.0, None)
        queries.append(
            (
                Spectrum(axis=x, flux=y_q, name=f"probe_{ref.name}", provenance=ref.provenance),
                ref.name,
            )
        )

    cache = ReferenceLibraryCache(refs)
    matchers = [
        VectorMatcher("cosine"),
        VectorMatcher("pearson"),
        VectorMatcher("sam"),
        PeakSetMatcher(),
        ShiftBroadenMatcher(shift_max=0.15, broaden_grid=(0.0, 0.04)),
        SakoeChibaDTWMatcher(sakoe_chiba_radius=8),
        MixtureMatcher(l1_alpha=0.01, n_bootstrap=15),
        NeuralEmbeddingMatcher(latent_dim=10, seed=42, max_iter=150),
    ]
    rows = compare_matchers(queries, cache, matchers)
    table = format_comparison_table(rows)
    assert "SYNTHETIC_SANITY_CHECK_ONLY" in table
    assert len(rows) == 8
    for row in rows:
        assert 0.0 <= row.top1_accuracy <= 1.0
        assert 0.0 <= row.mrr <= 1.0
        assert row.runtime_sec >= 0.0


def test_stress_library_size_and_near_isomer_distractors() -> None:
    lib = generate_synthetic_stress_library(n_entries=54, seed=42)
    assert len(lib) >= 50
    assert all(s.provenance is not None and s.provenance.origin == "synthetic" for s in lib)
    # Verify near-isomer distractors have >0.95 cosine similarity to base PAH templates
    vec = VectorMatcher("cosine")
    isomer_01 = [s for s in lib if s.name.endswith("_isomer_01")][0]
    res = vec.match(isomer_01, lib[:6])
    assert res[0].calibrated_score > 0.95


@pytest.mark.optional_deps
def test_mixture_bayesian_emcee_optional() -> None:
    pytest.importorskip("emcee")
    refs = load_bundled_sample_library()
    fit = MixtureMatcher(
        l1_alpha=0.01, n_bootstrap=10, use_bayes=True, n_mcmc_steps=40
    ).fit_mixture(refs[2], refs)
    assert "bayes_median_weight" in fit.match_results[0].details


@pytest.mark.optional_deps
def test_neural_torch_backend_optional() -> None:
    pytest.importorskip("torch")
    refs = load_bundled_sample_library()
    res = NeuralEmbeddingMatcher(backend="torch", latent_dim=8, seed=42).match(refs[1], refs)
    assert res[0].experimental is True
    assert res[0].details["backend"] == "torch"
