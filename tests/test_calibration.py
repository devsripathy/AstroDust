"""Tests for Step 6 null models, empirical p-values, BH/BY FDR, ECE/Brier, and FG priors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.stats import kstest

from astrodust_spec.cli import main as cli_main
from astrodust_spec.evaluation import (
    ScoreProbabilityCalibrator,
    benjamini_hochberg,
    benjamini_yekutieli,
    build_null_score_distribution,
    calibrate_match_results,
    calibrated_ece,
    check_multiplicity_feasibility,
    compute_calibration_metrics,
    compute_fg_consistency,
    compute_top1_margin_test,
    empirical_p_value,
    generate_block_shuffle_null,
    gpd_tail_p_value,
    max_stat_adjusted_p_values,
)
from astrodust_spec.io import load_bundled_observations, load_bundled_sample_library
from astrodust_spec.matching import (
    PeakSetMatcher,
    ReferenceLibraryCache,
    ShiftBroadenMatcher,
    VectorMatcher,
)
from astrodust_spec.preprocess import BaselineStep, DenoiseStep, PreprocessPipeline, ResampleStep
from astrodust_spec.types import Spectrum


def test_shift_broaden_null_equivalence_and_search_multiplicity_proof() -> None:
    """Prove batched null matches ShiftBroadenMatcher and unsearched null is anti-conservative."""
    refs = load_bundled_sample_library()
    obs = load_bundled_observations()[0]  # ngc7023_like_synth (synthetic)
    pipe = PreprocessPipeline(
        [
            ResampleStep(min_value=3.0, max_value=20.0, num_points=425),
            BaselineStep(method="arpls", params={"lam": 1e6}, uncertainty_mode="analytic"),
        ]
    )
    q_proc = pipe.run(obs, seed=42)
    cache = ReferenceLibraryCache([refs[2]], pipeline=pipe)  # pah_cation_compact_synth
    sb = ShiftBroadenMatcher(shift_max=0.16, broaden_grid=(0.0, 0.04, 0.08))

    # 1. Exact equivalence between fast vectorized null path and looping sb.match()
    dist_fast = build_null_score_distribution(
        q_proc, cache, sb, null_method="block_shuffle", n_null=12, seed=1001
    )
    null_specs = generate_block_shuffle_null(
        q_proc, 12, rng=np.random.default_rng(1001)
    )
    loop_scores = np.array([sb.match(ns, cache)[0].calibrated_score for ns in null_specs])
    assert np.allclose(dist_fast.scores[:, 0], loop_scores, atol=1e-12)
    assert dist_fast.n_search_grid_points > 1

    # 2. Unsearched null (VectorMatcher) gives lower null scores and smaller (anti-conservative) p
    vec = VectorMatcher("cosine")
    dist_nosearch = build_null_score_distribution(
        q_proc, cache, vec, null_method="block_shuffle", n_null=400, seed=1001
    )
    dist_search = build_null_score_distribution(
        q_proc, cache, sb, null_method="block_shuffle", n_null=400, seed=1001
    )
    assert np.mean(dist_search.scores[:, 0]) > np.mean(dist_nosearch.scores[:, 0])
    assert np.quantile(dist_search.scores[:, 0], 0.95) > np.quantile(
        dist_nosearch.scores[:, 0], 0.95
    )

    # Evaluate an unrelated random-shift spectrum under ShiftBroadenMatcher using both nulls
    probe = Spectrum(
        axis=q_proc.axis,
        flux=np.roll(q_proc.flux, 95),
        name="unrelated_shifted",
    )
    obs_sb_score = sb.match(probe, cache)[0].calibrated_score
    p_correct = empirical_p_value(obs_sb_score, dist_search.scores[:, 0])
    p_biased_nosearch = empirical_p_value(obs_sb_score, dist_nosearch.scores[:, 0])
    assert p_biased_nosearch <= p_correct


def test_empirical_p_never_zero_and_null_uniformity_ks() -> None:
    """Verify minimum achievable p = 1/(1+N) and uniform p-values under H0 (separate seeds)."""
    refs = load_bundled_sample_library()
    target = refs[2]
    vec = VectorMatcher("cosine", include_band_diagnostics=False)

    # Default n_null = 2000 -> p_min = 1/2001
    dist_2000 = build_null_score_distribution(
        target, [target], vec, null_method="block_shuffle", n_null=2000, seed=1001
    )
    p_min = empirical_p_value(10.0, dist_2000.scores[:, 0])
    assert p_min == pytest.approx(1.0 / 2001.0)
    assert p_min > 0.0

    # Generate 150 independent null evaluation spectra with DIFFERENT seed (2026 != 1001)
    eval_nulls = generate_block_shuffle_null(
        target, 150, rng=np.random.default_rng(2026)
    )
    eval_scores = np.array([vec.match(s, [target])[0].calibrated_score for s in eval_nulls])
    p_vals = np.array([empirical_p_value(float(sc), dist_2000.scores[:, 0]) for sc in eval_scores])

    ks_res = kstest(p_vals, "uniform")
    assert ks_res.pvalue > 0.05
    # Empirical FPR at alpha=0.05 should sit near 0.05 (within [0.01, 0.12] for N=150)
    fpr_05 = float(np.mean(p_vals <= 0.05))
    assert 0.01 <= fpr_05 <= 0.12


def test_fdr_bh_and_by_control_and_calibration_metrics() -> None:
    """Verify BY/BH FDR control on correlated/mixed p-values and ECE/Brier computation."""
    rng = np.random.default_rng(303)
    # 5 true positives (small p) + 25 true nulls (uniform p) across 40 trials
    fdr_bh_list: list[float] = []
    fdr_by_list: list[float] = []
    for _ in range(40):
        p_true = rng.uniform(0.0, 0.002, size=5)
        p_false = rng.uniform(0.0, 1.0, size=25)
        p_all = np.concatenate([p_true, p_false])
        is_false = np.array([False] * 5 + [True] * 25)

        q_bh = benjamini_hochberg(p_all)
        q_by = benjamini_yekutieli(p_all)
        assert np.all(q_by >= q_bh - 1e-15)  # BY is strictly more conservative than BH

        for q_arr, store in ((q_bh, fdr_bh_list), (q_by, fdr_by_list)):
            rej = q_arr <= 0.05
            fdp = float(np.sum(rej & is_false)) / max(int(np.sum(rej)), 1)
            store.append(fdp)

    assert np.mean(fdr_bh_list) <= 0.08
    assert np.mean(fdr_by_list) <= 0.05

    # Reliability diagram / ECE / Brier sanity check + isotonic calibrator
    probs = np.array([0.05, 0.10, 0.85, 0.95, 0.90, 0.15])
    labels = np.array([0, 0, 1, 1, 1, 0])
    rep = compute_calibration_metrics(probs, labels, n_bins=5)
    assert 0.0 <= rep.brier_score < 0.05
    assert 0.0 <= rep.ece < 0.15
    assert sum(rep.bin_counts) == 6

    cal = ScoreProbabilityCalibrator(method="isotonic").fit(probs, labels)
    cal_p = cal.predict_proba(np.array([0.05, 0.95]))
    assert cal_p[0] < 0.2 and cal_p[1] > 0.8


def test_calibrate_match_results_with_fg_prior_and_null_comparison() -> None:
    """Populate MatchResult p_value/q_value with pre- and post-prior diagnostics."""
    refs = load_bundled_sample_library()
    obs = load_bundled_observations()[0]  # ngc7023_like_synth (synthetic)
    pipe = PreprocessPipeline(
        [
            ResampleStep(min_value=3.0, max_value=20.0, num_points=425),
            BaselineStep(method="arpls", params={"lam": 1e6}, uncertainty_mode="analytic"),
        ]
    )
    q_proc = pipe.run(obs, seed=42)
    cache = ReferenceLibraryCache(refs, pipeline=pipe)
    sb = ShiftBroadenMatcher(shift_max=0.12, broaden_grid=(0.0, 0.04))
    raw_res = sb.match(q_proc, cache)

    # Compare all three null models
    cal_by_method = {}
    for nm in ("block_shuffle", "random_shift", "synthetic_peaks"):
        cal = calibrate_match_results(
            q_proc,
            cache,
            raw_res,
            sb,
            null_method=nm,  # type: ignore[arg-type]
            n_null=300,
            fdr_method="by",
            seed=1001,
        )
        cal_by_method[nm] = cal
        top = cal[0]
        assert top.p_value is not None and top.p_value >= 1.0 / 301.0
        assert top.q_value is not None
        assert top.fg_consistency is not None
        assert "p_value_raw" in top.details and "p_value_prior" in top.details
        assert "q_value_by_raw" in top.details and "q_value_bh_raw" in top.details
        assert "decision_raw" in top.details and "decision_prior" in top.details

    # FG consistency higher for PAH cation than silicate distractor on NGC 7023-like spectrum
    fg_cat = compute_fg_consistency(q_proc, cache.get_processed()[2])
    fg_sil = compute_fg_consistency(q_proc, cache.get_processed()[0])
    assert fg_cat > fg_sil


def test_null_with_pipeline_general_matcher_and_platt_calibrator() -> None:
    refs = load_bundled_sample_library()
    pipe = PreprocessPipeline([ResampleStep(min_value=3.0, max_value=20.0, num_points=250)])
    q_proc = pipe.run(refs[2], seed=42)
    cache = ReferenceLibraryCache([refs[2]], pipeline=pipe)

    # Exercise general matcher fallback (PeakSetMatcher) and preprocess_pipeline inside null builder
    pk_dist = build_null_score_distribution(
        q_proc,
        cache,
        PeakSetMatcher(),
        null_method="random_shift",
        n_null=6,
        preprocess_pipeline=pipe,
        seed=1001,
    )
    assert pk_dist.scores.shape == (6, 1)

    # Exercise Pearson ShiftBroaden batch null + Platt calibrator
    sb_pearson = ShiftBroadenMatcher(shift_max=0.06, broaden_grid=(0.0,), base_metric="pearson")
    sb_dist = build_null_score_distribution(
        q_proc, cache, sb_pearson, null_method="synthetic_peaks", n_null=6, seed=1001
    )
    assert sb_dist.scores.shape == (6, 1)

    platt = ScoreProbabilityCalibrator(method="platt").fit(
        [0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]
    )
    preds = platt.predict_proba([0.1, 0.9])
    assert preds[0] < 0.5 < preds[1]


def test_multiplicity_feasibility_and_cli_warning(tmp_path: Path) -> None:
    feas_bad = check_multiplicity_feasibility(30, 300, fdr_method="by", alpha=0.05)
    assert not feas_bad.is_feasible
    assert feas_bad.required_n_null >= 2395
    assert feas_bad.warning_message is not None

    feas_ok = check_multiplicity_feasibility(30, feas_bad.required_n_null, fdr_method="by")
    assert feas_ok.is_feasible
    assert feas_ok.warning_message is None

    refs = load_bundled_sample_library()
    vec = VectorMatcher("cosine", include_band_diagnostics=False)
    res = vec.match(refs[2], refs)
    with pytest.warns(UserWarning, match="Multiplicity feasibility failure"):
        cal = calibrate_match_results(
            refs[2], refs, res, vec, null_method="block_shuffle", n_null=50, fdr_method="by"
        )
    assert cal[0].details["multiplicity_feasible"] is False
    assert cal[0].details["required_n_null"] > 50

    cfg_path = tmp_path / "unfeasible.yaml"
    out_dir = tmp_path / "out"
    cfg_path.write_text(
        f"calibration:\n  n_references: 50\n  n_null: 200\n  fdr_method: by\n  fdr_alpha: 0.05\n"
        f"outputs:\n  dir: {out_dir.as_posix()}\n  save_manifest: false\n",
        encoding="utf-8",
    )
    with pytest.warns(UserWarning, match="Multiplicity feasibility failure"):
        rc = cli_main(["match", "--config", str(cfg_path)])
    assert rc == 0


def test_gpd_tail_and_max_stat_adjusted_p_values() -> None:
    rng = np.random.default_rng(77)
    nulls = rng.beta(2.0, 8.0, size=400)
    obs = float(np.max(nulls)) + 0.08
    p_emp = empirical_p_value(obs, nulls)
    p_gpd = gpd_tail_p_value(obs, nulls)
    assert 1e-12 <= p_gpd <= p_emp

    mat = rng.uniform(0.0, 0.7, size=(199, 6))
    obs_vec = np.array([0.85, 0.50, 0.40, 0.30, 0.20, 0.10])
    p_max = max_stat_adjusted_p_values(obs_vec, mat)
    assert p_max.shape == (6,)
    assert p_max[0] == pytest.approx(1.0 / 200.0)
    assert np.all(np.diff(p_max) >= -1e-15)


def test_top1_vs_top2_margin_test() -> None:
    refs = load_bundled_sample_library()
    target = refs[2]
    # Ambiguous near-identical copy + tiny perturbation under noise
    rng = np.random.default_rng(99)
    near_copy = Spectrum(
        axis=target.axis.copy(),
        flux=np.clip(target.flux * 0.995 + 0.002, 0.0, None),
        name="near_copy",
    )
    noisy_q = Spectrum(
        axis=target.axis.copy(),
        flux=target.flux + rng.normal(0.0, 0.05 * float(np.max(target.flux)), target.flux.size),
        name="noisy_q",
    )
    amb = compute_top1_margin_test(noisy_q, target, near_copy, n_boot=150, seed=42)
    assert amb.is_ambiguous
    assert amb.p_value_margin > 0.05

    distinct = refs[0]  # silicate distractor
    clear = compute_top1_margin_test(noisy_q, target, distinct, n_boot=150, seed=42)
    assert not clear.is_ambiguous
    assert clear.margin > 0.2
    assert clear.p_value_margin <= 0.05

    # Exact ties and short arrays yield is_ambiguous=True, p_value_margin=1.0
    tie = compute_top1_margin_test(target, target, target, n_boot=50)
    assert tie.is_ambiguous and tie.margin == pytest.approx(0.0) and tie.p_value_margin == 1.0
    short = Spectrum(axis=np.arange(6, dtype=float), flux=np.ones(6), name="short")
    assert compute_top1_margin_test(short, short, short, n_boot=50).is_ambiguous

    # Matcher-specific scoring: Pearson VectorMatcher, SAM, ShiftBroadenMatcher + penalties, PeakSet
    pear = VectorMatcher("pearson", include_band_diagnostics=False)
    sam_m = VectorMatcher("sam", include_band_diagnostics=False)
    res_p = compute_top1_margin_test(noisy_q, target, distinct, matcher=pear, n_boot=80)
    res_s = compute_top1_margin_test(noisy_q, target, distinct, matcher=sam_m, n_boot=80)
    assert not res_p.is_ambiguous and not res_s.is_ambiguous

    pipe_sg = PreprocessPipeline(
        [DenoiseStep(method="savgol", savgol_window=5, savgol_polyorder=2)]
    )
    q_sg = pipe_sg.run(noisy_q, seed=42)
    sb_pear = ShiftBroadenMatcher(shift_max=0.05, broaden_grid=(0.0, 0.03), base_metric="pearson")
    res_sb = compute_top1_margin_test(
        q_sg,
        target,
        distinct,
        shift1=0.01,
        broaden1=0.02,
        penalty1=0.001,
        penalty2=0.02,
        matcher=sb_pear,
        n_boot=80,
    )
    assert not res_sb.is_ambiguous

    pk_res = compute_top1_margin_test(
        noisy_q, target, distinct, matcher=PeakSetMatcher(), n_boot=30, seed=42
    )
    assert pk_res.score1 >= pk_res.score2


def test_calibration_edge_cases_and_error_guards() -> None:
    assert check_multiplicity_feasibility(10, 200, fdr_method="bh", alpha=0.05).is_feasible
    for bad_kwargs in (
        {"n_references": 0, "n_null": 10},
        {"n_references": 5, "n_null": 0},
        {"n_references": 5, "n_null": 10, "alpha": 0.0},
        {"n_references": 5, "n_null": 10, "fdr_method": "invalid"},
    ):
        with pytest.raises(ValueError):
            check_multiplicity_feasibility(**bad_kwargs)  # type: ignore[arg-type]

    # GPD edge cases: tiny n_null, ties, constant array, n_ge >= 10 fallback, empty array
    tiny_null = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    assert gpd_tail_p_value(0.8, tiny_null) == pytest.approx(1.0 / 6.0)
    ties_null = np.full(40, 0.5)
    assert gpd_tail_p_value(0.7, ties_null) == pytest.approx(1.0 / 41.0)
    beta_null = np.linspace(0.0, 0.8, 100)
    assert gpd_tail_p_value(0.2, beta_null) == pytest.approx(empirical_p_value(0.2, beta_null))
    with pytest.raises(ValueError):
        gpd_tail_p_value(0.5, np.array([]))
    with pytest.raises(ValueError):
        empirical_p_value(0.5, np.array([]))
    with pytest.raises(ValueError):
        max_stat_adjusted_p_values([0.5, 0.4], np.ones((10, 3)))

    assert benjamini_hochberg([]).size == 0
    assert benjamini_yekutieli([]).size == 0
    assert calibrated_ece([0.1, 0.9], [0, 1]) == 0.0
    assert calibrated_ece([0.1, 0.2, 0.3, 0.4], [1, 1, 1, 1]) == 0.0
    with pytest.raises(ValueError):
        calibrated_ece([0.1, 0.2, 0.3, 0.4], [0, 0, 1, 1], test_frac=1.0)
    with pytest.raises(ValueError):
        ScoreProbabilityCalibrator(method="bad")  # type: ignore[arg-type]
    with pytest.raises(RuntimeError):
        ScoreProbabilityCalibrator(method="isotonic").predict_proba([0.5])
    with pytest.raises(RuntimeError):
        ScoreProbabilityCalibrator(method="platt").predict_proba([0.5])

    # Run calibrate_match_results with tail_method='gpd' and coarse shift_step check
    refs = load_bundled_sample_library()
    vec = VectorMatcher("cosine", include_band_diagnostics=False)
    res_gpd = calibrate_match_results(
        refs[2], refs, vec.match(refs[2], refs), vec, null_method="block_shuffle",
        n_null=60, tail_method="gpd", fdr_method="bh",
    )
    assert res_gpd[0].details["tail_method"] == "gpd"
    assert res_gpd[0].p_value is not None and res_gpd[0].p_value >= 1e-12
