"""Config-driven, seeded, parallel robustness experiment runner and breaking-point finder."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from astrodust_spec.evaluation.calibration import (
    ScoreProbabilityCalibrator,
    compute_calibration_metrics,
    empirical_p_value,
)
from astrodust_spec.evaluation.null_models import (
    NullMethod,
    build_null_score_distribution,
    generate_block_shuffle_null,
)
from astrodust_spec.matching.base import Matcher, ReferenceLibraryCache
from astrodust_spec.robustness.perturbations import (
    add_baseline_drift,
    add_pink_noise,
    add_white_noise,
    apply_wavelength_drift,
    degrade_resolution,
    mask_spectral_coverage,
    scale_library_with_distractors,
)
from astrodust_spec.types import Spectrum

PerturbationName = Literal[
    "white_noise",
    "pink_noise",
    "resolution",
    "wavelength_offset",
    "nonlinear_drift",
    "baseline_drift",
    "missing_windows",
    "library_scaling",
]


@dataclass(frozen=True)
class RobustnessSweepConfig:
    """Configuration for a seeded robustness perturbation sweep."""

    perturbation: PerturbationName
    levels: tuple[float, ...]
    n_seeds: int = 100
    base_seed: int = 42
    top_k: int = 3
    breaking_point_threshold: float = 0.70
    fdr_alpha: float = 0.05
    n_null: int = 99
    null_method: NullMethod = "block_shuffle"
    n_workers: int = 1
    executor_type: Literal["thread", "process"] = "thread"
    n_bootstrap_ci: int = 300


@dataclass(frozen=True)
class RobustnessTrialRecord:
    """Tidy per-trial output record."""

    method: str
    perturbation: str
    level: float
    seed: int
    trial_id: int
    target_name: str
    top1_hit: int
    topk_hit: int
    reciprocal_rank: float
    true_score: float
    max_distractor_score: float
    score_stability: float
    p_value: float
    null_false_positive: int
    data_origin_label: str


@dataclass(frozen=True)
class RobustnessSummaryRow:
    """Aggregated metrics with 95% bootstrap CIs per ``(method, perturbation, level)``."""

    method: str
    perturbation: str
    level: float
    n_trials: int
    top1_mean: float
    top1_ci95_low: float
    top1_ci95_high: float
    topk_mean: float
    topk_ci95_low: float
    topk_ci95_high: float
    mrr_mean: float
    mrr_ci95_low: float
    mrr_ci95_high: float
    roc_auc: float
    ece: float
    score_stability_mean: float
    null_fpr_05: float
    data_origin_label: str


@dataclass(frozen=True)
class BreakingPoint:
    """Explicit breaking-point summary for a matcher under a perturbation sweep."""

    method: str
    perturbation: str
    breaking_level: float | None
    threshold: float
    baseline_top1: float
    definition: str


@dataclass
class RobustnessReport:
    """Full robustness sweep container with tidy DataFrame, summaries, and breaking points."""

    records: list[RobustnessTrialRecord] = field(default_factory=list)
    summaries: list[RobustnessSummaryRow] = field(default_factory=list)
    breaking_points: list[BreakingPoint] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        """Return tidy per-trial DataFrame (method, perturbation, level, seed, metrics)."""
        return pd.DataFrame([r.__dict__ for r in self.records])

    def summary_dataframe(self) -> pd.DataFrame:
        """Return aggregated per-level summary DataFrame with 95% CIs."""
        return pd.DataFrame([s.__dict__ for s in self.summaries])


def derive_trial_seed(base_seed: int, perturbation: str, level: float, trial_id: int) -> int:
    """Deterministically derive an independent per-trial integer seed."""
    key = f"{base_seed}:{perturbation}:{level:.8g}:{trial_id}".encode()
    return int(hashlib.sha256(key).hexdigest()[:16], 16)


def _apply_perturbation(
    spec: Spectrum,
    perturbation: PerturbationName,
    level: float,
    rng: np.random.Generator,
) -> Spectrum:
    if perturbation == "white_noise":
        return add_white_noise(spec, snr=level, rng=rng)
    if perturbation == "pink_noise":
        return add_pink_noise(spec, snr=level, rng=rng)
    if perturbation == "resolution":
        return degrade_resolution(spec, target_r=level)
    if perturbation == "wavelength_offset":
        return apply_wavelength_drift(spec, offset_um=level)
    if perturbation == "nonlinear_drift":
        return apply_wavelength_drift(
            spec, offset_um=0.5 * level, linear_drift=level, quadratic_drift=level
        )
    if perturbation == "baseline_drift":
        return add_baseline_drift(spec, slope_frac=level, curvature_frac=0.5 * level)
    if perturbation == "missing_windows":
        return mask_spectral_coverage(spec, missing_fraction=level, rng=rng)
    if perturbation == "library_scaling":
        return add_white_noise(spec, snr=25.0, rng=rng)
    raise ValueError(f"Unsupported perturbation: {perturbation!r}")


def _bootstrap_ci95(
    values: Sequence[float],
    rng: np.random.Generator,
    n_boot: int = 300,
) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        val = float(arr[0]) if arr.size == 1 else 0.0
        return val, val
    if float(np.std(arr)) <= 1e-15:
        m = float(np.mean(arr))
        return m, m
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, arr.size, size=arr.size)
        means[b] = float(np.mean(arr[idx]))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _run_single_trial(args: tuple[Any, ...]) -> RobustnessTrialRecord:
    """Top-level picklable worker executing one deterministic perturbation trial."""
    (
        matcher,
        target_spec,
        cache_or_lib,
        perturbation,
        level,
        trial_id,
        base_seed,
        top_k,
        fdr_alpha,
        baseline_score,
        null_dist_scores_col,
        origin_label,
    ) = args

    t_seed = derive_trial_seed(base_seed, perturbation, level, trial_id)
    rng = np.random.default_rng(t_seed)

    q_pert = _apply_perturbation(target_spec, perturbation, level, rng)
    ranked = matcher.match(q_pert, cache_or_lib)
    rank_pos = next(
        (r.rank for r in ranked if r.reference_name == target_spec.name),
        len(ranked) + 1,
    )
    true_res = next(r for r in ranked if r.reference_name == target_spec.name)
    distractor_scores = [r.calibrated_score for r in ranked if r.reference_name != target_spec.name]
    max_dist = max(distractor_scores) if distractor_scores else 0.0

    # Evaluate p-value against search-multiplicity-preserving null distribution
    p_val = empirical_p_value(true_res.calibrated_score, null_dist_scores_col)

    # Null validity check under perturbation: draw a perturbed null probe and test p <= alpha
    null_probe = generate_block_shuffle_null(q_pert, 1, rng=rng)[0]
    null_ranked = matcher.match(null_probe, cache_or_lib)
    null_target_res = next(r for r in null_ranked if r.reference_name == target_spec.name)
    p_null = empirical_p_value(null_target_res.calibrated_score, null_dist_scores_col)

    stability = 1.0 - min(abs(true_res.calibrated_score - baseline_score), 1.0)
    return RobustnessTrialRecord(
        method=matcher.name,
        perturbation=perturbation,
        level=float(level),
        seed=t_seed,
        trial_id=trial_id,
        target_name=target_spec.name,
        top1_hit=1 if rank_pos == 1 else 0,
        topk_hit=1 if rank_pos <= top_k else 0,
        reciprocal_rank=1.0 / rank_pos,
        true_score=float(true_res.calibrated_score),
        max_distractor_score=float(max_dist),
        score_stability=float(stability),
        p_value=float(p_val),
        null_false_positive=1 if p_null <= fdr_alpha else 0,
        data_origin_label=origin_label,
    )


def identify_breaking_point(
    summaries: Sequence[RobustnessSummaryRow],
    *,
    method: str,
    perturbation: str,
    threshold: float = 0.70,
) -> BreakingPoint:
    """Identify breaking point as first level where top-1 95% CI upper bound < threshold."""
    rows = [s for s in summaries if s.method == method and s.perturbation == perturbation]
    if not rows:
        raise ValueError(f"No summary rows for ({method!r}, {perturbation!r}).")

    baseline_top1 = rows[0].top1_mean
    breaking_lvl: float | None = None
    for row in rows:
        if row.top1_ci95_high < threshold:
            breaking_lvl = row.level
            break

    return BreakingPoint(
        method=method,
        perturbation=perturbation,
        breaking_level=breaking_lvl,
        threshold=threshold,
        baseline_top1=baseline_top1,
        definition=(
            f"First level in sweep order where top1_ci95_high < {threshold:.2f}."
        ),
    )


def run_robustness_sweep(
    library: Sequence[Spectrum],
    matchers: Sequence[Matcher],
    config: RobustnessSweepConfig,
    *,
    target_indices: Sequence[int] | None = None,
) -> RobustnessReport:
    """Execute a deterministic, seeded, parallelized robustness perturbation sweep."""
    if config.n_seeds < 1:
        raise ValueError("n_seeds must be at least 1.")
    if config.n_workers < 1:
        raise ValueError("n_workers must be at least 1.")

    origins = {
        s.provenance.origin if s.provenance is not None else "unknown"
        for s in library
    }
    origin_label = (
        "SYNTHETIC_SANITY_CHECK_ONLY (not real-world validation)"
        if "synthetic" in origins
        else f"origins={sorted(origins)}"
    )

    pool_idx = (
        list(target_indices)
        if target_indices is not None
        else [i for i, s in enumerate(library) if "distractor" not in s.name]
    )
    if not pool_idx:
        pool_idx = [0]

    report = RobustnessReport()
    base_cache = ReferenceLibraryCache(library)
    base_cache.get_matrix()
    base_cache.get_peaks()

    for matcher in matchers:
        # Unperturbed baseline scores for score-stability measurement
        base_scores: dict[str, float] = {}
        for idx in pool_idx:
            t_s = library[idx]
            b_res = next(r for r in matcher.match(t_s, base_cache) if r.reference_name == t_s.name)
            base_scores[t_s.name] = float(b_res.calibrated_score)

        for level in config.levels:
            if config.perturbation == "library_scaling":
                lvl_lib = scale_library_with_distractors(
                    library,
                    target_size=int(level),
                    seed=config.base_seed + int(level),
                )
                lvl_cache = ReferenceLibraryCache(lvl_lib)
                lvl_cache.get_matrix()
                lvl_cache.get_peaks()
            else:
                lvl_cache = base_cache

            # Build search-multiplicity-preserving perturbed null distributions once per target
            # at this (perturbation, level) using dedicated null seed offset.
            null_cols: dict[str, Any] = {}
            for idx in pool_idx:
                t_s = library[idx]
                rng_null_p = np.random.default_rng(
                    derive_trial_seed(config.base_seed + 99991, config.perturbation, level, idx)
                )
                q_ref_pert = _apply_perturbation(t_s, config.perturbation, level, rng_null_p)
                ndist = build_null_score_distribution(
                    q_ref_pert,
                    lvl_cache,
                    matcher,
                    null_method=config.null_method,
                    n_null=config.n_null,
                    seed=config.base_seed + 5000 + idx,
                )
                col_i = list(ndist.reference_names).index(t_s.name)
                null_cols[t_s.name] = ndist.scores[:, col_i]

            tasks: list[tuple[Any, ...]] = []
            for trial_id in range(config.n_seeds):
                t_idx = pool_idx[trial_id % len(pool_idx)]
                t_spec = library[t_idx]
                tasks.append(
                    (
                        matcher,
                        t_spec,
                        lvl_cache,
                        config.perturbation,
                        float(level),
                        trial_id,
                        config.base_seed,
                        config.top_k,
                        config.fdr_alpha,
                        base_scores[t_spec.name],
                        null_cols[t_spec.name],
                        origin_label,
                    )
                )

            if config.n_workers == 1:
                trial_records = [_run_single_trial(t) for t in tasks]
            elif config.executor_type == "process":
                with ProcessPoolExecutor(max_workers=config.n_workers) as pool:
                    trial_records = list(pool.map(_run_single_trial, tasks))
            else:
                with ThreadPoolExecutor(max_workers=config.n_workers) as pool:
                    trial_records = list(pool.map(_run_single_trial, tasks))

            # Sort deterministically by trial_id so output order is worker-count invariant
            trial_records.sort(key=lambda r: r.trial_id)
            report.records.extend(trial_records)

            # Aggregate metrics + 95% bootstrap CIs
            boot_rng = np.random.default_rng(
                derive_trial_seed(config.base_seed + 77777, config.perturbation, level, 0)
            )
            top1_vals = [float(r.top1_hit) for r in trial_records]
            topk_vals = [float(r.topk_hit) for r in trial_records]
            mrr_vals = [r.reciprocal_rank for r in trial_records]

            t1_lo, t1_hi = _bootstrap_ci95(top1_vals, boot_rng, config.n_bootstrap_ci)
            tk_lo, tk_hi = _bootstrap_ci95(topk_vals, boot_rng, config.n_bootstrap_ci)
            mr_lo, mr_hi = _bootstrap_ci95(mrr_vals, boot_rng, config.n_bootstrap_ci)

            y_bin = np.array([1] * len(trial_records) + [0] * len(trial_records))
            sc_bin = np.array(
                [r.true_score for r in trial_records]
                + [r.max_distractor_score for r in trial_records]
            )
            auc = (
                float(roc_auc_score(y_bin, sc_bin))
                if float(np.std(sc_bin)) > 1e-12
                else 0.5
            )
            # Out-of-fold Platt probability calibration so ECE reflects held-out calibration
            if len(np.unique(y_bin)) == 2 and float(np.std(sc_bin)) > 1e-12 and y_bin.size >= 4:
                oof_probs = np.empty_like(sc_bin, dtype=np.float64)
                half = np.arange(sc_bin.size) % 2 == 0
                for train_m, test_m in ((half, ~half), (~half, half)):
                    if (
                        len(np.unique(y_bin[train_m])) < 2
                        or float(np.std(sc_bin[train_m])) <= 1e-12
                    ):
                        oof_probs[test_m] = 0.5
                    else:
                        oof_probs[test_m] = (
                            ScoreProbabilityCalibrator("platt")
                            .fit(sc_bin[train_m], y_bin[train_m])
                            .predict_proba(sc_bin[test_m])
                        )
                ece_val = compute_calibration_metrics(oof_probs, y_bin, n_bins=5).ece
            else:
                ece_val = 0.0

            report.summaries.append(
                RobustnessSummaryRow(
                    method=matcher.name,
                    perturbation=config.perturbation,
                    level=float(level),
                    n_trials=len(trial_records),
                    top1_mean=float(np.mean(top1_vals)),
                    top1_ci95_low=t1_lo,
                    top1_ci95_high=t1_hi,
                    topk_mean=float(np.mean(topk_vals)),
                    topk_ci95_low=tk_lo,
                    topk_ci95_high=tk_hi,
                    mrr_mean=float(np.mean(mrr_vals)),
                    mrr_ci95_low=mr_lo,
                    mrr_ci95_high=mr_hi,
                    roc_auc=auc,
                    ece=ece_val,
                    score_stability_mean=float(np.mean([r.score_stability for r in trial_records])),
                    null_fpr_05=float(np.mean([r.null_false_positive for r in trial_records])),
                    data_origin_label=origin_label,
                )
            )

        bp = identify_breaking_point(
            report.summaries,
            method=matcher.name,
            perturbation=config.perturbation,
            threshold=config.breaking_point_threshold,
        )
        report.breaking_points.append(bp)

    return report
