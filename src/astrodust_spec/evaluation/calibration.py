"""Empirical p-values, BH/BY FDR control, reliability calibration, and PAH priors."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from astrodust_spec.evaluation.null_models import (
    NullDistribution,
    NullMethod,
    build_null_score_distribution,
)
from astrodust_spec.io.sample_data import load_functional_group_table
from astrodust_spec.matching.base import Matcher, ReferenceLibraryCache, align_spectrum_to_grid
from astrodust_spec.peaks.detect import estimate_local_noise_mad
from astrodust_spec.preprocess.pipeline import PreprocessPipeline
from astrodust_spec.types import FloatArray, MatchResult, Spectrum

FDRMethod = Literal["by", "bh"]


def empirical_p_value(
    observed_score: float,
    null_scores: NDArray[np.float64],
) -> float:
    """Compute Phipson-Smyth empirical one-sided p-value ``(1 + #{null >= obs}) / (1 + N)``.

    Important: An empirical p-value is a frequentist tail probability under the null
    hypothesis H0 (unrelated/random spectral shape), **not** a posterior probability
    of molecular identity. Never returns ``p = 0``; the minimum achievable p-value
    for ``N`` null samples is ``1 / (1 + N)`` (``1 / 2001 ~= 4.998e-4`` at ``N = 2000``).
    """
    arr = np.asarray(null_scores, dtype=np.float64)
    if arr.size < 1:
        raise ValueError("null_scores must contain at least 1 sample.")
    n_ge = int(np.sum(arr >= observed_score))
    return float((1 + n_ge) / (1 + arr.size))


def benjamini_hochberg(p_values: Sequence[float] | NDArray[np.float64]) -> FloatArray:
    """Benjamini-Hochberg step-up FDR adjusted q-values (valid under independence/PRDS)."""
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    p_sorted = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_q = (m / ranks) * p_sorted
    # Enforce monotonicity from largest to smallest rank
    q_sorted = np.minimum.accumulate(raw_q[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q = np.empty_like(p)
    q[order] = q_sorted
    return q


def benjamini_yekutieli(p_values: Sequence[float] | NDArray[np.float64]) -> FloatArray:
    """Benjamini-Yekutieli FDR adjusted q-values (valid under arbitrary dependence)."""
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    if m == 0:
        return np.array([], dtype=np.float64)
    c_m = float(np.sum(1.0 / np.arange(1, m + 1, dtype=np.float64)))
    order = np.argsort(p)
    p_sorted = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_q = (m * c_m / ranks) * p_sorted
    q_sorted = np.minimum.accumulate(raw_q[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q = np.empty_like(p)
    q[order] = q_sorted
    return q


@dataclass(frozen=True)
class CalibrationReport:
    """Reliability diagram summary metrics (ECE, Brier score, and bin diagnostics)."""

    brier_score: float
    ece: float
    bin_confidences: tuple[float, ...]
    bin_accuracies: tuple[float, ...]
    bin_counts: tuple[int, ...]


def compute_calibration_metrics(
    probs: Sequence[float] | NDArray[np.float64],
    labels: Sequence[int | bool] | NDArray[np.bool_],
    *,
    n_bins: int = 10,
) -> CalibrationReport:
    """Compute Brier score, Expected Calibration Error (ECE), and reliability bins."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    if p.size != y.size or p.size == 0:
        raise ValueError("probs and labels must be non-empty arrays of identical length.")
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")

    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_confs: list[float] = []
    bin_accs: list[float] = []
    bin_cnts: list[int] = []
    ece = 0.0
    n = float(p.size)

    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        cnt = int(np.sum(in_bin))
        bin_cnts.append(cnt)
        if cnt > 0:
            conf = float(np.mean(p[in_bin]))
            acc = float(np.mean(y[in_bin]))
            bin_confs.append(conf)
            bin_accs.append(acc)
            ece += (cnt / n) * abs(acc - conf)
        else:
            bin_confs.append(0.5 * (lo + hi))
            bin_accs.append(0.0)

    return CalibrationReport(
        brier_score=brier,
        ece=float(ece),
        bin_confidences=tuple(bin_confs),
        bin_accuracies=tuple(bin_accs),
        bin_counts=tuple(bin_cnts),
    )


class ScoreProbabilityCalibrator:
    """Calibrate similarity scores into posterior probabilities for reliability diagrams."""

    def __init__(self, method: Literal["isotonic", "platt"] = "isotonic") -> None:
        if method not in ("isotonic", "platt"):
            raise ValueError(f"Unsupported calibration method: {method!r}")
        self.method: Literal["isotonic", "platt"] = method
        self._iso: IsotonicRegression | None = None
        self._platt: LogisticRegression | None = None

    def fit(
        self,
        scores: Sequence[float] | NDArray[np.float64],
        labels: Sequence[int | bool] | NDArray[np.bool_],
    ) -> ScoreProbabilityCalibrator:
        x = np.asarray(scores, dtype=np.float64)
        y = np.asarray(labels, dtype=int)
        if self.method == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(x, y)
            self._iso = iso
        else:
            lr = LogisticRegression()
            lr.fit(x.reshape(-1, 1), y)
            self._platt = lr
        return self

    def predict_proba(self, scores: Sequence[float] | NDArray[np.float64]) -> FloatArray:
        x = np.asarray(scores, dtype=np.float64)
        if self.method == "isotonic":
            if self._iso is None:
                raise RuntimeError("Calibrator must be fitted before predict_proba.")
            return np.asarray(self._iso.predict(x), dtype=np.float64)
        if self._platt is None:
            raise RuntimeError("Calibrator must be fitted before predict_proba.")
        return np.asarray(self._platt.predict_proba(x.reshape(-1, 1))[:, 1], dtype=np.float64)


def calibrated_ece(
    scores: Sequence[float] | NDArray[np.float64],
    labels: Sequence[int | bool] | NDArray[np.bool_],
    *,
    n_bins: int = 5,
    test_frac: float = 0.3,
    seed: int = 0,
) -> float:
    """Compute held-out Expected Calibration Error using isotonic probability calibration."""
    sc = np.asarray(scores, dtype=np.float64)
    lb = np.asarray(labels, dtype=int)
    if sc.size != lb.size or sc.size < 4:
        return 0.0
    if not (0.0 < test_frac < 1.0):
        raise ValueError("test_frac must lie strictly in (0, 1).")

    rng = np.random.default_rng(seed)
    idx = rng.permutation(sc.size)
    n_te = max(2, min(int(round(sc.size * test_frac)), sc.size - 2))
    te, fi = idx[:n_te], idx[n_te:]
    if len(np.unique(lb[fi])) < 2 or float(np.std(sc[fi])) <= 1e-12:
        return 0.0

    probs = ScoreProbabilityCalibrator("isotonic").fit(sc[fi], lb[fi]).predict_proba(sc[te])
    return compute_calibration_metrics(probs, lb[te], n_bins=n_bins).ece


def _band_activity_vector(
    spectrum: Spectrum,
    bands: Sequence[dict[str, Any]],
    *,
    snr_thresh: float = 3.0,
) -> FloatArray:
    """Compute normalized band-presence strength in [0, 1] across canonical FG windows."""
    x = spectrum.axis
    y = spectrum.flux
    mask = spectrum.mask if spectrum.mask is not None else np.ones(x.size, dtype=bool)
    noise = estimate_local_noise_mad(y, mask=mask)
    peak_global = max(float(np.max(y[mask])), 1e-12)

    vec = np.zeros(len(bands), dtype=np.float64)
    for i, b in enumerate(bands):
        lo, hi = float(b["window_um"][0]), float(b["window_um"][1])
        in_w = mask & (x >= lo) & (x <= hi)
        if not np.any(in_w):
            continue
        local_max = float(np.max(y[in_w]))
        local_n = float(np.median(noise[in_w]))
        if local_max >= snr_thresh * local_n and local_max >= 0.05 * peak_global:
            vec[i] = local_max / peak_global
    return vec


def compute_fg_consistency(
    query: Spectrum,
    reference: Spectrum,
    *,
    fg_table: dict[str, Any] | None = None,
) -> float:
    """Compute soft functional-group presence consistency in ``[0, 1]``."""
    table = fg_table if fg_table is not None else load_functional_group_table()
    bands = list(table["bands"])
    q_vec = _band_activity_vector(query, bands)
    if reference.axis.size != query.axis.size or not np.allclose(reference.axis, query.axis):
        r_flux, r_mask = align_spectrum_to_grid(reference, query.axis)
        ref_aligned = Spectrum(
            axis=query.axis,
            flux=r_flux,
            axis_unit=query.axis_unit,
            flux_unit=reference.flux_unit,
            spectral_kind=reference.spectral_kind,
            regime=reference.regime,
            mask=r_mask,
            name=reference.name,
        )
    else:
        ref_aligned = reference
    r_vec = _band_activity_vector(ref_aligned, bands)

    q_norm = float(np.linalg.norm(q_vec))
    r_norm = float(np.linalg.norm(r_vec))
    if q_norm <= 1e-12 or r_norm <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(q_vec, r_vec) / (q_norm * r_norm), 0.0, 1.0))


def calibrate_match_results(
    query: Spectrum,
    library: Sequence[Spectrum] | ReferenceLibraryCache,
    results: Sequence[MatchResult],
    matcher: Matcher,
    *,
    null_method: NullMethod = "synthetic_peaks",
    n_null: int = 2000,
    fdr_method: FDRMethod = "by",
    fdr_alpha: float = 0.05,
    fg_prior_weight: float = 0.10,
    preprocess_pipeline: PreprocessPipeline | None = None,
    seed: int = 1001,
    null_dist: NullDistribution | None = None,
) -> list[MatchResult]:
    """Populate per-reference empirical p-values, BH/BY q-values, and FG prior diagnostics.

    Note: Reported empirical p-values and FDR q-values are frequentist measures against
    null model H0, **not** posterior probabilities that a candidate molecule is present.
    Always preserves pre-prior and post-prior p-values, q-values, and decisions in
    ``MatchResult.details``. ``null_method="synthetic_peaks"`` is the default because it
    is the most conservative against peak-dense chance overlaps on borderline spectra,
    and ``fdr_method="by"`` (Benjamini-Yekutieli) is the conservative default because PAH
    libraries contain correlated near-isomers; BH q-values are also reported.
    """
    if fdr_method not in ("by", "bh"):
        raise ValueError(f"Unsupported fdr_method: {fdr_method!r}")

    cache = (
        library
        if isinstance(library, ReferenceLibraryCache)
        else ReferenceLibraryCache(library)
    )
    dist = (
        null_dist
        if null_dist is not None
        else build_null_score_distribution(
            query,
            cache,
            matcher,
            null_method=null_method,
            n_null=n_null,
            preprocess_pipeline=preprocess_pipeline,
            seed=seed,
        )
    )
    name_to_col = {name: i for i, name in enumerate(dist.reference_names)}
    ref_map = {s.name: s for s in cache.get_processed()}
    fg_table = load_functional_group_table()

    p_raw_list: list[float] = []
    p_prior_list: list[float] = []
    fg_list: list[float] = []
    prior_scores: list[float] = []

    for res in results:
        col = name_to_col[res.reference_name]
        null_col = dist.scores[:, col]
        p_raw = empirical_p_value(res.calibrated_score, null_col)
        fg_val = compute_fg_consistency(query, ref_map[res.reference_name], fg_table=fg_table)
        # Adjust relative to centered FG prior (fg_val - 0.5): boosts aligned, penalizes mismatch
        adj = fg_prior_weight * (fg_val - 0.5)
        score_prior = res.calibrated_score + adj
        p_prior = empirical_p_value(score_prior, null_col)

        p_raw_list.append(p_raw)
        p_prior_list.append(p_prior)
        fg_list.append(fg_val)
        prior_scores.append(score_prior)

    q_bh_raw = benjamini_hochberg(p_raw_list)
    q_by_raw = benjamini_yekutieli(p_raw_list)
    q_bh_prior = benjamini_hochberg(p_prior_list)
    q_by_prior = benjamini_yekutieli(p_prior_list)

    q_selected_raw = q_by_raw if fdr_method == "by" else q_bh_raw
    q_selected_prior = q_by_prior if fdr_method == "by" else q_bh_prior

    updated: list[MatchResult] = []
    for idx, res in enumerate(results):
        det = dict(res.details)
        det.update(
            {
                "null_method": dist.method,
                "n_null": dist.n_null,
                "min_achievable_p": 1.0 / (1.0 + dist.n_null),
                "fdr_method_default": fdr_method,
                "fdr_alpha": fdr_alpha,
                "p_value_raw": p_raw_list[idx],
                "q_value_bh_raw": float(q_bh_raw[idx]),
                "q_value_by_raw": float(q_by_raw[idx]),
                "decision_raw": bool(q_selected_raw[idx] <= fdr_alpha),
                "score_with_fg_prior": prior_scores[idx],
                "p_value_prior": p_prior_list[idx],
                "q_value_bh_prior": float(q_bh_prior[idx]),
                "q_value_by_prior": float(q_by_prior[idx]),
                "decision_prior": bool(q_selected_prior[idx] <= fdr_alpha),
            }
        )
        updated.append(
            MatchResult(
                reference_name=res.reference_name,
                metric=res.metric,
                raw_score=res.raw_score,
                calibrated_score=res.calibrated_score,
                rank=res.rank,
                shift=res.shift,
                broadening=res.broadening,
                matched_bands=res.matched_bands,
                unmatched_reference_bands=res.unmatched_reference_bands,
                unmatched_observed_bands=res.unmatched_observed_bands,
                p_value=p_raw_list[idx],
                q_value=float(q_selected_raw[idx]),
                fg_consistency=fg_list[idx],
                experimental=res.experimental,
                details=det,
            )
        )
    return updated
