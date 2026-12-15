"""Empirical p-values, BH/BY FDR control, reliability calibration, and PAH priors."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter
from scipy.stats import genpareto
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
TailMethod = Literal["empirical", "gpd"]


@dataclass(frozen=True)
class MultiplicityFeasibilityResult:
    """Checks whether ``n_null`` permits any rank-1 rejection under BH/BY FDR."""

    n_references: int
    n_null: int
    fdr_method: FDRMethod
    alpha: float
    p_min: float
    rank1_threshold: float
    required_n_null: int
    is_feasible: bool
    warning_message: str | None


def check_multiplicity_feasibility(
    n_references: int,
    n_null: int,
    *,
    fdr_method: FDRMethod = "by",
    alpha: float = 0.05,
) -> MultiplicityFeasibilityResult:
    """Check whether ``p_min = 1 / (1 + n_null)`` can reach rank-1 BH/BY threshold.

    Under Benjamini-Yekutieli on ``M`` references, rank-1 rejection requires
    ``p_(1) <= alpha / (M * H_M)`` where ``H_M = sum_{j=1}^M 1/j``. If
    ``p_min = 1 / (1 + n_null)`` exceeds that threshold, **zero** rejections are
    mathematically possible regardless of signal strength.
    """
    if n_references < 1:
        raise ValueError("n_references must be at least 1.")
    if n_null < 1:
        raise ValueError("n_null must be at least 1.")
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1].")
    if fdr_method not in ("by", "bh"):
        raise ValueError(f"Unsupported fdr_method: {fdr_method!r}")

    p_min = 1.0 / (1.0 + n_null)
    if fdr_method == "by":
        h_m = float(np.sum(1.0 / np.arange(1, n_references + 1, dtype=np.float64)))
        threshold = alpha / (n_references * h_m)
    else:
        threshold = alpha / n_references

    required_n_null = max(1, math.ceil(1.0 / threshold) - 1)
    is_feasible = bool(n_null >= required_n_null)
    warn_msg: str | None = None
    if not is_feasible:
        warn_msg = (
            f"Multiplicity feasibility failure: under {fdr_method.upper()} for M={n_references} "
            f"references at alpha={alpha:.3g}, p_min={p_min:.4g} (n_null={n_null}) exceeds the "
            f"rank-1 rejection threshold {threshold:.4g}. Increase n_null >= {required_n_null}, "
            "or use GPD tail extrapolation / max-statistic null."
        )

    return MultiplicityFeasibilityResult(
        n_references=n_references,
        n_null=n_null,
        fdr_method=fdr_method,
        alpha=alpha,
        p_min=p_min,
        rank1_threshold=threshold,
        required_n_null=required_n_null,
        is_feasible=is_feasible,
        warning_message=warn_msg,
    )


def gpd_tail_p_value(
    observed_score: float,
    null_scores: NDArray[np.float64],
    *,
    tail_fraction: float = 0.10,
    min_exceedances: int = 15,
    discrete_switch: int = 10,
) -> float:
    """Empirical p-value with Knijnenburg GPD tail approximation for rare extremes."""
    arr = np.sort(np.asarray(null_scores, dtype=np.float64))
    n = arr.size
    if n < 1:
        raise ValueError("null_scores must contain at least 1 sample.")
    n_ge = int(np.sum(arr >= observed_score))
    if n_ge >= discrete_switch or n < min_exceedances + 2:
        return float((1 + n_ge) / (1 + n))

    k = min(n - 1, max(min_exceedances, int(round(tail_fraction * n))))
    thresh = float(arr[-(k + 1)])
    exceedances = arr[-k:] - thresh
    exceedances = exceedances[exceedances > 0.0]
    if exceedances.size < 8 or observed_score <= thresh:
        return float((1 + n_ge) / (1 + n))

    try:
        shape, _loc, scale = genpareto.fit(exceedances, floc=0.0)
        if not np.isfinite(scale) or scale <= 1e-12:
            return float((1 + n_ge) / (1 + n))
        sf = float(genpareto.sf(observed_score - thresh, shape, loc=0.0, scale=scale))
        if not np.isfinite(sf):
            return float((1 + n_ge) / (1 + n))
        p_gpd = (k / float(n)) * max(sf, 1e-12)
        return float(np.clip(p_gpd, 1e-12, float((1 + n_ge) / (1 + n))))
    except Exception:
        return float((1 + n_ge) / (1 + n))


def max_stat_adjusted_p_values(
    observed_scores: Sequence[float] | NDArray[np.float64],
    null_matrix: NDArray[np.float64],
) -> FloatArray:
    """Westfall-Young single-step max-statistic FWER/FDR adjusted p-values."""
    obs = np.asarray(observed_scores, dtype=np.float64)
    mat = np.asarray(null_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < 1 or mat.shape[1] != obs.size:
        raise ValueError(
            f"Expected null_matrix shape (N_null, {obs.size}), got {mat.shape}."
        )
    max_null = np.max(mat, axis=1)
    n = max_null.size
    return np.array(
        [(1 + int(np.sum(max_null >= float(s)))) / (1 + n) for s in obs],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class Top1MarginResult:
    """Block-bootstrap discrimination test between Top-1 and Top-2 candidates."""

    top1_name: str
    top2_name: str
    score1: float
    score2: float
    margin: float
    margin_ci95_low: float
    margin_ci95_high: float
    p_value_margin: float
    is_ambiguous: bool


def _transform_ref_for_margin(
    axis: NDArray[np.float64],
    flux: NDArray[np.float64],
    shift_um: float,
    broaden_um: float,
) -> FloatArray:
    out = np.asarray(flux, dtype=np.float64)
    if broaden_um > 1e-9:
        dx = max(float(np.median(np.abs(np.diff(axis)))), 1e-9)
        sigma_px = (broaden_um / 2.3548200450309493) / dx
        if sigma_px > 1e-3:
            out = gaussian_filter1d(out, sigma=sigma_px, mode="constant", cval=0.0)
    if abs(shift_um) > 1e-12:
        out = np.interp(axis - shift_um, axis, out, left=0.0, right=0.0)
    return out


def _score_pair_metric(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    metric: Literal["cosine", "pearson", "sam"],
) -> float:
    if metric == "pearson":
        ac = a - float(np.mean(a))
        bc = b - float(np.mean(b))
        na = max(float(np.linalg.norm(ac)), 1e-15)
        nb = max(float(np.linalg.norm(bc)), 1e-15)
        return float(np.dot(ac, bc) / (na * nb))
    na = max(float(np.linalg.norm(a)), 1e-15)
    nb = max(float(np.linalg.norm(b)), 1e-15)
    cos_v = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    if metric == "sam":
        return float(1.0 - np.arccos(cos_v) / np.pi)
    return cos_v


def compute_top1_margin_test(
    query: Spectrum,
    top1_ref: Spectrum,
    top2_ref: Spectrum,
    *,
    shift1: float = 0.0,
    broaden1: float = 0.0,
    shift2: float = 0.0,
    broaden2: float = 0.0,
    penalty1: float = 0.0,
    penalty2: float = 0.0,
    score1_override: float | None = None,
    score2_override: float | None = None,
    metric: Literal["cosine", "pearson", "sam", "matcher"] = "cosine",
    matcher: Matcher | None = None,
    n_boot: int = 300,
    block_size: int = 8,
    alpha: float = 0.05,
    seed: int = 42,
) -> Top1MarginResult:
    """Test whether Top-1 meaningfully outperforms Top-2 using the matcher's own score."""
    eff_metric: Literal["cosine", "pearson", "sam", "matcher"] = metric
    sg_params: tuple[int, int] | None = None
    if matcher is not None:
        base_attr = getattr(matcher, "base_metric", None)
        vec_attr = getattr(matcher, "metric", None)
        if base_attr in ("cosine", "pearson"):
            eff_metric = base_attr
            if getattr(matcher, "account_for_denoising", False):
                for entry in reversed(query.processing_history):
                    if entry.get("step") == "denoise" and entry.get("enabled"):
                        if str(entry.get("chosen_method", "")) == "savgol":
                            sg_params = (
                                int(entry.get("savgol_window", 7)),
                                int(entry.get("savgol_polyorder", 3)),
                            )
                        break
        elif vec_attr in ("cosine", "pearson", "sam"):
            eff_metric = vec_attr
        else:
            eff_metric = "matcher"

    axis = query.axis
    r1_raw, m1 = align_spectrum_to_grid(top1_ref, axis)
    r2_raw, m2 = align_spectrum_to_grid(top2_ref, axis)
    q_mask = query.mask if query.mask is not None else np.ones(axis.size, dtype=bool)
    mask = q_mask & m1 & m2

    def _apply_sg(arr: NDArray[np.float64]) -> FloatArray:
        if sg_params is None:
            return np.asarray(arr, dtype=np.float64)
        win, poly = sg_params
        ew = min(win, arr.size if arr.size % 2 == 1 else arr.size - 1)
        if ew <= poly:
            return np.asarray(arr, dtype=np.float64)
        return np.asarray(
            savgol_filter(arr, window_length=ew, polyorder=poly, mode="interp"),
            dtype=np.float64,
        )

    r1_full = _apply_sg(_transform_ref_for_margin(axis, r1_raw, shift1, broaden1))
    r2_full = _apply_sg(_transform_ref_for_margin(axis, r2_raw, shift2, broaden2))
    q_v = np.asarray(query.flux[mask], dtype=np.float64)
    r1_v = r1_full[mask]
    r2_v = r2_full[mask]

    if eff_metric == "matcher" and matcher is not None:
        raw_pair = matcher.match(query, [top1_ref, top2_ref])
        s1 = (
            float(score1_override)
            if score1_override is not None
            else next(r.calibrated_score for r in raw_pair if r.reference_name == top1_ref.name)
        )
        s2 = (
            float(score2_override)
            if score2_override is not None
            else next(r.calibrated_score for r in raw_pair if r.reference_name == top2_ref.name)
        )
    else:
        vec_m: Literal["cosine", "pearson", "sam"] = (
            eff_metric if eff_metric in ("cosine", "pearson", "sam") else "cosine"
        )
        s1 = (
            float(score1_override)
            if score1_override is not None
            else _score_pair_metric(q_v, r1_v, vec_m) - float(penalty1)
        )
        s2 = (
            float(score2_override)
            if score2_override is not None
            else _score_pair_metric(q_v, r2_v, vec_m) - float(penalty2)
        )
    obs_margin = float(s1 - s2)

    n = q_v.size
    if n < 8 or obs_margin <= 0.0:
        return Top1MarginResult(
            top1_name=top1_ref.name,
            top2_name=top2_ref.name,
            score1=s1,
            score2=s2,
            margin=obs_margin,
            margin_ci95_low=obs_margin,
            margin_ci95_high=obs_margin,
            p_value_margin=1.0,
            is_ambiguous=True,
        )

    rng = np.random.default_rng(seed)
    if eff_metric == "matcher" and matcher is not None:
        # Residual block-bootstrap for non-vector matchers (PeakSet / DTW) using matcher's own score
        scale = float(np.dot(q_v, r1_v) / max(float(np.dot(r1_v, r1_v)), 1e-15))
        resid = q_v - scale * r1_v
        base_sig = scale * r1_v
        n_b = min(n_boot, 60)
        b_len = min(max(1, block_size), max(1, n // 4))
        n_blocks = max(1, n - b_len + 1)
        k_blocks = max(1, math.ceil(n / b_len))
        deltas = np.empty(n_b, dtype=np.float64)
        for b in range(n_b):
            starts = rng.integers(0, n_blocks, size=k_blocks)
            idx = np.concatenate([np.arange(st, st + b_len) for st in starts])[:n]
            q_boot_flux = query.flux.copy()
            q_boot_flux[mask] = base_sig + resid[idx]
            q_boot = Spectrum(
                axis=axis,
                flux=q_boot_flux,
                axis_unit=query.axis_unit,
                flux_unit=query.flux_unit,
                spectral_kind=query.spectral_kind,
                regime=query.regime,
                mask=query.mask,
                name=query.name,
                processing_history=list(query.processing_history),
            )
            res_b = matcher.match(q_boot, [top1_ref, top2_ref])
            sc1_b = next(r.calibrated_score for r in res_b if r.reference_name == top1_ref.name)
            sc2_b = next(r.calibrated_score for r in res_b if r.reference_name == top2_ref.name)
            deltas[b] = sc1_b - sc2_b
    else:
        vec_m = eff_metric if eff_metric in ("cosine", "pearson", "sam") else "cosine"
        b_len = min(max(1, block_size), max(1, n // 4))
        n_blocks = max(1, n - b_len + 1)
        k_blocks = max(1, math.ceil(n / b_len))
        deltas = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            starts = rng.integers(0, n_blocks, size=k_blocks)
            idx = np.concatenate([np.arange(st, st + b_len) for st in starts])[:n]
            qb = q_v[idx]
            deltas[b] = (
                (_score_pair_metric(qb, r1_v[idx], vec_m) - float(penalty1))
                - (_score_pair_metric(qb, r2_v[idx], vec_m) - float(penalty2))
            )

    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_margin = float((1 + int(np.sum(deltas <= 0.0))) / (1 + deltas.size))
    ambiguous = bool(p_margin > alpha or lo <= 0.0)
    return Top1MarginResult(
        top1_name=top1_ref.name,
        top2_name=top2_ref.name,
        score1=s1,
        score2=s2,
        margin=obs_margin,
        margin_ci95_low=float(lo),
        margin_ci95_high=float(hi),
        p_value_margin=p_margin,
        is_ambiguous=ambiguous,
    )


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
    tail_method: TailMethod = "empirical",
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
    if tail_method not in ("empirical", "gpd"):
        raise ValueError(f"Unsupported tail_method: {tail_method!r}")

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
    feasibility = check_multiplicity_feasibility(
        max(1, len(results)), dist.n_null, fdr_method=fdr_method, alpha=fdr_alpha
    )
    if not feasibility.is_feasible and tail_method == "empirical" and feasibility.warning_message:
        warnings.warn(feasibility.warning_message, UserWarning, stacklevel=2)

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
        p_raw = (
            gpd_tail_p_value(res.calibrated_score, null_col)
            if tail_method == "gpd"
            else empirical_p_value(res.calibrated_score, null_col)
        )
        fg_val = compute_fg_consistency(query, ref_map[res.reference_name], fg_table=fg_table)
        # Adjust relative to centered FG prior (fg_val - 0.5): boosts aligned, penalizes mismatch
        adj = fg_prior_weight * (fg_val - 0.5)
        score_prior = res.calibrated_score + adj
        p_prior = (
            gpd_tail_p_value(score_prior, null_col)
            if tail_method == "gpd"
            else empirical_p_value(score_prior, null_col)
        )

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

    margin_res: Top1MarginResult | None = None
    if len(results) >= 2:
        sorted_res = sorted(results, key=lambda r: r.rank)
        r1, r2 = sorted_res[0], sorted_res[1]
        margin_res = compute_top1_margin_test(
            query,
            ref_map[r1.reference_name],
            ref_map[r2.reference_name],
            shift1=r1.shift,
            broaden1=r1.broadening,
            shift2=r2.shift,
            broaden2=r2.broadening,
            penalty1=float(r1.details.get("prior_penalty", 0.0)),
            penalty2=float(r2.details.get("prior_penalty", 0.0)),
            score1_override=r1.calibrated_score,
            score2_override=r2.calibrated_score,
            matcher=matcher,
            alpha=fdr_alpha,
            seed=seed,
        )

    updated: list[MatchResult] = []
    for idx, res in enumerate(results):
        det = dict(res.details)
        det.update(
            {
                "null_method": dist.method,
                "tail_method": tail_method,
                "n_null": dist.n_null,
                "min_achievable_p": feasibility.p_min,
                "multiplicity_feasible": feasibility.is_feasible,
                "required_n_null": feasibility.required_n_null,
                "multiplicity_warning": feasibility.warning_message,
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
        if res.rank == 1 and margin_res is not None:
            det.update(
                {
                    "top1_vs_top2_margin": margin_res.margin,
                    "top1_vs_top2_p": margin_res.p_value_margin,
                    "top1_vs_top2_ambiguous": margin_res.is_ambiguous,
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
