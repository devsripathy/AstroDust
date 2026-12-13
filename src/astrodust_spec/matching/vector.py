"""Vectorised full-spectrum similarity matchers (Cosine, Pearson, SAM)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from astrodust_spec.matching.base import (
    ReferenceLibraryCache,
    align_spectrum_to_grid,
    extract_band_overlap,
    safe_detect_peaks,
)
from astrodust_spec.types import FloatArray, MatchResult, Spectrum

VectorMetricName = Literal["cosine", "pearson", "sam"]


def _compute_vector_scores(
    q_vec: FloatArray,
    ref_mat: FloatArray,
    valid_mask: np.ndarray,
    metric: VectorMetricName,
) -> tuple[FloatArray, FloatArray]:
    """Compute vectorised scores across all M library rows; returns (raw_scores, cal_scores)."""
    q = np.where(valid_mask, q_vec, 0.0)
    r = np.where(valid_mask[None, :], ref_mat, 0.0)

    if metric == "pearson":
        n_valid = max(int(np.sum(valid_mask)), 1)
        q_mean = float(np.sum(q)) / n_valid
        r_mean = np.sum(r, axis=1, keepdims=True) / n_valid
        q = np.where(valid_mask, q - q_mean, 0.0)
        r = np.where(valid_mask[None, :], r - r_mean, 0.0)

    q_norm = float(np.linalg.norm(q))
    r_norms = np.linalg.norm(r, axis=1)
    denom = np.maximum(q_norm * r_norms, 1e-15)
    cos_vals = np.clip((r @ q) / denom, -1.0, 1.0)

    if metric in ("cosine", "pearson"):
        return cos_vals.astype(np.float64), cos_vals.astype(np.float64)

    # Spectral Angle Mapper: angle in [0, pi], monotonic similarity 1 - angle/pi
    angles = np.arccos(cos_vals)
    sim = 1.0 - angles / np.pi
    return angles.astype(np.float64), sim.astype(np.float64)


class VectorMatcher:
    """Vectorised similarity matcher supporting Cosine, Pearson, and Spectral Angle Mapper."""

    def __init__(
        self,
        metric: VectorMetricName = "cosine",
        *,
        include_band_diagnostics: bool = True,
    ) -> None:
        if metric not in ("cosine", "pearson", "sam"):
            raise ValueError(f"Unsupported vector metric: {metric!r}")
        self.metric: VectorMetricName = metric
        self.name = metric
        self.include_band_diagnostics = include_band_diagnostics

    def match(
        self,
        query: Spectrum,
        library: Sequence[Spectrum] | ReferenceLibraryCache,
    ) -> list[MatchResult]:
        """Score and rank all library spectra against ``query`` using BLAS matrix ops."""
        cache = (
            library
            if isinstance(library, ReferenceLibraryCache)
            else ReferenceLibraryCache(library)
        )
        axis, ref_mat, ref_mask_mat = cache.get_matrix()
        q_flux, q_mask = align_spectrum_to_grid(query, axis)
        common_mask = q_mask & np.all(ref_mask_mat, axis=0)
        if int(np.sum(common_mask)) < 2:
            raise ValueError("Fewer than 2 unmasked common channels remain for matching.")

        raw_scores, sim_scores = _compute_vector_scores(q_flux, ref_mat, common_mask, self.metric)
        order = np.argsort(-sim_scores, kind="mergesort")

        obs_peaks = safe_detect_peaks(query) if self.include_band_diagnostics else []
        ref_peaks_map = cache.get_peaks() if self.include_band_diagnostics else {}
        processed_refs = cache.get_processed()

        results: list[MatchResult] = []
        for rank_idx, lib_i in enumerate(order, start=1):
            ref_spec = processed_refs[int(lib_i)]
            matched: tuple[float, ...] = ()
            unmatched_ref: tuple[float, ...] = ()
            unmatched_obs: tuple[float, ...] = ()
            if self.include_band_diagnostics:
                matched, unmatched_ref, unmatched_obs = extract_band_overlap(
                    obs_peaks, ref_peaks_map[ref_spec.name]
                )
            details = (
                {"sam_angle_rad": float(raw_scores[int(lib_i)])}
                if self.metric == "sam"
                else {}
            )
            results.append(
                MatchResult(
                    reference_name=ref_spec.name,
                    metric=self.metric,
                    raw_score=float(raw_scores[int(lib_i)]),
                    calibrated_score=float(sim_scores[int(lib_i)]),
                    rank=rank_idx,
                    shift=0.0,
                    broadening=0.0,
                    matched_bands=matched,
                    unmatched_reference_bands=unmatched_ref,
                    unmatched_observed_bands=unmatched_obs,
                    p_value=None,
                    q_value=None,
                    details=details,
                )
            )
        return results
