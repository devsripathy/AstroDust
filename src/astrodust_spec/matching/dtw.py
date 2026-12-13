"""Dynamic Time Warping (DTW) matcher constrained by a Sakoe-Chiba band."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from astrodust_spec.matching.base import (
    ReferenceLibraryCache,
    align_spectrum_to_grid,
    extract_band_overlap,
    safe_detect_peaks,
)
from astrodust_spec.types import FloatArray, MatchResult, Spectrum


def sakoe_chiba_dtw(
    a: FloatArray,
    b: FloatArray,
    axis: FloatArray,
    *,
    radius: int = 12,
) -> tuple[float, float]:
    """Compute Sakoe-Chiba band-constrained DTW distance and energy-weighted mean shift.

    Args:
        a: 1D observed spectrum array (L2-normalized internally).
        b: 1D reference spectrum array (L2-normalized internally).
        axis: Spectral coordinate array aligned with ``a`` and ``b``.
        radius: Maximum allowed index warping offset ``|i - j| <= radius``.

    Returns:
        ``(normalized_dtw_distance, mean_warp_shift)``.
    """
    n = a.size
    if n != b.size or n != axis.size:
        raise ValueError("DTW inputs a, b, and axis must have identical lengths.")
    if n < 2:
        raise ValueError("DTW requires at least 2 channels.")
    if radius < 0:
        raise ValueError("Sakoe-Chiba radius must be non-negative.")

    a_norm = a / max(float(np.linalg.norm(a)), 1e-15)
    b_norm = b / max(float(np.linalg.norm(b)), 1e-15)

    inf = 1e18
    cost = np.full((n, n), inf, dtype=np.float64)
    # Track cumulative predecessor choices for traceback: 0=diag, 1=up (i-1,j), 2=left (i,j-1)
    ptr = np.full((n, n), -1, dtype=np.int8)
    cost[0, 0] = (a_norm[0] - b_norm[0]) ** 2

    for i in range(n):
        j_lo = max(0, i - radius)
        j_hi = min(n - 1, i + radius)
        ai = a_norm[i]
        for j in range(j_lo, j_hi + 1):
            if i == 0 and j == 0:
                continue
            c_diag = cost[i - 1, j - 1] if (i > 0 and j > 0) else inf
            c_up = cost[i - 1, j] if i > 0 else inf
            c_left = cost[i, j - 1] if j > 0 else inf

            if c_diag <= c_up and c_diag <= c_left:
                best_prev, move = c_diag, 0
            elif c_up <= c_left:
                best_prev, move = c_up, 1
            else:
                best_prev, move = c_left, 2

            d2 = (ai - b_norm[j]) ** 2
            cost[i, j] = d2 + best_prev
            ptr[i, j] = move

    # Traceback optimal warp path to estimate average shift (x_obs - x_ref)
    i, j = n - 1, n - 1
    shifts: list[float] = []
    weights: list[float] = []
    while i >= 0 and j >= 0:
        w = max(abs(float(a_norm[i])), abs(float(b_norm[j])), 1e-6)
        shifts.append(float(axis[i] - axis[j]))
        weights.append(w)
        if i == 0 and j == 0:
            break
        mv = int(ptr[i, j])
        if mv == 0:
            i -= 1
            j -= 1
        elif mv == 1:
            i -= 1
        else:
            j -= 1

    mean_shift = float(np.average(shifts, weights=weights)) if shifts else 0.0
    dist = float(np.sqrt(max(cost[n - 1, n - 1], 0.0)))
    return dist, mean_shift


class SakoeChibaDTWMatcher:
    """Constrained Dynamic Time Warping matcher preventing unphysical cross-band warps."""

    name = "dtw"

    def __init__(self, *, sakoe_chiba_radius: int = 12, max_grid_points: int = 450) -> None:
        if sakoe_chiba_radius < 0:
            raise ValueError("sakoe_chiba_radius must be non-negative.")
        self.sakoe_chiba_radius = int(sakoe_chiba_radius)
        self.max_grid_points = int(max_grid_points)

    def match(
        self,
        query: Spectrum,
        library: Sequence[Spectrum] | ReferenceLibraryCache,
    ) -> list[MatchResult]:
        """Score and rank all library spectra via Sakoe-Chiba constrained DTW."""
        cache = (
            library
            if isinstance(library, ReferenceLibraryCache)
            else ReferenceLibraryCache(library)
        )
        axis, ref_mat, ref_mask_mat = cache.get_matrix()
        q_flux, q_mask = align_spectrum_to_grid(query, axis)
        common_mask = q_mask & np.all(ref_mask_mat, axis=0)
        if int(np.sum(common_mask)) < 4:
            raise ValueError("Fewer than 4 unmasked channels for DTW matching.")

        ax_v = axis[common_mask]
        q_v = q_flux[common_mask]
        r_v = ref_mat[:, common_mask]

        # Optional uniform stride if grid is very fine to keep DP bounded in runtime
        stride = 1
        if ax_v.size > self.max_grid_points:
            stride = int(np.ceil(ax_v.size / self.max_grid_points))
            ax_v = ax_v[::stride]
            q_v = q_v[::stride]
            r_v = r_v[:, ::stride]

        eff_radius = max(1, int(round(self.sakoe_chiba_radius / stride)))
        obs_peaks = safe_detect_peaks(query)
        ref_peaks_map = cache.get_peaks()
        processed_refs = cache.get_processed()

        raw_records: list[tuple[float, float, float, str]] = []
        for idx, ref_spec in enumerate(processed_refs):
            dist, mean_sh = sakoe_chiba_dtw(q_v, r_v[idx], ax_v, radius=eff_radius)
            sim = 1.0 / (1.0 + dist)
            raw_records.append((sim, dist, mean_sh, ref_spec.name))

        raw_records.sort(key=lambda item: item[0], reverse=True)
        dx = float(np.median(np.diff(axis)))
        tol_band = max(0.25, self.sakoe_chiba_radius * dx)

        results: list[MatchResult] = []
        for rank_idx, (sim, dist, mean_sh, name) in enumerate(raw_records, start=1):
            matched, ur_b, uo_b = extract_band_overlap(
                obs_peaks, ref_peaks_map[name], tol=tol_band
            )
            results.append(
                MatchResult(
                    reference_name=name,
                    metric=self.name,
                    raw_score=dist,
                    calibrated_score=sim,
                    rank=rank_idx,
                    shift=mean_sh,
                    broadening=0.0,
                    matched_bands=matched,
                    unmatched_reference_bands=ur_b,
                    unmatched_observed_bands=uo_b,
                    p_value=None,
                    q_value=None,
                    details={"dtw_distance": dist, "sakoe_chiba_radius": eff_radius},
                )
            )
        return results
