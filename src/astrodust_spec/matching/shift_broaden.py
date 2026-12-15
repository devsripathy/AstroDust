"""Shift- and broadening-tolerant spectral matcher accounting for denoising broadening."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import convolve1d
from scipy.signal import savgol_filter

from astrodust_spec.matching.base import (
    ReferenceLibraryCache,
    align_spectrum_to_grid,
    extract_band_overlap,
    safe_detect_peaks,
)
from astrodust_spec.types import FloatArray, MatchResult, Spectrum


def _broadening_kernel(
    dx: float,
    sigma: float,
    kernel_type: Literal["gaussian", "lorentzian"] = "gaussian",
) -> FloatArray:
    if sigma <= 1e-12:
        return np.array([1.0], dtype=np.float64)
    half = max(3, int(np.ceil(5.0 * sigma / dx)))
    grid = np.arange(-half, half + 1, dtype=np.float64) * dx
    if kernel_type == "gaussian":
        k = np.exp(-0.5 * (grid / sigma) ** 2)
    else:
        k = (sigma**2) / (grid**2 + sigma**2)
    k /= float(np.sum(k))
    return np.asarray(k, dtype=np.float64)


def _shift_matrix(
    mat: NDArray[np.float64],
    axis: NDArray[np.float64],
    shift: float,
    dx: float,
    is_uniform: bool,
) -> FloatArray:
    """Evaluate ``mat(axis - shift)`` across all reference rows."""
    if abs(shift) <= 1e-12:
        return np.asarray(mat, dtype=np.float64)
    if is_uniform:
        shift_idx = shift / dx
        idx_grid = np.arange(axis.size, dtype=np.float64) - shift_idx
        lo = np.floor(idx_grid).astype(int)
        frac = idx_grid - lo
        hi = lo + 1
        valid_lo = (lo >= 0) & (lo < axis.size)
        valid_hi = (hi >= 0) & (hi < axis.size)
        lo_c = np.clip(lo, 0, axis.size - 1)
        hi_c = np.clip(hi, 0, axis.size - 1)
        return np.asarray(
            np.where(valid_lo[None, :], (1.0 - frac[None, :]) * mat[:, lo_c], 0.0)
            + np.where(valid_hi[None, :], frac[None, :] * mat[:, hi_c], 0.0),
            dtype=np.float64,
        )
    out = np.empty_like(mat)
    x_eval = axis - shift
    for r in range(mat.shape[0]):
        out[r] = np.interp(x_eval, axis, mat[r], left=0.0, right=0.0)
    return out


def _detect_denoise_from_history(query: Spectrum) -> tuple[str | None, tuple[int, int] | None]:
    """Inspect ``query.processing_history`` for an active denoising step."""
    for entry in reversed(query.processing_history):
        if entry.get("step") == "denoise" and entry.get("enabled"):
            chosen = str(entry.get("chosen_method", ""))
            if chosen == "savgol":
                win = int(entry.get("savgol_window", 7))
                poly = int(entry.get("savgol_polyorder", 3))
                return "savgol", (win, poly)
            return chosen or "unknown", None
    return None, None


class ShiftBroadenMatcher:
    """Joint global-shift and kernel-broadening search with quadratic penalties.

    When ``account_for_denoising=True`` and ``query.processing_history`` records an active
    Savitzky-Golay denoising step, the exact same Savitzky-Golay operator is applied to each
    shifted-and-broadened reference candidate so the inferred broadening ``sigma_b`` reflects
    only the net physical broadening beyond denoising.
    """

    name = "shift_broaden"

    def __init__(
        self,
        *,
        shift_max: float = 0.25,
        shift_step: float | None = None,
        shift_scale: float = 0.25,
        shift_penalty: float = 5e-4,
        broaden_grid: Sequence[float] = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15),
        broaden_scale: float = 0.15,
        broaden_penalty: float = 1e-5,
        kernel_type: Literal["gaussian", "lorentzian"] = "gaussian",
        base_metric: Literal["cosine", "pearson"] = "cosine",
        account_for_denoising: bool = True,
        savgol_params_override: tuple[int, int] | None = None,
        margin_testing: bool = True,
    ) -> None:
        self.shift_max = float(shift_max)
        self.shift_step = shift_step
        self.shift_scale = float(shift_scale)
        self.shift_penalty = float(shift_penalty)
        self.broaden_grid = tuple(float(b) for b in broaden_grid)
        self.broaden_scale = float(broaden_scale)
        self.broaden_penalty = float(broaden_penalty)
        self.kernel_type: Literal["gaussian", "lorentzian"] = kernel_type
        self.base_metric: Literal["cosine", "pearson"] = base_metric
        self.account_for_denoising = account_for_denoising
        self.savgol_params_override = savgol_params_override
        self.margin_testing = bool(margin_testing)

    def effective_shift_step(self, dx: float) -> float:
        """Return effective shift grid spacing (``<= 0.01 um`` when ``margin_testing=True``)."""
        if self.shift_step is not None:
            return float(self.shift_step)
        return min(float(dx), 0.01) if self.margin_testing else float(dx)

    def match(
        self,
        query: Spectrum,
        library: Sequence[Spectrum] | ReferenceLibraryCache,
    ) -> list[MatchResult]:
        """Find best penalized ``(shift, broadening)`` per reference against ``query``."""
        cache = (
            library
            if isinstance(library, ReferenceLibraryCache)
            else ReferenceLibraryCache(library)
        )
        axis, ref_mat, ref_mask_mat = cache.get_matrix()
        q_flux, q_mask = align_spectrum_to_grid(query, axis)
        common_mask = q_mask & np.all(ref_mask_mat, axis=0)
        if int(np.sum(common_mask)) < 4:
            raise ValueError("Fewer than 4 valid channels for shift/broadening matching.")

        dx = float(np.median(np.diff(axis)))
        is_uniform = bool(np.allclose(np.diff(axis), dx, rtol=1e-4, atol=1e-9))
        step = self.effective_shift_step(dx)
        n_steps = int(round(self.shift_max / max(step, 1e-9)))
        shifts = np.linspace(-n_steps * step, n_steps * step, 2 * n_steps + 1)

        if self.savgol_params_override is not None:
            sg_params: tuple[int, int] | None = self.savgol_params_override
        elif self.account_for_denoising:
            den_method, sg_params = _detect_denoise_from_history(query)
            if den_method is not None and den_method != "savgol":
                raise ValueError(
                    f"ShiftBroadenMatcher cannot linearly compensate for nonlinear {den_method!r} "
                    "denoising in query.processing_history. Set "
                    "preprocess.denoise.skip_for_matching=true, use 'savgol', or set "
                    "account_for_denoising=False."
                )
        else:
            sg_params = None

        q_vec = np.where(common_mask, q_flux, 0.0)
        if self.base_metric == "pearson":
            n_v = max(int(np.sum(common_mask)), 1)
            q_vec = np.where(common_mask, q_vec - float(np.sum(q_vec)) / n_v, 0.0)
        q_norm = max(float(np.linalg.norm(q_vec)), 1e-15)
        q_unit = q_vec / q_norm

        kernels = {b: _broadening_kernel(dx, b, self.kernel_type) for b in self.broaden_grid}
        obs_peaks = safe_detect_peaks(query)
        ref_peaks_map = cache.get_peaks()
        processed_refs = cache.get_processed()

        # Precompute shifted observation variants? No: shifting reference is symmetric to
        # shifting obs in opposite direction if boundary effects are small, EXCEPT smoothing
        # must happen on the reference before or after shift consistently.
        # Vectorize across all M references for each (b, shift)!
        n_refs = ref_mat.shape[0]
        best_pen_score = np.full(n_refs, -np.inf, dtype=np.float64)
        best_raw_score = np.zeros(n_refs, dtype=np.float64)
        best_shift = np.zeros(n_refs, dtype=np.float64)
        best_broad = np.zeros(n_refs, dtype=np.float64)

        for b in self.broaden_grid:
            kern = kernels[b]
            b_pen = self.broaden_penalty * (b / max(self.broaden_scale, 1e-9)) ** 2
            if kern.size == 1:
                broad_mat = ref_mat.copy()
            else:
                broad_mat = convolve1d(ref_mat, kern, axis=1, mode="constant", cval=0.0)

            if sg_params is not None:
                win, poly = sg_params
                n_cols = broad_mat.shape[1]
                eff_win = min(win, n_cols if n_cols % 2 == 1 else n_cols - 1)
                if eff_win > poly:
                    broad_mat = np.asarray(
                        savgol_filter(
                            broad_mat,
                            window_length=eff_win,
                            polyorder=poly,
                            axis=1,
                            mode="interp",
                        ),
                        dtype=np.float64,
                    )

            for sh in shifts:
                s_pen = self.shift_penalty * (float(sh) / max(self.shift_scale, 1e-9)) ** 2
                cand_mat = _shift_matrix(broad_mat, axis, float(sh), dx, is_uniform)

                cand_masked = np.where(common_mask[None, :], cand_mat, 0.0)
                if self.base_metric == "pearson":
                    n_v = max(int(np.sum(common_mask)), 1)
                    c_mean = np.sum(cand_masked, axis=1, keepdims=True) / n_v
                    cand_masked = np.where(common_mask[None, :], cand_masked - c_mean, 0.0)
                c_norms = np.maximum(np.linalg.norm(cand_masked, axis=1), 1e-15)
                raw_sim = (cand_masked @ q_unit) / c_norms
                pen_sim = raw_sim - s_pen - b_pen

                improved = pen_sim > best_pen_score
                best_pen_score[improved] = pen_sim[improved]
                best_raw_score[improved] = raw_sim[improved]
                best_shift[improved] = float(sh)
                best_broad[improved] = b

        n_grid_points = len(self.broaden_grid) * int(shifts.size)
        order = np.argsort(-best_pen_score, kind="mergesort")
        results: list[MatchResult] = []
        for rank_idx, idx in enumerate(order, start=1):
            i = int(idx)
            ref_spec = processed_refs[i]
            matched, unmatched_ref, unmatched_obs = extract_band_overlap(
                obs_peaks, ref_peaks_map[ref_spec.name], tol=max(0.25, self.shift_max)
            )
            raw_s = float(best_raw_score[i])
            pen_s = float(best_pen_score[i])
            results.append(
                MatchResult(
                    reference_name=ref_spec.name,
                    metric=self.name,
                    raw_score=raw_s,
                    calibrated_score=pen_s,
                    rank=rank_idx,
                    shift=float(best_shift[i]),
                    broadening=float(best_broad[i]),
                    matched_bands=matched,
                    unmatched_reference_bands=unmatched_ref,
                    unmatched_observed_bands=unmatched_obs,
                    p_value=None,
                    q_value=None,
                    details={
                        "delta_um": float(best_shift[i]),
                        "sigma_broad": float(best_broad[i]),
                        "prior_penalty": float(raw_s - pen_s),
                        "unpenalized_score": raw_s,
                        "denoise_compensated": sg_params is not None,
                        "savgol_params": list(sg_params) if sg_params is not None else None,
                        "n_grid_points": n_grid_points,
                        "n_shifts": int(shifts.size),
                        "n_broadenings": len(self.broaden_grid),
                        "shift_step_um": float(step),
                        "margin_testing": self.margin_testing,
                    },
                )
            )
        return results
