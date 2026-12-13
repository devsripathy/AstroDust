"""Null spectral generators and full-search null score distributions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import convolve1d
from scipy.signal import savgol_filter

from astrodust_spec.matching.base import (
    Matcher,
    ReferenceLibraryCache,
    align_spectrum_to_grid,
    safe_detect_peaks,
)
from astrodust_spec.matching.shift_broaden import (
    ShiftBroadenMatcher,
    _broadening_kernel,
    _detect_denoise_from_history,
    _shift_matrix,
)
from astrodust_spec.matching.vector import VectorMatcher
from astrodust_spec.peaks.detect import estimate_local_noise_mad
from astrodust_spec.preprocess.pipeline import PreprocessPipeline
from astrodust_spec.types import FloatArray, Spectrum

NullMethod = Literal["block_shuffle", "random_shift", "synthetic_peaks"]


@dataclass(frozen=True)
class NullDistribution:
    """Empirical null score matrix ``(n_null, n_references)`` for a matcher and query."""

    method: NullMethod
    n_null: int
    reference_names: tuple[str, ...]
    scores: FloatArray  # shape (n_null, M)
    seed: int
    n_search_grid_points: int = 1


def generate_block_shuffle_null(
    spectrum: Spectrum,
    n_null: int,
    *,
    block_size: int = 15,
    rng: np.random.Generator | None = None,
) -> list[Spectrum]:
    """Generate null spectra by randomly permuting contiguous spectral blocks.

    Preserves marginal flux distribution, local channel-to-channel autocorrelation,
    and total L2 power while destroying global vibrational band positions.
    """
    if n_null < 1:
        raise ValueError("n_null must be at least 1.")
    gen = rng or np.random.default_rng(1001)
    y = spectrum.flux
    n = y.size
    blk = max(2, min(int(block_size), n // 2))

    # Split indices into contiguous blocks (last block absorbs remainder)
    starts = list(range(0, n, blk))
    if len(starts) > 1 and (n - starts[-1]) < max(2, blk // 2):
        starts.pop()
    blocks_idx = [
        np.arange(s, starts[i + 1] if i + 1 < len(starts) else n)
        for i, s in enumerate(starts)
    ]

    nulls: list[Spectrum] = []
    n_blk = len(blocks_idx)
    for k in range(n_null):
        perm = gen.permutation(n_blk)
        idx_order = np.concatenate([blocks_idx[int(p)] for p in perm])
        nulls.append(
            Spectrum(
                axis=spectrum.axis.copy(),
                flux=y[idx_order].copy(),
                axis_unit=spectrum.axis_unit,
                flux_unit=spectrum.flux_unit,
                spectral_kind=spectrum.spectral_kind,
                regime=spectrum.regime,
                uncertainty=spectrum.uncertainty[idx_order].copy()
                if spectrum.uncertainty is not None
                else None,
                mask=spectrum.mask.copy() if spectrum.mask is not None else None,
                name=f"{spectrum.name}_null_blk_{k}",
                processing_history=list(spectrum.processing_history),
                metadata=dict(spectrum.metadata),
            )
        )
    return nulls


def generate_random_shift_null(
    spectrum: Spectrum,
    n_null: int,
    *,
    min_shift_um: float = 0.45,
    rng: np.random.Generator | None = None,
) -> list[Spectrum]:
    """Generate null spectra by circularly shifting outside physical anharmonic bounds.

    Preserves exact band shapes, widths, and relative intensities while destroying
    alignment with physical functional-group wavelengths.
    """
    if n_null < 1:
        raise ValueError("n_null must be at least 1.")
    gen = rng or np.random.default_rng(1001)
    n = spectrum.axis.size
    dx = float(np.median(np.abs(np.diff(spectrum.axis))))
    min_px = max(2, int(np.ceil(min_shift_um / max(dx, 1e-9))))
    max_px = max(min_px + 1, n - min_px)
    if min_px >= n // 2:
        min_px = max(1, n // 4)
        max_px = max(min_px + 1, n - min_px)

    nulls: list[Spectrum] = []
    for k in range(n_null):
        shift_px = int(gen.integers(min_px, max_px))
        y_rot = np.roll(spectrum.flux, shift_px)
        u_rot = (
            np.roll(spectrum.uncertainty, shift_px)
            if spectrum.uncertainty is not None
            else None
        )
        nulls.append(
            Spectrum(
                axis=spectrum.axis.copy(),
                flux=y_rot,
                axis_unit=spectrum.axis_unit,
                flux_unit=spectrum.flux_unit,
                spectral_kind=spectrum.spectral_kind,
                regime=spectrum.regime,
                uncertainty=u_rot,
                mask=spectrum.mask.copy() if spectrum.mask is not None else None,
                name=f"{spectrum.name}_null_shift_{k}",
                processing_history=list(spectrum.processing_history),
                metadata=dict(spectrum.metadata),
            )
        )
    return nulls


def generate_synthetic_peaks_null(
    spectrum: Spectrum,
    n_null: int,
    *,
    rng: np.random.Generator | None = None,
) -> list[Spectrum]:
    """Generate random multi-peak spectra matched to observation's peak count, widths, and power.

    Controls for score inflation caused by spectral peak density or template broadness.
    """
    if n_null < 1:
        raise ValueError("n_null must be at least 1.")
    gen = rng or np.random.default_rng(1001)
    x = spectrum.axis
    y = spectrum.flux
    dx = float(np.median(np.abs(np.diff(x))))
    pad = min(0.30, 0.05 * float(x[-1] - x[0]))
    x_lo = float(x[0]) + pad
    x_hi = float(x[-1]) - pad

    obs_peaks = safe_detect_peaks(spectrum, min_snr=3.0)
    k_peaks = max(2, len(obs_peaks))
    if obs_peaks:
        fwhms = np.array([max(p.fwhm, 2.0 * dx) for p in obs_peaks], dtype=np.float64)
        amps = np.array([max(p.amplitude, 1e-6) for p in obs_peaks], dtype=np.float64)
    else:
        fwhms = np.array([0.16, 0.28], dtype=np.float64)
        amps = np.array([max(float(np.max(y)), 1e-3), max(float(np.max(y)) * 0.5, 1e-3)])

    noise_est = estimate_local_noise_mad(y, mask=spectrum.mask)
    noise_sigma = float(np.median(noise_est))
    target_norm = max(float(np.linalg.norm(y)), 1e-12)

    nulls: list[Spectrum] = []
    for k in range(n_null):
        syn = np.zeros_like(x)
        sampled_w = gen.choice(fwhms, size=k_peaks, replace=True)
        sampled_a = gen.choice(amps, size=k_peaks, replace=True)
        centers = gen.uniform(x_lo, x_hi, size=k_peaks)
        for c0, w0, a0 in zip(centers, sampled_w, sampled_a, strict=True):
            g = 0.5 * float(w0)
            syn += float(a0) * (g**2) / ((x - float(c0)) ** 2 + g**2)
        syn += gen.normal(0.0, noise_sigma * 0.5, size=x.size)
        syn = np.clip(syn, 0.0, None)
        cur_norm = max(float(np.linalg.norm(syn)), 1e-12)
        syn *= target_norm / cur_norm
        nulls.append(
            Spectrum(
                axis=x.copy(),
                flux=syn,
                axis_unit=spectrum.axis_unit,
                flux_unit=spectrum.flux_unit,
                spectral_kind=spectrum.spectral_kind,
                regime=spectrum.regime,
                uncertainty=(
                    spectrum.uncertainty.copy() if spectrum.uncertainty is not None else None
                ),
                mask=spectrum.mask.copy() if spectrum.mask is not None else None,
                name=f"{spectrum.name}_null_synpk_{k}",
                processing_history=list(spectrum.processing_history),
                metadata=dict(spectrum.metadata),
            )
        )
    return nulls


def generate_null_spectra(
    spectrum: Spectrum,
    method: NullMethod,
    n_null: int,
    *,
    seed: int = 1001,
    block_size: int = 15,
    min_shift_um: float = 0.45,
) -> list[Spectrum]:
    """Dispatch to one of the three null spectrum generators."""
    rng = np.random.default_rng(seed)
    if method == "block_shuffle":
        return generate_block_shuffle_null(spectrum, n_null, block_size=block_size, rng=rng)
    if method == "random_shift":
        return generate_random_shift_null(spectrum, n_null, min_shift_um=min_shift_um, rng=rng)
    if method == "synthetic_peaks":
        return generate_synthetic_peaks_null(spectrum, n_null, rng=rng)
    raise ValueError(f"Unsupported null_method: {method!r}")


def _batch_score_vector(
    null_mat: FloatArray,
    ref_mat: FloatArray,
    common_mask: NDArray[np.bool_],
    metric: str,
) -> FloatArray:
    q = np.where(common_mask[None, :], null_mat, 0.0)
    r = np.where(common_mask[None, :], ref_mat, 0.0)
    if metric == "pearson":
        n_v = max(int(np.sum(common_mask)), 1)
        q = np.where(common_mask[None, :], q - np.sum(q, axis=1, keepdims=True) / n_v, 0.0)
        r = np.where(common_mask[None, :], r - np.sum(r, axis=1, keepdims=True) / n_v, 0.0)

    q_norms = np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-15)
    r_norms = np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-15)
    cos_mat = np.clip((q / q_norms) @ (r / r_norms).T, -1.0, 1.0)
    if metric in ("cosine", "pearson"):
        return np.asarray(cos_mat, dtype=np.float64)
    angles = np.arccos(cos_mat)
    return np.asarray(1.0 - angles / np.pi, dtype=np.float64)


def _batch_score_shift_broaden(
    null_mat: FloatArray,
    ref_mat: FloatArray,
    axis: FloatArray,
    common_mask: NDArray[np.bool_],
    matcher: ShiftBroadenMatcher,
    query: Spectrum,
) -> tuple[FloatArray, int]:
    """Exact vectorised evaluation of ShiftBroadenMatcher maximum over all (shift, broad) points."""
    dx = float(np.median(np.diff(axis)))
    is_uniform = bool(np.allclose(np.diff(axis), dx, rtol=1e-4, atol=1e-9))
    step = float(matcher.shift_step) if matcher.shift_step is not None else dx
    n_steps = int(round(matcher.shift_max / max(step, 1e-9)))
    shifts = np.linspace(-n_steps * step, n_steps * step, 2 * n_steps + 1)

    if matcher.savgol_params_override is not None:
        sg_params: tuple[int, int] | None = matcher.savgol_params_override
    elif matcher.account_for_denoising:
        den_m, sg_params = _detect_denoise_from_history(query)
        if den_m is not None and den_m != "savgol":
            raise ValueError(
                f"ShiftBroadenMatcher cannot compensate for {den_m!r} denoising in null search."
            )
    else:
        sg_params = None

    q = np.where(common_mask[None, :], null_mat, 0.0)
    if matcher.base_metric == "pearson":
        n_v = max(int(np.sum(common_mask)), 1)
        q = np.where(common_mask[None, :], q - np.sum(q, axis=1, keepdims=True) / n_v, 0.0)
    q_unit = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-15)

    n_null = null_mat.shape[0]
    n_refs = ref_mat.shape[0]
    best_scores = np.full((n_null, n_refs), -np.inf, dtype=np.float64)

    for b in matcher.broaden_grid:
        kern = _broadening_kernel(dx, b, matcher.kernel_type)
        b_pen = matcher.broaden_penalty * (b / max(matcher.broaden_scale, 1e-9)) ** 2
        broad_mat = (
            ref_mat.copy()
            if kern.size == 1
            else convolve1d(ref_mat, kern, axis=1, mode="constant", cval=0.0)
        )
        if sg_params is not None:
            win, poly = sg_params
            n_cols = broad_mat.shape[1]
            eff_win = min(win, n_cols if n_cols % 2 == 1 else n_cols - 1)
            if eff_win > poly:
                broad_mat = np.asarray(
                    savgol_filter(
                        broad_mat, window_length=eff_win, polyorder=poly, axis=1, mode="interp"
                    ),
                    dtype=np.float64,
                )

        for sh in shifts:
            s_pen = matcher.shift_penalty * (float(sh) / max(matcher.shift_scale, 1e-9)) ** 2
            cand_mat = _shift_matrix(broad_mat, axis, float(sh), dx, is_uniform)
            cand_masked = np.where(common_mask[None, :], cand_mat, 0.0)
            if matcher.base_metric == "pearson":
                n_v = max(int(np.sum(common_mask)), 1)
                c_mean = np.sum(cand_masked, axis=1, keepdims=True) / n_v
                cand_masked = np.where(common_mask[None, :], cand_masked - c_mean, 0.0)
            c_unit = cand_masked / np.maximum(
                np.linalg.norm(cand_masked, axis=1, keepdims=True), 1e-15
            )
            pen_mat = (q_unit @ c_unit.T) - s_pen - b_pen
            best_scores = np.maximum(best_scores, pen_mat)

    n_grid_pts = len(matcher.broaden_grid) * int(shifts.size)
    return best_scores, n_grid_pts


def build_null_score_distribution(
    query: Spectrum,
    library: Sequence[Spectrum] | ReferenceLibraryCache,
    matcher: Matcher,
    *,
    null_method: NullMethod = "block_shuffle",
    n_null: int = 2000,
    preprocess_pipeline: PreprocessPipeline | None = None,
    seed: int = 1001,
    block_size: int = 15,
    min_shift_um: float = 0.45,
) -> NullDistribution:
    """Compute null score distribution passing every null spectrum through the SAME pipeline
    and SAME matcher (including shift/broadening search maximization).
    """
    cache = (
        library
        if isinstance(library, ReferenceLibraryCache)
        else ReferenceLibraryCache(library)
    )
    axis, ref_mat, ref_mask_mat = cache.get_matrix()
    processed_refs = cache.get_processed()
    ref_names = tuple(s.name for s in processed_refs)
    name_to_col = {name: i for i, name in enumerate(ref_names)}

    null_spectra = generate_null_spectra(
        query,
        null_method,
        n_null,
        seed=seed,
        block_size=block_size,
        min_shift_um=min_shift_um,
    )
    if preprocess_pipeline is not None:
        null_spectra = [
            preprocess_pipeline.run(ns, seed=seed + idx)
            for idx, ns in enumerate(null_spectra)
        ]

    # Fast exact vectorised paths for VectorMatcher & ShiftBroadenMatcher (identical results!)
    if isinstance(matcher, (VectorMatcher, ShiftBroadenMatcher)):
        null_mat = np.empty((n_null, axis.size), dtype=np.float64)
        _, q_mask = align_spectrum_to_grid(query, axis)
        common_mask = q_mask & np.all(ref_mask_mat, axis=0)
        for k, ns in enumerate(null_spectra):
            fl, mk = align_spectrum_to_grid(ns, axis)
            null_mat[k] = fl
            common_mask &= mk
        if int(np.sum(common_mask)) < 4:
            raise ValueError("Fewer than 4 common unmasked channels for null distribution.")

        if isinstance(matcher, VectorMatcher):
            scores = _batch_score_vector(null_mat, ref_mat, common_mask, matcher.metric)
            n_grid_pts = 1
        else:
            ref_q = null_spectra[0]
            scores, n_grid_pts = _batch_score_shift_broaden(
                null_mat, ref_mat, axis, common_mask, matcher, ref_q
            )
        return NullDistribution(
            method=null_method,
            n_null=n_null,
            reference_names=ref_names,
            scores=scores,
            seed=seed,
            n_search_grid_points=n_grid_pts,
        )

    # General fallback for peak-set, DTW, mixture, or neural matchers
    scores = np.empty((n_null, len(ref_names)), dtype=np.float64)
    for k, ns in enumerate(null_spectra):
        res_list = matcher.match(ns, cache)
        for r in res_list:
            scores[k, name_to_col[r.reference_name]] = r.calibrated_score

    return NullDistribution(
        method=null_method,
        n_null=n_null,
        reference_names=ref_names,
        scores=scores,
        seed=seed,
        n_search_grid_points=1,
    )
