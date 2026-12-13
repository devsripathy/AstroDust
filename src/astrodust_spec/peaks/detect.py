"""Multi-method spectral peak detection with local MAD noise estimation."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import convolve1d, median_filter
from scipy.signal import find_peaks, peak_widths, savgol_filter

from astrodust_spec.types import FloatArray, Peak, Spectrum

DetectionMethod = Literal["find_peaks", "second_derivative", "cwt"]

# Scale factor for centered second difference r_i = y_i - 0.5*(y_{i-1} + y_{i+1})
# Under white Gaussian noise N(0, sigma^2), std(r_i) = sqrt(1.5) * sigma.
_MAD_GAUSS_SCALE = 0.6744897501960817
_DIFF2_NOISE_FACTOR = float(np.sqrt(1.5))


def estimate_local_noise_mad(
    flux: NDArray[np.float64],
    *,
    window_size: int = 31,
    mask: NDArray[np.bool_] | None = None,
) -> FloatArray:
    """Estimate per-channel noise sigma via sliding-window MAD of 2nd-difference residuals."""
    y = np.asarray(flux, dtype=np.float64)
    n = y.size
    if n < 5:
        raise ValueError("Local MAD noise estimation requires at least 5 channels.")

    valid = np.ones(n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    y_interp = y.copy()
    if not np.all(valid):
        valid_idx = np.flatnonzero(valid)
        if valid_idx.size < 3:
            raise ValueError("Need at least 3 unmasked channels for noise estimation.")
        y_interp = np.interp(np.arange(n), valid_idx, y[valid_idx])

    resid = np.zeros(n, dtype=np.float64)
    resid[1:-1] = y_interp[1:-1] - 0.5 * (y_interp[:-2] + y_interp[2:])
    resid[0] = resid[2] if n > 2 else resid[1]
    resid[-1] = resid[-3] if n > 2 else resid[-2]

    win = max(5, min(window_size if window_size % 2 == 1 else window_size + 1, n))
    local_med = median_filter(resid, size=win, mode="reflect")
    abs_dev = np.abs(resid - local_med)
    local_mad = median_filter(abs_dev, size=win, mode="reflect")
    sigma = local_mad / (_MAD_GAUSS_SCALE * _DIFF2_NOISE_FACTOR)

    # Prevent boundary/local collapse below half the global noise scale
    global_mad = float(np.median(abs_dev)) / (_MAD_GAUSS_SCALE * _DIFF2_NOISE_FACTOR)
    floor = max(global_mad * 0.50, float(np.ptp(y_interp)) * 1e-6, 1e-12)
    return np.asarray(np.maximum(sigma, floor), dtype=np.float64)


def _ricker_kernel(width: float, half_len: int) -> FloatArray:
    t = np.arange(-half_len, half_len + 1, dtype=np.float64)
    w2 = width**2
    norm = 2.0 / (np.sqrt(3.0 * width) * (np.pi**0.25))
    return np.asarray(norm * (1.0 - (t**2) / w2) * np.exp(-(t**2) / (2.0 * w2)), dtype=np.float64)


def detect_find_peaks(
    axis: NDArray[np.float64],
    flux: NDArray[np.float64],
    local_noise: NDArray[np.float64],
    *,
    min_snr: float = 3.0,
    min_width_pts: float = 1.5,
    min_distance_pts: int = 3,
    mask: NDArray[np.bool_] | None = None,
) -> list[int]:
    """Detect peaks using ``scipy.signal.find_peaks`` with local MAD thresholds."""
    y_work = flux.copy()
    if mask is not None:
        y_work = np.where(mask, y_work, np.min(flux[mask]) if np.any(mask) else 0.0)
    prom = min_snr * local_noise
    height = min_snr * local_noise
    indices, _ = find_peaks(
        y_work,
        prominence=prom,
        height=height,
        width=min_width_pts,
        distance=max(1, min_distance_pts),
    )
    if mask is not None:
        indices = np.array([i for i in indices if mask[i]], dtype=int)
    _ = axis
    return [int(i) for i in indices]


def detect_second_derivative(
    axis: NDArray[np.float64],
    flux: NDArray[np.float64],
    local_noise: NDArray[np.float64],
    *,
    min_snr: float = 3.0,
    window_length: int = 9,
    min_distance_pts: int = 3,
    mask: NDArray[np.bool_] | None = None,
) -> list[int]:
    """Detect peaks (including blended shoulders) via negative Savitzky-Golay 2nd derivative."""
    n = flux.size
    win = min(window_length, n if n % 2 == 1 else n - 1)
    if win < 5:
        return []
    dx = float(np.median(np.abs(np.diff(axis))))
    neg_d2 = -np.asarray(
        savgol_filter(flux, window_length=win, polyorder=3, deriv=2, delta=dx, mode="interp"),
        dtype=np.float64,
    )
    d2_mad = float(np.median(np.abs(neg_d2 - np.median(neg_d2)))) / _MAD_GAUSS_SCALE
    d2_thresh = max(min_snr * d2_mad, 1e-12)
    indices, _ = find_peaks(
        neg_d2,
        height=d2_thresh,
        prominence=d2_thresh * 0.5,
        distance=max(1, min_distance_pts),
    )
    valid = np.ones(n, dtype=bool) if mask is None else mask
    return [
        int(i)
        for i in indices
        if valid[i] and flux[i] >= min_snr * local_noise[i]
    ]


def detect_cwt(
    axis: NDArray[np.float64],
    flux: NDArray[np.float64],
    local_noise: NDArray[np.float64],
    *,
    min_snr: float = 3.0,
    min_distance_pts: int = 3,
    mask: NDArray[np.bool_] | None = None,
) -> list[int]:
    """Detect peaks via multi-scale Ricker CWT ridge linking (SciPy 1.18-compatible)."""
    n = flux.size
    dx = float(np.median(np.abs(np.diff(axis))))
    y_work = flux.copy()
    if mask is not None and not np.all(mask):
        idx_v = np.flatnonzero(mask)
        if idx_v.size >= 3:
            y_work = np.interp(np.arange(n), idx_v, flux[idx_v])

    widths = np.linspace(max(2.0, 0.04 / dx), min(max(6.0, 0.25 / dx), n / 6.0), 7)
    coeffs = np.empty((widths.size, n), dtype=np.float64)
    for k, w in enumerate(widths):
        half_len = min(int(np.ceil(4.0 * w)), max(4, n // 4))
        kern = _ricker_kernel(float(w), half_len)
        coeffs[k] = convolve1d(y_work, kern, mode="nearest")

    # Estimate finest-scale CWT noise via MAD
    finest = coeffs[0]
    cwt_sigma = float(np.median(np.abs(finest - np.median(finest)))) / _MAD_GAUSS_SCALE
    cwt_thresh = max(min_snr * cwt_sigma, 1e-12)

    # Collect per-scale peaks and link ridges across scales
    scale_peaks: list[list[int]] = []
    for k in range(widths.size):
        pk, _ = find_peaks(coeffs[k], height=cwt_thresh, distance=max(1, min_distance_pts))
        scale_peaks.append([int(i) for i in pk])

    # Cluster peak locations across scales
    clusters: list[tuple[int, int, float]] = []  # (best_idx, count, best_score)
    tol_pts = max(2, min_distance_pts)
    for k, pks in enumerate(scale_peaks):
        for idx in pks:
            score = float(coeffs[k, idx])
            matched = False
            for c_i, (c_idx, c_cnt, c_best) in enumerate(clusters):
                if abs(idx - c_idx) <= tol_pts:
                    new_idx = idx if score > c_best else c_idx
                    clusters[c_i] = (new_idx, c_cnt + 1, max(c_best, score))
                    matched = True
                    break
            if not matched:
                clusters.append((idx, 1, score))

    valid = np.ones(n, dtype=bool) if mask is None else mask
    selected = [
        idx
        for idx, count, _ in clusters
        if count >= 2 and valid[idx] and flux[idx] >= min_snr * local_noise[idx]
    ]
    return sorted(selected)


def detect_peaks(
    spectrum: Spectrum,
    *,
    min_snr: float = 3.0,
    methods: Sequence[DetectionMethod] = ("find_peaks", "second_derivative", "cwt"),
    match_tol: float | None = None,
    min_agreement: float = 0.0,
    noise_window_size: int = 31,
) -> list[Peak]:
    """Run multiple peak detectors and merge detections with cross-method agreement.

    Definitions used across detection diagnostics and benchmarks:
        SNR: Per-peak signal-to-noise ratio ``amplitude / local_noise``, where
            ``amplitude`` is the continuum-subtracted peak height above zero and
            ``local_noise`` is the sliding-window MAD estimate of centered second
            differences (``estimate_local_noise_mad``), floored by ``spectrum.uncertainty``
            when provided.
        FDP (False Discovery Proportion): Fraction of detected peaks in a spectrum
            that do not match any ground-truth center within ``tol``, i.e.
            ``FP / max(TP + FP, 1)``.
        Window FPR: Fraction of background (non-peak) spectral resolution windows
            producing a false positive detection, ``FP / max(N_background_windows, 1)``.
    """
    if not methods:
        raise ValueError("At least one detection method must be specified.")
    for m in methods:
        if m not in ("find_peaks", "second_derivative", "cwt"):
            raise ValueError(f"Unsupported peak detection method: {m!r}")

    order = np.argsort(spectrum.axis)
    x = spectrum.axis[order]
    y = spectrum.flux[order]
    mask = spectrum.mask[order] if spectrum.mask is not None else np.ones(x.size, dtype=bool)
    dx = float(np.median(np.diff(x)))
    tol = float(match_tol) if match_tol is not None else max(3.0 * dx, 0.12)

    local_noise = estimate_local_noise_mad(y, window_size=noise_window_size, mask=mask)
    if spectrum.uncertainty is not None:
        unc_ordered = spectrum.uncertainty[order]
        local_noise = np.maximum(local_noise, unc_ordered)

    per_method: dict[DetectionMethod, list[int]] = {}
    for m in methods:
        if m == "find_peaks":
            per_method[m] = detect_find_peaks(x, y, local_noise, min_snr=min_snr, mask=mask)
        elif m == "second_derivative":
            per_method[m] = detect_second_derivative(x, y, local_noise, min_snr=min_snr, mask=mask)
        else:
            per_method[m] = detect_cwt(x, y, local_noise, min_snr=min_snr, mask=mask)

    # Cluster detections across methods by spectral coordinate proximity
    clusters: list[tuple[list[int], set[DetectionMethod]]] = []
    for method_name, idxs in per_method.items():
        for idx in idxs:
            pos = float(x[idx])
            placed = False
            for c_idxs, c_methods in clusters:
                rep_pos = float(np.mean([x[i] for i in c_idxs]))
                if abs(pos - rep_pos) <= tol:
                    c_idxs.append(idx)
                    c_methods.add(method_name)
                    placed = True
                    break
            if not placed:
                clusters.append(([idx], {method_name}))

    n_methods = len(methods)
    peaks: list[Peak] = []
    for c_idxs, c_methods in clusters:
        agreement = len(c_methods) / n_methods
        if agreement < min_agreement:
            continue
        # Choose channel with highest flux among agreeing detectors
        best_idx = max(c_idxs, key=lambda i: float(y[i]))
        amp = float(y[best_idx])
        pos = float(x[best_idx])
        snr = amp / max(float(local_noise[best_idx]), 1e-12)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            widths_pts, _, left_ips, right_ips = peak_widths(y, [best_idx], rel_height=0.5)
        fwhm = max(float(widths_pts[0]) * dx, dx)
        lo_i = max(0, int(np.floor(left_ips[0])) - 2)
        hi_i = min(x.size, int(np.ceil(right_ips[0])) + 3)
        area = float(np.trapezoid(np.maximum(y[lo_i:hi_i], 0.0), x[lo_i:hi_i]))

        peaks.append(
            Peak(
                position=pos,
                fwhm=fwhm,
                area=area,
                amplitude=amp,
                snr=snr,
                profile="empirical",
                detector_agreement=agreement,
            )
        )

    peaks.sort(key=lambda p: p.position)
    return peaks
