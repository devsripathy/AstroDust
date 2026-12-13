"""Denoising (Savitzky-Golay vs. Wavelet) and SNR-vs-peak-distortion benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import convolve1d
from scipy.signal import savgol_coeffs, savgol_filter

from astrodust_spec.preprocess._utils import passthrough_disabled
from astrodust_spec.types import FloatArray, Spectrum

DenoiseMethod = Literal["savgol", "wavelet", "auto_benchmark"]


def _haar_dwt_denoise_1d(y: NDArray[np.float64], level: int = 3) -> FloatArray:
    """Pure-NumPy symmetric-padded Haar DWT soft-thresholding fallback."""
    n = y.size
    if n < 8:
        return cast(FloatArray, np.array(y, dtype=np.float64, copy=True))

    # Pad symmetrically to a multiple of 2**level
    eff_level = min(level, int(np.floor(np.log2(n))))
    mult = 2**eff_level
    rem = n % mult
    pad = (mult - rem) if rem != 0 else 0
    arr = np.pad(y, (0, pad), mode="reflect") if pad > 0 else y.copy()

    details: list[FloatArray] = []
    approx = arr
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    for _ in range(eff_level):
        even = approx[0::2]
        odd = approx[1::2]
        approx = (even + odd) * inv_sqrt2
        details.append((even - odd) * inv_sqrt2)

    # Estimate noise sigma via MAD of finest detail level (Donoho & Johnstone 1994)
    finest = details[0]
    mad = float(np.median(np.abs(finest - np.median(finest))))
    sigma = mad / 0.67448975 if mad > 0 else float(np.std(finest))
    thresh = sigma * float(np.sqrt(2.0 * np.log(max(n, 2))))

    thresh_details = [
        np.sign(d) * np.maximum(np.abs(d) - thresh, 0.0) for d in details
    ]

    rec = approx
    for d in reversed(thresh_details):
        out = np.empty(rec.size * 2, dtype=np.float64)
        out[0::2] = (rec + d) * inv_sqrt2
        out[1::2] = (rec - d) * inv_sqrt2
        rec = out

    return np.asarray(rec[:n], dtype=np.float64)


def denoise_savgol(
    flux: NDArray[np.float64],
    *,
    window_length: int = 7,
    polyorder: int = 3,
    uncertainty: NDArray[np.float64] | None = None,
) -> tuple[FloatArray, FloatArray | None]:
    """Savitzky-Golay filter with exact linear variance propagation."""
    y = np.asarray(flux, dtype=np.float64)
    n = y.size
    win = min(window_length, n if n % 2 == 1 else n - 1)
    if win < 3 or win <= polyorder:
        raise ValueError(
            f"Invalid Savitzky-Golay window_length={window_length} for length={n}, "
            f"polyorder={polyorder}."
        )

    y_smooth = np.asarray(
        savgol_filter(y, window_length=win, polyorder=polyorder, mode="interp"),
        dtype=np.float64,
    )
    if uncertainty is None:
        return y_smooth, None

    var_in = np.asarray(uncertainty, dtype=np.float64) ** 2
    half = win // 2
    interior_coeffs = np.asarray(savgol_coeffs(win, polyorder), dtype=np.float64)
    # Note: savgol_filter evaluates coeffs[::-1] in convolution; squaring is symmetric.
    var_out = np.asarray(
        convolve1d(var_in, interior_coeffs[::-1] ** 2, mode="nearest"),
        dtype=np.float64,
    )

    # Exact mode="interp" edge variance for boundary windows
    for idx in range(half):
        c_left = np.asarray(savgol_coeffs(win, polyorder, pos=idx, use="dot"), dtype=np.float64)
        var_out[idx] = float(np.sum((c_left**2) * var_in[:win]))

        pos_right = win - 1 - idx
        c_right = np.asarray(
            savgol_coeffs(win, polyorder, pos=pos_right, use="dot"), dtype=np.float64
        )
        var_out[n - 1 - idx] = float(np.sum((c_right**2) * var_in[n - win :]))

    return y_smooth, np.sqrt(np.maximum(var_out, 0.0))


def denoise_wavelet(
    flux: NDArray[np.float64],
    *,
    wavelet: str = "haar",
    level: int = 3,
    transform: Literal["dwt", "swt"] = "dwt",
    require_pywt: bool = False,
) -> FloatArray:
    """Soft-threshold DWT or translation-invariant SWT wavelet denoiser."""
    y = np.asarray(flux, dtype=np.float64)
    try:
        import pywt

        if transform == "swt":
            eff_level = max(1, level)
            mult = 2**eff_level
            rem = y.size % mult
            pad = (mult - rem) if rem != 0 else 0
            y_pad = np.pad(y, (0, pad), mode="reflect") if pad > 0 else y
            max_lvl = pywt.swt_max_level(y_pad.size)
            eff_level = max(1, min(eff_level, max_lvl if max_lvl > 0 else 1))
            coeffs_swt = pywt.swt(y_pad, wavelet, level=eff_level)
            # swt returns [(cA_n, cD_n), ..., (cA_1, cD_1)]
            finest = coeffs_swt[-1][1]
            mad = float(np.median(np.abs(finest - np.median(finest))))
            sigma = mad / 0.67448975 if mad > 0 else float(np.std(finest))
            thresh = sigma * float(np.sqrt(2.0 * np.log(max(y.size, 2))))
            new_swt = [
                (ca, pywt.threshold(cd, thresh, mode="soft"))
                for ca, cd in coeffs_swt
            ]
            rec = np.asarray(pywt.iswt(new_swt, wavelet)[: y.size], dtype=np.float64)
            return rec

        max_lvl = pywt.dwt_max_level(y.size, pywt.Wavelet(wavelet).dec_len)
        eff_level = max(1, min(level, max_lvl))
        coeffs = pywt.wavedec(y, wavelet, mode="symmetric", level=eff_level)
        finest = coeffs[-1]
        mad = float(np.median(np.abs(finest - np.median(finest))))
        sigma = mad / 0.67448975 if mad > 0 else float(np.std(finest))
        thresh = sigma * float(np.sqrt(2.0 * np.log(max(y.size, 2))))
        new_coeffs = [coeffs[0], *(pywt.threshold(c, thresh, mode="soft") for c in coeffs[1:])]
        rec = np.asarray(
            pywt.waverec(new_coeffs, wavelet, mode="symmetric")[: y.size], dtype=np.float64
        )
        return rec
    except ImportError as exc:
        if require_pywt or wavelet.lower() != "haar" or transform == "swt":
            raise ImportError(
                f"PyWavelets is required for wavelet={wavelet!r}, transform={transform!r}. "
                "Install optional extra: pip install 'astrodust-spec[wavelet]' or use DWT 'haar'."
            ) from exc
        return _haar_dwt_denoise_1d(y, level=level)


@dataclass(frozen=True)
class DenoiseBenchmarkResult:
    """Empirical SNR-gain vs. peak-distortion benchmark metrics."""

    method: Literal["savgol", "wavelet"]
    snr_gain: float
    height_bias_pct: float
    width_broadening_pct: float
    position_bias_um: float
    passed_distortion_gate: bool


def _measure_peak_stats(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    center: float,
    half_win: float = 0.5,
) -> tuple[float, float, float]:
    sub = (x >= center - half_win) & (x <= center + half_win)
    xs = x[sub]
    ys = y[sub]
    idx_max = int(np.argmax(ys))
    amp = float(ys[idx_max])
    pos = float(xs[idx_max])
    above = xs[ys >= 0.5 * amp]
    fwhm = float(above[-1] - above[0]) if above.size >= 2 else float(x[1] - x[0])
    return amp, fwhm, pos


def benchmark_denoisers(
    *,
    axis: NDArray[np.float64] | None = None,
    savgol_window: int = 7,
    savgol_polyorder: int = 3,
    wavelet: str = "haar",
    wavelet_level: int = 3,
    wavelet_transform: Literal["dwt", "swt"] = "dwt",
    noise_sigma: float = 0.04,
    max_height_distortion_pct: float = 10.0,
    max_width_broadening_pct: float = 20.0,
    seed: int = 42,
) -> list[DenoiseBenchmarkResult]:
    """Benchmark Savitzky-Golay vs. Wavelet denoising on planted multi-width PAH features."""
    rng = np.random.default_rng(seed)
    x = (
        np.asarray(axis, dtype=np.float64)
        if axis is not None
        else np.linspace(3.0, 20.0, 851, dtype=np.float64)
    )

    # Planted PAH features spanning narrow (3.29 um), medium (6.22 um), and broad (7.70 um) widths
    specs = [(3.29, 0.08, 0.85), (6.22, 0.16, 1.00), (7.70, 0.36, 1.30), (11.23, 0.18, 0.90)]
    clean = np.zeros_like(x)
    for x0, fwhm, amp in specs:
        g = 0.5 * fwhm
        clean += amp * (g**2) / ((x - x0) ** 2 + g**2)

    quiet_mask = np.ones_like(x, dtype=bool)
    for x0, _, _ in specs:
        quiet_mask &= np.abs(x - x0) > 1.2

    clean_stats = [_measure_peak_stats(x, clean, x0) for x0, _, _ in specs]
    results: list[DenoiseBenchmarkResult] = []
    n_trials = 25

    for method in ("savgol", "wavelet"):
        snr_gains: list[float] = []
        height_biases: list[float] = []
        width_biases: list[float] = []
        pos_biases: list[float] = []

        for _ in range(n_trials):
            noisy = clean + rng.normal(0.0, noise_sigma, size=x.size)
            in_noise = float(np.std(noisy[quiet_mask]))
            in_snr = float(np.max(clean)) / max(in_noise, 1e-12)

            if method == "savgol":
                den, _ = denoise_savgol(
                    noisy, window_length=savgol_window, polyorder=savgol_polyorder
                )
            else:
                den = denoise_wavelet(
                    noisy,
                    wavelet=wavelet,
                    level=wavelet_level,
                    transform=wavelet_transform,
                )

            out_noise = float(np.std(den[quiet_mask]))
            out_snr = float(np.max(den)) / max(out_noise, 1e-12)
            snr_gains.append(out_snr / max(in_snr, 1e-12))

            for (x0, _, _), (c_amp, c_fwhm, c_pos) in zip(specs, clean_stats, strict=True):
                d_amp, d_fwhm, d_pos = _measure_peak_stats(x, den, x0)
                height_biases.append(100.0 * abs(d_amp - c_amp) / c_amp)
                width_biases.append(100.0 * abs(d_fwhm - c_fwhm) / c_fwhm)
                pos_biases.append(abs(d_pos - c_pos))

        mean_h = float(np.mean(height_biases))
        mean_w = float(np.mean(width_biases))
        results.append(
            DenoiseBenchmarkResult(
                method=method,
                snr_gain=float(np.mean(snr_gains)),
                height_bias_pct=mean_h,
                width_broadening_pct=mean_w,
                position_bias_um=float(np.mean(pos_biases)),
                passed_distortion_gate=(
                    mean_h <= max_height_distortion_pct
                    and mean_w <= max_width_broadening_pct
                ),
            )
        )
    return results


class DenoiseStep:
    """Denoise spectrum via Savitzky-Golay, Wavelet, or SNR-vs-distortion auto-selection."""

    step_name = "denoise"

    def __init__(
        self,
        *,
        method: DenoiseMethod = "auto_benchmark",
        savgol_window: int = 7,
        savgol_polyorder: int = 3,
        wavelet: str = "haar",
        wavelet_level: int = 3,
        wavelet_transform: Literal["dwt", "swt"] = "dwt",
        max_height_distortion_pct: float = 10.0,
        max_width_broadening_pct: float = 20.0,
        uncertainty_mode: Literal["analytic", "mc"] = "analytic",
        n_mc: int = 40,
        enabled: bool = True,
    ) -> None:
        self.method: DenoiseMethod = method
        self.savgol_window = int(savgol_window)
        self.savgol_polyorder = int(savgol_polyorder)
        self.wavelet = wavelet
        self.wavelet_level = int(wavelet_level)
        self.wavelet_transform: Literal["dwt", "swt"] = wavelet_transform
        self.max_height_distortion_pct = float(max_height_distortion_pct)
        self.max_width_broadening_pct = float(max_width_broadening_pct)
        self.uncertainty_mode: Literal["analytic", "mc"] = uncertainty_mode
        self.n_mc = int(n_mc)
        self.enabled = enabled

    @property
    def is_linear(self) -> bool:
        return self.method == "savgol"

    def apply(self, spectrum: Spectrum, *, rng: np.random.Generator | None = None) -> Spectrum:
        if not self.enabled:
            return passthrough_disabled(spectrum, self.step_name)

        chosen: Literal["savgol", "wavelet"]
        bench_summary: list[dict[str, Any]] | None = None

        if self.method == "auto_benchmark":
            bench = benchmark_denoisers(
                axis=spectrum.axis,
                savgol_window=self.savgol_window,
                savgol_polyorder=self.savgol_polyorder,
                wavelet=self.wavelet,
                wavelet_level=self.wavelet_level,
                wavelet_transform=self.wavelet_transform,
                max_height_distortion_pct=self.max_height_distortion_pct,
                max_width_broadening_pct=self.max_width_broadening_pct,
                seed=42,
            )
            bench_summary = [
                {
                    "method": b.method,
                    "snr_gain": round(b.snr_gain, 4),
                    "height_bias_pct": round(b.height_bias_pct, 3),
                    "width_broadening_pct": round(b.width_broadening_pct, 3),
                    "position_bias_um": round(b.position_bias_um, 5),
                    "passed_gate": b.passed_distortion_gate,
                }
                for b in bench
            ]
            passing = [b for b in bench if b.passed_distortion_gate]
            pool = passing if passing else bench
            best = max(pool, key=lambda b: b.snr_gain if passing else -b.height_bias_pct)
            chosen = best.method
        else:
            chosen = self.method

        new_unc: FloatArray | None = None
        if chosen == "savgol":
            if self.uncertainty_mode == "mc" and spectrum.uncertainty is not None:
                new_flux, _ = denoise_savgol(
                    spectrum.flux,
                    window_length=self.savgol_window,
                    polyorder=self.savgol_polyorder,
                    uncertainty=None,
                )
                gen = rng or np.random.default_rng(0)
                draws = np.empty((self.n_mc, spectrum.flux.size), dtype=np.float64)
                for k in range(self.n_mc):
                    y_mc = spectrum.flux + gen.normal(0.0, spectrum.uncertainty)
                    draws[k], _ = denoise_savgol(
                        y_mc,
                        window_length=self.savgol_window,
                        polyorder=self.savgol_polyorder,
                    )
                new_unc = np.asarray(np.std(draws, axis=0, ddof=1), dtype=np.float64)
            else:
                new_flux, new_unc = denoise_savgol(
                    spectrum.flux,
                    window_length=self.savgol_window,
                    polyorder=self.savgol_polyorder,
                    uncertainty=spectrum.uncertainty,
                )
        else:
            new_flux = denoise_wavelet(
                spectrum.flux,
                wavelet=self.wavelet,
                level=self.wavelet_level,
                transform=self.wavelet_transform,
            )
            if spectrum.uncertainty is not None:
                gen = rng or np.random.default_rng(0)
                draws = np.empty((self.n_mc, spectrum.flux.size), dtype=np.float64)
                for k in range(self.n_mc):
                    y_mc = spectrum.flux + gen.normal(0.0, spectrum.uncertainty)
                    draws[k] = denoise_wavelet(
                        y_mc,
                        wavelet=self.wavelet,
                        level=self.wavelet_level,
                        transform=self.wavelet_transform,
                    )
                new_unc = np.asarray(np.std(draws, axis=0, ddof=1), dtype=np.float64)

        history = list(spectrum.processing_history)
        history.append(
            {
                "step": self.step_name,
                "enabled": True,
                "configured_method": self.method,
                "chosen_method": chosen,
                "savgol_window": self.savgol_window if chosen == "savgol" else None,
                "savgol_polyorder": self.savgol_polyorder if chosen == "savgol" else None,
                "benchmark": bench_summary,
            }
        )
        return Spectrum(
            axis=spectrum.axis.copy(),
            flux=new_flux,
            axis_unit=spectrum.axis_unit,
            flux_unit=spectrum.flux_unit,
            spectral_kind=spectrum.spectral_kind,
            regime=spectrum.regime,
            uncertainty=new_unc,
            mask=spectrum.mask.copy() if spectrum.mask is not None else None,
            name=spectrum.name,
            provenance=spectrum.provenance,
            processing_history=history,
            metadata=dict(spectrum.metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step_name,
            "enabled": self.enabled,
            "method": self.method,
            "savgol_window": self.savgol_window,
            "savgol_polyorder": self.savgol_polyorder,
            "wavelet": self.wavelet,
            "wavelet_level": self.wavelet_level,
            "wavelet_transform": self.wavelet_transform,
            "max_height_distortion_pct": self.max_height_distortion_pct,
            "max_width_broadening_pct": self.max_width_broadening_pct,
            "uncertainty_mode": self.uncertainty_mode,
            "n_mc": self.n_mc,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DenoiseStep:
        return cls(
            method=data.get("method", "auto_benchmark"),
            savgol_window=int(data.get("savgol_window", 11)),
            savgol_polyorder=int(data.get("savgol_polyorder", 3)),
            wavelet=str(data.get("wavelet", "haar")),
            wavelet_level=int(data.get("wavelet_level", 3)),
            wavelet_transform=data.get("wavelet_transform", "dwt"),
            max_height_distortion_pct=float(data.get("max_height_distortion_pct", 10.0)),
            max_width_broadening_pct=float(data.get("max_width_broadening_pct", 20.0)),
            uncertainty_mode=data.get("uncertainty_mode", "analytic"),
            n_mc=int(data.get("n_mc", 40)),
            enabled=bool(data.get("enabled", True)),
        )
