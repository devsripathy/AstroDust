"""Spectral normalization (area, max, band-ratio) with uncertainty propagation."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from astrodust_spec.preprocess._utils import passthrough_disabled
from astrodust_spec.types import FloatArray, Spectrum

NormalizeMethod = Literal["area", "max", "band_ratio"]


def _trapezoid_weights(x: NDArray[np.float64], mask: NDArray[np.bool_]) -> FloatArray:
    """Return weights ``c`` such that ``sum(c * y) == np.trapezoid(y[mask], x[mask])``."""
    w = np.zeros(x.size, dtype=np.float64)
    idx = np.flatnonzero(mask)
    if idx.size < 2:
        raise ValueError("Need at least 2 unmasked points to compute area normalization.")
    xv = x[idx]
    dx = np.diff(xv)
    c_sub = np.zeros(idx.size, dtype=np.float64)
    c_sub[0] = 0.5 * dx[0]
    c_sub[-1] = 0.5 * dx[-1]
    if idx.size > 2:
        c_sub[1:-1] = 0.5 * (dx[:-1] + dx[1:])
    w[idx] = c_sub
    return w


class NormalizeStep:
    """Normalize a Spectrum by integrated area, peak max, or band-ratio integral."""

    step_name = "normalize"
    is_linear = False

    def __init__(
        self,
        *,
        method: NormalizeMethod = "area",
        band_window: tuple[float, float] = (7.40, 8.05),
        uncertainty_mode: Literal["analytic", "mc"] = "analytic",
        n_mc: int = 80,
        enabled: bool = True,
    ) -> None:
        if method not in ("area", "max", "band_ratio"):
            raise ValueError(f"Unsupported normalize method: {method!r}")
        if band_window[1] <= band_window[0]:
            raise ValueError("band_window must satisfy band_window[1] > band_window[0].")
        self.method: NormalizeMethod = method
        self.band_window = (float(band_window[0]), float(band_window[1]))
        self.uncertainty_mode: Literal["analytic", "mc"] = uncertainty_mode
        self.n_mc = int(n_mc)
        self.enabled = enabled

    def _compute_scale_and_weights(
        self,
        axis: NDArray[np.float64],
        flux: NDArray[np.float64],
        valid: NDArray[np.bool_],
    ) -> tuple[float, FloatArray | None, int | None]:
        if self.method == "area":
            weights = _trapezoid_weights(axis, valid)
            scale = float(np.dot(weights, flux))
            if scale <= 0.0:
                raise ValueError("Integrated spectral area must be strictly positive to normalize.")
            return scale, weights, None

        if self.method == "band_ratio":
            win_mask = valid & (axis >= self.band_window[0]) & (axis <= self.band_window[1])
            weights = _trapezoid_weights(axis, win_mask)
            scale = float(np.dot(weights, flux))
            if scale <= 0.0:
                raise ValueError(
                    f"Band-ratio integral over {self.band_window} must be strictly positive."
                )
            return scale, weights, None

        # method == "max"
        valid_idx = np.flatnonzero(valid)
        if valid_idx.size == 0:
            raise ValueError("No valid channels available for max normalization.")
        rel_max = int(np.argmax(flux[valid_idx]))
        k_star = int(valid_idx[rel_max])
        scale = float(flux[k_star])
        if scale <= 0.0:
            raise ValueError("Peak maximum must be strictly positive to normalize.")
        return scale, None, k_star

    def apply(self, spectrum: Spectrum, *, rng: np.random.Generator | None = None) -> Spectrum:
        if not self.enabled:
            return passthrough_disabled(spectrum, self.step_name)

        valid = (
            spectrum.mask.copy()
            if spectrum.mask is not None
            else np.ones(spectrum.axis.size, dtype=bool)
        )
        scale, weights, k_star = self._compute_scale_and_weights(
            spectrum.axis, spectrum.flux, valid
        )
        new_flux = spectrum.flux / scale

        new_unc: FloatArray | None = None
        if spectrum.uncertainty is not None:
            sig = spectrum.uncertainty
            if self.uncertainty_mode == "mc":
                gen = rng or np.random.default_rng(0)
                draws = np.empty((self.n_mc, spectrum.flux.size), dtype=np.float64)
                for k in range(self.n_mc):
                    y_mc = spectrum.flux + gen.normal(0.0, sig)
                    s_mc, _, _ = self._compute_scale_and_weights(spectrum.axis, y_mc, valid)
                    draws[k] = y_mc / s_mc
                new_unc = np.asarray(np.std(draws, axis=0, ddof=1), dtype=np.float64)
            elif weights is not None:
                # Exact linearized variance including Cov(y_i, S) = c_i * sig_i^2
                var_s = float(np.sum((weights * sig) ** 2))
                var_out = (
                    (sig / scale) ** 2
                    + (spectrum.flux**2 / (scale**4)) * var_s
                    - 2.0 * spectrum.flux * weights * (sig**2) / (scale**3)
                )
                new_unc = np.sqrt(np.maximum(var_out, 0.0))
            else:
                assert k_star is not None
                var_out = (sig / scale) ** 2 + (
                    spectrum.flux * sig[k_star] / (scale**2)
                ) ** 2
                var_out[k_star] = 0.0
                new_unc = np.sqrt(np.maximum(var_out, 0.0))

        history = list(spectrum.processing_history)
        history.append(
            {
                "step": self.step_name,
                "enabled": True,
                "method": self.method,
                "scale_factor": scale,
                "band_window": list(self.band_window) if self.method == "band_ratio" else None,
            }
        )
        return Spectrum(
            axis=spectrum.axis.copy(),
            flux=new_flux,
            axis_unit=spectrum.axis_unit,
            flux_unit="",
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
            "band_window": list(self.band_window),
            "uncertainty_mode": self.uncertainty_mode,
            "n_mc": self.n_mc,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NormalizeStep:
        bw = data.get("band_window", [7.40, 8.05])
        return cls(
            method=data.get("method", "area"),
            band_window=(float(bw[0]), float(bw[1])),
            uncertainty_mode=data.get("uncertainty_mode", "analytic"),
            n_mc=int(data.get("n_mc", 80)),
            enabled=bool(data.get("enabled", True)),
        )
