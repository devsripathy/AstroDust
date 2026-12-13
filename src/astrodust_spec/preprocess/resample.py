"""Conservative, flux-preserving bin-overlap resampling with analytic variance propagation."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from astrodust_spec.io.units import convert_spectrum_units
from astrodust_spec.preprocess._utils import passthrough_disabled
from astrodust_spec.types import FloatArray, Spectrum


def compute_bin_edges(centers: NDArray[np.float64]) -> FloatArray:
    """Compute strictly increasing bin edges from strictly increasing bin centers."""
    arr = np.asarray(centers, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("Bin centers must be a 1D array with at least 2 points.")
    if not np.all(np.diff(arr) > 0):
        raise ValueError("Bin centers must be strictly increasing.")

    edges = np.empty(arr.size + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (arr[:-1] + arr[1:])
    edges[0] = arr[0] - 0.5 * (arr[1] - arr[0])
    edges[-1] = arr[-1] + 0.5 * (arr[-1] - arr[-2])
    return edges


def conservative_rebin(
    in_centers: NDArray[np.float64],
    in_flux: NDArray[np.float64],
    out_centers: NDArray[np.float64],
    *,
    in_uncertainty: NDArray[np.float64] | None = None,
    in_mask: NDArray[np.bool_] | None = None,
    in_edges: NDArray[np.float64] | None = None,
    out_edges: NDArray[np.float64] | None = None,
    mask_threshold: float = 0.5,
) -> tuple[FloatArray, FloatArray | None, NDArray[np.bool_]]:
    """Rebin a 1D spectrum via exact piecewise-constant bin-overlap integration.

    Conserves integrated quantity ``sum(y_j * dx_j)`` to floating-point precision
    where output bins lie within input bin edges, and propagates uncorrelated
    variances analytically via ``var_out[i] = sum_j w_ij^2 * var_in[j]``.
    """
    x_in = np.asarray(in_centers, dtype=np.float64)
    y_in = np.asarray(in_flux, dtype=np.float64)
    x_out = np.asarray(out_centers, dtype=np.float64)
    err_in = np.asarray(in_uncertainty, dtype=np.float64) if in_uncertainty is not None else None
    mask_in = (
        np.asarray(in_mask, dtype=bool) if in_mask is not None else np.ones(x_in.size, dtype=bool)
    )

    if x_in[0] > x_in[-1]:
        order = np.argsort(x_in)
        x_in = x_in[order]
        y_in = y_in[order]
        mask_in = mask_in[order]
        if err_in is not None:
            err_in = err_in[order]
        if in_edges is not None:
            in_edges = np.sort(np.asarray(in_edges, dtype=np.float64))

    if x_out.size < 2 or not np.all(np.diff(x_out) > 0):
        raise ValueError("out_centers must be strictly increasing with at least 2 points.")

    e_in = (
        np.asarray(in_edges, dtype=np.float64)
        if in_edges is not None
        else compute_bin_edges(x_in)
    )
    e_out = (
        np.asarray(out_edges, dtype=np.float64)
        if out_edges is not None
        else compute_bin_edges(x_out)
    )
    if e_in.size != x_in.size + 1 or e_out.size != x_out.size + 1:
        raise ValueError("Bin edges array length must equal centers length + 1.")

    n_in = x_in.size
    n_out = x_out.size
    y_out = np.zeros(n_out, dtype=np.float64)
    var_out = np.zeros(n_out, dtype=np.float64) if err_in is not None else None
    mask_out = np.zeros(n_out, dtype=bool)

    j_start = 0
    for i in range(n_out):
        lo_out = e_out[i]
        hi_out = e_out[i + 1]
        width_out = hi_out - lo_out

        while j_start < n_in and e_in[j_start + 1] <= lo_out:
            j_start += 1

        j = j_start
        covered = 0.0
        valid_overlap = 0.0
        acc_flux = 0.0
        acc_var = 0.0

        while j < n_in and e_in[j] < hi_out:
            overlap = min(hi_out, e_in[j + 1]) - max(lo_out, e_in[j])
            if overlap > 0.0:
                covered += overlap
                if mask_in[j]:
                    valid_overlap += overlap
                    w = overlap / width_out
                    acc_flux += w * y_in[j]
                    if err_in is not None:
                        acc_var += (w * err_in[j]) ** 2
            j += 1

        if covered > 0.0 and valid_overlap > 0.0:
            # Rescale partial valid coverage if partially masked/edge-clipped
            scale = covered / valid_overlap if valid_overlap < covered else 1.0
            if covered < width_out * (1.0 - 1e-12):
                # Output bin extends outside input domain; normalize over covered support
                scale *= width_out / covered
            y_out[i] = acc_flux * scale
            if var_out is not None:
                var_out[i] = acc_var * (scale**2)
            mask_out[i] = (valid_overlap / width_out) >= mask_threshold
        else:
            y_out[i] = 0.0
            if var_out is not None:
                var_out[i] = 0.0
            mask_out[i] = False

    err_out = np.sqrt(var_out) if var_out is not None else None
    return y_out, err_out, mask_out


class ResampleStep:
    """Resample a Spectrum conservatively onto a common spectral grid."""

    step_name = "resample"
    is_linear = True

    def __init__(
        self,
        *,
        axis_unit: str = "um",
        min_value: float = 3.0,
        max_value: float = 20.0,
        num_points: int = 1701,
        flux_unit: str | None = None,
        enabled: bool = True,
    ) -> None:
        if max_value <= min_value:
            raise ValueError("ResampleStep max_value must exceed min_value.")
        if num_points < 2:
            raise ValueError("ResampleStep num_points must be at least 2.")
        self.axis_unit = axis_unit
        self.min_value = float(min_value)
        self.max_value = float(max_value)
        self.num_points = int(num_points)
        self.flux_unit = flux_unit
        self.enabled = enabled

    def target_axis(self) -> FloatArray:
        """Return target bin centers array."""
        return np.linspace(self.min_value, self.max_value, self.num_points, dtype=np.float64)

    def apply(self, spectrum: Spectrum, *, rng: np.random.Generator | None = None) -> Spectrum:
        """Convert units if needed and conservatively rebin onto the target grid."""
        _ = rng
        if not self.enabled:
            return passthrough_disabled(spectrum, self.step_name)

        dst_flux_unit = self.flux_unit
        if dst_flux_unit is not None and spectrum.spectral_kind in ("absorbance", "transmission"):
            dst_flux_unit = spectrum.flux_unit
        aligned = convert_spectrum_units(
            spectrum,
            target_axis_unit=self.axis_unit,
            target_flux_unit=dst_flux_unit,
            sort_ascending=True,
        )
        grid = self.target_axis()
        new_flux, new_unc, new_mask = conservative_rebin(
            aligned.axis,
            aligned.flux,
            grid,
            in_uncertainty=aligned.uncertainty,
            in_mask=aligned.mask,
        )

        history = list(aligned.processing_history)
        history.append(
            {
                "step": self.step_name,
                "enabled": True,
                "axis_unit": self.axis_unit,
                "min_value": self.min_value,
                "max_value": self.max_value,
                "num_points": self.num_points,
                "valid_channels": int(np.sum(new_mask)),
            }
        )
        return Spectrum(
            axis=grid,
            flux=new_flux,
            axis_unit=self.axis_unit,
            flux_unit=aligned.flux_unit,
            spectral_kind=aligned.spectral_kind,
            regime=aligned.regime,
            uncertainty=new_unc,
            mask=new_mask,
            name=aligned.name,
            provenance=aligned.provenance,
            processing_history=history,
            metadata=dict(aligned.metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step_name,
            "enabled": self.enabled,
            "axis_unit": self.axis_unit,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "num_points": self.num_points,
            "flux_unit": self.flux_unit,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResampleStep:
        return cls(
            axis_unit=str(data.get("axis_unit", "um")),
            min_value=float(data.get("min_value", 3.0)),
            max_value=float(data.get("max_value", 20.0)),
            num_points=int(data.get("num_points", 1701)),
            flux_unit=data.get("flux_unit"),
            enabled=bool(data.get("enabled", True)),
        )
