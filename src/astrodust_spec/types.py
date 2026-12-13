"""Core typed data structures for AstroDust-Spec."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

SpectralKind = Literal["emission", "absorbance", "transmission"]
Regime = Literal["pah_emission", "ice_absorption"]
DataOrigin = Literal["real", "synthetic"]

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ProvenanceRecord:
    """Tracks origin, licensing, checksums, and retrieval metadata for a dataset."""

    source_name: str
    dataset_id: str
    url: str
    license: str
    citation: str
    downloaded_utc: str
    sha256: str
    origin: DataOrigin = "real"
    notes: str = ""

    def __post_init__(self) -> None:
        if self.origin not in ("real", "synthetic"):
            raise ValueError(f"origin must be 'real' or 'synthetic', got {self.origin!r}.")


@dataclass
class Spectrum:
    """Regime-agnostic 1D infrared spectrum with explicit units and provenance.

    Attributes:
        axis: Strictly monotonic 1D spectral coordinate array (wavelength or wavenumber).
        flux: 1D intensity, flux density, absorbance, or transmission array.
        axis_unit: Astropy-compatible spectral unit string (e.g., ``"um"``, ``"cm^-1"``).
        flux_unit: Astropy-compatible intensity unit string (e.g., ``"W / (m2 * um)"``, ``""``).
        spectral_kind: Physical meaning of ``flux`` (``"emission"``, ``"absorbance"``,
            or ``"transmission"``), governing whether Jacobians apply on axis conversion.
        regime: Scientific domain tag (``"pah_emission"`` or ``"ice_absorption"``).
        uncertainty: Optional per-channel 1-sigma uncertainty array.
        mask: Optional boolean mask where ``True`` marks a valid (unmasked) channel.
        name: Human-readable spectrum or molecule identifier.
        provenance: Optional provenance metadata record.
        processing_history: Ordered log of applied preprocessing step dicts.
        metadata: Free-form metadata dictionary (charge, formula, instrument, etc.).
    """

    axis: FloatArray
    flux: FloatArray
    axis_unit: str = "um"
    flux_unit: str = "W / (m2 * um)"
    spectral_kind: SpectralKind = "emission"
    regime: Regime = "pah_emission"
    uncertainty: FloatArray | None = None
    mask: NDArray[np.bool_] | None = None
    name: str = "unnamed"
    provenance: ProvenanceRecord | None = None
    processing_history: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.axis = np.asarray(self.axis, dtype=np.float64)
        self.flux = np.asarray(self.flux, dtype=np.float64)

        if self.axis.ndim != 1 or self.flux.ndim != 1:
            raise ValueError(
                f"Spectrum axis and flux must be 1D arrays; got shapes "
                f"{self.axis.shape} and {self.flux.shape}."
            )
        if self.axis.size < 2:
            raise ValueError("Spectrum must contain at least 2 spectral channels.")
        if self.axis.size != self.flux.size:
            raise ValueError(
                f"axis length ({self.axis.size}) does not match flux length ({self.flux.size})."
            )
        if not np.all(np.isfinite(self.axis)):
            raise ValueError("Spectrum axis contains NaN or Inf values.")
        if not np.all(np.isfinite(self.flux)):
            raise ValueError("Spectrum flux contains NaN or Inf values.")

        diffs = np.diff(self.axis)
        if not (np.all(diffs > 0) or np.all(diffs < 0)):
            raise ValueError("Spectrum axis must be strictly monotonic (increasing or decreasing).")

        if self.spectral_kind not in ("emission", "absorbance", "transmission"):
            raise ValueError(f"Unsupported spectral_kind: {self.spectral_kind!r}")
        if self.regime not in ("pah_emission", "ice_absorption"):
            raise ValueError(f"Unsupported regime: {self.regime!r}")

        if self.uncertainty is not None:
            self.uncertainty = np.asarray(self.uncertainty, dtype=np.float64)
            if self.uncertainty.shape != self.flux.shape:
                raise ValueError(
                    f"uncertainty shape {self.uncertainty.shape} must match flux shape "
                    f"{self.flux.shape}."
                )
            if np.any(self.uncertainty < 0) or not np.all(np.isfinite(self.uncertainty)):
                raise ValueError("uncertainty must be finite and non-negative.")

        if self.mask is not None:
            self.mask = np.asarray(self.mask, dtype=bool)
            if self.mask.shape != self.flux.shape:
                raise ValueError(
                    f"mask shape {self.mask.shape} must match flux shape {self.flux.shape}."
                )


@dataclass(frozen=True)
class Peak:
    """Detected or fitted spectral feature."""

    position: float
    fwhm: float
    area: float
    amplitude: float
    snr: float
    position_err: float | None = None
    fwhm_err: float | None = None
    area_err: float | None = None
    reduced_chi2: float | None = None
    profile: str = "empirical"
    detector_agreement: float = 1.0


@dataclass(frozen=True)
class MatchResult:
    """Structured evidence record for a single candidate reference match."""

    reference_name: str
    metric: str
    raw_score: float
    calibrated_score: float
    rank: int
    shift: float = 0.0
    broadening: float = 0.0
    matched_bands: tuple[float, ...] = ()
    unmatched_reference_bands: tuple[float, ...] = ()
    unmatched_observed_bands: tuple[float, ...] = ()
    p_value: float | None = None
    q_value: float | None = None
    fg_consistency: float | None = None
    experimental: bool = False
    details: dict[str, Any] = field(default_factory=dict)
