"""Explicit astropy unit conversions, flux-density Jacobians, and flux integration."""

from __future__ import annotations

from typing import Literal, cast

import astropy.units as u
import numpy as np
from numpy.typing import NDArray

from astrodust_spec.types import FloatArray, Spectrum

FluxDensityKind = Literal[
    "per_wavelength",
    "per_frequency",
    "per_wavenumber",
    "dimensionless",
]


def parse_unit(unit_str: str) -> u.UnitBase:
    """Parse an Astropy unit string, treating empty string as dimensionless."""
    cleaned = unit_str.strip()
    if cleaned == "" or cleaned.lower() in {"dimensionless", "none", "arbitrary", "arb"}:
        return u.dimensionless_unscaled
    try:
        return u.Unit(cleaned)
    except ValueError as exc:
        raise ValueError(f"Unrecognized spectral or flux unit: {unit_str!r}") from exc


def convert_spectral_axis(axis: NDArray[np.float64], from_unit: str, to_unit: str) -> FloatArray:
    """Convert a spectral axis (e.g., ``cm^-1`` <-> ``um``) via ``astropy.units.spectral()``."""
    src_u = parse_unit(from_unit)
    dst_u = parse_unit(to_unit)
    if src_u == dst_u:
        return cast(FloatArray, np.array(axis, dtype=np.float64, copy=True))

    arr = np.asarray(axis, dtype=np.float64)
    if np.any(arr <= 0):
        raise ValueError("Spectral axis values must be strictly positive for spectral conversions.")

    try:
        converted = (arr * src_u).to_value(dst_u, equivalencies=u.spectral())
    except u.UnitConversionError as exc:
        raise ValueError(
            f"Incompatible spectral axis conversion from {from_unit!r} to {to_unit!r}."
        ) from exc
    return np.asarray(converted, dtype=np.float64)


def _strip_solid_angle(unit: u.UnitBase) -> tuple[u.UnitBase, bool]:
    """Return unit with ``sr^-1`` factor removed if surface brightness, plus boolean flag."""
    if unit.is_equivalent(u.W / (u.m**2 * u.um * u.sr)):
        return u.Unit(unit * u.sr), True
    if unit.is_equivalent(u.Jy / u.sr):
        return u.Unit(unit * u.sr), True
    if unit.is_equivalent(u.W / (u.m**2 * u.cm**-1 * u.sr)):
        return u.Unit(unit * u.sr), True
    return unit, False


def classify_flux_unit(unit_str: str) -> tuple[FluxDensityKind, bool]:
    """Classify a flux/intensity unit into wavelength, frequency, wavenumber, or dimensionless."""
    unit = parse_unit(unit_str)
    if unit == u.dimensionless_unscaled:
        return "dimensionless", False

    base_unit, has_sr = _strip_solid_angle(unit)
    if base_unit.is_equivalent(u.W / (u.m**2 * u.um)):
        return "per_wavelength", has_sr
    if base_unit.is_equivalent(u.Jy):
        return "per_frequency", has_sr
    if base_unit.is_equivalent(u.W / (u.m**2 * u.cm**-1)):
        return "per_wavenumber", has_sr

    raise ValueError(
        f"Unsupported flux/intensity unit {unit_str!r}. Expected flux density or surface "
        "brightness per wavelength, frequency, or wavenumber, or dimensionless."
    )


def convert_flux_density(
    values: NDArray[np.float64],
    axis: NDArray[np.float64],
    axis_unit: str,
    from_flux_unit: str,
    to_flux_unit: str,
) -> FloatArray:
    """Convert flux density values using exact physical Jacobians.

    Enforces ``F_lambda d_lambda = F_nu d_nu = F_wavenumber d_wavenumber`` across
    ``W/(m2*um)``, ``Jy`` / ``W/(m2*Hz)``, ``W/(m2*cm^-1)``, and their ``/sr``
    surface-brightness counterparts.
    """
    src_u = parse_unit(from_flux_unit)
    dst_u = parse_unit(to_flux_unit)
    arr = np.asarray(values, dtype=np.float64)
    if src_u == dst_u:
        return cast(FloatArray, np.array(arr, dtype=np.float64, copy=True))

    src_kind, src_sr = classify_flux_unit(from_flux_unit)
    dst_kind, dst_sr = classify_flux_unit(to_flux_unit)

    if src_kind == "dimensionless" or dst_kind == "dimensionless":
        if src_kind == dst_kind:
            return np.asarray((arr * src_u).to_value(dst_u), dtype=np.float64)
        raise ValueError(
            f"Cannot convert between dimensionless unit {from_flux_unit!r} and physical "
            f"flux density {to_flux_unit!r}."
        )
    if src_sr != dst_sr:
        raise ValueError(
            f"Cannot convert between flux density and surface brightness "
            f"({from_flux_unit!r} -> {to_flux_unit!r})."
        )

    wavelength_um = convert_spectral_axis(axis, axis_unit, "um") * u.um
    canon_unit = u.W / (u.m**2 * u.um * u.sr) if src_sr else u.W / (u.m**2 * u.um)

    # Step 1: Convert source flux to canonical per-wavelength density.
    if src_kind == "per_wavelength":
        f_lambda = (arr * src_u).to(canon_unit)
    elif src_kind == "per_frequency":
        f_lambda = (arr * src_u).to(canon_unit, equivalencies=u.spectral_density(wavelength_um))
    else:  # per_wavenumber: F_lambda = F_wavenumber / lambda^2
        f_lambda = ((arr * src_u) / (wavelength_um**2)).to(canon_unit)

    # Step 2: Convert canonical per-wavelength density to target flux unit.
    if dst_kind == "per_wavelength":
        out = f_lambda.to_value(dst_u)
    elif dst_kind == "per_frequency":
        out = f_lambda.to_value(dst_u, equivalencies=u.spectral_density(wavelength_um))
    else:  # per_wavenumber: F_wavenumber = F_lambda * lambda^2
        out = (f_lambda * (wavelength_um**2)).to_value(dst_u)

    return np.asarray(out, dtype=np.float64)


def convert_spectrum_units(
    spectrum: Spectrum,
    target_axis_unit: str,
    target_flux_unit: str | None = None,
    *,
    sort_ascending: bool = True,
) -> Spectrum:
    """Convert a Spectrum's spectral axis and optionally its flux unit with exact Jacobians.

    For ``spectral_kind`` in (``"absorbance"``, ``"transmission"``), no Jacobian is
    applied when changing the spectral axis; dimensionless values remain invariant.
    """
    new_axis = convert_spectral_axis(spectrum.axis, spectrum.axis_unit, target_axis_unit)
    dst_flux_unit = spectrum.flux_unit if target_flux_unit is None else target_flux_unit

    if spectrum.spectral_kind in ("absorbance", "transmission"):
        src_kind, _ = classify_flux_unit(spectrum.flux_unit)
        dst_kind, _ = classify_flux_unit(dst_flux_unit)
        if src_kind != "dimensionless" or dst_kind != "dimensionless":
            raise ValueError(
                f"spectral_kind={spectrum.spectral_kind!r} requires dimensionless units "
                f"(no Jacobian applies); got {spectrum.flux_unit!r} -> {dst_flux_unit!r}."
            )
        src_u = parse_unit(spectrum.flux_unit)
        dst_u = parse_unit(dst_flux_unit)
        new_flux = np.asarray((spectrum.flux * src_u).to_value(dst_u), dtype=np.float64)
        new_unc = (
            np.asarray((spectrum.uncertainty * src_u).to_value(dst_u), dtype=np.float64)
            if spectrum.uncertainty is not None
            else None
        )
    else:
        if parse_unit(spectrum.flux_unit) == parse_unit(dst_flux_unit):
            new_flux = spectrum.flux.copy()
            new_unc = spectrum.uncertainty.copy() if spectrum.uncertainty is not None else None
        else:
            new_flux = convert_flux_density(
                spectrum.flux,
                spectrum.axis,
                spectrum.axis_unit,
                spectrum.flux_unit,
                dst_flux_unit,
            )
            new_unc = (
                convert_flux_density(
                    spectrum.uncertainty,
                    spectrum.axis,
                    spectrum.axis_unit,
                    spectrum.flux_unit,
                    dst_flux_unit,
                )
                if spectrum.uncertainty is not None
                else None
            )

    new_mask = spectrum.mask.copy() if spectrum.mask is not None else None

    if sort_ascending and new_axis[0] > new_axis[-1]:
        order = np.argsort(new_axis)
        new_axis = new_axis[order]
        new_flux = new_flux[order]
        if new_unc is not None:
            new_unc = new_unc[order]
        if new_mask is not None:
            new_mask = new_mask[order]

    history = list(spectrum.processing_history)
    history.append(
        {
            "step": "convert_units",
            "from_axis_unit": spectrum.axis_unit,
            "to_axis_unit": target_axis_unit,
            "from_flux_unit": spectrum.flux_unit,
            "to_flux_unit": dst_flux_unit,
        }
    )

    return Spectrum(
        axis=new_axis,
        flux=new_flux,
        axis_unit=target_axis_unit,
        flux_unit=dst_flux_unit,
        spectral_kind=spectrum.spectral_kind,
        regime=spectrum.regime,
        uncertainty=new_unc,
        mask=new_mask,
        name=spectrum.name,
        provenance=spectrum.provenance,
        processing_history=history,
        metadata=dict(spectrum.metadata),
    )


def integrate_spectrum(spectrum: Spectrum) -> float:
    """Compute positive-oriented trapezoidal integral ``integral F(x) dx``."""
    order = np.argsort(spectrum.axis)
    x = spectrum.axis[order]
    y = spectrum.flux[order]
    if spectrum.mask is not None:
        m = spectrum.mask[order]
        x = x[m]
        y = y[m]
    if x.size < 2:
        raise ValueError("Need at least 2 unmasked points to integrate spectrum.")
    return float(np.trapezoid(y, x))
