"""Spectral file loaders for CSV/ASCII, FITS, and JCAMP-DX formats."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from astrodust_spec.types import ProvenanceRecord, Regime, SpectralKind, Spectrum

_JCAMP_AXIS_UNIT_MAP: dict[str, str] = {
    "1/CM": "cm^-1",
    "CM-1": "cm^-1",
    "CM^-1": "cm^-1",
    "WAVENUMBER": "cm^-1",
    "WAVENUMBERS": "cm^-1",
    "MICROMETER": "um",
    "MICROMETERS": "um",
    "MICRON": "um",
    "MICRONS": "um",
    "UM": "um",
    "NANOMETER": "nm",
    "NANOMETERS": "nm",
    "NM": "nm",
}

_JCAMP_FLUX_UNIT_MAP: dict[str, str] = {
    "ABSORBANCE": "",
    "TRANSMITTANCE": "",
    "TRANSMISSION": "",
    "ARBITRARY UNITS": "",
    "ARB": "",
    "OPTICAL DEPTH": "",
}


def _extract_comment_metadata(lines: list[str]) -> dict[str, str]:
    """Parse ``# key: value`` metadata comments at top of CSV/ASCII files."""
    meta: dict[str, str] = {}
    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("#"):
            if stripped:
                break
            continue
        body = stripped.lstrip("#").strip()
        if ":" in body:
            k, v = body.split(":", 1)
            meta[k.strip().lower()] = v.strip()
    return meta


def load_csv(
    path: str | Path,
    *,
    axis_col: str | int = 0,
    flux_col: str | int = 1,
    uncertainty_col: str | int | None = None,
    axis_unit: str | None = None,
    flux_unit: str | None = None,
    spectral_kind: SpectralKind | None = None,
    regime: Regime | None = None,
    name: str | None = None,
    delimiter: str | None = None,
    provenance: ProvenanceRecord | None = None,
) -> Spectrum:
    """Load a spectrum from a CSV, TSV, or whitespace-delimited ASCII table."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {file_path}")

    raw_lines = file_path.read_text(encoding="utf-8").splitlines()
    comment_meta = _extract_comment_metadata(raw_lines)
    data_lines = [ln.strip() for ln in raw_lines if ln.strip() and not ln.strip().startswith("#")]
    if len(data_lines) < 2:
        raise ValueError(f"CSV file {file_path} must contain at least 2 data rows.")

    if delimiter is None:
        sample = data_lines[0]
        if "," in sample:
            rows = list(csv.reader(data_lines))
        elif "\t" in sample:
            rows = [ln.split("\t") for ln in data_lines]
        else:
            rows = [ln.split() for ln in data_lines]
    else:
        rows = [ln.split(delimiter) for ln in data_lines]

    # Detect header row if first row contains non-numeric tokens.
    headers: list[str] | None = None
    try:
        [float(cell) for cell in rows[0]]
        start_idx = 0
    except ValueError:
        headers = [cell.strip() for cell in rows[0]]
        start_idx = 1

    body_rows = rows[start_idx:]
    if len(body_rows) < 2:
        raise ValueError(f"CSV file {file_path} has fewer than 2 numeric spectral rows.")

    n_cols = len(body_rows[0])
    if any(len(r) != n_cols for r in body_rows):
        raise ValueError(f"Inconsistent column count in CSV file {file_path}.")

    def _resolve_col(col: str | int) -> int:
        if isinstance(col, int):
            if col < 0 or col >= n_cols:
                raise ValueError(f"Column index {col} out of range (0..{n_cols - 1}).")
            return col
        if headers is None:
            raise ValueError(f"Column name {col!r} requested, but CSV has no header row.")
        lowered = [h.lower() for h in headers]
        if col.lower() not in lowered:
            raise ValueError(f"Column {col!r} not found in headers {headers}.")
        return lowered.index(col.lower())

    ax_idx = _resolve_col(axis_col)
    fl_idx = _resolve_col(flux_col)
    unc_idx: int | None = None
    if uncertainty_col is not None:
        unc_idx = _resolve_col(uncertainty_col)
    elif headers is not None:
        for candidate in ("uncertainty", "err", "error", "sigma", "flux_err"):
            lowered = [h.lower() for h in headers]
            if candidate in lowered:
                unc_idx = lowered.index(candidate)
                break
    elif n_cols >= 3 and isinstance(axis_col, int) and isinstance(flux_col, int):
        unc_idx = 2

    try:
        numeric = np.array([[float(c) for c in r] for r in body_rows], dtype=np.float64)
    except ValueError as exc:
        raise ValueError(f"Non-numeric value encountered in CSV file {file_path}.") from exc

    resolved_axis_unit = axis_unit or comment_meta.get("axis_unit", "um")
    resolved_flux_unit = (
        flux_unit if flux_unit is not None else comment_meta.get("flux_unit", "W / (m2 * um)")
    )
    resolved_kind_str = spectral_kind or comment_meta.get("spectral_kind", "emission")
    resolved_regime_str = regime or comment_meta.get("regime", "pah_emission")

    return Spectrum(
        axis=numeric[:, ax_idx],
        flux=numeric[:, fl_idx],
        axis_unit=resolved_axis_unit,
        flux_unit=resolved_flux_unit,
        spectral_kind=resolved_kind_str,  # type: ignore[arg-type]
        regime=resolved_regime_str,  # type: ignore[arg-type]
        uncertainty=numeric[:, unc_idx] if unc_idx is not None else None,
        name=name or comment_meta.get("name", file_path.stem),
        provenance=provenance,
        metadata={"source_format": "csv", "source_path": str(file_path)},
    )


def _find_column(names: list[str], candidates: tuple[str, ...]) -> str | None:
    lowered = {n.lower(): n for n in names}
    for cand in candidates:
        if cand in lowered:
            return lowered[cand]
    return None


def load_fits(
    path: str | Path,
    *,
    hdu: int | str | None = None,
    axis_col: str | None = None,
    flux_col: str | None = None,
    uncertainty_col: str | None = None,
    axis_unit: str | None = None,
    flux_unit: str | None = None,
    spectral_kind: SpectralKind = "emission",
    regime: Regime = "pah_emission",
    name: str | None = None,
    provenance: ProvenanceRecord | None = None,
) -> Spectrum:
    """Load a 1D spectrum from a FITS binary/ASCII table or 1D WCS image HDU."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"FITS file not found: {file_path}")

    try:
        with fits.open(file_path) as hdul:
            selected = None
            if hdu is not None:
                selected = hdul[hdu]
            else:
                for ext in hdul:
                    if isinstance(ext, (fits.BinTableHDU, fits.TableHDU)) and ext.data is not None:
                        selected = ext
                        break
                if selected is None:
                    for ext in hdul:
                        if ext.data is not None and np.asarray(ext.data).ndim == 1:
                            selected = ext
                            break
            if selected is None:
                raise ValueError(
                    f"No spectral table HDU or 1D image HDU found in FITS file {file_path}."
                )

            if isinstance(selected, (fits.BinTableHDU, fits.TableHDU)):
                col_names = list(selected.columns.names)
                ax_name = axis_col or _find_column(
                    col_names, ("wavelength", "wave", "lambda", "wavenumber", "x")
                )
                fl_name = flux_col or _find_column(
                    col_names, ("flux", "flux_density", "intensity", "spec", "y")
                )
                if ax_name is None or fl_name is None:
                    raise ValueError(
                        f"FITS table columns {col_names} lack recognizable axis/flux columns."
                    )
                if ax_name not in col_names or fl_name not in col_names:
                    raise ValueError(
                        f"Requested FITS columns ({ax_name!r}, {fl_name!r}) missing in {col_names}."
                    )

                unc_name = uncertainty_col or _find_column(
                    col_names, ("uncertainty", "err", "error", "sigma", "flux_err")
                )
                axis_arr = np.asarray(selected.data[ax_name], dtype=np.float64)
                flux_arr = np.asarray(selected.data[fl_name], dtype=np.float64)
                unc_arr = (
                    np.asarray(selected.data[unc_name], dtype=np.float64)
                    if unc_name is not None and unc_name in col_names
                    else None
                )

                ax_idx = col_names.index(ax_name) + 1
                fl_idx = col_names.index(fl_name) + 1
                raw_ax_unit = str(selected.header.get(f"TUNIT{ax_idx}", "um")).strip()
                resolved_ax_u = axis_unit or raw_ax_unit
                resolved_fl_u = (
                    flux_unit
                    if flux_unit is not None
                    else str(selected.header.get(f"TUNIT{fl_idx}", "W / (m2 * um)")).strip()
                )
            else:
                flux_arr = np.asarray(selected.data, dtype=np.float64)
                if flux_arr.ndim != 1 or flux_arr.size < 2:
                    raise ValueError(f"1D FITS image HDU has invalid shape {flux_arr.shape}.")
                hdr = selected.header
                if "CRVAL1" not in hdr:
                    raise ValueError("1D FITS image HDU is missing required CRVAL1 WCS keyword.")
                crval1 = float(hdr["CRVAL1"])
                cdelt1 = float(hdr.get("CDELT1", hdr.get("CD1_1", 0.0)))
                if cdelt1 == 0.0:
                    raise ValueError("1D FITS image HDU has missing or zero CDELT1/CD1_1.")
                crpix1 = float(hdr.get("CRPIX1", 1.0))
                pix = np.arange(1, flux_arr.size + 1, dtype=np.float64)
                axis_arr = crval1 + (pix - crpix1) * cdelt1
                unc_arr = None
                resolved_ax_u = axis_unit or str(hdr.get("CUNIT1", "um")).strip()
                resolved_fl_u = (
                    flux_unit
                    if flux_unit is not None
                    else str(hdr.get("BUNIT", "W / (m2 * um)")).strip()
                )
    except (OSError, EOFError, fits.VerifyError) as exc:
        raise ValueError(f"Failed to read malformed FITS file {file_path}: {exc}") from exc

    return Spectrum(
        axis=axis_arr,
        flux=flux_arr,
        axis_unit=resolved_ax_u or "um",
        flux_unit=resolved_fl_u,
        spectral_kind=spectral_kind,
        regime=regime,
        uncertainty=unc_arr,
        name=name or file_path.stem,
        provenance=provenance,
        metadata={"source_format": "fits", "source_path": str(file_path)},
    )


_SQZ_POS = {"@": 0, "A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7, "H": 8, "I": 9}
_SQZ_NEG = {"a": -1, "b": -2, "c": -3, "d": -4, "e": -5, "f": -6, "g": -7, "h": -8, "i": -9}
_DIF_POS = {"%": 0, "J": 1, "K": 2, "L": 3, "M": 4, "N": 5, "O": 6, "P": 7, "Q": 8, "R": 9}
_DIF_NEG = {"j": -1, "k": -2, "l": -3, "m": -4, "n": -5, "o": -6, "p": -7, "q": -8, "r": -9}
_DUP_MAP = {
    "S": 1,
    "T": 2,
    "U": 3,
    "V": 4,
    "W": 5,
    "X": 6,
    "Y": 7,
    "Z": 8,
    "s": 9,
}


def _decode_jcamp_y_tokens(line: str) -> list[float]:
    """Decode AFFN whitespace/comma-separated or SQZ/DIF/DUP JCAMP Y-value lines."""
    # First handle simple whitespace/comma separated AFFN numeric lines
    if re.fullmatch(r"[\s,+\-.0-9eE]+", line):
        tokens = [t for t in re.split(r"[\s,]+", line.strip()) if t]
        return [float(t) for t in tokens]

    # Parse compressed JCAMP-DX tokens (SQZ / DIF / DUP)
    values: list[float] = []
    idx = 0
    n = len(line)
    in_dif = False
    last_dif = 0.0

    while idx < n:
        ch = line[idx]
        if ch.isspace() or ch == ",":
            idx += 1
            continue
        if ch in _DUP_MAP:
            dup_str = str(_DUP_MAP[ch])
            idx += 1
            while idx < n and line[idx].isdigit():
                dup_str += line[idx]
                idx += 1
            count = int(dup_str) - 1
            if not values:
                raise ValueError("JCAMP DUP pseudo-digit appeared before any value.")
            for _ in range(count):
                if in_dif:
                    values.append(values[-1] + last_dif)
                else:
                    values.append(values[-1])
            continue

        sign_mult = 1
        first_digit: str | None = None
        is_dif = False
        if ch in _SQZ_POS:
            first_digit = str(_SQZ_POS[ch])
            in_dif = False
        elif ch in _SQZ_NEG:
            sign_mult = -1
            first_digit = str(abs(_SQZ_NEG[ch]))
            in_dif = False
        elif ch in _DIF_POS:
            first_digit = str(_DIF_POS[ch])
            is_dif = True
            in_dif = True
        elif ch in _DIF_NEG:
            sign_mult = -1
            first_digit = str(abs(_DIF_NEG[ch]))
            is_dif = True
            in_dif = True
        elif ch in "+-.0123456789":
            in_dif = False
        else:
            raise ValueError(f"Invalid JCAMP-DX character {ch!r} in data line: {line!r}")

        idx += 1
        buf = (first_digit if first_digit is not None else ch)
        while idx < n and (line[idx].isdigit() or line[idx] == "."):
            buf += line[idx]
            idx += 1
        num = sign_mult * float(buf)
        if is_dif:
            if not values:
                raise ValueError("JCAMP DIF token appeared before an initial Y value.")
            last_dif = num
            values.append(values[-1] + num)
        else:
            values.append(num)
    return values


def _map_jcamp_unit(raw: str | None, mapping: dict[str, str], default: str) -> str:
    if not raw:
        return default
    key = raw.strip().upper()
    return mapping.get(key, raw.strip())


def load_jcamp(
    path: str | Path,
    *,
    spectral_kind: SpectralKind = "absorbance",
    regime: Regime = "pah_emission",
    name: str | None = None,
    provenance: ProvenanceRecord | None = None,
) -> Spectrum:
    """Load a 1D IR spectrum from a JCAMP-DX (``.jdx`` / ``.dx``) file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"JCAMP-DX file not found: {file_path}")

    text = file_path.read_text(encoding="utf-8", errors="replace")
    headers: dict[str, str] = {}
    data_mode: str | None = None
    data_lines: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.split("$$", 1)[0].strip()
        if not line:
            continue
        if line.startswith("##"):
            if "=" not in line:
                raise ValueError(f"Malformed JCAMP-DX header record: {raw_line!r}")
            key_part, val_part = line[2:].split("=", 1)
            key = key_part.strip().upper()
            val = val_part.strip()
            if key in ("XYDATA", "XYPOINTS"):
                data_mode = key
                headers[key] = val
            elif key == "END":
                break
            else:
                headers[key] = val
                data_mode = None
        elif data_mode is not None:
            data_lines.append(line)

    if not data_lines:
        raise ValueError(f"JCAMP-DX file {file_path} contains no XYDATA or XYPOINTS records.")

    xfactor = float(headers.get("XFACTOR", "1.0"))
    yfactor = float(headers.get("YFACTOR", "1.0"))
    npoints = int(float(headers["NPOINTS"])) if "NPOINTS" in headers else None

    x_vals: list[float] = []
    y_vals: list[float] = []

    if "XYPOINTS" in headers and "XYDATA" not in headers:
        for ln in data_lines:
            pairs = [p for p in re.split(r"[;\s]+", ln) if p]
            for token in pairs:
                if "," in token:
                    xs, ys = token.split(",", 1)
                    x_vals.append(float(xs) * xfactor)
                    y_vals.append(float(ys) * yfactor)
                else:
                    raise ValueError(f"Expected X,Y pair in XYPOINTS line: {ln!r}")
    else:
        first_x = float(headers["FIRSTX"]) if "FIRSTX" in headers else None
        last_x = float(headers["LASTX"]) if "LASTX" in headers else None
        if "DELTAX" in headers:
            deltax = float(headers["DELTAX"])
        elif first_x is not None and last_x is not None and npoints and npoints > 1:
            deltax = (last_x - first_x) / ((npoints - 1) * xfactor)
        else:
            deltax = 1.0

        for ln in data_lines:
            nums = _decode_jcamp_y_tokens(ln)
            if len(nums) < 2:
                raise ValueError(f"Malformed JCAMP-DX XYDATA line (expected X and Ys): {ln!r}")
            x0 = nums[0] * xfactor
            for offset, y_raw in enumerate(nums[1:]):
                x_vals.append(x0 + offset * deltax * xfactor)
                y_vals.append(y_raw * yfactor)

    if npoints is not None and len(y_vals) != npoints:
        raise ValueError(
            f"JCAMP-DX NPOINTS mismatch in {file_path}: header={npoints}, parsed={len(y_vals)}."
        )

    axis_unit = _map_jcamp_unit(headers.get("XUNITS"), _JCAMP_AXIS_UNIT_MAP, "cm^-1")
    flux_unit = _map_jcamp_unit(headers.get("YUNITS"), _JCAMP_FLUX_UNIT_MAP, "")

    meta: dict[str, Any] = {
        "source_format": "jcamp-dx",
        "source_path": str(file_path),
        "jcamp_title": headers.get("TITLE", ""),
    }
    return Spectrum(
        axis=np.asarray(x_vals, dtype=np.float64),
        flux=np.asarray(y_vals, dtype=np.float64),
        axis_unit=axis_unit,
        flux_unit=flux_unit,
        spectral_kind=spectral_kind,
        regime=regime,
        name=name or headers.get("TITLE") or file_path.stem,
        provenance=provenance,
        metadata=meta,
    )


def load_spectrum(path: str | Path, *, file_format: str | None = None, **kwargs: Any) -> Spectrum:
    """Load a spectrum by auto-detecting CSV, FITS, or JCAMP-DX from file extension."""
    file_path = Path(path)
    fmt = (file_format or file_path.suffix.lstrip(".")).lower()
    if fmt in {"csv", "tsv", "txt", "dat", "ascii"}:
        return load_csv(file_path, **kwargs)
    if fmt in {"fits", "fit", "fts"}:
        return load_fits(file_path, **kwargs)
    if fmt in {"jdx", "dx", "jcamp"}:
        return load_jcamp(file_path, **kwargs)
    raise ValueError(f"Unsupported spectral file format {fmt!r} for {file_path}.")
