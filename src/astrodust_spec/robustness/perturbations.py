"""Physical and instrumental perturbation operators for robustness evaluation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from astrodust_spec.types import FloatArray, ProvenanceRecord, Spectrum


def _estimate_grid_resolving_power(axis: NDArray[np.float64]) -> float:
    """Estimate Nyquist-limited native resolving power ``lambda / (2 * d_lambda)``."""
    dx = float(np.median(np.abs(np.diff(axis))))
    mid = float(np.median(axis))
    return mid / max(2.0 * dx, 1e-12)


def add_white_noise(
    spectrum: Spectrum,
    *,
    snr: float,
    rng: np.random.Generator,
) -> Spectrum:
    """Add i.i.d. Gaussian noise with ``sigma = peak_signal / snr``."""
    if snr <= 0.0:
        raise ValueError("snr must be strictly positive.")
    peak = max(float(np.max(spectrum.flux)), 1e-12)
    sigma = peak / float(snr)
    noise = rng.normal(0.0, sigma, size=spectrum.flux.size)
    new_unc = (
        np.sqrt(spectrum.uncertainty**2 + sigma**2)
        if spectrum.uncertainty is not None
        else np.full_like(spectrum.flux, sigma)
    )
    meta = dict(spectrum.metadata)
    meta["perturbation"] = {"type": "white_noise", "snr": float(snr), "sigma": sigma}
    return Spectrum(
        axis=spectrum.axis.copy(),
        flux=spectrum.flux + noise,
        axis_unit=spectrum.axis_unit,
        flux_unit=spectrum.flux_unit,
        spectral_kind=spectrum.spectral_kind,
        regime=spectrum.regime,
        uncertainty=new_unc,
        mask=spectrum.mask.copy() if spectrum.mask is not None else None,
        name=spectrum.name,
        provenance=spectrum.provenance,
        processing_history=list(spectrum.processing_history),
        metadata=meta,
    )


def add_pink_noise(
    spectrum: Spectrum,
    *,
    snr: float,
    alpha: float = 1.0,
    rng: np.random.Generator,
) -> Spectrum:
    """Add zero-mean correlated ``1/f^alpha`` noise scaled to ``rms = peak_signal / snr``."""
    if snr <= 0.0:
        raise ValueError("snr must be strictly positive.")
    n = spectrum.flux.size
    peak = max(float(np.max(spectrum.flux)), 1e-12)
    target_rms = peak / float(snr)

    white = rng.normal(0.0, 1.0, size=n)
    freqs = np.fft.rfftfreq(n)
    scale = np.zeros_like(freqs)
    if freqs.size > 1:
        # Power spectrum ~ 1 / f^alpha -> amplitude ~ 1 / f^(alpha/2); DC zeroed
        scale[1:] = 1.0 / np.maximum(freqs[1:], freqs[1]) ** (0.5 * alpha)
    pink = np.fft.irfft(np.fft.rfft(white) * scale, n=n)
    pink -= float(np.mean(pink))
    cur_rms = max(float(np.std(pink)), 1e-12)
    pink = pink * (target_rms / cur_rms)

    new_unc = (
        np.sqrt(spectrum.uncertainty**2 + target_rms**2)
        if spectrum.uncertainty is not None
        else np.full_like(spectrum.flux, target_rms)
    )
    meta = dict(spectrum.metadata)
    meta["perturbation"] = {
        "type": "pink_noise",
        "snr": float(snr),
        "alpha": float(alpha),
        "rms": target_rms,
    }
    return Spectrum(
        axis=spectrum.axis.copy(),
        flux=spectrum.flux + pink,
        axis_unit=spectrum.axis_unit,
        flux_unit=spectrum.flux_unit,
        spectral_kind=spectrum.spectral_kind,
        regime=spectrum.regime,
        uncertainty=new_unc,
        mask=spectrum.mask.copy() if spectrum.mask is not None else None,
        name=spectrum.name,
        provenance=spectrum.provenance,
        processing_history=list(spectrum.processing_history),
        metadata=meta,
    )


def degrade_resolution(
    spectrum: Spectrum,
    *,
    target_r: float,
    current_r: float | None = None,
) -> Spectrum:
    """Convolve spectrum to resolving power ``target_r`` while conserving integrated flux.

    Accounts for the spectrum's existing resolving power ``current_r`` (from argument,
    ``spectrum.metadata['resolving_power']``, or Nyquist grid estimate) using quadrature
    differential broadening ``sqrt(1/target_r^2 - 1/current_r^2)``. Uses column-normalized
    LSF redistribution weights so total integrated flux is strictly conserved.
    """
    if target_r <= 0.0:
        raise ValueError("target_r must be strictly positive.")

    x = spectrum.axis
    y = spectrum.flux
    r_curr = (
        float(current_r)
        if current_r is not None
        else float(
            spectrum.metadata.get("resolving_power", _estimate_grid_resolving_power(x))
        )
    )
    meta = dict(spectrum.metadata)

    if target_r >= r_curr:
        meta["resolving_power"] = r_curr
        return Spectrum(
            axis=x.copy(),
            flux=y.copy(),
            axis_unit=spectrum.axis_unit,
            flux_unit=spectrum.flux_unit,
            spectral_kind=spectrum.spectral_kind,
            regime=spectrum.regime,
            uncertainty=spectrum.uncertainty.copy() if spectrum.uncertainty is not None else None,
            mask=spectrum.mask.copy() if spectrum.mask is not None else None,
            name=spectrum.name,
            provenance=spectrum.provenance,
            processing_history=list(spectrum.processing_history),
            metadata=meta,
        )

    # Differential FWHM(lambda) = lambda * sqrt(1/R_target^2 - 1/R_curr^2)
    r_eff_inv = np.sqrt(1.0 / (target_r**2) - 1.0 / (r_curr**2))
    fwhm_arr = x * r_eff_inv
    sigma_arr = np.maximum(fwhm_arr / 2.3548200450309493, 1e-9)

    # Bin widths for flux-conserving redistribution: sum_i (y_out_i * dx_i) == sum_j (y_in_j * dx_j)
    dx = np.empty_like(x)
    dx[1:-1] = 0.5 * (x[2:] - x[:-2])
    dx[0] = x[1] - x[0]
    dx[-1] = x[-1] - x[-2]

    # Build LSF redistribution matrix where each source bin j spreads its flux (y_j * dx_j)
    # normalized to sum_i P_{ij} = 1 across output bins i, then divide by dx_i.
    diff = x[:, None] - x[None, :]  # (N_out, N_in)
    ker = np.exp(-0.5 * (diff / sigma_arr[None, :]) ** 2)
    col_sums = np.maximum(np.sum(ker, axis=0, keepdims=True), 1e-15)
    p_mat = ker / col_sums  # columns sum to 1 -> flux strictly conserved!
    flux_out = (p_mat @ (y * dx)) / dx

    unc_out: FloatArray | None = None
    if spectrum.uncertainty is not None:
        weights = p_mat * (dx[None, :] / dx[:, None])
        unc_out = np.sqrt((weights**2) @ (spectrum.uncertainty**2))

    meta["resolving_power"] = float(target_r)
    meta["perturbation"] = {
        "type": "resolution",
        "target_r": float(target_r),
        "previous_r": r_curr,
    }
    return Spectrum(
        axis=x.copy(),
        flux=np.asarray(flux_out, dtype=np.float64),
        axis_unit=spectrum.axis_unit,
        flux_unit=spectrum.flux_unit,
        spectral_kind=spectrum.spectral_kind,
        regime=spectrum.regime,
        uncertainty=unc_out,
        mask=spectrum.mask.copy() if spectrum.mask is not None else None,
        name=spectrum.name,
        provenance=spectrum.provenance,
        processing_history=list(spectrum.processing_history),
        metadata=meta,
    )


def apply_wavelength_drift(
    spectrum: Spectrum,
    *,
    offset_um: float = 0.0,
    linear_drift: float = 0.0,
    quadratic_drift: float = 0.0,
) -> Spectrum:
    """Shift and nonlinearly warp wavelength calibration onto nominal axis grid."""
    x = spectrum.axis
    u = (x - x[0]) / max(float(x[-1] - x[0]), 1e-12) - 0.5
    delta = offset_um + linear_drift * u + quadratic_drift * (u**2)
    # Observed flux at nominal x corresponds to true spectrum at x - delta(x)
    flux_out = np.interp(x - delta, x, spectrum.flux, left=0.0, right=0.0)
    unc_out = (
        np.interp(x - delta, x, spectrum.uncertainty, left=0.0, right=0.0)
        if spectrum.uncertainty is not None
        else None
    )
    meta = dict(spectrum.metadata)
    meta["perturbation"] = {
        "type": "wavelength_drift",
        "offset_um": float(offset_um),
        "linear_drift": float(linear_drift),
        "quadratic_drift": float(quadratic_drift),
    }
    return Spectrum(
        axis=x.copy(),
        flux=np.asarray(flux_out, dtype=np.float64),
        axis_unit=spectrum.axis_unit,
        flux_unit=spectrum.flux_unit,
        spectral_kind=spectrum.spectral_kind,
        regime=spectrum.regime,
        uncertainty=unc_out,
        mask=spectrum.mask.copy() if spectrum.mask is not None else None,
        name=spectrum.name,
        provenance=spectrum.provenance,
        processing_history=list(spectrum.processing_history),
        metadata=meta,
    )


def add_baseline_drift(
    spectrum: Spectrum,
    *,
    slope_frac: float = 0.0,
    curvature_frac: float = 0.0,
    offset_frac: float = 0.0,
) -> Spectrum:
    """Add continuum offset, slope, and quadratic curvature scaled to peak signal."""
    x = spectrum.axis
    peak = max(float(np.max(spectrum.flux)), 1e-12)
    u = (x - x[0]) / max(float(x[-1] - x[0]), 1e-12)
    cont = peak * (offset_frac + slope_frac * u + curvature_frac * (u**2))
    meta = dict(spectrum.metadata)
    meta["perturbation"] = {
        "type": "baseline_drift",
        "slope_frac": float(slope_frac),
        "curvature_frac": float(curvature_frac),
        "offset_frac": float(offset_frac),
    }
    return Spectrum(
        axis=x.copy(),
        flux=spectrum.flux + cont,
        axis_unit=spectrum.axis_unit,
        flux_unit=spectrum.flux_unit,
        spectral_kind=spectrum.spectral_kind,
        regime=spectrum.regime,
        uncertainty=spectrum.uncertainty.copy() if spectrum.uncertainty is not None else None,
        mask=spectrum.mask.copy() if spectrum.mask is not None else None,
        name=spectrum.name,
        provenance=spectrum.provenance,
        processing_history=list(spectrum.processing_history),
        metadata=meta,
    )


def mask_spectral_coverage(
    spectrum: Spectrum,
    *,
    missing_fraction: float,
    rng: np.random.Generator,
    n_windows: int = 3,
) -> Spectrum:
    """Mask out ``missing_fraction`` of the spectral domain in contiguous windows."""
    if not (0.0 <= missing_fraction < 0.95):
        raise ValueError("missing_fraction must be in [0.0, 0.95).")
    x = spectrum.axis
    mask = (
        spectrum.mask.copy()
        if spectrum.mask is not None
        else np.ones(x.size, dtype=bool)
    )
    if missing_fraction > 0.0:
        total_drop = int(round(missing_fraction * x.size))
        win_len = max(1, total_drop // max(1, n_windows))
        starts = rng.choice(
            max(1, x.size - win_len),
            size=min(n_windows, max(1, x.size - win_len)),
            replace=False,
        )
        for st in starts:
            mask[int(st) : int(st) + win_len] = False
        if int(np.sum(mask)) < 4:
            mask[:4] = True

    meta = dict(spectrum.metadata)
    meta["perturbation"] = {
        "type": "missing_windows",
        "missing_fraction": float(missing_fraction),
        "retained_channels": int(np.sum(mask)),
    }
    return Spectrum(
        axis=x.copy(),
        flux=spectrum.flux.copy(),
        axis_unit=spectrum.axis_unit,
        flux_unit=spectrum.flux_unit,
        spectral_kind=spectrum.spectral_kind,
        regime=spectrum.regime,
        uncertainty=spectrum.uncertainty.copy() if spectrum.uncertainty is not None else None,
        mask=mask,
        name=spectrum.name,
        provenance=spectrum.provenance,
        processing_history=list(spectrum.processing_history),
        metadata=meta,
    )


def scale_library_with_distractors(
    base_library: Sequence[Spectrum],
    *,
    target_size: int,
    near_isomer_fraction: float = 0.4,
    seed: int = 42,
) -> list[Spectrum]:
    """Scale a reference library up to ``target_size`` by adding synthetic near-isomers/variants."""
    if target_size <= len(base_library):
        return list(base_library[:target_size])
    rng = np.random.default_rng(seed)
    lib = list(base_library)
    axis = lib[0].axis
    pah_pool = [s for s in base_library if "distractor" not in s.name] or list(base_library)

    prov = ProvenanceRecord(
        source_name="AstroDust-Spec Synthetic Scaled Library",
        dataset_id=f"scaled_{target_size}",
        url="synthetic://astrodust_spec/scaled_distractors",
        license="CC0-1.0 / MIT (Synthetic)",
        citation="Synthetic distractor scaling for robustness tests; sanity check only.",
        downloaded_utc="2026-12-14T00:00:00+00:00",
        sha256="0" * 64,
        origin="synthetic",
    )

    k = 0
    while len(lib) < target_size:
        parent = pah_pool[k % len(pah_pool)]
        k += 1
        if rng.random() < near_isomer_fraction:
            sh = float(rng.uniform(-0.025, 0.025))
            shifted = np.interp(axis - sh, axis, parent.flux, left=0.0, right=0.0)
            partner = pah_pool[(k + 1) % len(pah_pool)].flux
            alpha = float(rng.uniform(0.05, 0.15))
            flux = np.clip((1.0 - alpha) * shifted + alpha * partner, 0.0, None)
            name = f"{parent.name}_dist_iso_{k:03d}"
        else:
            w = rng.dirichlet(np.ones(len(pah_pool)) * 0.7)
            comb = sum(float(wi) * s.flux for wi, s in zip(w, pah_pool, strict=True))
            sh = float(rng.uniform(-0.08, 0.08))
            flux = np.clip(np.interp(axis - sh, axis, comb, left=0.0, right=0.0), 0.0, None)
            name = f"pah_dist_var_{k:03d}"

        lib.append(
            Spectrum(
                axis=axis.copy(),
                flux=np.asarray(flux, dtype=np.float64),
                axis_unit=parent.axis_unit,
                flux_unit=parent.flux_unit,
                spectral_kind=parent.spectral_kind,
                regime=parent.regime,
                name=name,
                provenance=prov,
            )
        )
    return lib
