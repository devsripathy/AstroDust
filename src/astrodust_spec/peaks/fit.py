"""Overlapping band deconvolution with lmfit (Lorentzian/Gaussian/Voigt) and AIC/BIC."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from lmfit import CompositeModel, Model
from lmfit.model import ModelResult
from lmfit.models import (
    ConstantModel,
    GaussianModel,
    LorentzianModel,
    SkewedVoigtModel,
    SplitLorentzianModel,
    VoigtModel,
)
from numpy.typing import NDArray
from scipy.signal import find_peaks

from astrodust_spec.peaks.detect import detect_peaks, estimate_local_noise_mad
from astrodust_spec.types import FloatArray, Peak, Spectrum

ProfileType = Literal["lorentzian", "gaussian", "voigt", "split_lorentzian", "skewed_voigt"]
CriterionType = Literal["bic", "aic"]


@dataclass(frozen=True)
class WindowFitResult:
    """Deconvolution result for a single contiguous spectral window."""

    peaks: tuple[Peak, ...]
    selected_k: int
    criterion: CriterionType
    criterion_values: dict[int, float]
    aic_values: dict[int, float]
    bic_values: dict[int, float]
    reduced_chi2: float
    model_flux: FloatArray
    residual_flux: FloatArray


@dataclass(frozen=True)
class SpectrumDeconvolutionResult:
    """Full-spectrum deconvolution summary combining all active band windows."""

    peaks: tuple[Peak, ...]
    window_results: tuple[WindowFitResult, ...]
    model_flux: FloatArray
    residual_flux: FloatArray
    mean_reduced_chi2: float


def _make_component_model(profile: ProfileType, prefix: str) -> Model:
    if profile == "lorentzian":
        return LorentzianModel(prefix=prefix)
    if profile == "gaussian":
        return GaussianModel(prefix=prefix)
    if profile == "voigt":
        return VoigtModel(prefix=prefix)
    if profile == "split_lorentzian":
        return SplitLorentzianModel(prefix=prefix)
    if profile == "skewed_voigt":
        return SkewedVoigtModel(prefix=prefix)
    raise ValueError(f"Unsupported profile type: {profile!r}")


def _build_k_model(
    profile: ProfileType,
    k: int,
    *,
    include_constant_baseline: bool = False,
) -> Model:
    model: Model | CompositeModel = _make_component_model(profile, prefix="p0_")
    for j in range(1, k):
        model = model + _make_component_model(profile, prefix=f"p{j}_")
    if include_constant_baseline:
        model = model + ConstantModel(prefix="base_")
    return model


def _estimate_initial_sigma(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    center_idx: int,
    profile: ProfileType,
) -> float:
    dx = float(np.median(np.diff(x)))
    peak_val = max(float(y[center_idx]), 1e-9)
    half_mask = y >= 0.5 * peak_val
    if np.any(half_mask):
        # Measure contiguous half-max segment containing center_idx
        idx_l = center_idx
        while idx_l > 0 and half_mask[idx_l - 1]:
            idx_l -= 1
        idx_r = center_idx
        while idx_r < x.size - 1 and half_mask[idx_r + 1]:
            idx_r += 1
        fwhm_est = max(float(x[idx_r] - x[idx_l]), 2.0 * dx)
    else:
        fwhm_est = 4.0 * dx

    if profile in ("lorentzian", "split_lorentzian"):
        return max(0.5 * fwhm_est, dx)
    if profile == "gaussian":
        return max(fwhm_est / 2.35482, dx)
    # Voigt / SkewedVoigt FWHM ~= 3.6013 * sigma when gamma == sigma
    return max(fwhm_est / 3.6013, dx)


def _empirical_fwhm(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    if y.size < 2 or float(np.max(y)) <= 0.0:
        return 0.0
    half = 0.5 * float(np.max(y))
    above = x[y >= half]
    if above.size >= 2:
        return float(above[-1] - above[0])
    return float(abs(x[1] - x[0]))


def _compute_ic(
    result: ModelResult,
    n_obs: int,
    has_weights: bool,
) -> tuple[float, float]:
    """Compute (AIC, BIC) using chi-square when uncertainties exist, else Gaussian RSS."""
    k_free = max(1, len(result.var_names))
    if has_weights:
        chi2 = float(result.chisqr)
        aic = chi2 + 2.0 * k_free
        bic = chi2 + k_free * float(np.log(max(n_obs, 2)))
    else:
        rss = max(float(np.sum(result.residual**2)), 1e-30)
        aic = n_obs * float(np.log(rss / max(n_obs, 1))) + 2.0 * k_free
        bic = n_obs * float(np.log(rss / max(n_obs, 1))) + k_free * float(np.log(max(n_obs, 2)))
    return aic, bic


def deconvolve_window(
    axis: NDArray[np.float64],
    flux: NDArray[np.float64],
    *,
    uncertainty: NDArray[np.float64] | None = None,
    mask: NDArray[np.bool_] | None = None,
    profile: ProfileType = "voigt",
    criterion: CriterionType = "bic",
    max_components: int = 4,
    min_delta_bic: float = 10.0,
    min_component_separation: float | None = None,
    include_constant_baseline: bool = False,
    initial_positions: list[float] | None = None,
    local_noise: NDArray[np.float64] | None = None,
    agreement_map: dict[float, float] | None = None,
) -> WindowFitResult:
    """Fit 1..max_components profiles on a spectral window and select K via BIC/AIC."""
    x_all = np.asarray(axis, dtype=np.float64)
    y_all = np.asarray(flux, dtype=np.float64)
    order = np.argsort(x_all)
    x_all = x_all[order]
    y_all = y_all[order]

    valid = (
        np.ones(x_all.size, dtype=bool)
        if mask is None
        else np.asarray(mask, dtype=bool)[order]
    )
    x = x_all[valid]
    y = y_all[valid]
    if x.size < 6:
        raise ValueError("Deconvolution window requires at least 6 valid spectral channels.")

    dx = float(np.median(np.diff(x)))
    x_min, x_max = float(x[0]), float(x[-1])
    span = x_max - x_min

    weights: FloatArray | None = None
    has_weights = uncertainty is not None
    if uncertainty is not None:
        unc_v = np.asarray(uncertainty, dtype=np.float64)[order][valid]
        weights = 1.0 / np.maximum(unc_v, 1e-12)

    noise_est = (
        np.asarray(local_noise, dtype=np.float64)[order][valid]
        if local_noise is not None
        else (
            np.asarray(uncertainty, dtype=np.float64)[order][valid]
            if uncertainty is not None
            else estimate_local_noise_mad(y_all, mask=valid)[valid]
        )
    )

    k_cap = min(max_components, max(1, (x.size - 2) // 4))
    seed_queue: list[float] = list(initial_positions or [])

    aic_map: dict[int, float] = {}
    bic_map: dict[int, float] = {}
    fitted_models: dict[int, ModelResult] = {}

    prev_best_fit: ModelResult | None = None
    prev_centers: list[float] = []

    for k in range(1, k_cap + 1):
        model = _build_k_model(profile, k, include_constant_baseline=include_constant_baseline)
        params = model.make_params()

        # Seed centers: reuse previous centers + pick residual peak (or supplied seed) for new comp
        centers_k = list(prev_centers)
        while len(centers_k) < k:
            if seed_queue:
                candidate = float(seed_queue.pop(0))
                if x_min <= candidate <= x_max and all(abs(candidate - c) > dx for c in centers_k):
                    centers_k.append(candidate)
                    continue
            if prev_best_fit is not None:
                resid = y - prev_best_fit.best_fit
                # Look for strongest positive residual peak at least 1.5*dx away from existing
                pks, _ = find_peaks(resid, distance=max(1, int(round(1.5))))
                chosen_idx: int | None = None
                if pks.size > 0:
                    sorted_pks = sorted(pks, key=lambda idx: float(resid[idx]), reverse=True)
                    for p_i in sorted_pks:
                        if all(abs(float(x[p_i]) - c) > 1.5 * dx for c in centers_k):
                            chosen_idx = int(p_i)
                            break
                if chosen_idx is None:
                    chosen_idx = int(np.argmax(resid))
                centers_k.append(float(x[chosen_idx]))
            else:
                centers_k.append(float(x[int(np.argmax(y))]))

        for j, c_val in enumerate(centers_k):
            pref = f"p{j}_"
            c_idx = int(np.argmin(np.abs(x - c_val)))
            sig_init = _estimate_initial_sigma(x, np.maximum(y, 1e-6), c_idx, profile)
            # Estimate area from peak height * fwhm
            prev_val = prev_best_fit.best_fit[c_idx] if prev_best_fit else 0.0
            ref_y = (
                float(max(y[c_idx] - prev_val, 1e-4))
                if prev_best_fit is not None and j == k - 1
                else float(max(y[c_idx], 1e-4))
            )
            amp_init = max(ref_y * sig_init * 2.5, 1e-6)
            amp_max = max(float(np.ptp(y)) * span * 5.0, 1.0)

            params[f"{pref}center"].set(value=c_val, min=x_min, max=x_max)
            params[f"{pref}sigma"].set(value=sig_init, min=0.25 * dx, max=0.8 * span)
            params[f"{pref}amplitude"].set(value=amp_init, min=0.0, max=amp_max)
            if profile == "split_lorentzian":
                params[f"{pref}sigma_r"].set(value=sig_init, min=0.25 * dx, max=0.8 * span)
            elif profile in ("voigt", "skewed_voigt"):
                params[f"{pref}gamma"].set(
                    value=sig_init * 0.5, min=0.1 * dx, max=0.8 * span, vary=True
                )
                if profile == "skewed_voigt":
                    params[f"{pref}skew"].set(value=0.2, min=-10.0, max=10.0, vary=True)

        if include_constant_baseline:
            params["base_c"].set(value=float(np.percentile(y, 10)))

        fit_res = model.fit(
            y,
            params,
            x=x,
            weights=weights,
            scale_covar=not has_weights,
            nan_policy="omit",
        )
        aic, bic = _compute_ic(fit_res, x.size, has_weights)
        aic_map[k] = aic
        bic_map[k] = bic
        fitted_models[k] = fit_res
        prev_best_fit = fit_res
        prev_centers = [float(fit_res.params[f"p{j}_center"].value) for j in range(k)]

    ic_map = bic_map if criterion == "bic" else aic_map

    # Determine minimum physical component separation from K=1 fit width if not overridden
    fit1 = fitted_models[1]
    if "p0_fwhm" in fit1.params:
        k1_fwhm = float(fit1.params["p0_fwhm"].value)
    else:
        comp1_y = np.asarray(fit1.eval_components(x=x).get("p0_", fit1.best_fit), dtype=np.float64)
        k1_fwhm = _empirical_fwhm(x, comp1_y)
    eff_min_sep = (
        float(min_component_separation)
        if min_component_separation is not None
        else max(3.0 * dx, 0.45 * k1_fwhm)
    )

    best_k = 1
    delta_req = float(min_delta_bic) if criterion == "bic" else 0.0
    for k_cand in range(2, k_cap + 1):
        cand_fit = fitted_models[k_cand]
        centers = sorted(float(cand_fit.params[f"p{j}_center"].value) for j in range(k_cand))
        min_pair_sep = min(centers[idx + 1] - centers[idx] for idx in range(len(centers) - 1))
        if min_pair_sep < eff_min_sep:
            continue
        if ic_map[k_cand] <= ic_map[best_k] - delta_req:
            best_k = k_cand

    best_fit = fitted_models[best_k]

    comps = best_fit.eval_components(x=x)
    peaks: list[Peak] = []
    for j in range(best_k):
        pref = f"p{j}_"
        pos_p = best_fit.params[f"{pref}center"]
        amp_p = best_fit.params[f"{pref}amplitude"]
        comp_y = np.asarray(comps.get(pref, np.zeros_like(x)), dtype=np.float64)
        if f"{pref}fwhm" in best_fit.params:
            fwhm_val = float(best_fit.params[f"{pref}fwhm"].value)
            fwhm_err_val = (
                float(best_fit.params[f"{pref}fwhm"].stderr)
                if best_fit.params[f"{pref}fwhm"].stderr is not None
                else None
            )
        else:
            fwhm_val = _empirical_fwhm(x, comp_y)
            fwhm_err_val = None
        peak_height = float(np.max(comp_y)) if comp_y.size > 0 else 0.0
        c_idx = int(np.argmin(np.abs(x - float(pos_p.value))))
        snr = peak_height / max(float(noise_est[c_idx]), 1e-12)

        agreement = 1.0
        if agreement_map:
            nearest = min(agreement_map, key=lambda p0: abs(p0 - float(pos_p.value)))
            if abs(nearest - float(pos_p.value)) <= max(3.0 * dx, 0.15):
                agreement = agreement_map[nearest]

        peaks.append(
            Peak(
                position=float(pos_p.value),
                fwhm=fwhm_val,
                area=float(amp_p.value),
                amplitude=peak_height,
                snr=snr,
                position_err=float(pos_p.stderr) if pos_p.stderr is not None else None,
                fwhm_err=fwhm_err_val,
                area_err=float(amp_p.stderr) if amp_p.stderr is not None else None,
                reduced_chi2=float(best_fit.redchi),
                profile=profile,
                detector_agreement=agreement,
            )
        )

    peaks.sort(key=lambda p: p.position)
    full_model = np.asarray(best_fit.eval(x=x_all), dtype=np.float64)
    full_resid = y_all - full_model
    return WindowFitResult(
        peaks=tuple(peaks),
        selected_k=best_k,
        criterion=criterion,
        criterion_values=ic_map,
        aic_values=aic_map,
        bic_values=bic_map,
        reduced_chi2=float(best_fit.redchi),
        model_flux=full_model,
        residual_flux=full_resid,
    )


def deconvolve_spectrum(
    spectrum: Spectrum,
    *,
    detected_peaks: list[Peak] | None = None,
    profile: ProfileType = "voigt",
    criterion: CriterionType = "bic",
    max_components: int = 4,
    min_delta_bic: float = 10.0,
    min_component_separation: float | None = None,
    window_pad: float = 0.55,
    min_snr: float = 3.0,
) -> SpectrumDeconvolutionResult:
    """Deconvolve overlapping bands across an entire Spectrum using grouped windows."""
    seeds = (
        detected_peaks
        if detected_peaks is not None
        else detect_peaks(spectrum, min_snr=min_snr)
    )
    if not seeds:
        raise ValueError("No candidate peaks detected; cannot deconvolve empty peak list.")

    order = np.argsort(spectrum.axis)
    x = spectrum.axis[order]
    y = spectrum.flux[order]
    mask = spectrum.mask[order] if spectrum.mask is not None else np.ones(x.size, dtype=bool)
    unc = spectrum.uncertainty[order] if spectrum.uncertainty is not None else None
    local_noise = estimate_local_noise_mad(y, mask=mask)
    agreement_map = {p.position: p.detector_agreement for p in seeds}

    # Merge overlapping peak windows
    raw_windows: list[tuple[float, float, list[float]]] = []
    for p in sorted(seeds, key=lambda pk: pk.position):
        lo = max(float(x[0]), p.position - max(window_pad, 2.0 * p.fwhm))
        hi = min(float(x[-1]), p.position + max(window_pad, 2.0 * p.fwhm))
        if raw_windows and lo <= raw_windows[-1][1]:
            prev_lo, prev_hi, prev_pos = raw_windows[-1]
            raw_windows[-1] = (prev_lo, max(prev_hi, hi), [*prev_pos, p.position])
        else:
            raw_windows.append((lo, hi, [p.position]))

    win_results: list[WindowFitResult] = []
    all_peaks: list[Peak] = []
    total_model = np.zeros_like(y)

    for lo, hi, pos_list in raw_windows:
        in_win = (x >= lo) & (x <= hi)
        if int(np.sum(in_win & mask)) < 6:
            continue
        w_res = deconvolve_window(
            x[in_win],
            y[in_win],
            uncertainty=unc[in_win] if unc is not None else None,
            mask=mask[in_win],
            profile=profile,
            criterion=criterion,
            max_components=max(max_components, len(pos_list)),
            min_delta_bic=min_delta_bic,
            min_component_separation=min_component_separation,
            initial_positions=pos_list,
            local_noise=local_noise[in_win],
            agreement_map=agreement_map,
        )
        win_results.append(w_res)
        all_peaks.extend(w_res.peaks)
        total_model[in_win] = w_res.model_flux

    all_peaks.sort(key=lambda p: p.position)
    mean_rchi2 = (
        float(np.mean([w.reduced_chi2 for w in win_results])) if win_results else 0.0
    )
    return SpectrumDeconvolutionResult(
        peaks=tuple(all_peaks),
        window_results=tuple(win_results),
        model_flux=total_model,
        residual_flux=y - total_model,
        mean_reduced_chi2=mean_rchi2,
    )
