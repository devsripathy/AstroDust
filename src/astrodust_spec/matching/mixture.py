"""Sparse L1-regularized NNLS mixture decomposition with bootstrap & optional emcee."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize, nnls

from astrodust_spec.matching.base import (
    ReferenceLibraryCache,
    align_spectrum_to_grid,
    extract_band_overlap,
    safe_detect_peaks,
)
from astrodust_spec.types import FloatArray, MatchResult, Spectrum


@dataclass(frozen=True)
class MixtureFitResult:
    """Full mixture decomposition output with uncertainties and matrix conditioning."""

    reference_names: tuple[str, ...]
    weights: FloatArray
    normalized_weights: FloatArray
    weight_std: FloatArray
    weight_ci95_low: FloatArray
    weight_ci95_high: FloatArray
    r2_score: float
    rmse: float
    condition_number: float
    reconstructed_flux: FloatArray
    residual_flux: FloatArray
    match_results: tuple[MatchResult, ...]


def solve_l1_nnls(
    design: NDArray[np.float64],
    target: NDArray[np.float64],
    *,
    l1_alpha: float = 0.0,
) -> FloatArray:
    """Solve ``min_{w >= 0} ||design @ w - target||_2^2 + l1_alpha * sum(w)``."""
    w0, _ = nnls(design, target)
    if l1_alpha <= 0.0:
        return np.asarray(w0, dtype=np.float64)

    m = design.shape[1]
    dtd = design.T @ design
    dty = design.T @ target

    def _obj_and_grad(w: NDArray[np.float64]) -> tuple[float, FloatArray]:
        resid = design @ w - target
        val = float(np.dot(resid, resid) + l1_alpha * np.sum(w))
        grad = np.asarray(2.0 * (dtd @ w - dty) + l1_alpha, dtype=np.float64)
        return val, grad

    res = minimize(
        _obj_and_grad,
        w0,
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * m,
        options={"ftol": 1e-12, "gtol": 1e-10, "maxiter": 500},
    )
    return np.asarray(np.maximum(res.x, 0.0), dtype=np.float64)


class MixtureMatcher:
    """Decompose an observed spectrum into non-negative reference components."""

    name = "nnls_mixture"

    def __init__(
        self,
        *,
        l1_alpha: float = 0.01,
        n_bootstrap: int = 100,
        seed: int = 42,
        use_bayes: bool = False,
        n_mcmc_steps: int = 400,
    ) -> None:
        if l1_alpha < 0.0:
            raise ValueError("l1_alpha must be non-negative.")
        self.l1_alpha = float(l1_alpha)
        self.n_bootstrap = int(n_bootstrap)
        self.seed = int(seed)
        self.use_bayes = use_bayes
        self.n_mcmc_steps = int(n_mcmc_steps)

    def fit_mixture(
        self,
        query: Spectrum,
        library: Sequence[Spectrum] | ReferenceLibraryCache,
    ) -> MixtureFitResult:
        """Fit L1-NNLS mixture weights, bootstrap 95% CIs, and condition number."""
        cache = (
            library
            if isinstance(library, ReferenceLibraryCache)
            else ReferenceLibraryCache(library)
        )
        axis, ref_mat, ref_mask_mat = cache.get_matrix()
        q_flux, q_mask = align_spectrum_to_grid(query, axis)
        common_mask = q_mask & np.all(ref_mask_mat, axis=0)
        if int(np.sum(common_mask)) < ref_mat.shape[0] + 2:
            raise ValueError("Insufficient valid spectral channels for mixture decomposition.")

        # Normalize columns of design matrix to unit L2 norm so weights are comparable
        # and condition number reflects spectral collinearity rather than unit scaling.
        raw_cols = ref_mat[:, common_mask].T  # (N_valid, M)
        col_norms = np.maximum(np.linalg.norm(raw_cols, axis=0), 1e-15)
        design = raw_cols / col_norms[None, :]
        y_vec = q_flux[common_mask]
        y_norm = max(float(np.linalg.norm(y_vec)), 1e-15)
        y_unit = y_vec / y_norm

        cond_num = float(np.linalg.cond(design))
        weights_unit = solve_l1_nnls(design, y_unit, l1_alpha=self.l1_alpha)

        # Express fractional weights for multi-reference libraries; for M==1 use raw projection
        total_w = float(np.sum(weights_unit))
        if design.shape[1] == 1:
            norm_weights = weights_unit.copy()
        else:
            norm_weights = (
                weights_unit / total_w if total_w > 0 else np.zeros_like(weights_unit)
            )

        y_hat_unit = design @ weights_unit
        resid_unit = y_unit - y_hat_unit
        ss_res = float(np.sum(resid_unit**2))
        ss_tot = max(float(np.sum((y_unit - np.mean(y_unit)) ** 2)), 1e-15)
        r2 = 1.0 - ss_res / ss_tot
        rmse = float(np.sqrt(np.mean((resid_unit * y_norm) ** 2)))

        # Bootstrap uncertainty on unit-scale weights
        rng = np.random.default_rng(self.seed)
        m = design.shape[1]
        boot_w = np.empty((max(self.n_bootstrap, 2), m), dtype=np.float64)
        if query.uncertainty is not None:
            sig_unit = np.maximum(query.uncertainty[common_mask] / y_norm, 1e-8)
            for b in range(boot_w.shape[0]):
                y_b = y_unit + rng.normal(0.0, sig_unit)
                w_b = solve_l1_nnls(design, y_b, l1_alpha=self.l1_alpha)
                sb = float(np.sum(w_b))
                boot_w[b] = w_b / sb if sb > 0 else w_b
        else:
            centered_res = resid_unit - float(np.mean(resid_unit))
            for b in range(boot_w.shape[0]):
                res_b = rng.choice(centered_res, size=y_unit.size, replace=True)
                y_b = y_hat_unit + res_b
                w_b = solve_l1_nnls(design, y_b, l1_alpha=self.l1_alpha)
                sb = float(np.sum(w_b))
                boot_w[b] = w_b / sb if sb > 0 else w_b

        w_std = np.asarray(np.std(boot_w, axis=0, ddof=1), dtype=np.float64)
        ci_low = np.asarray(np.percentile(boot_w, 2.5, axis=0), dtype=np.float64)
        ci_high = np.asarray(np.percentile(boot_w, 97.5, axis=0), dtype=np.float64)

        bayes_med: FloatArray | None = None
        if self.use_bayes:
            try:
                import emcee
            except ImportError as exc:
                raise ImportError(
                    "emcee is required for Bayesian mixture sampling. "
                    "Install optional extra: pip install 'astrodust-spec[bayes]'."
                ) from exc

            sigma_lik = (
                float(np.median(query.uncertainty[common_mask])) / y_norm
                if query.uncertainty is not None
                else max(float(np.std(resid_unit)), 1e-4)
            )

            def _log_prob(theta: NDArray[np.float64]) -> float:
                if np.any(theta < 0.0) or np.any(theta > 5.0):
                    return -np.inf
                r = y_unit - design @ theta
                ll = -0.5 * float(np.sum((r / sigma_lik) ** 2))
                lp = -self.l1_alpha * float(np.sum(theta))
                return ll + lp

            nwalkers = max(2 * m + 4, 16)
            p0 = np.clip(
                weights_unit[None, :] + rng.normal(0.0, 0.01, size=(nwalkers, m)),
                1e-4,
                4.0,
            )
            sampler = emcee.EnsembleSampler(nwalkers, m, _log_prob)
            sampler.run_mcmc(p0, self.n_mcmc_steps, progress=False)
            chain = sampler.get_chain(discard=self.n_mcmc_steps // 2, flat=True)
            bayes_med = np.asarray(np.median(chain, axis=0), dtype=np.float64)

        # Reconstruct full-axis flux
        full_cols = ref_mat.T / col_norms[None, :]
        recon_full = full_cols @ (weights_unit * y_norm)
        resid_full = align_spectrum_to_grid(query, axis)[0] - recon_full

        obs_peaks = safe_detect_peaks(query)
        ref_peaks_map = cache.get_peaks()
        processed_refs = cache.get_processed()
        order = np.argsort(-norm_weights, kind="mergesort")

        results: list[MatchResult] = []
        for rank_idx, idx in enumerate(order, start=1):
            i = int(idx)
            ref_spec = processed_refs[i]
            matched, ur_b, uo_b = extract_band_overlap(obs_peaks, ref_peaks_map[ref_spec.name])
            details = {
                "raw_weight": float(weights_unit[i]),
                "normalized_weight": float(norm_weights[i]),
                "weight_std": float(w_std[i]),
                "weight_ci95": [float(ci_low[i]), float(ci_high[i])],
                "r2_score": r2,
                "condition_number": cond_num,
            }
            if bayes_med is not None:
                details["bayes_median_weight"] = float(bayes_med[i])
            results.append(
                MatchResult(
                    reference_name=ref_spec.name,
                    metric=self.name,
                    raw_score=float(norm_weights[i]),
                    calibrated_score=float(norm_weights[i]),
                    rank=rank_idx,
                    shift=0.0,
                    broadening=0.0,
                    matched_bands=matched,
                    unmatched_reference_bands=ur_b,
                    unmatched_observed_bands=uo_b,
                    p_value=None,
                    q_value=None,
                    details=details,
                )
            )

        return MixtureFitResult(
            reference_names=tuple(s.name for s in processed_refs),
            weights=weights_unit,
            normalized_weights=norm_weights,
            weight_std=w_std,
            weight_ci95_low=ci_low,
            weight_ci95_high=ci_high,
            r2_score=r2,
            rmse=rmse,
            condition_number=cond_num,
            reconstructed_flux=np.asarray(recon_full, dtype=np.float64),
            residual_flux=np.asarray(resid_full, dtype=np.float64),
            match_results=tuple(results),
        )

    def match(
        self,
        query: Spectrum,
        library: Sequence[Spectrum] | ReferenceLibraryCache,
    ) -> list[MatchResult]:
        """Rank library components by fractional mixture contribution."""
        return list(self.fit_mixture(query, library).match_results)
