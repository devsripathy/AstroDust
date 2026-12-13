"""Baseline / continuum estimation (arPLS, AirPLS, polynomial, rubber-band) and benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull

from astrodust_spec.preprocess._utils import passthrough_disabled
from astrodust_spec.types import FloatArray, Spectrum

BaselineMethod = Literal["arpls", "airpls", "polynomial", "rubberband"]


def _second_diff_penalty_matrix(n: int) -> sparse.csc_matrix:
    """Build sparse ``D^T D`` second-order difference penalty matrix of size ``n x n``."""
    diags = np.array([[1.0], [-2.0], [1.0]]) * np.ones((3, n))
    d = sparse.spdiags(diags, [0, 1, 2], n - 2, n, format="csc")
    return (d.T @ d).tocsc()


def baseline_arpls(
    flux: NDArray[np.float64],
    *,
    lam: float = 5e6,
    tol: float = 1e-6,
    max_iter: int = 100,
    mask: NDArray[np.bool_] | None = None,
) -> FloatArray:
    """Asymmetrically Reweighted Penalized Least Squares (Baek et al. 2015)."""
    y = np.asarray(flux, dtype=np.float64)
    n = y.size
    if n < 4:
        raise ValueError("arPLS baseline requires at least 4 channels.")

    valid = np.ones(n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    p = float(lam) * _second_diff_penalty_matrix(n)
    tol_val = float(tol)
    n_iter = int(max_iter)
    w = valid.astype(np.float64)
    z = y.copy()

    for _ in range(n_iter):
        w_mat = sparse.diags(w, offsets=0, shape=(n, n), format="csc")
        z = np.asarray(spsolve(w_mat + p, w * y), dtype=np.float64)
        d = y - z
        neg = d[(d < 0) & valid]
        if neg.size < 2:
            break
        m = float(np.mean(neg))
        s = float(np.std(neg))
        if s <= 1e-15:
            break
        arg = np.clip(2.0 * (d - (2.0 * s - m)) / s, -60.0, 60.0)
        w_new = np.where(valid, 1.0 / (1.0 + np.exp(arg)), 0.0)
        rel_change = float(np.linalg.norm(w - w_new) / max(np.linalg.norm(w), 1e-12))
        w = w_new
        if rel_change < tol_val:
            break
    return cast(FloatArray, np.asarray(z, dtype=np.float64))


def baseline_airpls(
    flux: NDArray[np.float64],
    *,
    lam: float = 5e6,
    max_iter: int = 50,
    tol: float = 1e-4,
    mask: NDArray[np.bool_] | None = None,
) -> FloatArray:
    """Adaptive Iteratively Reweighted Penalized Least Squares (Zhang et al. 2010)."""
    y = np.asarray(flux, dtype=np.float64)
    n = y.size
    if n < 4:
        raise ValueError("AirPLS baseline requires at least 4 channels.")

    valid = np.ones(n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    p = float(lam) * _second_diff_penalty_matrix(n)
    tol_val = float(tol)
    n_iter = int(max_iter)
    w = valid.astype(np.float64)
    z = y.copy()
    norm_y = float(np.sum(np.abs(y[valid]))) + 1e-12

    for t in range(1, n_iter + 1):
        w_mat = sparse.diags(w, offsets=0, shape=(n, n), format="csc")
        z = np.asarray(spsolve(w_mat + p, w * y), dtype=np.float64)
        d = y - z
        neg_mask = (d < 0) & valid
        dssn = float(np.abs(np.sum(d[neg_mask])))
        if dssn < tol_val * norm_y or int(np.sum(neg_mask)) == 0:
            break
        w_new = np.zeros(n, dtype=np.float64)
        # Zhang et al. (2010) Eq. 6: d < 0, so exponent is negative -> weights in (0, 1]
        exp_arg = np.clip(-t * np.abs(d[neg_mask]) / dssn, -60.0, 0.0)
        w_new[neg_mask] = np.exp(exp_arg)
        if valid[0] and w_new[0] == 0.0:
            w_new[0] = 1.0
        if valid[-1] and w_new[-1] == 0.0:
            w_new[-1] = 1.0
        w = w_new
    return cast(FloatArray, np.asarray(z, dtype=np.float64))


def baseline_polynomial(
    axis: NDArray[np.float64],
    flux: NDArray[np.float64],
    *,
    degree: int = 3,
    n_sigma: float = 2.0,
    max_iter: int = 20,
    mask: NDArray[np.bool_] | None = None,
) -> FloatArray:
    """Iteratively sigma-clipped polynomial continuum (rejecting positive emission peaks)."""
    x = np.asarray(axis, dtype=np.float64)
    y = np.asarray(flux, dtype=np.float64)
    valid = np.ones(x.size, dtype=bool) if mask is None else np.asarray(mask, dtype=bool).copy()
    if int(np.sum(valid)) <= degree + 1:
        raise ValueError("Not enough valid channels to fit polynomial baseline.")

    # Normalize x to [-1, 1] for numerical stability
    x_mid = 0.5 * (x[0] + x[-1])
    x_half = max(0.5 * abs(x[-1] - x[0]), 1e-12)
    u = (x - x_mid) / x_half

    fit_mask = valid.copy()
    coeffs = np.zeros(degree + 1, dtype=np.float64)
    for _ in range(max_iter):
        if int(np.sum(fit_mask)) <= degree + 1:
            break
        coeffs = np.polyfit(u[fit_mask], y[fit_mask], deg=degree)
        resid = y - np.polyval(coeffs, u)
        neg_or_low = resid[fit_mask]
        med = float(np.median(neg_or_low))
        mad = float(np.median(np.abs(neg_or_low - med))) * 1.4826
        scale = max(mad, 1e-12)
        # Asymmetric clipping: aggressively clip positive emission features above continuum
        new_fit_mask = valid & (resid <= med + n_sigma * scale) & (resid >= med - 4.0 * scale)
        if np.array_equal(new_fit_mask, fit_mask) or int(np.sum(new_fit_mask)) <= degree + 1:
            break
        fit_mask = new_fit_mask

    return np.asarray(np.polyval(coeffs, u), dtype=np.float64)


def baseline_rubberband(
    axis: NDArray[np.float64],
    flux: NDArray[np.float64],
    *,
    mask: NDArray[np.bool_] | None = None,
) -> FloatArray:
    """Lower convex-hull piecewise linear baseline over valid spectral points."""
    x = np.asarray(axis, dtype=np.float64)
    y = np.asarray(flux, dtype=np.float64)
    valid = np.ones(x.size, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)

    xv = x[valid]
    yv = y[valid]
    if xv.size < 3:
        raise ValueError("Rubber-band baseline requires at least 3 valid channels.")

    order = np.argsort(xv)
    xv = xv[order]
    yv = yv[order]

    # Add high-y sentinel corners so ConvexHull isolates strictly the lower hull
    y_top = float(np.max(yv)) + max(float(np.ptp(yv)), 1.0) * 10.0
    pts = np.vstack(
        [
            np.column_stack([xv, yv]),
            np.array([[xv[0], y_top], [xv[-1], y_top]]),
        ]
    )
    hull = ConvexHull(pts)
    n_real = xv.size
    lower_idx = sorted(v for v in hull.vertices if v < n_real)
    if 0 not in lower_idx:
        lower_idx.insert(0, 0)
    if (n_real - 1) not in lower_idx:
        lower_idx.append(n_real - 1)

    return np.asarray(np.interp(x, xv[lower_idx], yv[lower_idx]), dtype=np.float64)


def estimate_baseline(
    axis: NDArray[np.float64],
    flux: NDArray[np.float64],
    *,
    method: BaselineMethod = "arpls",
    mask: NDArray[np.bool_] | None = None,
    **kwargs: Any,
) -> FloatArray:
    """Dispatch to a named baseline estimation algorithm."""
    if method == "arpls":
        return baseline_arpls(flux, mask=mask, **kwargs)
    if method == "airpls":
        return baseline_airpls(flux, mask=mask, **kwargs)
    if method == "polynomial":
        return baseline_polynomial(axis, flux, mask=mask, **kwargs)
    if method == "rubberband":
        return baseline_rubberband(axis, flux, mask=mask)
    raise ValueError(f"Unsupported baseline method: {method!r}.")


@dataclass(frozen=True)
class BaselineBenchmarkResult:
    """Recovery metrics on a synthetic known-continuum PAH benchmark."""

    method: BaselineMethod
    baseline_rmse: float
    baseline_bias: float
    band_flux_rel_err: float
    continuum_name: str = "aggregate"


def benchmark_baselines(seed: int = 42) -> list[BaselineBenchmarkResult]:
    """Compare arPLS, AirPLS, polynomial, and rubber-band on known IR continua + PAH bands."""
    rng = np.random.default_rng(seed)
    lam = np.linspace(3.0, 20.0, 851)

    def _lorentz(x0: float, fwhm: float, amp: float) -> FloatArray:
        g = 0.5 * fwhm
        return np.asarray(amp * (g**2) / ((lam - x0) ** 2 + g**2), dtype=np.float64)

    signal = (
        _lorentz(3.29, 0.06, 0.70)
        + _lorentz(6.22, 0.16, 1.00)
        + _lorentz(7.70, 0.38, 1.40)
        + _lorentz(8.60, 0.22, 0.65)
        + _lorentz(11.23, 0.18, 0.90)
        + _lorentz(12.74, 0.28, 0.45)
    )
    true_band_flux = float(np.trapezoid(signal, lam))

    # Suite of realistic IR dust continua: rising warm dust, curved thermal bump, tilted concave
    u = (lam - 3.0) / 17.0
    continua = [
        0.05 + 0.35 * (u**1.5),
        0.10 + 0.40 * np.exp(-0.5 * ((lam - 14.5) / 4.5) ** 2),
        0.25 - 0.15 * u + 0.22 * (u**2),
    ]

    methods: tuple[BaselineMethod, ...] = ("arpls", "airpls", "polynomial", "rubberband")
    results: list[BaselineBenchmarkResult] = []
    for method in methods:
        rmses: list[float] = []
        biases: list[float] = []
        flux_errs: list[float] = []
        for cont in continua:
            noise = rng.normal(0.0, 0.01, size=lam.size)
            obs = signal + cont + noise
            est = estimate_baseline(lam, obs, method=method)
            rmses.append(float(np.sqrt(np.mean((est - cont) ** 2))))
            biases.append(float(np.mean(est - cont)))
            recovered_flux = float(np.trapezoid(obs - est, lam))
            flux_errs.append(abs(recovered_flux - true_band_flux) / true_band_flux)
        results.append(
            BaselineBenchmarkResult(
                method=method,
                baseline_rmse=float(np.mean(rmses)),
                baseline_bias=float(np.mean(biases)),
                band_flux_rel_err=float(np.mean(flux_errs)),
            )
        )
    return results


def benchmark_baselines_heldout(seed: int = 101) -> list[BaselineBenchmarkResult]:
    """Held-out baseline benchmark with unseen silicate 9.7 um dip, steep slope, and drift."""
    rng = np.random.default_rng(seed)
    lam = np.linspace(3.0, 20.0, 851)

    def _lorentz(x0: float, fwhm: float, amp: float) -> FloatArray:
        g = 0.5 * fwhm
        return np.asarray(amp * (g**2) / ((lam - x0) ** 2 + g**2), dtype=np.float64)

    # Different band widths and ratios from the tuning benchmark
    signal = (
        _lorentz(3.29, 0.09, 0.80)
        + _lorentz(6.22, 0.22, 1.10)
        + _lorentz(7.70, 0.48, 1.50)
        + _lorentz(8.60, 0.28, 0.60)
        + _lorentz(11.23, 0.24, 1.00)
        + _lorentz(12.74, 0.34, 0.50)
    )
    true_band_flux = float(np.trapezoid(signal, lam))
    u = (lam - 3.0) / 17.0
    continua: dict[str, FloatArray] = {
        "silicate_9p7_dip": 0.85 - 0.55 * np.exp(-0.5 * ((lam - 9.7) / 1.1) ** 2) + 0.15 * u,
        "steep_thermal": 0.05 + 1.8 * (u**2.2),
        "sinusoidal_drift": 0.45 + 0.18 * np.sin(2.0 * np.pi * u) + 0.30 * u,
    }

    methods: tuple[BaselineMethod, ...] = ("arpls", "polynomial", "airpls", "rubberband")
    results: list[BaselineBenchmarkResult] = []
    for cname, cont in continua.items():
        noise = rng.normal(0.0, 0.015, size=lam.size)
        obs = signal + cont + noise
        for method in methods:
            est = estimate_baseline(lam, obs, method=method)
            rmse = float(np.sqrt(np.mean((est - cont) ** 2)))
            bias = float(np.mean(est - cont))
            rec_flux = float(np.trapezoid(obs - est, lam))
            ferr = abs(rec_flux - true_band_flux) / true_band_flux
            results.append(
                BaselineBenchmarkResult(
                    method=method,
                    baseline_rmse=rmse,
                    baseline_bias=bias,
                    band_flux_rel_err=ferr,
                    continuum_name=cname,
                )
            )
    return results


class BaselineStep:
    """Subtract continuum baseline with MC or analytic uncertainty propagation."""

    step_name = "baseline"
    is_linear = False

    def __init__(
        self,
        *,
        method: BaselineMethod = "arpls",
        params: dict[str, Any] | None = None,
        uncertainty_mode: Literal["mc", "analytic"] = "mc",
        n_mc: int = 40,
        enabled: bool = True,
    ) -> None:
        self.method: BaselineMethod = method
        self.params: dict[str, Any] = dict(params or {})
        self.uncertainty_mode: Literal["mc", "analytic"] = uncertainty_mode
        self.n_mc = int(n_mc)
        self.enabled = enabled

    def apply(self, spectrum: Spectrum, *, rng: np.random.Generator | None = None) -> Spectrum:
        if not self.enabled:
            return passthrough_disabled(spectrum, self.step_name)

        base = estimate_baseline(
            spectrum.axis,
            spectrum.flux,
            method=self.method,
            mask=spectrum.mask,
            **self.params,
        )
        new_flux = spectrum.flux - base

        new_unc: FloatArray | None = None
        if spectrum.uncertainty is not None:
            if self.uncertainty_mode == "mc":
                gen = rng or np.random.default_rng(0)
                draws = np.empty((self.n_mc, spectrum.flux.size), dtype=np.float64)
                for k in range(self.n_mc):
                    y_mc = spectrum.flux + gen.normal(0.0, spectrum.uncertainty)
                    b_mc = estimate_baseline(
                        spectrum.axis,
                        y_mc,
                        method=self.method,
                        mask=spectrum.mask,
                        **self.params,
                    )
                    draws[k] = y_mc - b_mc
                new_unc = np.asarray(np.std(draws, axis=0, ddof=1), dtype=np.float64)
            else:
                new_unc = spectrum.uncertainty.copy()

        history = list(spectrum.processing_history)
        history.append(
            {
                "step": self.step_name,
                "enabled": True,
                "method": self.method,
                "params": dict(self.params),
                "uncertainty_mode": self.uncertainty_mode,
                "mean_baseline": float(np.mean(base)),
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
            "params": dict(self.params),
            "uncertainty_mode": self.uncertainty_mode,
            "n_mc": self.n_mc,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BaselineStep:
        return cls(
            method=data.get("method", "arpls"),
            params=dict(data.get("params", {})),
            uncertainty_mode=data.get("uncertainty_mode", "mc"),
            n_mc=int(data.get("n_mc", 40)),
            enabled=bool(data.get("enabled", True)),
        )
