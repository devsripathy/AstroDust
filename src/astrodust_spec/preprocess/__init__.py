"""Composable, serialisable spectral preprocessing pipeline."""

from astrodust_spec.preprocess.baseline import (
    BaselineBenchmarkResult,
    BaselineMethod,
    BaselineStep,
    baseline_airpls,
    baseline_arpls,
    baseline_polynomial,
    baseline_rubberband,
    benchmark_baselines,
    benchmark_baselines_heldout,
    estimate_baseline,
)
from astrodust_spec.preprocess.denoise import (
    DenoiseBenchmarkResult,
    DenoiseMethod,
    DenoiseStep,
    benchmark_denoisers,
    denoise_savgol,
    denoise_wavelet,
)
from astrodust_spec.preprocess.mask import MaskStep, MaskWindow, load_mask_windows
from astrodust_spec.preprocess.normalize import NormalizeMethod, NormalizeStep
from astrodust_spec.preprocess.pipeline import PreprocessPipeline, PreprocessStep
from astrodust_spec.preprocess.resample import ResampleStep, compute_bin_edges, conservative_rebin

__all__ = [
    "BaselineBenchmarkResult",
    "BaselineMethod",
    "BaselineStep",
    "DenoiseBenchmarkResult",
    "DenoiseMethod",
    "DenoiseStep",
    "MaskStep",
    "MaskWindow",
    "NormalizeMethod",
    "NormalizeStep",
    "PreprocessPipeline",
    "PreprocessStep",
    "ResampleStep",
    "baseline_airpls",
    "baseline_arpls",
    "baseline_polynomial",
    "baseline_rubberband",
    "benchmark_baselines",
    "benchmark_baselines_heldout",
    "benchmark_denoisers",
    "compute_bin_edges",
    "conservative_rebin",
    "denoise_savgol",
    "denoise_wavelet",
    "estimate_baseline",
    "load_mask_windows",
]
