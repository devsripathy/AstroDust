"""Multi-method peak detection and BIC/AIC profile deconvolution."""

from astrodust_spec.peaks.detect import (
    DetectionMethod,
    detect_cwt,
    detect_find_peaks,
    detect_peaks,
    detect_second_derivative,
    estimate_local_noise_mad,
)
from astrodust_spec.peaks.fit import (
    CriterionType,
    ProfileType,
    SpectrumDeconvolutionResult,
    WindowFitResult,
    deconvolve_spectrum,
    deconvolve_window,
)

__all__ = [
    "CriterionType",
    "DetectionMethod",
    "ProfileType",
    "SpectrumDeconvolutionResult",
    "WindowFitResult",
    "deconvolve_spectrum",
    "deconvolve_window",
    "detect_cwt",
    "detect_find_peaks",
    "detect_peaks",
    "detect_second_derivative",
    "estimate_local_noise_mad",
]
