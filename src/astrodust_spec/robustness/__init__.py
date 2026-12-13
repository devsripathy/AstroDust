"""Seeded perturbation engine and parallel robustness experiment runner."""

from astrodust_spec.robustness.perturbations import (
    add_baseline_drift,
    add_pink_noise,
    add_white_noise,
    apply_wavelength_drift,
    degrade_resolution,
    mask_spectral_coverage,
    scale_library_with_distractors,
)
from astrodust_spec.robustness.runner import (
    BreakingPoint,
    PerturbationName,
    RobustnessReport,
    RobustnessSummaryRow,
    RobustnessSweepConfig,
    RobustnessTrialRecord,
    derive_trial_seed,
    identify_breaking_point,
    run_robustness_sweep,
)

__all__ = [
    "BreakingPoint",
    "PerturbationName",
    "RobustnessReport",
    "RobustnessSummaryRow",
    "RobustnessSweepConfig",
    "RobustnessTrialRecord",
    "add_baseline_drift",
    "add_pink_noise",
    "add_white_noise",
    "apply_wavelength_drift",
    "degrade_resolution",
    "derive_trial_seed",
    "identify_breaking_point",
    "mask_spectral_coverage",
    "run_robustness_sweep",
    "scale_library_with_distractors",
]
