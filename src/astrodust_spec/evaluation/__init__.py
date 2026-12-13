"""Null-model calibration, FDR control, functional-group priors, metrics, and reports."""

from astrodust_spec.evaluation.calibration import (
    CalibrationReport,
    FDRMethod,
    ScoreProbabilityCalibrator,
    benjamini_hochberg,
    benjamini_yekutieli,
    calibrate_match_results,
    calibrated_ece,
    compute_calibration_metrics,
    compute_fg_consistency,
    empirical_p_value,
)
from astrodust_spec.evaluation.null_models import (
    NullDistribution,
    NullMethod,
    build_null_score_distribution,
    generate_block_shuffle_null,
    generate_null_spectra,
    generate_random_shift_null,
    generate_synthetic_peaks_null,
)

__all__ = [
    "CalibrationReport",
    "FDRMethod",
    "NullDistribution",
    "NullMethod",
    "ScoreProbabilityCalibrator",
    "benjamini_hochberg",
    "benjamini_yekutieli",
    "build_null_score_distribution",
    "calibrate_match_results",
    "calibrated_ece",
    "compute_calibration_metrics",
    "compute_fg_consistency",
    "empirical_p_value",
    "generate_block_shuffle_null",
    "generate_null_spectra",
    "generate_random_shift_null",
    "generate_synthetic_peaks_null",
]
