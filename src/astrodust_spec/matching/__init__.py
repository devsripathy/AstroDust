"""Spectral similarity metrics, shift/broadening search, DTW, and mixture fitting."""

from astrodust_spec.matching.base import (
    Matcher,
    ReferenceLibraryCache,
    align_spectrum_to_grid,
    extract_band_overlap,
)
from astrodust_spec.matching.compare import (
    MatcherBenchmarkRow,
    compare_matchers,
    format_comparison_table,
    generate_synthetic_stress_library,
)
from astrodust_spec.matching.dtw import SakoeChibaDTWMatcher, sakoe_chiba_dtw
from astrodust_spec.matching.mixture import MixtureFitResult, MixtureMatcher, solve_l1_nnls
from astrodust_spec.matching.neural import NeuralEmbeddingMatcher
from astrodust_spec.matching.peak_set import PeakSetMatcher
from astrodust_spec.matching.shift_broaden import ShiftBroadenMatcher
from astrodust_spec.matching.vector import VectorMatcher, VectorMetricName

__all__ = [
    "Matcher",
    "MatcherBenchmarkRow",
    "MixtureFitResult",
    "MixtureMatcher",
    "NeuralEmbeddingMatcher",
    "PeakSetMatcher",
    "ReferenceLibraryCache",
    "SakoeChibaDTWMatcher",
    "ShiftBroadenMatcher",
    "VectorMatcher",
    "VectorMetricName",
    "align_spectrum_to_grid",
    "compare_matchers",
    "extract_band_overlap",
    "format_comparison_table",
    "generate_synthetic_stress_library",
    "sakoe_chiba_dtw",
    "solve_l1_nnls",
]
