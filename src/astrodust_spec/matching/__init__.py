"""Spectral similarity metrics, shift/broadening search, DTW, and mixture fitting."""

from astrodust_spec.matching.base import (
    Matcher,
    ReferenceLibraryCache,
    align_spectrum_to_grid,
    extract_band_overlap,
)
from astrodust_spec.matching.peak_set import PeakSetMatcher
from astrodust_spec.matching.shift_broaden import ShiftBroadenMatcher
from astrodust_spec.matching.vector import VectorMatcher, VectorMetricName

__all__ = [
    "Matcher",
    "PeakSetMatcher",
    "ReferenceLibraryCache",
    "ShiftBroadenMatcher",
    "VectorMatcher",
    "VectorMetricName",
    "align_spectrum_to_grid",
    "extract_band_overlap",
]
