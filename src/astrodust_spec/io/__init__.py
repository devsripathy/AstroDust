"""Spectral I/O, explicit astropy unit handling, caching, and dataset downloaders."""

from astrodust_spec.io.cache import ContentCache
from astrodust_spec.io.downloaders import (
    AistSDBSLocalBridge,
    CassisDownloader,
    IsoSwsDownloader,
    JwstMastDownloader,
    LidaDownloader,
    NistWebBookDownloader,
    PAHdbDownloader,
)
from astrodust_spec.io.loaders import load_csv, load_fits, load_jcamp, load_spectrum
from astrodust_spec.io.sample_data import (
    load_bundled_observations,
    load_bundled_sample_library,
    load_functional_group_table,
)
from astrodust_spec.io.units import (
    classify_flux_unit,
    convert_flux_density,
    convert_spectral_axis,
    convert_spectrum_units,
    integrate_spectrum,
)

__all__ = [
    "AistSDBSLocalBridge",
    "CassisDownloader",
    "ContentCache",
    "IsoSwsDownloader",
    "JwstMastDownloader",
    "LidaDownloader",
    "NistWebBookDownloader",
    "PAHdbDownloader",
    "classify_flux_unit",
    "convert_flux_density",
    "convert_spectral_axis",
    "convert_spectrum_units",
    "integrate_spectrum",
    "load_bundled_observations",
    "load_bundled_sample_library",
    "load_csv",
    "load_fits",
    "load_functional_group_table",
    "load_jcamp",
    "load_spectrum",
]
