"""AstroDust-Spec: calibrated, falsifiable IR spectral matching for astrochemistry."""

from astrodust_spec.config import AstroDustConfig, GridConfig, load_config
from astrodust_spec.manifest import RunManifest, build_manifest, set_global_seed
from astrodust_spec.types import (
    MatchResult,
    Peak,
    ProvenanceRecord,
    Regime,
    SpectralKind,
    Spectrum,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AstroDustConfig",
    "GridConfig",
    "MatchResult",
    "Peak",
    "ProvenanceRecord",
    "Regime",
    "RunManifest",
    "SpectralKind",
    "Spectrum",
    "build_manifest",
    "load_config",
    "set_global_seed",
]
