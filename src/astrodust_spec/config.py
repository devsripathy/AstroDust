"""YAML configuration schema, validation, and serialization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

import yaml

from astrodust_spec.types import Regime, SpectralKind


@dataclass
class GridConfig:
    """Common spectral resampling grid parameters."""

    axis_unit: str = "um"
    min_value: float = 3.0
    max_value: float = 20.0
    num_points: int = 1701
    flux_unit: str = "W / (m2 * um)"

    def __post_init__(self) -> None:
        if self.max_value <= self.min_value:
            raise ValueError("grid.max_value must be strictly greater than grid.min_value.")
        if self.num_points < 10:
            raise ValueError("grid.num_points must be at least 10.")


@dataclass
class AstroDustConfig:
    """Top-level configuration for reproducible AstroDust-Spec runs."""

    regime: Regime = "pah_emission"
    spectral_kind: SpectralKind = "emission"
    seed: int = 42
    grid: GridConfig = field(default_factory=GridConfig)
    literature_targets: list[str] = field(default_factory=lambda: ["NGC 7023", "Orion Bar"])
    preprocess: dict[str, Any] = field(default_factory=dict)
    peaks: dict[str, Any] = field(default_factory=dict)
    matching: dict[str, Any] = field(default_factory=dict)
    calibration: dict[str, Any] = field(default_factory=dict)
    robustness: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Any] = field(
        default_factory=lambda: {"dir": "outputs", "save_manifest": True}
    )

    def __post_init__(self) -> None:
        if self.regime not in ("pah_emission", "ice_absorption"):
            raise ValueError(f"Invalid regime: {self.regime!r}")
        if self.spectral_kind not in ("emission", "absorbance", "transmission"):
            raise ValueError(f"Invalid spectral_kind: {self.spectral_kind!r}")
        if self.seed < 0:
            raise ValueError("seed must be non-negative.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)


def load_config(path: str | Path) -> AstroDustConfig:
    """Load and validate an AstroDust-Spec YAML configuration file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration root must be a mapping, got {type(raw).__name__}.")

    grid_raw = raw.get("grid", {})
    if not isinstance(grid_raw, dict):
        raise ValueError("Configuration 'grid' section must be a mapping.")
    grid = GridConfig(**grid_raw)

    regime = cast(Regime, raw.get("regime", "pah_emission"))
    spectral_kind = cast(SpectralKind, raw.get("spectral_kind", "emission"))

    return AstroDustConfig(
        regime=regime,
        spectral_kind=spectral_kind,
        seed=int(raw.get("seed", 42)),
        grid=grid,
        literature_targets=list(raw.get("literature_targets", ["NGC 7023", "Orion Bar"])),
        preprocess=dict(raw.get("preprocess", {})),
        peaks=dict(raw.get("peaks", {})),
        matching=dict(raw.get("matching", {})),
        calibration=dict(raw.get("calibration", {})),
        robustness=dict(raw.get("robustness", {})),
        outputs=dict(raw.get("outputs", {"dir": "outputs", "save_manifest": True})),
    )
