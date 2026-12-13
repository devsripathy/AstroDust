"""Composable, YAML-serialisable preprocessing pipeline with config hashing."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import yaml

from astrodust_spec.config import AstroDustConfig
from astrodust_spec.manifest import set_global_seed, sha256_bytes
from astrodust_spec.preprocess.baseline import BaselineStep
from astrodust_spec.preprocess.denoise import DenoiseStep
from astrodust_spec.preprocess.mask import MaskStep, load_mask_windows
from astrodust_spec.preprocess.normalize import NormalizeStep
from astrodust_spec.preprocess.resample import ResampleStep
from astrodust_spec.types import Spectrum


class PreprocessStep(Protocol):
    """Protocol implemented by all composable preprocessing steps."""

    step_name: str
    enabled: bool

    def apply(self, spectrum: Spectrum, *, rng: np.random.Generator | None = None) -> Spectrum:
        """Transform ``spectrum`` and append a provenance entry to ``processing_history``."""

    def to_dict(self) -> dict[str, Any]:
        """Serialize step configuration to a JSON/YAML-compatible dictionary."""


_STEP_REGISTRY: dict[str, type[Any]] = {
    "mask": MaskStep,
    "resample": ResampleStep,
    "baseline": BaselineStep,
    "denoise": DenoiseStep,
    "normalize": NormalizeStep,
}


class PreprocessPipeline:
    """Ordered sequence of serialisable spectral preprocessing transforms."""

    def __init__(self, steps: Sequence[PreprocessStep]) -> None:
        self.steps: list[PreprocessStep] = list(steps)

    def run(self, spectrum: Spectrum, *, seed: int = 42) -> Spectrum:
        """Execute all steps sequentially and embed pipeline config hash in metadata."""
        rng = set_global_seed(seed)
        current = spectrum
        for step in self.steps:
            current = step.apply(current, rng=rng)
        current.metadata["pipeline_config_hash"] = self.config_hash()
        return current

    def config_hash(self) -> str:
        """Return deterministic SHA-256 hash of pipeline step sequence and parameters."""
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return sha256_bytes(payload)

    def to_dict(self) -> dict[str, Any]:
        """Serialize pipeline to a plain dictionary."""
        return {"steps": [step.to_dict() for step in self.steps]}

    def to_yaml(self, path: str | Path | None = None) -> str:
        """Serialize pipeline to YAML string (and optionally write to file)."""
        text = yaml.safe_dump(self.to_dict(), sort_keys=False)
        if path is not None:
            out = Path(path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PreprocessPipeline:
        """Reconstruct a PreprocessPipeline from serialized dictionary."""
        raw_steps = data.get("steps", [])
        if not isinstance(raw_steps, list):
            raise ValueError("Pipeline 'steps' must be a list.")
        steps: list[PreprocessStep] = []
        for entry in raw_steps:
            if not isinstance(entry, dict) or "step" not in entry:
                raise ValueError(f"Invalid serialized step entry: {entry!r}")
            step_type = str(entry["step"])
            if step_type not in _STEP_REGISTRY:
                raise ValueError(f"Unknown preprocessing step: {step_type!r}")
            steps.append(_STEP_REGISTRY[step_type].from_dict(entry))
        return cls(steps)

    @classmethod
    def from_yaml(cls, path_or_text: str | Path) -> PreprocessPipeline:
        """Load a PreprocessPipeline from a YAML file path or YAML text."""
        candidate = Path(path_or_text)
        text = (
            candidate.read_text(encoding="utf-8")
            if isinstance(path_or_text, Path) or candidate.is_file()
            else str(path_or_text)
        )
        raw = yaml.safe_load(text) or {}
        if not isinstance(raw, dict):
            raise ValueError("Pipeline YAML root must be a mapping.")
        return cls.from_dict(raw)

    @classmethod
    def from_config(cls, cfg: AstroDustConfig, *, for_matching: bool = False) -> PreprocessPipeline:
        """Build a PreprocessPipeline from an AstroDustConfig object.

        When ``for_matching=True`` and ``preprocess.denoise.skip_for_matching`` is enabled,
        the denoising step is bypassed so smoothing-induced broadening does not bias
        shift/broadening matching.
        """
        prep = cfg.preprocess
        steps: list[PreprocessStep] = []

        mask_file = prep.get("mask_file")
        if mask_file:
            windows = load_mask_windows(mask_file)
            steps.append(MaskStep(windows=windows, enabled=True))

        res_cfg = dict(prep.get("resample", {}))
        if res_cfg or prep:
            steps.append(
                ResampleStep(
                    axis_unit=cfg.grid.axis_unit,
                    min_value=cfg.grid.min_value,
                    max_value=cfg.grid.max_value,
                    num_points=cfg.grid.num_points,
                    flux_unit=cfg.grid.flux_unit,
                    enabled=bool(res_cfg.get("enabled", True)),
                )
            )

        base_cfg = dict(prep.get("baseline", {}))
        if base_cfg:
            skip_keys = ("enabled", "method", "uncertainty_mode", "n_mc")
            base_params = {k: v for k, v in base_cfg.items() if k not in skip_keys}
            steps.append(
                BaselineStep(
                    method=base_cfg.get("method", "arpls"),
                    params=base_params,
                    uncertainty_mode=base_cfg.get("uncertainty_mode", "mc"),
                    n_mc=int(base_cfg.get("n_mc", 40)),
                    enabled=bool(base_cfg.get("enabled", True)),
                )
            )

        den_cfg = dict(prep.get("denoise", {}))
        if den_cfg:
            den_enabled = bool(den_cfg.get("enabled", True))
            if for_matching and bool(den_cfg.get("skip_for_matching", False)):
                den_enabled = False
            steps.append(
                DenoiseStep(
                    method=den_cfg.get("method", "auto_benchmark"),
                    savgol_window=int(den_cfg.get("savgol_window", 7)),
                    savgol_polyorder=int(den_cfg.get("savgol_polyorder", 3)),
                    wavelet=str(den_cfg.get("wavelet", "haar")),
                    wavelet_level=int(den_cfg.get("wavelet_level", 3)),
                    uncertainty_mode=den_cfg.get("uncertainty_mode", "analytic"),
                    enabled=den_enabled,
                )
            )

        norm_cfg = dict(prep.get("normalize", {}))
        if norm_cfg:
            bw = norm_cfg.get("band_window", [7.40, 8.05])
            steps.append(
                NormalizeStep(
                    method=norm_cfg.get("method", "area"),
                    band_window=(float(bw[0]), float(bw[1])),
                    uncertainty_mode=norm_cfg.get("uncertainty_mode", "analytic"),
                    enabled=bool(norm_cfg.get("enabled", True)),
                )
            )

        return cls(steps)
