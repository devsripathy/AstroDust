"""Spectral artefact and fine-structure line masking step."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from astrodust_spec.preprocess._utils import passthrough_disabled
from astrodust_spec.types import Spectrum


@dataclass(frozen=True)
class MaskWindow:
    """Spectral window to mask out (inclusive bounds in the spectrum's axis unit)."""

    name: str
    min_value: float
    max_value: float
    enabled: bool = True
    note: str = ""

    def __post_init__(self) -> None:
        if self.max_value < self.min_value:
            raise ValueError(
                f"MaskWindow {self.name!r} has max_value ({self.max_value}) < "
                f"min_value ({self.min_value})."
            )


def load_mask_windows(path: str | Path) -> list[MaskWindow]:
    """Load mask windows from a YAML config file (e.g., ``configs/masks_jwst_spitzer.yaml``)."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Mask configuration file not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict) or "masks" not in raw:
        raise ValueError(f"Mask file {cfg_path} must contain a top-level 'masks' list.")

    windows: list[MaskWindow] = []
    for entry in raw["masks"]:
        bounds = entry["range_um"] if "range_um" in entry else entry["range"]
        windows.append(
            MaskWindow(
                name=str(entry.get("name", "unnamed")),
                min_value=float(bounds[0]),
                max_value=float(bounds[1]),
                enabled=bool(entry.get("enabled", True)),
                note=str(entry.get("note", "")),
            )
        )
    return windows


class MaskStep:
    """Apply configured spectral masks to ``Spectrum.mask`` (True = valid channel)."""

    step_name = "mask"
    is_linear = True

    def __init__(
        self,
        windows: Sequence[MaskWindow | tuple[float, float]] = (),
        *,
        enabled: bool = True,
    ) -> None:
        self.enabled = enabled
        normalized: list[MaskWindow] = []
        for idx, win in enumerate(windows):
            if isinstance(win, MaskWindow):
                normalized.append(win)
            else:
                normalized.append(
                    MaskWindow(
                        name=f"window_{idx}",
                        min_value=float(win[0]),
                        max_value=float(win[1]),
                    )
                )
        self.windows = normalized

    def apply(self, spectrum: Spectrum, *, rng: np.random.Generator | None = None) -> Spectrum:
        """Return a new Spectrum with masked channels set to ``False`` in ``mask``."""
        _ = rng
        base_mask = (
            spectrum.mask.copy()
            if spectrum.mask is not None
            else np.ones(spectrum.axis.size, dtype=bool)
        )
        if not self.enabled:
            return passthrough_disabled(spectrum, self.step_name, default_mask=base_mask)

        masked_windows: list[str] = []
        for win in self.windows:
            if not win.enabled:
                continue
            in_win = (spectrum.axis >= win.min_value) & (spectrum.axis <= win.max_value)
            base_mask &= ~in_win
            masked_windows.append(win.name)

        n_masked = int(np.sum(~base_mask))
        if n_masked >= spectrum.axis.size - 1:
            raise ValueError("Masking removed almost all spectral channels (< 2 remaining).")

        history = list(spectrum.processing_history)
        history.append(
            {
                "step": self.step_name,
                "enabled": True,
                "windows": masked_windows,
                "masked_channels": n_masked,
            }
        )
        return Spectrum(
            axis=spectrum.axis.copy(),
            flux=spectrum.flux.copy(),
            axis_unit=spectrum.axis_unit,
            flux_unit=spectrum.flux_unit,
            spectral_kind=spectrum.spectral_kind,
            regime=spectrum.regime,
            uncertainty=spectrum.uncertainty.copy() if spectrum.uncertainty is not None else None,
            mask=base_mask,
            name=spectrum.name,
            provenance=spectrum.provenance,
            processing_history=history,
            metadata=dict(spectrum.metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step_name,
            "enabled": self.enabled,
            "windows": [asdict(w) for w in self.windows],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MaskStep:
        windows = [MaskWindow(**w) for w in data.get("windows", [])]
        return cls(windows=windows, enabled=bool(data.get("enabled", True)))
