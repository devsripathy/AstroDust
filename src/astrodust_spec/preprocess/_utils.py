"""Internal shared helpers for preprocessing steps."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from astrodust_spec.types import Spectrum


def passthrough_disabled(
    spectrum: Spectrum,
    step_name: str,
    *,
    default_mask: NDArray[np.bool_] | None = None,
) -> Spectrum:
    """Clone a Spectrum while recording a disabled preprocessing step."""
    history = list(spectrum.processing_history)
    history.append({"step": step_name, "enabled": False})
    mask_out = (
        default_mask
        if default_mask is not None
        else (spectrum.mask.copy() if spectrum.mask is not None else None)
    )
    unc_out = spectrum.uncertainty.copy() if spectrum.uncertainty is not None else None
    return Spectrum(
        axis=spectrum.axis.copy(),
        flux=spectrum.flux.copy(),
        axis_unit=spectrum.axis_unit,
        flux_unit=spectrum.flux_unit,
        spectral_kind=spectrum.spectral_kind,
        regime=spectrum.regime,
        uncertainty=unc_out,
        mask=mask_out,
        name=spectrum.name,
        provenance=spectrum.provenance,
        processing_history=history,
        metadata=dict(spectrum.metadata),
    )
