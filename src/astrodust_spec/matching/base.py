"""Shared matcher protocols, preprocessed library cache, and band-overlap helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from astrodust_spec.peaks.detect import detect_peaks
from astrodust_spec.preprocess.pipeline import PreprocessPipeline
from astrodust_spec.preprocess.resample import conservative_rebin
from astrodust_spec.types import FloatArray, MatchResult, Peak, Spectrum


class Matcher(Protocol):
    """Protocol implemented by all spectral matching algorithms."""

    name: str

    def match(
        self,
        query: Spectrum,
        library: Sequence[Spectrum] | ReferenceLibraryCache,
    ) -> list[MatchResult]:
        """Rank all spectra in ``library`` against ``query`` and return MatchResults."""


def align_spectrum_to_grid(
    spectrum: Spectrum,
    target_axis: NDArray[np.float64],
) -> tuple[FloatArray, NDArray[np.bool_]]:
    """Return flux and valid mask aligned to ``target_axis`` (rebinning only if grids differ)."""
    if spectrum.axis.size == target_axis.size and np.allclose(
        spectrum.axis, target_axis, atol=1e-9
    ):
        mask = (
            spectrum.mask.copy()
            if spectrum.mask is not None
            else np.ones(target_axis.size, dtype=bool)
        )
        return spectrum.flux.copy(), mask

    flux, _, mask = conservative_rebin(
        spectrum.axis,
        spectrum.flux,
        target_axis,
        in_mask=spectrum.mask,
    )
    return flux, mask


def extract_band_overlap(
    obs_peaks: Sequence[Peak],
    ref_peaks: Sequence[Peak],
    *,
    tol: float = 0.25,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Return ``(matched_ref_bands, unmatched_ref_bands, unmatched_obs_bands)``."""
    matched_ref: list[float] = []
    unmatched_ref: list[float] = []
    used_obs: set[int] = set()

    for rp in ref_peaks:
        best_i: int | None = None
        best_dist = tol + 1.0
        for i, op in enumerate(obs_peaks):
            if i in used_obs:
                continue
            d = abs(op.position - rp.position)
            if d <= tol and d < best_dist:
                best_dist = d
                best_i = i
        if best_i is not None:
            used_obs.add(best_i)
            matched_ref.append(round(rp.position, 4))
        else:
            unmatched_ref.append(round(rp.position, 4))

    unmatched_obs = [
        round(op.position, 4) for i, op in enumerate(obs_peaks) if i not in used_obs
    ]
    return tuple(matched_ref), tuple(unmatched_ref), tuple(unmatched_obs)


def safe_detect_peaks(spectrum: Spectrum, *, min_snr: float = 3.0) -> list[Peak]:
    """Detect peaks with fallback to global max if spectrum is very short/noisy."""
    if spectrum.axis.size < 7:
        idx = int(np.argmax(spectrum.flux))
        return [
            Peak(
                position=float(spectrum.axis[idx]),
                fwhm=float(abs(spectrum.axis[1] - spectrum.axis[0])),
                area=float(np.trapezoid(np.maximum(spectrum.flux, 0.0), spectrum.axis)),
                amplitude=float(spectrum.flux[idx]),
                snr=10.0,
            )
        ]
    return detect_peaks(spectrum, min_snr=min_snr, min_agreement=1 / 3)


class ReferenceLibraryCache:
    """Caches preprocessed reference spectra and aligned matrix ``(M, N)`` by config hash."""

    def __init__(
        self,
        library: Sequence[Spectrum],
        *,
        pipeline: PreprocessPipeline | None = None,
        seed: int = 42,
        cache_dir: str | Path | None = None,
    ) -> None:
        if not library:
            raise ValueError("Reference library cannot be empty.")
        self.raw_library = list(library)
        self.pipeline = pipeline
        self.seed = seed
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._processed: list[Spectrum] | None = None
        self._matrix: FloatArray | None = None
        self._mask_matrix: NDArray[np.bool_] | None = None
        self._axis: FloatArray | None = None
        self._peaks_cache: dict[str, list[Peak]] = {}

    def cache_key(self) -> str:
        """Compute deterministic SHA-256 key combining raw spectra and pipeline config."""
        h = hashlib.sha256()
        for spec in self.raw_library:
            h.update(spec.name.encode("utf-8"))
            h.update(np.asarray(spec.axis, dtype=np.float64).tobytes())
            h.update(np.asarray(spec.flux, dtype=np.float64).tobytes())
        pipe_hash = self.pipeline.config_hash() if self.pipeline is not None else "raw"
        h.update(pipe_hash.encode("utf-8"))
        h.update(json.dumps({"seed": self.seed}).encode("utf-8"))
        return h.hexdigest()

    def get_processed(self) -> list[Spectrum]:
        """Return preprocessed reference spectra (from memory or disk cache)."""
        if self._processed is not None:
            return self._processed

        if self.pipeline is not None:
            processed = [self.pipeline.run(s, seed=self.seed) for s in self.raw_library]
        else:
            processed = list(self.raw_library)

        axis0 = np.sort(processed[0].axis)
        n_refs = len(processed)
        mat = np.empty((n_refs, axis0.size), dtype=np.float64)
        mask_mat = np.ones((n_refs, axis0.size), dtype=bool)
        for i, spec in enumerate(processed):
            fl, mk = align_spectrum_to_grid(spec, axis0)
            mat[i] = fl
            mask_mat[i] = mk

        self._processed = processed
        self._axis = axis0
        self._matrix = mat
        self._mask_matrix = mask_mat

        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            npz_path = self.cache_dir / f"lib_{self.cache_key()[:16]}.npz"
            np.savez_compressed(
                npz_path,
                axis=axis0,
                matrix=mat,
                mask_matrix=mask_mat,
                names=np.array([s.name for s in processed]),
            )
        return processed

    def get_matrix(self) -> tuple[FloatArray, FloatArray, NDArray[np.bool_]]:
        """Return ``(axis, matrix [M x N], mask_matrix [M x N])``."""
        if self._matrix is None or self._axis is None or self._mask_matrix is None:
            self.get_processed()
        assert self._axis is not None and self._matrix is not None and self._mask_matrix is not None
        return self._axis, self._matrix, self._mask_matrix

    def get_peaks(self, *, min_snr: float = 3.0) -> dict[str, list[Peak]]:
        """Return cached detected peaks per reference spectrum name."""
        if not self._peaks_cache:
            for spec in self.get_processed():
                self._peaks_cache[spec.name] = safe_detect_peaks(spec, min_snr=min_snr)
        return self._peaks_cache
