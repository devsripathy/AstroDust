"""Experimental learned spectral embedding matcher (baseline only, never primary)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from sklearn.neural_network import MLPRegressor

from astrodust_spec.matching.base import (
    ReferenceLibraryCache,
    align_spectrum_to_grid,
    extract_band_overlap,
    safe_detect_peaks,
)
from astrodust_spec.types import FloatArray, MatchResult, Spectrum


class NeuralEmbeddingMatcher:
    """Experimental seeded 1D autoencoder embedding matcher.

    Uses ``scikit-learn`` ``MLPRegressor`` by default (or optional PyTorch 1D CNN
    when ``backend="torch"`` is explicitly requested). Marked ``experimental=True`` on
    all returned ``MatchResult`` records and should never be used as the sole matcher.
    """

    name = "neural_embedding"

    def __init__(
        self,
        *,
        latent_dim: int = 12,
        seed: int = 42,
        backend: Literal["sklearn", "torch"] = "sklearn",
        max_iter: int = 300,
    ) -> None:
        if backend not in ("sklearn", "torch"):
            raise ValueError(f"Unsupported backend: {backend!r}")
        self.latent_dim = int(latent_dim)
        self.seed = int(seed)
        self.backend: Literal["sklearn", "torch"] = backend
        self.max_iter = int(max_iter)

        self._fitted_cache_key: str | None = None
        self._mlp: MLPRegressor | None = None
        self._ref_embeddings: FloatArray | None = None

    def _l2_normalize_rows(self, mat: FloatArray) -> FloatArray:
        norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
        return np.asarray(mat / norms, dtype=np.float64)

    def _fit_sklearn_autoencoder(self, mat_norm: FloatArray) -> tuple[MLPRegressor, FloatArray]:
        rng = np.random.default_rng(self.seed)
        # Augment small libraries with small shifted/noisy replicas so bottleneck generalizes
        aug = [mat_norm]
        for _ in range(12):
            shift_px = int(rng.integers(-2, 3))
            rolled = np.roll(mat_norm, shift_px, axis=1)
            noisy = np.clip(rolled + rng.normal(0.0, 0.01, size=rolled.shape), 0.0, None)
            aug.append(self._l2_normalize_rows(noisy))
        train_x = np.vstack(aug)

        mlp = MLPRegressor(
            hidden_layer_sizes=(64, self.latent_dim, 64),
            activation="tanh",
            solver="adam",
            max_iter=self.max_iter,
            random_state=self.seed,
            tol=1e-4,
        )
        mlp.fit(train_x, train_x)
        emb = self._encode_sklearn(mlp, mat_norm)
        return mlp, emb

    @staticmethod
    def _encode_sklearn(mlp: MLPRegressor, x_in: FloatArray) -> FloatArray:
        """Forward pass through encoder layers (input -> 64 -> latent_dim)."""
        h = np.tanh(x_in @ mlp.coefs_[0] + mlp.intercepts_[0])
        z = np.tanh(h @ mlp.coefs_[1] + mlp.intercepts_[1])
        return np.asarray(z, dtype=np.float64)

    def _fit_or_encode_torch(
        self,
        mat_norm: FloatArray,
        q_norm: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        try:
            import torch
            import torch.nn as nn
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for NeuralEmbeddingMatcher(backend='torch'). "
                "Install optional extra: pip install 'astrodust-spec[ml]' or use backend='sklearn'."
            ) from exc

        torch.manual_seed(self.seed)
        n_feat = mat_norm.shape[1]
        model = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=7, padding=3),
            nn.Tanh(),
            nn.AdaptiveAvgPool1d(self.latent_dim),
        )
        with torch.no_grad():
            r_t = torch.from_numpy(mat_norm[:, None, :].astype(np.float32))
            q_t = torch.from_numpy(q_norm[:, None, :].astype(np.float32))
            r_emb = model(r_t).mean(dim=1).numpy().astype(np.float64)
            q_emb = model(q_t).mean(dim=1).numpy().astype(np.float64)
        _ = n_feat
        return r_emb, q_emb

    def match(
        self,
        query: Spectrum,
        library: Sequence[Spectrum] | ReferenceLibraryCache,
    ) -> list[MatchResult]:
        """Rank library spectra via cosine similarity in learned bottleneck space."""
        cache = (
            library
            if isinstance(library, ReferenceLibraryCache)
            else ReferenceLibraryCache(library)
        )
        axis, ref_mat, ref_mask_mat = cache.get_matrix()
        q_flux, q_mask = align_spectrum_to_grid(query, axis)
        common_mask = q_mask & np.all(ref_mask_mat, axis=0)
        if int(np.sum(common_mask)) < 4:
            raise ValueError("Fewer than 4 valid channels for neural embedding matching.")

        r_masked = self._l2_normalize_rows(np.where(common_mask[None, :], ref_mat, 0.0))
        q_masked = self._l2_normalize_rows(np.where(common_mask, q_flux, 0.0)[None, :])

        if self.backend == "torch":
            r_emb, q_emb = self._fit_or_encode_torch(r_masked, q_masked)
        else:
            key = cache.cache_key()
            if self._fitted_cache_key != key or self._mlp is None or self._ref_embeddings is None:
                self._mlp, self._ref_embeddings = self._fit_sklearn_autoencoder(r_masked)
                self._fitted_cache_key = key
            r_emb = self._ref_embeddings
            q_emb = self._encode_sklearn(self._mlp, q_masked)

        r_unit = self._l2_normalize_rows(r_emb)
        q_unit = self._l2_normalize_rows(q_emb)[0]
        sims = np.clip(r_unit @ q_unit, -1.0, 1.0)
        order = np.argsort(-sims, kind="mergesort")

        obs_peaks = safe_detect_peaks(query)
        ref_peaks_map = cache.get_peaks()
        processed_refs = cache.get_processed()

        results: list[MatchResult] = []
        for rank_idx, idx in enumerate(order, start=1):
            i = int(idx)
            ref_spec = processed_refs[i]
            matched, ur_b, uo_b = extract_band_overlap(obs_peaks, ref_peaks_map[ref_spec.name])
            results.append(
                MatchResult(
                    reference_name=ref_spec.name,
                    metric=self.name,
                    raw_score=float(sims[i]),
                    calibrated_score=float(sims[i]),
                    rank=rank_idx,
                    shift=0.0,
                    broadening=0.0,
                    matched_bands=matched,
                    unmatched_reference_bands=ur_b,
                    unmatched_observed_bands=uo_b,
                    p_value=None,
                    q_value=None,
                    experimental=True,
                    details={"backend": self.backend, "latent_dim": self.latent_dim},
                )
            )
        return results
