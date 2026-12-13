"""Hungarian peak-set matcher with position tolerance and unmatched strong-band penalty."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from astrodust_spec.matching.base import ReferenceLibraryCache, safe_detect_peaks
from astrodust_spec.types import MatchResult, Peak, Spectrum


def _peak_weights(peaks: Sequence[Peak]) -> np.ndarray:
    if not peaks:
        return np.array([], dtype=np.float64)
    raw = np.array([max(p.area, p.amplitude, 1e-12) for p in peaks], dtype=np.float64)
    total = float(np.sum(raw))
    return raw / total if total > 0 else np.full(len(peaks), 1.0 / len(peaks))


class PeakSetMatcher:
    """Optimal one-to-one peak assignment via Hungarian algorithm with strong-band penalties."""

    name = "peak_hungarian"

    def __init__(
        self,
        *,
        position_tol: float = 0.25,
        strong_band_rel_thresh: float = 0.15,
        unmatched_penalty: float = 0.50,
        min_snr: float = 3.0,
    ) -> None:
        if position_tol <= 0:
            raise ValueError("position_tol must be strictly positive.")
        self.position_tol = float(position_tol)
        self.strong_band_rel_thresh = float(strong_band_rel_thresh)
        self.unmatched_penalty = float(unmatched_penalty)
        self.min_snr = float(min_snr)

    def score_peak_sets(
        self,
        obs_peaks: Sequence[Peak],
        ref_peaks: Sequence[Peak],
    ) -> tuple[float, float, tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
        """Score two peak lists via linear_sum_assignment; returns (score, mean_shift, bands)."""
        if not obs_peaks or not ref_peaks:
            un_ref = tuple(round(p.position, 4) for p in ref_peaks)
            un_obs = tuple(round(p.position, 4) for p in obs_peaks)
            return -self.unmatched_penalty, 0.0, (), un_ref, un_obs

        w_obs = _peak_weights(obs_peaks)
        w_ref = _peak_weights(ref_peaks)
        n_obs = len(obs_peaks)
        n_ref = len(ref_peaks)

        # Maximize weighted proximity -> minimize cost = 1 - proximity_weight
        large_cost = 1e6
        cost = np.full((n_obs, n_ref), large_cost, dtype=np.float64)
        pair_score = np.zeros((n_obs, n_ref), dtype=np.float64)

        for i, op in enumerate(obs_peaks):
            for j, rp in enumerate(ref_peaks):
                dist = abs(op.position - rp.position)
                if dist <= self.position_tol:
                    prox = 1.0 - (dist / self.position_tol) ** 2
                    sc = float(np.sqrt(w_obs[i] * w_ref[j]) * prox)
                    pair_score[i, j] = sc
                    cost[i, j] = -sc

        row_ind, col_ind = linear_sum_assignment(cost)
        matched_obs: set[int] = set()
        matched_ref: set[int] = set()
        matched_bands: list[float] = []
        shifts: list[float] = []
        total_match_score = 0.0

        for r, c in zip(row_ind, col_ind, strict=True):
            if cost[r, c] < large_cost * 0.5:
                matched_obs.add(int(r))
                matched_ref.add(int(c))
                matched_bands.append(round(ref_peaks[c].position, 4))
                shifts.append(obs_peaks[r].position - ref_peaks[c].position)
                total_match_score += float(pair_score[r, c])

        unmatched_ref_bands = [
            round(rp.position, 4) for j, rp in enumerate(ref_peaks) if j not in matched_ref
        ]
        unmatched_obs_bands = [
            round(op.position, 4) for i, op in enumerate(obs_peaks) if i not in matched_obs
        ]

        strong_ref_pen = sum(
            float(w_ref[j])
            for j in range(n_ref)
            if j not in matched_ref and w_ref[j] >= self.strong_band_rel_thresh
        )
        strong_obs_pen = sum(
            float(w_obs[i])
            for i in range(n_obs)
            if i not in matched_obs and w_obs[i] >= self.strong_band_rel_thresh
        )
        penalty = self.unmatched_penalty * 0.5 * (strong_ref_pen + strong_obs_pen)
        final_score = total_match_score - penalty
        mean_shift = float(np.mean(shifts)) if shifts else 0.0
        return (
            final_score,
            mean_shift,
            tuple(matched_bands),
            tuple(unmatched_ref_bands),
            tuple(unmatched_obs_bands),
        )

    def match(
        self,
        query: Spectrum,
        library: Sequence[Spectrum] | ReferenceLibraryCache,
        *,
        query_peaks: Sequence[Peak] | None = None,
    ) -> list[MatchResult]:
        """Rank library spectra by Hungarian peak-set matching."""
        cache = (
            library
            if isinstance(library, ReferenceLibraryCache)
            else ReferenceLibraryCache(library)
        )
        obs_peaks = (
            list(query_peaks)
            if query_peaks is not None
            else safe_detect_peaks(query, min_snr=self.min_snr)
        )
        ref_peaks_map = cache.get_peaks(min_snr=self.min_snr)
        processed_refs = cache.get_processed()

        raw_records: list[
            tuple[float, float, tuple[float, ...], tuple[float, ...], tuple[float, ...], str]
        ] = []
        for ref_spec in processed_refs:
            sc, sh, m_b, ur_b, uo_b = self.score_peak_sets(obs_peaks, ref_peaks_map[ref_spec.name])
            raw_records.append((sc, sh, m_b, ur_b, uo_b, ref_spec.name))

        raw_records.sort(key=lambda item: item[0], reverse=True)
        return [
            MatchResult(
                reference_name=name,
                metric=self.name,
                raw_score=sc,
                calibrated_score=sc,
                rank=rank_idx,
                shift=sh,
                broadening=0.0,
                matched_bands=m_b,
                unmatched_reference_bands=ur_b,
                unmatched_observed_bands=uo_b,
                p_value=None,
                q_value=None,
            )
            for rank_idx, (sc, sh, m_b, ur_b, uo_b, name) in enumerate(raw_records, start=1)
        ]
