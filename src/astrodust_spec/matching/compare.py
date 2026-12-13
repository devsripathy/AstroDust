"""Common matcher comparison harness reporting Top-1, Top-3, MRR, CIs, and runtime."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from astrodust_spec.io.sample_data import load_bundled_sample_library
from astrodust_spec.matching.base import Matcher, ReferenceLibraryCache
from astrodust_spec.types import ProvenanceRecord, Spectrum


@dataclass(frozen=True)
class MatcherBenchmarkRow:
    """Comparison row for a single matcher evaluated on a common query/library suite."""

    matcher_name: str
    top1_accuracy: float
    top3_accuracy: float
    mrr: float
    runtime_sec: float
    n_queries: int
    data_origin_note: str
    top1_ci95_halfwidth: float = 0.0
    top3_ci95_halfwidth: float = 0.0
    mrr_ci95_halfwidth: float = 0.0


def _ci95_halfwidth(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return float(1.96 * np.std(values, ddof=1) / np.sqrt(len(values)))


def generate_synthetic_stress_library(
    n_entries: int = 54,
    *,
    seed: int = 42,
) -> list[Spectrum]:
    """Build a >=50-entry synthetic PAH library with near-isomer distractors (>0.95 cosine).

    Explicitly marked ``origin="synthetic"`` for algorithmic sanity checks only;
    never treat accuracy on this library as real-world validation.
    """
    if n_entries < 10:
        raise ValueError("n_entries must be at least 10.")

    base = load_bundled_sample_library()
    rng = np.random.default_rng(seed)
    axis = base[0].axis
    library = list(base)
    pah_bases = [s for s in base if "distractor" not in s.name]

    synth_prov = ProvenanceRecord(
        source_name="AstroDust-Spec Synthetic Stress Library",
        dataset_id="stress_54_synth",
        url="synthetic://astrodust_spec/stress_library",
        license="CC0-1.0 / MIT (Synthetic)",
        citation="Synthetic stress templates; sanity check only, not real validation.",
        downloaded_utc="2026-12-13T00:00:00+00:00",
        sha256="0" * 64,
        origin="synthetic",
        notes="Near-isomer distractors (>0.95 cosine) and band-ratio variants.",
    )

    idx = 0
    while len(library) < n_entries:
        parent = pah_bases[idx % len(pah_bases)]
        idx += 1
        if idx <= len(pah_bases) * 3:
            # Near-isomer distractor: >0.95 cosine similarity to parent template
            pert_shift = float(rng.uniform(-0.025, 0.025))
            shifted = np.interp(axis - pert_shift, axis, parent.flux, left=0.0, right=0.0)
            tilt = 1.0 + rng.uniform(-0.12, 0.12) * ((axis - 11.5) / 8.5)
            mix_partner = pah_bases[(idx + 1) % len(pah_bases)].flux
            alpha = float(rng.uniform(0.05, 0.16))
            flux = np.clip((1.0 - alpha) * shifted * tilt + alpha * mix_partner, 0.0, None)
            name = f"{parent.name}_isomer_{idx:02d}"
        else:
            # Broader synthetic PAH family member (random mixture of 2-3 templates + shift)
            w = rng.dirichlet(np.ones(len(pah_bases)) * 0.7)
            comb = sum(float(wi) * s.flux for wi, s in zip(w, pah_bases, strict=True))
            sh = float(rng.uniform(-0.06, 0.06))
            flux = np.clip(np.interp(axis - sh, axis, comb, left=0.0, right=0.0), 0.0, None)
            name = f"pah_variant_{idx:02d}_synth"

        library.append(
            Spectrum(
                axis=axis.copy(),
                flux=np.asarray(flux, dtype=np.float64),
                axis_unit=parent.axis_unit,
                flux_unit=parent.flux_unit,
                spectral_kind=parent.spectral_kind,
                regime=parent.regime,
                name=name,
                provenance=synth_prov,
            )
        )
    return library


def compare_matchers(
    queries: Sequence[tuple[Spectrum, str]],
    library: Sequence[Spectrum] | ReferenceLibraryCache,
    matchers: Sequence[Matcher],
) -> list[MatcherBenchmarkRow]:
    """Run every matcher on identical ``(query, true_reference_name)`` pairs.

    Any accuracy measured on synthetic libraries is explicitly labelled as a
    sanity check rather than real-world validation.
    """
    if not queries:
        raise ValueError("queries cannot be empty.")

    cache = (
        library
        if isinstance(library, ReferenceLibraryCache)
        else ReferenceLibraryCache(library)
    )
    cache.get_matrix()
    cache.get_peaks()

    origins = {
        s.provenance.origin if s.provenance is not None else "unknown"
        for s in [q for q, _ in queries] + cache.get_processed()
    }
    origin_note = (
        "SYNTHETIC_SANITY_CHECK_ONLY (not real-world validation)"
        if "synthetic" in origins
        else f"origins={sorted(origins)}"
    )

    rows: list[MatcherBenchmarkRow] = []
    n = len(queries)
    for matcher in matchers:
        t0 = time.perf_counter()
        top1_vals: list[float] = []
        top3_vals: list[float] = []
        rr_vals: list[float] = []
        for q_spec, truth_name in queries:
            ranked = matcher.match(q_spec, cache)
            rank_pos = next(
                (r.rank for r in ranked if r.reference_name == truth_name),
                None,
            )
            if rank_pos is not None:
                top1_vals.append(1.0 if rank_pos == 1 else 0.0)
                top3_vals.append(1.0 if rank_pos <= 3 else 0.0)
                rr_vals.append(1.0 / rank_pos)
            else:
                top1_vals.append(0.0)
                top3_vals.append(0.0)
                rr_vals.append(0.0)
        elapsed = time.perf_counter() - t0
        rows.append(
            MatcherBenchmarkRow(
                matcher_name=matcher.name,
                top1_accuracy=float(np.mean(top1_vals)),
                top3_accuracy=float(np.mean(top3_vals)),
                mrr=float(np.mean(rr_vals)),
                runtime_sec=elapsed,
                n_queries=n,
                data_origin_note=origin_note,
                top1_ci95_halfwidth=_ci95_halfwidth(top1_vals),
                top3_ci95_halfwidth=_ci95_halfwidth(top3_vals),
                mrr_ci95_halfwidth=_ci95_halfwidth(rr_vals),
            )
        )
    return rows


def format_comparison_table(rows: Sequence[MatcherBenchmarkRow]) -> str:
    """Format comparison rows with 95% CIs into a single readable summary table."""
    note = rows[0].data_origin_note if rows else ""
    lines = [
        f"Matcher Comparison ({note})",
        f"{'Matcher':<16} | {'Top-1 +/- 95%CI':>15} | {'Top-3 +/- 95%CI':>15} | "
        f"{'MRR +/- 95%CI':>15} | {'Time (s)':>8}",
        "-" * 79,
    ]
    for r in rows:
        t1 = f"{r.top1_accuracy:.3f}+/-{r.top1_ci95_halfwidth:.3f}"
        t3 = f"{r.top3_accuracy:.3f}+/-{r.top3_ci95_halfwidth:.3f}"
        mr = f"{r.mrr:.3f}+/-{r.mrr_ci95_halfwidth:.3f}"
        lines.append(
            f"{r.matcher_name:<16} | {t1:>15} | {t3:>15} | {mr:>15} | {r.runtime_sec:>8.4f}"
        )
    return "\n".join(lines)
