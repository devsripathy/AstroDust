"""Common matcher comparison harness reporting Top-1, Top-3, MRR, and runtime."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

from astrodust_spec.matching.base import Matcher, ReferenceLibraryCache
from astrodust_spec.types import Spectrum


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
    # Warm up library matrix and peak cache before per-matcher timing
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
        top1_hits = 0
        top3_hits = 0
        rr_sum = 0.0
        for q_spec, truth_name in queries:
            ranked = matcher.match(q_spec, cache)
            rank_pos = next(
                (r.rank for r in ranked if r.reference_name == truth_name),
                None,
            )
            if rank_pos is not None:
                if rank_pos == 1:
                    top1_hits += 1
                if rank_pos <= 3:
                    top3_hits += 1
                rr_sum += 1.0 / rank_pos
        elapsed = time.perf_counter() - t0
        rows.append(
            MatcherBenchmarkRow(
                matcher_name=matcher.name,
                top1_accuracy=top1_hits / n,
                top3_accuracy=top3_hits / n,
                mrr=rr_sum / n,
                runtime_sec=elapsed,
                n_queries=n,
                data_origin_note=origin_note,
            )
        )
    return rows


def format_comparison_table(rows: Sequence[MatcherBenchmarkRow]) -> str:
    """Format comparison rows into a single readable summary table."""
    note = rows[0].data_origin_note if rows else ""
    lines = [
        f"Matcher Comparison ({note})",
        f"{'Matcher':<18} | {'Top-1':>7} | {'Top-3':>7} | {'MRR':>7} | {'Time (s)':>8}",
        "-" * 58,
    ]
    for r in rows:
        lines.append(
            f"{r.matcher_name:<18} | {r.top1_accuracy:>7.3f} | "
            f"{r.top3_accuracy:>7.3f} | {r.mrr:>7.3f} | {r.runtime_sec:>8.4f}"
        )
    return "\n".join(lines)
