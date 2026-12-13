"""Local real-data ingestion, provenance registration, and calibrated matching smoke script.

Usage:
    python scripts/run_real_data_smoke.py --data-cache path/to/data_cache

Expected directory layout under ``--data-cache`` (unless overridden by ``--pahdb-dir``
and ``--obs-path``):
    data_cache/
      pahdb/          # Local PAHdb reference files (.csv, .tsv, .txt, .jdx, .fits)
      observations/   # One or more real astronomical spectra (.csv, .tsv, .fits, .jdx)
      cache_store/    # Auto-created SHA-256 ContentCache & registry.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from astrodust_spec.config import load_config
from astrodust_spec.evaluation.calibration import calibrate_match_results
from astrodust_spec.io.cache import ContentCache
from astrodust_spec.io.loaders import load_spectrum
from astrodust_spec.manifest import sha256_bytes
from astrodust_spec.matching.base import ReferenceLibraryCache
from astrodust_spec.matching.mixture import MixtureFitResult, MixtureMatcher
from astrodust_spec.matching.shift_broaden import ShiftBroadenMatcher
from astrodust_spec.matching.vector import VectorMatcher
from astrodust_spec.preprocess.pipeline import PreprocessPipeline
from astrodust_spec.types import MatchResult, ProvenanceRecord, Regime, SpectralKind, Spectrum

_SUPPORTED_SUFFIXES = {
    ".csv",
    ".tsv",
    ".txt",
    ".dat",
    ".ascii",
    ".fits",
    ".fit",
    ".fts",
    ".jdx",
    ".dx",
}


@dataclass(frozen=True)
class RealDataRunSummary:
    """Outputs returned by :func:`run_real_data_pipeline`."""

    observation: Spectrum
    library_size: int
    cosine_results: list[MatchResult]
    calibrated_shift_broaden: list[MatchResult]
    mixture_fit: MixtureFitResult


def _find_spectral_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {directory}")
    files = sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in _SUPPORTED_SUFFIXES
    )
    if not files:
        raise FileNotFoundError(
            f"No supported spectral files ({sorted(_SUPPORTED_SUFFIXES)}) found in {directory}."
        )
    return files


def _ingest_real_file(
    path: Path,
    cache: ContentCache,
    *,
    cache_key: str,
    source_name: str,
    license_str: str,
    citation: str,
    spectral_kind: SpectralKind,
    regime: Regime,
) -> Spectrum:
    """Read local file bytes, record SHA-256 + origin='real' in ContentCache, and load Spectrum."""
    payload = path.read_bytes()
    digest = sha256_bytes(payload)
    prov = ProvenanceRecord(
        source_name=source_name,
        dataset_id=path.stem,
        url=f"file://{path.resolve().as_posix()}",
        license=license_str,
        citation=citation,
        downloaded_utc=datetime.now(timezone.utc).isoformat(),
        sha256=digest,
        origin="real",
        notes=f"Ingested locally from {path.name}",
    )
    cache.put_bytes(cache_key, payload, prov)
    verified = cache.get_bytes(cache_key, verify_checksum=True)
    if verified is None or verified[1].origin != "real":
        raise RuntimeError(f"Failed to verify origin='real' cache entry for {cache_key!r}.")

    return load_spectrum(
        path,
        spectral_kind=spectral_kind,
        regime=regime,
        name=path.stem,
        provenance=verified[1],
    )


def run_real_data_pipeline(
    data_cache_dir: str | Path,
    *,
    pahdb_dir: str | Path | None = None,
    obs_path: str | Path | None = None,
    config_path: str | Path = "configs/default.yaml",
    n_null: int = 500,
    seed: int = 42,
    pahdb_license: str = "NASA Ames PAHdb Terms / Public Research Use",
    pahdb_citation: str = "Boersma et al. 2014, ApJS 211, 8; Bauschlicher et al. 2018",
    obs_source: str = "Local Astronomical Observation",
    obs_license: str = "Public Archive (ISO/Spitzer/MAST)",
    obs_citation: str = "Local real spectrum; verify mission archive citation.",
) -> RealDataRunSummary:
    """Ingest a local PAHdb subset and real observation with origin='real', match, and calibrate."""
    cache_root = Path(data_cache_dir)
    ref_dir = Path(pahdb_dir) if pahdb_dir is not None else cache_root / "pahdb"
    if obs_path is not None:
        resolved_obs = Path(obs_path)
    else:
        obs_candidates = _find_spectral_files(cache_root / "observations")
        resolved_obs = obs_candidates[0]

    if not resolved_obs.is_file():
        raise FileNotFoundError(f"Observation spectrum not found: {resolved_obs}")

    cfg = load_config(config_path)
    store = ContentCache(cache_root / "cache_store")

    ref_files = _find_spectral_files(ref_dir)
    references: list[Spectrum] = [
        _ingest_real_file(
            p,
            store,
            cache_key=f"real/pahdb/{p.name}",
            source_name="NASA Ames PAHdb (local subset)",
            license_str=pahdb_license,
            citation=pahdb_citation,
            spectral_kind=cfg.spectral_kind,
            regime=cfg.regime,
        )
        for p in ref_files
    ]
    observation = _ingest_real_file(
        resolved_obs,
        store,
        cache_key=f"real/observation/{resolved_obs.name}",
        source_name=obs_source,
        license_str=obs_license,
        citation=obs_citation,
        spectral_kind=cfg.spectral_kind,
        regime=cfg.regime,
    )

    for spec in [observation, *references]:
        if spec.provenance is None or spec.provenance.origin != "real":
            raise AssertionError(f"Expected origin='real' for {spec.name!r}.")

    # Avoid nonlinear wavelet broadening/distortion incompatibility with ShiftBroadenMatcher
    den_cfg = cfg.preprocess.get("denoise")
    if isinstance(den_cfg, dict) and den_cfg.get("method") in ("auto_benchmark", "wavelet"):
        den_cfg["skip_for_matching"] = True
    pipeline = PreprocessPipeline.from_config(cfg, for_matching=True)
    proc_obs = pipeline.run(observation, seed=seed)
    lib_cache = ReferenceLibraryCache(references, pipeline=pipeline, seed=seed)

    cos_matcher = VectorMatcher("cosine")
    cos_results = cos_matcher.match(proc_obs, lib_cache)

    m_cfg = cfg.matching
    sb_matcher = ShiftBroadenMatcher(
        shift_max=float(m_cfg.get("shift_max_um", 0.25)),
        shift_scale=float(m_cfg.get("shift_scale_um", 0.25)),
        shift_penalty=float(m_cfg.get("shift_penalty", 5e-4)),
        broaden_grid=tuple(float(x) for x in m_cfg.get("broaden_grid_um", [0.0, 0.04, 0.08])),
        broaden_scale=float(m_cfg.get("broaden_scale_um", 0.15)),
        broaden_penalty=float(m_cfg.get("broaden_penalty", 1e-5)),
    )
    sb_raw = sb_matcher.match(proc_obs, lib_cache)
    sb_calibrated = calibrate_match_results(
        proc_obs,
        lib_cache,
        sb_raw,
        sb_matcher,
        null_method="synthetic_peaks",
        n_null=n_null,
        fdr_method="by",
        fdr_alpha=float(cfg.calibration.get("fdr_alpha", 0.05)),
        fg_prior_weight=float(m_cfg.get("fg_prior_weight", 0.10)),
        preprocess_pipeline=None,  # Already preprocessed on common grid
        seed=seed,
    )

    mix_matcher = MixtureMatcher(l1_alpha=1e-3, n_bootstrap=50, seed=seed)
    mix_fit = mix_matcher.fit_mixture(proc_obs, lib_cache)

    return RealDataRunSummary(
        observation=proc_obs,
        library_size=len(references),
        cosine_results=cos_results,
        calibrated_shift_broaden=sb_calibrated,
        mixture_fit=mix_fit,
    )


def _format_report(summary: RealDataRunSummary) -> str:
    obs_origin = summary.observation.provenance.origin if summary.observation.provenance else "none"
    hdr = (
        f"{'Rank':>4} {'Reference':<22} {'Score':>7} {'Shift':>7} "
        f"{'Broad':>7} {'p_raw':>8} {'q_BY':>8} {'FG':>5} {'Sig':>5}"
    )
    lines = [
        f"Observation: {summary.observation.name} (origin={obs_origin})",
        f"Ingested PAHdb references: {summary.library_size} (all origin='real')",
        "",
        "Top calibrated ShiftBroadenMatcher results (null=synthetic_peaks, FDR=BY):",
        (
            "NOTE: Empirical p-values measure rarity under the null hypothesis, "
            "NOT posterior probability of presence."
        ),
        hdr,
    ]
    for r in summary.calibrated_shift_broaden[:10]:
        sig = "YES" if r.details.get("decision_raw") else "no"
        lines.append(
            f"{r.rank:4d} {r.reference_name:<22.22} {r.calibrated_score:7.4f} "
            f"{r.shift:+7.3f} {r.broadening:7.3f} "
            f"{(r.p_value or 1.0):8.4f} {(r.q_value or 1.0):8.4f} "
            f"{(r.fg_consistency or 0.0):5.2f} {sig:>5}"
        )

    lines.extend(
        [
            "",
            f"L1-NNLS Mixture fit: R^2={summary.mixture_fit.r2_score:.4f}, "
            f"cond(A)={summary.mixture_fit.condition_number:.2f}",
        ]
    )
    for name, w, lo, hi in zip(
        summary.mixture_fit.reference_names,
        summary.mixture_fit.normalized_weights,
        summary.mixture_fit.weight_ci95_low,
        summary.mixture_fit.weight_ci95_high,
        strict=True,
    ):
        if w > 1e-3:
            lines.append(f"  {name:<22}: weight={w:.3f} (bootstrap 95% CI [{lo:.3f}, {hi:.3f}])")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-cache", required=True, help="Local data_cache directory path.")
    parser.add_argument("--pahdb-dir", default=None, help="Directory with local PAHdb spectra.")
    parser.add_argument("--obs-path", default=None, help="Path to one real observation spectrum.")
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config file.")
    parser.add_argument("--n-null", type=int, default=500, help="Null Monte Carlo size.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    args = parser.parse_args(argv)

    summary = run_real_data_pipeline(
        args.data_cache,
        pahdb_dir=args.pahdb_dir,
        obs_path=args.obs_path,
        config_path=args.config,
        n_null=args.n_null,
        seed=args.seed,
    )
    print(_format_report(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
