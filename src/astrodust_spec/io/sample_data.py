"""Offline bundled synthetic PAH sample library, observations, and functional-group priors."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import Any

from astrodust_spec.io.loaders import load_csv
from astrodust_spec.types import DataOrigin, ProvenanceRecord, Spectrum


def _data_root() -> Path:
    return Path(str(resources.files("astrodust_spec").joinpath("data")))


def load_functional_group_table() -> dict[str, Any]:
    """Load canonical mid-IR PAH functional-group band definitions."""
    path = _data_root() / "pah_functional_groups.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "bands" not in data:
        raise ValueError(f"Malformed functional-group table at {path}.")
    return data


def _load_provenance_map() -> dict[str, ProvenanceRecord]:
    prov_path = _data_root() / "provenance.json"
    raw = json.loads(prov_path.read_text(encoding="utf-8"))
    records: dict[str, ProvenanceRecord] = {}
    for key, entry in raw.items():
        origin_val: DataOrigin = entry.get("origin", "synthetic")
        records[key] = ProvenanceRecord(
            source_name=str(entry["source_name"]),
            dataset_id=str(entry["dataset_id"]),
            url=str(entry["url"]),
            license=str(entry["license"]),
            citation=str(entry["citation"]),
            downloaded_utc=str(entry["downloaded_utc"]),
            sha256=str(entry["sha256"]),
            origin=origin_val,
            notes=str(entry.get("notes", "")),
        )
    return records


def load_bundled_sample_library() -> list[Spectrum]:
    """Load the bundled synthetic PAH reference library (offline, redistributable)."""
    root = _data_root()
    prov_map = _load_provenance_map()
    ref_dir = root / "references"
    spectra: list[Spectrum] = []
    for csv_path in sorted(ref_dir.glob("*.csv")):
        key = f"references/{csv_path.name}"
        prov = prov_map.get(key)
        spec = load_csv(
            csv_path,
            spectral_kind="emission",
            regime="pah_emission",
            name=csv_path.stem,
            provenance=prov,
        )
        spectra.append(spec)
    return spectra


def load_bundled_observations() -> list[Spectrum]:
    """Load bundled synthetic NGC 7023-like and Orion Bar-like PAH emission observations."""
    root = _data_root()
    prov_map = _load_provenance_map()
    obs_dir = root / "observations"
    spectra: list[Spectrum] = []
    for csv_path in sorted(obs_dir.glob("*.csv")):
        key = f"observations/{csv_path.name}"
        prov = prov_map.get(key)
        spec = load_csv(
            csv_path,
            spectral_kind="emission",
            regime="pah_emission",
            name=csv_path.stem,
            provenance=prov,
        )
        spectra.append(spec)
    return spectra
