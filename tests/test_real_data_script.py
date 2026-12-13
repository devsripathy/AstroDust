"""Tests for the local real-data ingestion and calibrated matching smoke script."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from astrodust_spec.io.sample_data import (
    load_bundled_observations,
    load_bundled_sample_library,
)


def _load_script_module():
    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "run_real_data_smoke.py"
    )
    spec = importlib.util.spec_from_file_location("run_real_data_smoke", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_csv(path: Path, axis: object, flux: object) -> None:
    lines = ["wavelength_um,flux"]
    for x, y in zip(axis, flux, strict=True):  # type: ignore[arg-type]
        lines.append(f"{float(x):.6f},{float(y):.8e}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_real_data_smoke_script_ingests_with_origin_real(tmp_path: Path) -> None:
    mod = _load_script_module()
    cache_root = tmp_path / "data_cache"
    pahdb_dir = cache_root / "pahdb"
    obs_dir = cache_root / "observations"
    pahdb_dir.mkdir(parents=True)
    obs_dir.mkdir(parents=True)

    refs = load_bundled_sample_library()[:4]
    obs = load_bundled_observations()[0]
    for r in refs:
        _write_csv(pahdb_dir / f"{r.name}.csv", r.axis, r.flux)
    obs_file = obs_dir / f"{obs.name}.csv"
    _write_csv(obs_file, obs.axis, obs.flux)

    rc = mod.main(
        [
            "--data-cache",
            str(cache_root),
            "--n-null",
            "19",
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    registry = cache_root / "cache_store" / "registry.json"
    assert registry.is_file()
    reg_text = registry.read_text(encoding="utf-8")
    assert '"origin": "real"' in reg_text

    summary = mod.run_real_data_pipeline(cache_root, n_null=19, seed=42)
    assert summary.library_size == 4
    assert summary.observation.provenance is not None
    assert summary.observation.provenance.origin == "real"
    assert len(summary.calibrated_shift_broaden) == 4
    assert summary.calibrated_shift_broaden[0].p_value is not None
    assert summary.calibrated_shift_broaden[0].q_value is not None
    assert summary.calibrated_shift_broaden[0].details["null_method"] == "synthetic_peaks"
