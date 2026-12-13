"""Smoke tests for package scaffold, regime-agnostic schema, manifest, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import astrodust_spec
from astrodust_spec import (
    AstroDustConfig,
    MatchResult,
    Peak,
    Spectrum,
    build_manifest,
    cli,
    load_config,
    set_global_seed,
)


def test_package_version() -> None:
    assert astrodust_spec.__version__ == "0.1.0"


def test_spectrum_valid_and_validation_errors() -> None:
    axis = np.linspace(3.0, 20.0, 100)
    flux = np.exp(-0.5 * ((axis - 7.7) / 0.2) ** 2)
    err = np.full_like(flux, 0.01)

    spec = Spectrum(
        axis=axis,
        flux=flux,
        axis_unit="um",
        flux_unit="W / (m2 * um)",
        spectral_kind="emission",
        regime="pah_emission",
        uncertainty=err,
        name="synthetic_pah",
    )
    assert spec.axis.size == 100
    assert spec.spectral_kind == "emission"
    assert spec.regime == "pah_emission"

    # Length mismatch
    with pytest.raises(ValueError, match="does not match flux length"):
        Spectrum(axis=axis, flux=flux[:-1])

    # Non-monotonic axis
    bad_axis = axis.copy()
    bad_axis[10] = bad_axis[9]
    with pytest.raises(ValueError, match="strictly monotonic"):
        Spectrum(axis=bad_axis, flux=flux)

    # NaN in flux
    bad_flux = flux.copy()
    bad_flux[5] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        Spectrum(axis=axis, flux=bad_flux)

    # Negative uncertainty
    bad_err = err.copy()
    bad_err[0] = -0.1
    with pytest.raises(ValueError, match="non-negative"):
        Spectrum(axis=axis, flux=flux, uncertainty=bad_err)

    # Invalid spectral_kind
    with pytest.raises(ValueError, match="spectral_kind"):
        Spectrum(axis=axis, flux=flux, spectral_kind="invalid")  # type: ignore[arg-type]

    # Invalid regime
    with pytest.raises(ValueError, match="regime"):
        Spectrum(axis=axis, flux=flux, regime="invalid")  # type: ignore[arg-type]

    # Mask shape mismatch
    with pytest.raises(ValueError, match="mask shape"):
        Spectrum(axis=axis, flux=flux, mask=np.ones(10, dtype=bool))


def test_config_validation_errors(tmp_path: Path) -> None:
    from astrodust_spec.config import GridConfig

    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")

    bad_root = tmp_path / "bad.yaml"
    bad_root.write_text("- not_a_mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_config(bad_root)

    with pytest.raises(ValueError, match="max_value"):
        GridConfig(min_value=10.0, max_value=5.0)
    with pytest.raises(ValueError, match="num_points"):
        GridConfig(num_points=5)
    with pytest.raises(ValueError, match="seed"):
        AstroDustConfig(seed=-1)


def test_default_config_is_pah_emission_focused() -> None:
    cfg = load_config(Path("configs/default.yaml"))
    assert cfg.regime == "pah_emission"
    assert cfg.spectral_kind == "emission"
    assert cfg.grid.axis_unit == "um"
    assert cfg.grid.min_value == pytest.approx(3.0)
    assert cfg.grid.max_value == pytest.approx(20.0)
    assert "NGC 7023" in cfg.literature_targets
    assert "Orion Bar" in cfg.literature_targets


def test_regime_agnostic_ice_absorption_schema_supported(tmp_path: Path) -> None:
    """Architecture supports ice_absorption/absorbance without refactoring."""
    ice_cfg_path = tmp_path / "ice.yaml"
    ice_cfg_path.write_text(
        "regime: ice_absorption\nspectral_kind: absorbance\nseed: 7\n",
        encoding="utf-8",
    )
    cfg = load_config(ice_cfg_path)
    assert isinstance(cfg, AstroDustConfig)
    assert cfg.regime == "ice_absorption"
    assert cfg.spectral_kind == "absorbance"

    spec = Spectrum(
        axis=np.linspace(2.5, 15.0, 50),
        flux=np.ones(50) * 0.2,
        axis_unit="um",
        flux_unit="",
        spectral_kind="absorbance",
        regime="ice_absorption",
        name="h2o_ice_placeholder",
    )
    assert spec.regime == "ice_absorption"


@pytest.mark.skip(
    reason=(
        "Ice absorption benchmark intentionally deferred; matchers are currently "
        "validated on mid-IR PAH emission features only (see docs/LIMITATIONS.md)."
    )
)
def test_ice_absorption_benchmark_placeholder() -> None:
    """Placeholder for future LIDA / YSO interstellar ice absorption validation."""
    raise NotImplementedError


def test_manifest_and_deterministic_seed(tmp_path: Path) -> None:
    sample = tmp_path / "sample.csv"
    sample.write_text("3.3,1.0\n6.2,2.0\n", encoding="utf-8")

    rng1 = set_global_seed(123)
    rng2 = set_global_seed(123)
    assert np.allclose(rng1.normal(size=5), rng2.normal(size=5))

    manifest = build_manifest(
        config_dict={"regime": "pah_emission", "seed": 123},
        seed=123,
        data_files={"sample": sample},
        notes="smoke test",
    )
    out = manifest.save_json(tmp_path / "manifest.json")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["seed"] == 123
    assert "sample" in loaded["data_hashes"]
    assert len(loaded["config_sha256"]) == 64


def test_dataclasses_and_cli_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    peak = Peak(position=6.22, fwhm=0.18, area=1.4, amplitude=7.2, snr=24.0)
    match = MatchResult(
        reference_name="coronene_cation",
        metric="cosine",
        raw_score=0.92,
        calibrated_score=0.92,
        rank=1,
        p_value=0.004,
        q_value=0.012,
    )
    assert peak.position == pytest.approx(6.22)
    assert match.rank == 1

    assert cli.main(["--version"]) == 0
    assert "astrodust-spec 0.1.0" in capsys.readouterr().out
    assert cli.main([]) == 0
    assert "usage: astrodust" in capsys.readouterr().out

    cfg_path = tmp_path / "cfg.yaml"
    out_dir = tmp_path / "run_out"
    cfg_path.write_text(
        f"regime: pah_emission\noutputs:\n  dir: '{out_dir.as_posix()}'\n  save_manifest: true\n",
        encoding="utf-8",
    )
    assert cli.main(["run", "--config", str(cfg_path)]) == 0
    assert (out_dir / "manifest.json").is_file()
    assert cli.main(["match", "--config", str(cfg_path)]) == 0
    assert cli.main(["robustness", "--config", str(cfg_path)]) == 0
    assert cli.main(["report", "--config", str(cfg_path)]) == 0
