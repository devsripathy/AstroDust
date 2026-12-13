"""Live network smoke tests for public spectral archive downloaders.

These tests are excluded from default offline runs and CI via ``-m 'not network'``.
Run locally on a networked machine with:
    pytest tests/live -m network -v
"""

from __future__ import annotations

from pathlib import Path

import pytest

from astrodust_spec.io import (
    CassisDownloader,
    ContentCache,
    IsoSwsDownloader,
    JwstMastDownloader,
    LidaDownloader,
    NistWebBookDownloader,
    PAHdbDownloader,
)

pytestmark = pytest.mark.network


def test_live_pahdb(tmp_path: Path) -> None:
    cache = ContentCache(tmp_path / "cache")
    spec = PAHdbDownloader(cache).fetch(18)
    assert spec.axis.size > 10
    assert spec.provenance is not None and spec.provenance.origin == "real"


def test_live_nist_webbook(tmp_path: Path) -> None:
    # Pyrene CAS 129-00-0
    cache = ContentCache(tmp_path / "cache")
    spec = NistWebBookDownloader(cache).fetch("129-00-0")
    assert spec.axis.size > 10
    assert spec.provenance is not None and spec.provenance.origin == "real"


def test_live_lida(tmp_path: Path) -> None:
    cache = ContentCache(tmp_path / "cache")
    spec = LidaDownloader(cache).fetch("1")
    assert spec.axis.size > 10
    assert spec.regime == "ice_absorption"


def test_live_iso_sws(tmp_path: Path) -> None:
    cache = ContentCache(tmp_path / "cache")
    spec = IsoSwsDownloader(cache).fetch("ngc7023")
    assert spec.axis.size > 10


def test_live_cassis(tmp_path: Path) -> None:
    cache = ContentCache(tmp_path / "cache")
    spec = CassisDownloader(cache).fetch("17741056")
    assert spec.axis.size > 10


def test_live_jwst_mast(tmp_path: Path) -> None:
    pytest.importorskip("astroquery.mast")
    cache = ContentCache(tmp_path / "cache")
    spec = JwstMastDownloader(cache).fetch(
        "jw01288-o001_t001_miri_ch1-short",
        "jw01288-o001_t001_miri_ch1-short_x1d.fits",
    )
    assert spec.axis.size > 10
