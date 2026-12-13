"""Tests for units/Jacobian conversions, loaders, SHA-256 cache, downloaders, and sample data."""

from __future__ import annotations

from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.io import fits

from astrodust_spec.io import (
    AistSDBSLocalBridge,
    CassisDownloader,
    ContentCache,
    IsoSwsDownloader,
    JwstMastDownloader,
    LidaDownloader,
    NistWebBookDownloader,
    PAHdbDownloader,
    classify_flux_unit,
    convert_flux_density,
    convert_spectral_axis,
    convert_spectrum_units,
    integrate_spectrum,
    load_bundled_observations,
    load_bundled_sample_library,
    load_csv,
    load_fits,
    load_functional_group_table,
    load_jcamp,
    load_spectrum,
)
from astrodust_spec.types import ProvenanceRecord, Spectrum

FIXTURES = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# Property tests for astropy units, Jacobians, and flux conservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 7, 42, 99])
def test_unit_round_trips_and_flux_conservation_nonuniform_grid(seed: int) -> None:
    """Verify round-trips and integrated flux conservation on non-uniform grids."""
    rng = np.random.default_rng(seed)
    # Construct a strictly increasing non-uniform grid over 3..20 um (dense enough for trapezoid)
    deltas = rng.uniform(0.002, 0.012, size=2400)
    lam = 3.0 + np.cumsum(deltas)
    lam = lam[lam <= 20.0]

    # Smooth multi-band emission spectrum vanishing near boundaries
    flux_lam = (
        1.2 * np.exp(-0.5 * ((lam - 6.22) / 0.14) ** 2)
        + 2.0 * np.exp(-0.5 * ((lam - 7.70) / 0.28) ** 2)
        + 0.9 * np.exp(-0.5 * ((lam - 11.23) / 0.16) ** 2)
    )
    unc_lam = 0.02 * flux_lam + 1e-4
    spec_lam = Spectrum(
        axis=lam,
        flux=flux_lam,
        axis_unit="um",
        flux_unit="W / (m2 * um)",
        spectral_kind="emission",
        regime="pah_emission",
        uncertainty=unc_lam,
        name=f"nonuniform_{seed}",
    )

    # Axis round-trip um -> cm^-1 -> Hz -> um
    wn = convert_spectral_axis(lam, "um", "cm^-1")
    hz = convert_spectral_axis(wn, "cm^-1", "Hz")
    lam_rt = convert_spectral_axis(hz, "Hz", "um")
    assert np.allclose(lam_rt, lam, rtol=1e-12)

    # Spectrum round-trip F_lambda -> F_nu (Jy) -> F_wavenumber -> F_lambda
    spec_jy = convert_spectrum_units(spec_lam, "um", "Jy")
    spec_wn = convert_spectrum_units(spec_jy, "cm^-1", "W / (m2 * cm^-1)")
    spec_rt = convert_spectrum_units(spec_wn, "um", "W / (m2 * um)")

    assert np.allclose(spec_rt.axis, spec_lam.axis, rtol=1e-11)
    assert np.allclose(spec_rt.flux, spec_lam.flux, rtol=1e-11)
    assert spec_rt.uncertainty is not None
    assert np.allclose(spec_rt.uncertainty, unc_lam, rtol=1e-11)

    # Integrated flux conservation across non-uniform wavelength <-> wavenumber <-> frequency grids
    int_lam = integrate_spectrum(spec_lam)
    int_wn = integrate_spectrum(spec_wn)
    assert int_wn == pytest.approx(int_lam, rel=2e-5)

    # Compare F_nu integrated over Hz with F_wavenumber (linear scaling: machine precision)
    spec_hz = convert_spectrum_units(spec_jy, "Hz", "W / (m2 * Hz)")
    int_hz = integrate_spectrum(spec_hz)
    assert int_hz == pytest.approx(int_wn, rel=1e-12)
    assert int_hz == pytest.approx(int_lam, rel=2e-5)


def test_surface_brightness_jacobian_and_absorbance_no_jacobian() -> None:
    lam = np.linspace(3.0, 15.0, 300)
    sb_mjy_sr = 10.0 * np.exp(-0.5 * ((lam - 7.7) / 0.3) ** 2) + 1.0
    spec_sb = Spectrum(
        axis=lam,
        flux=sb_mjy_sr,
        axis_unit="um",
        flux_unit="MJy / sr",
        spectral_kind="emission",
    )
    spec_sb_lam = convert_spectrum_units(spec_sb, "um", "W / (m2 * um * sr)")
    spec_sb_wn = convert_spectrum_units(spec_sb_lam, "cm^-1", "W / (m2 * cm^-1 * sr)")
    spec_sb_rt = convert_spectrum_units(spec_sb_wn, "um", "MJy / sr")
    assert np.allclose(spec_sb_rt.flux, sb_mjy_sr, rtol=1e-11)

    # Absorbance / optical depth is dimensionless: NO Jacobian applied on um <-> cm^-1
    tau = np.exp(-0.5 * ((lam - 6.0) / 0.2) ** 2)
    spec_abs = Spectrum(
        axis=lam,
        flux=tau,
        axis_unit="um",
        flux_unit="",
        spectral_kind="absorbance",
        regime="ice_absorption",
        uncertainty=np.full_like(tau, 0.01),
    )
    spec_abs_wn = convert_spectrum_units(spec_abs, "cm^-1")
    # Reversed order because sort_ascending=True
    assert np.allclose(spec_abs_wn.flux, tau[::-1], rtol=1e-14)
    assert spec_abs_wn.uncertainty is not None
    assert np.allclose(spec_abs_wn.uncertainty, 0.01)

    with pytest.raises(ValueError, match="dimensionless"):
        convert_spectrum_units(spec_abs, "cm^-1", "Jy")


def test_unit_error_cases() -> None:
    assert classify_flux_unit("") == ("dimensionless", False)
    with pytest.raises(ValueError, match="Unrecognized"):
        classify_flux_unit("not_a_real_unit")
    with pytest.raises(ValueError, match="Unsupported flux/intensity"):
        classify_flux_unit("m / s")
    with pytest.raises(ValueError, match="strictly positive"):
        convert_spectral_axis(np.array([0.0, 5.0]), "um", "cm^-1")
    with pytest.raises(ValueError, match="Incompatible spectral axis"):
        convert_spectral_axis(np.array([3.0, 5.0]), "um", "Jy")
    with pytest.raises(ValueError, match="surface brightness"):
        convert_flux_density(np.array([1.0, 2.0]), np.array([3.0, 5.0]), "um", "Jy", "MJy / sr")
    with pytest.raises(ValueError, match="dimensionless"):
        convert_flux_density(np.array([1.0, 2.0]), np.array([3.0, 5.0]), "um", "", "Jy")
    # At 10 um: 1 W/(m2*um) * (10 um)^2 -> 0.01 W/(m2*cm^-1)
    f_wn = convert_flux_density(
        np.array([1.0]), np.array([10.0]), "um", "W / (m2 * um)", "W / (m2 * cm^-1)"
    )
    expected_wn = ((1.0 * u.W / (u.m**2 * u.um)) * (10.0 * u.um) ** 2).to_value(
        u.W / (u.m**2 * u.cm**-1)
    )
    assert f_wn[0] == pytest.approx(expected_wn, rel=1e-12)
    assert f_wn[0] == pytest.approx(0.01, rel=1e-12)


# ---------------------------------------------------------------------------
# File loaders: CSV, FITS, JCAMP-DX
# ---------------------------------------------------------------------------


def test_load_csv_valid_and_malformed(tmp_path: Path) -> None:
    spec = load_spectrum(FIXTURES / "sample_pah.csv")
    assert spec.axis.size == 5
    assert spec.axis_unit == "um"
    assert spec.flux_unit == "W / (m2 * um)"
    assert spec.uncertainty is not None
    assert spec.uncertainty[0] == pytest.approx(0.01)

    # Headerless TSV
    tsv = tmp_path / "plain.tsv"
    tsv.write_text("3.0\t1.0\n4.0\t2.0\n", encoding="utf-8")
    spec_tsv = load_csv(tsv)
    assert spec_tsv.axis.tolist() == [3.0, 4.0]

    # Malformed cases
    empty = tmp_path / "empty.csv"
    empty.write_text("# comment only\n", encoding="utf-8")
    with pytest.raises(ValueError, match="at least 2 data rows"):
        load_csv(empty)

    bad_num = tmp_path / "bad.csv"
    bad_num.write_text("x,y\n3.0,1.0\n4.0,oops\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Non-numeric"):
        load_csv(bad_num)

    inconsistent = tmp_path / "inconsistent.csv"
    inconsistent.write_text("3.0,1.0\n4.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Inconsistent column count"):
        load_csv(inconsistent)

    with pytest.raises(ValueError, match="not found in headers"):
        load_csv(FIXTURES / "sample_pah.csv", flux_col="NONEXISTENT")

    with pytest.raises(FileNotFoundError):
        load_csv(tmp_path / "missing.csv")

    # Non-monotonic, duplicate x, and NaN axis errors
    non_mono = tmp_path / "non_mono.csv"
    non_mono.write_text("x,y\n3.0,1.0\n5.0,2.0\n4.0,1.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="strictly monotonic"):
        load_csv(non_mono)

    dup_x = tmp_path / "dup_x.csv"
    dup_x.write_text("x,y\n3.0,1.0\n3.0,2.0\n4.0,1.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="strictly monotonic"):
        load_csv(dup_x)

    nan_x = tmp_path / "nan_x.csv"
    nan_x.write_text("x,y\n3.0,1.0\nnan,2.0\n4.0,1.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="NaN or Inf"):
        load_csv(nan_x)

    # TSV with delimiter and named columns
    with pytest.raises(ValueError, match="out of range"):
        load_csv(tsv, axis_col=9)
    with pytest.raises(ValueError, match="no header row"):
        load_csv(tsv, axis_col="x")


def test_load_fits_bintable_and_wcs_1d_and_errors(tmp_path: Path) -> None:
    # BinTableHDU fixture
    tbl_path = tmp_path / "spec_table.fits"
    cols = fits.ColDefs(
        [
            fits.Column(name="WAVELENGTH", format="D", unit="um", array=np.array([3.3, 6.2, 7.7])),
            fits.Column(
                name="FLUX",
                format="D",
                unit="W / (m2 * um)",
                array=np.array([0.8, 1.2, 1.5]),
            ),
            fits.Column(
                name="ERR",
                format="D",
                unit="W / (m2 * um)",
                array=np.array([0.02, 0.02, 0.03]),
            ),
        ]
    )
    fits.BinTableHDU.from_columns(cols).writeto(tbl_path)
    spec_tbl = load_spectrum(tbl_path)
    assert spec_tbl.axis.tolist() == pytest.approx([3.3, 6.2, 7.7])
    assert spec_tbl.uncertainty is not None
    assert spec_tbl.flux_unit == "W / (m2 * um)"

    # 1D WCS PrimaryHDU fixture
    wcs_path = tmp_path / "spec_1d.fits"
    hdu = fits.PrimaryHDU(data=np.array([0.2, 0.5, 0.9, 0.4], dtype=np.float64))
    hdu.header["CRVAL1"] = 6.0
    hdu.header["CDELT1"] = 0.1
    hdu.header["CRPIX1"] = 1.0
    hdu.header["CUNIT1"] = "um"
    hdu.header["BUNIT"] = "Jy"
    hdu.writeto(wcs_path)
    spec_wcs = load_fits(wcs_path)
    assert spec_wcs.axis.tolist() == pytest.approx([6.0, 6.1, 6.2, 6.3])
    assert spec_wcs.flux_unit == "Jy"

    # Malformed FITS missing CRVAL1
    bad_fits = tmp_path / "bad.fits"
    fits.PrimaryHDU(data=np.array([1.0, 2.0])).writeto(bad_fits)
    with pytest.raises(ValueError, match="CRVAL1"):
        load_fits(bad_fits)

    not_fits = tmp_path / "corrupt.fits"
    not_fits.write_text("NOT A FITS FILE", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed FITS"):
        load_fits(not_fits)

    # Truncated FITS file
    trunc_fits = tmp_path / "truncated.fits"
    trunc_fits.write_bytes(tbl_path.read_bytes()[:400])
    with pytest.raises(ValueError, match="malformed FITS"):
        load_fits(trunc_fits)

    # Missing FITS file
    with pytest.raises(FileNotFoundError):
        load_fits(tmp_path / "missing.fits")

    # Missing recognizable columns in FITS table
    bad_cols_fits = tmp_path / "bad_cols.fits"
    fits.BinTableHDU.from_columns(
        [
            fits.Column(name="FOO", format="D", array=np.array([1.0, 2.0])),
            fits.Column(name="BAR", format="D", array=np.array([3.0, 4.0])),
        ]
    ).writeto(bad_cols_fits)
    with pytest.raises(ValueError, match="recognizable axis/flux"):
        load_fits(bad_cols_fits)
    with pytest.raises(ValueError, match="missing in"):
        load_fits(bad_cols_fits, axis_col="NOPE", flux_col="BAR")

    # Zero CDELT1 and 2D primary HDU error
    zero_cdelt = tmp_path / "zero_cdelt.fits"
    h_zero = fits.PrimaryHDU(data=np.array([1.0, 2.0]))
    h_zero.header["CRVAL1"] = 5.0
    h_zero.header["CDELT1"] = 0.0
    h_zero.writeto(zero_cdelt)
    with pytest.raises(ValueError, match="CDELT1"):
        load_fits(zero_cdelt)

    no_1d = tmp_path / "image_2d.fits"
    fits.PrimaryHDU(data=np.ones((2, 2))).writeto(no_1d)
    with pytest.raises(ValueError, match="No spectral table HDU"):
        load_fits(no_1d)


def test_load_jcamp_formats_and_errors(tmp_path: Path) -> None:
    s_affn = load_spectrum(FIXTURES / "sample_affn.jdx")
    assert s_affn.axis_unit == "cm^-1"
    assert s_affn.axis.tolist() == pytest.approx([1600.0, 1602.0, 1604.0, 1606.0, 1608.0, 1610.0])
    assert s_affn.flux.tolist() == pytest.approx([0.1, 0.25, 0.5, 0.42, 0.18, 0.09])

    s_comp = load_jcamp(FIXTURES / "sample_compressed.jdx")
    assert s_comp.axis_unit == "um"
    assert s_comp.flux.tolist() == pytest.approx([0.10, 0.25, 0.45, 0.65, 0.05])

    s_xyp = load_jcamp(FIXTURES / "sample_xypoints.jdx")
    assert s_xyp.axis.tolist() == pytest.approx([1000.0, 1200.0, 1400.0])
    assert s_xyp.flux.tolist() == pytest.approx([0.10, 0.45, 0.20])

    # Malformed NPOINTS mismatch
    bad_jdx = tmp_path / "bad_npoints.jdx"
    bad_jdx.write_text(
        "##TITLE=Bad\n##NPOINTS=10\n##XYDATA=(X++(Y..Y))\n100.0 1.0 2.0\n##END=\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="NPOINTS mismatch"):
        load_jcamp(bad_jdx)

    # Compressed negative SQZ/DIF tokens
    neg_jdx = tmp_path / "neg_comp.jdx"
    neg_jdx.write_text(
        "##TITLE=Neg\n##XUNITS=1/CM\n##YUNITS=ABSORBANCE\n"
        "##FIRSTX=1000.0\n##LASTX=1002.0\n##NPOINTS=3\n##DELTAX=1.0\n"
        "##XYDATA=(X++(Y..Y))\n1000.0 A0j5%0\n##END=\n",
        encoding="utf-8",
    )
    s_neg = load_jcamp(neg_jdx)
    assert s_neg.flux.tolist() == pytest.approx([10.0, -5.0, -5.0])

    # Missing XYDATA / empty JCAMP
    no_data_jdx = tmp_path / "empty.jdx"
    no_data_jdx.write_text("##TITLE=Empty\n##END=\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no XYDATA or XYPOINTS"):
        load_jcamp(no_data_jdx)

    empty_file_jdx = tmp_path / "blank.jdx"
    empty_file_jdx.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no XYDATA or XYPOINTS"):
        load_jcamp(empty_file_jdx)

    # Malformed JCAMP header without '='
    bad_hdr_jdx = tmp_path / "bad_hdr.jdx"
    bad_hdr_jdx.write_text("##TITLE_NO_EQUALS\n##END=\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JCAMP-DX header"):
        load_jcamp(bad_hdr_jdx)

    # Malformed XYPOINTS without comma
    bad_xyp_jdx = tmp_path / "bad_xyp.jdx"
    bad_xyp_jdx.write_text("##XYPOINTS=(XY..XY)\n1000.0 0.5\n##END=\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected X,Y pair"):
        load_jcamp(bad_xyp_jdx)

    # Malformed XYDATA single token or invalid compression character
    bad_xydata_jdx = tmp_path / "bad_xydata.jdx"
    bad_xydata_jdx.write_text("##XYDATA=(X++(Y..Y))\n1000.0\n##END=\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JCAMP-DX XYDATA"):
        load_jcamp(bad_xydata_jdx)

    bad_char_jdx = tmp_path / "bad_char.jdx"
    bad_char_jdx.write_text("##XYDATA=(X++(Y..Y))\n1000.0 A0?5\n##END=\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JCAMP-DX character"):
        load_jcamp(bad_char_jdx)

    # Missing file
    with pytest.raises(FileNotFoundError):
        load_jcamp(tmp_path / "missing.jdx")

    # Unsupported extension
    unknown = tmp_path / "spec.xyz"
    unknown.write_text("data", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported spectral file format"):
        load_spectrum(unknown)


# ---------------------------------------------------------------------------
# Cache, Provenance, Offline Downloaders, and Bundled Synthetic Data
# ---------------------------------------------------------------------------


def test_content_cache_and_tamper_detection(tmp_path: Path) -> None:
    cache = ContentCache(tmp_path / "cache")
    payload = b"wavelength_um,flux\n3.3,1.0\n6.2,1.2\n"
    prov = ProvenanceRecord(
        source_name="TestSource",
        dataset_id="ds1",
        url="https://example.org/ds1.csv",
        license="CC0",
        citation="Test 2026",
        downloaded_utc="2026-12-13T00:00:00+00:00",
        sha256="",
        origin="real",
    )
    blob_path, stored = cache.put_bytes("test:ds1", payload, prov)
    assert cache.has("test:ds1")
    got_payload, got_prov = cache.get_bytes("test:ds1") or (b"", prov)
    assert got_payload == payload
    assert got_prov.sha256 == stored.sha256
    assert got_prov.origin == "real"
    assert "test:ds1" in cache.list_provenance()

    # Corrupt cached file on disk -> must raise ValueError, never silently return
    blob_path.write_bytes(b"corrupted bytes")
    with pytest.raises(ValueError, match="integrity check failed"):
        cache.get_bytes("test:ds1")

    # Missing blob file -> FileNotFoundError
    blob_path.unlink()
    with pytest.raises(FileNotFoundError, match="Cached blob missing"):
        cache.get_bytes("test:ds1")

    # Mismatched sha256 on put_bytes -> ValueError
    bad_prov = ProvenanceRecord(
        source_name="TestSource",
        dataset_id="ds2",
        url="https://example.org/ds2.csv",
        license="CC0",
        citation="Test 2026",
        downloaded_utc="2026-12-13T00:00:00+00:00",
        sha256="0" * 64,
        origin="real",
    )
    with pytest.raises(ValueError, match="does not match payload digest"):
        cache.put_bytes("test:ds2", payload, bad_prov)

    # Corrupt registry.json -> ValueError
    bad_cache_dir = tmp_path / "bad_cache"
    bad_cache_dir.mkdir()
    (bad_cache_dir / "registry.json").write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt provenance registry"):
        ContentCache(bad_cache_dir)


class _MockTransport:
    def __init__(self, payloads: dict[str, bytes]) -> None:
        self.payloads = payloads
        self.calls: list[str] = []

    def get_bytes(self, url: str) -> bytes:
        self.calls.append(url)
        for key, blob in self.payloads.items():
            if key in url:
                return blob
        raise KeyError(f"No mock fixture for URL: {url}")


class _MockMastClient:
    def __init__(self, fits_bytes: bytes) -> None:
        self.fits_bytes = fits_bytes
        self.calls = 0

    def fetch_product_bytes(self, obs_id: str, product_filename: str) -> tuple[bytes, str]:
        self.calls += 1
        return self.fits_bytes, f"mast://JWST/{obs_id}/{product_filename}"


def test_downloaders_offline_fixtures_and_sdbs_bridge(tmp_path: Path) -> None:
    cache = ContentCache(tmp_path / "cache")
    csv_bytes = (FIXTURES / "sample_pah.csv").read_bytes()
    jdx_bytes = (FIXTURES / "sample_affn.jdx").read_bytes()

    # Build tiny FITS bytes for ISO/CASSIS/JWST mock transport
    fits_tmp = tmp_path / "fixture.fits"
    cols = fits.ColDefs(
        [
            fits.Column(
                name="WAVELENGTH", format="D", unit="um", array=np.array([5.0, 10.0, 15.0])
            ),
            fits.Column(name="FLUX", format="D", unit="Jy", array=np.array([1.2, 2.5, 0.9])),
        ]
    )
    fits.BinTableHDU.from_columns(cols).writeto(fits_tmp)
    fits_bytes = fits_tmp.read_bytes()

    transport = _MockTransport(
        {
            "pahdb": csv_bytes,
            "webbook.nist.gov": jdx_bytes,
            "icedb": b"2000.0,0.1\n3000.0,0.8\n",
            "sws": fits_bytes,
            "cassis": fits_bytes,
        }
    )

    s_pah = PAHdbDownloader(cache, transport=transport).fetch(18)
    s_nist = NistWebBookDownloader(cache, transport=transport).fetch("129-00-0")
    s_lida = LidaDownloader(cache, transport=transport).fetch("h2o_15K")
    s_iso = IsoSwsDownloader(cache, transport=transport).fetch("ngc7023")
    s_cassis = CassisDownloader(cache, transport=transport).fetch("123456")

    assert s_pah.provenance is not None and s_pah.provenance.source_name == "NASA Ames PAHdb"
    assert s_nist.axis_unit == "cm^-1"
    assert s_lida.regime == "ice_absorption" and s_lida.spectral_kind == "absorbance"
    assert s_iso.flux_unit == "Jy"
    assert s_cassis.provenance is not None and "Lebouteiller" in s_cassis.provenance.citation

    # Second call must hit cache without calling transport again
    prev_calls = len(transport.calls)
    _ = PAHdbDownloader(cache, transport=transport).fetch(18)
    assert len(transport.calls) == prev_calls

    # JWST MAST mock + missing astroquery fallback check
    mast_mock = _MockMastClient(fits_bytes)
    s_jwst = JwstMastDownloader(cache, mast_client=mast_mock).fetch("jw01288", "spec_x1d.fits")
    assert s_jwst.name == "JWST_jw01288"
    assert mast_mock.calls == 1
    _ = JwstMastDownloader(cache, mast_client=mast_mock).fetch("jw01288", "spec_x1d.fits")
    assert mast_mock.calls == 1  # served from cache

    with pytest.raises(ImportError, match="astroquery"):
        JwstMastDownloader(cache, mast_client=None).fetch("jw_uncached", "other_x1d.fits")

    # AIST SDBS local-import-only bridge
    sdbs = AistSDBSLocalBridge(cache)
    with pytest.raises(NotImplementedError, match="Terms of Use"):
        sdbs.download("1001")
    with pytest.raises(ValueError, match="disclaimer_acknowledged=True"):
        sdbs.import_local_file(FIXTURES / "sample_affn.jdx", "1001", disclaimer_acknowledged=False)

    s_sdbs = sdbs.import_local_file(
        FIXTURES / "sample_affn.jdx", "1001", disclaimer_acknowledged=True
    )
    assert s_sdbs.provenance is not None
    assert s_sdbs.provenance.source_name == "AIST SDBS"
    assert s_sdbs.provenance.origin == "real"


def test_bundled_offline_sample_data_and_provenance() -> None:
    refs = load_bundled_sample_library()
    obs = load_bundled_observations()
    fg = load_functional_group_table()

    assert len(refs) == 6
    assert len(obs) == 2
    assert {s.name for s in obs} == {"ngc7023_like_synth", "orion_bar_like_synth"}
    assert len(fg["bands"]) == 9

    for spec in [*refs, *obs]:
        assert spec.spectral_kind == "emission"
        assert spec.regime == "pah_emission"
        assert spec.uncertainty is not None
        assert spec.provenance is not None
        assert spec.provenance.origin == "synthetic"
        assert len(spec.provenance.sha256) == 64
