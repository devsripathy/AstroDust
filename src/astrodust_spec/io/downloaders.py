"""Cached public-archive downloaders and AIST SDBS local-import bridge."""

from __future__ import annotations

import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol
from urllib.request import Request, urlopen

from astrodust_spec.io.cache import ContentCache
from astrodust_spec.io.loaders import load_csv, load_fits, load_jcamp, load_spectrum
from astrodust_spec.manifest import sha256_bytes
from astrodust_spec.types import ProvenanceRecord, Regime, SpectralKind, Spectrum


class HttpTransport(Protocol):
    """Minimal HTTP transport abstraction enabling offline fixture testing."""

    def get_bytes(self, url: str) -> bytes:
        """Fetch raw response bytes for a public URL."""


class UrllibTransport:
    """Default standard-library HTTP transport with explicit timeout and User-Agent."""

    def __init__(self, timeout: float = 30.0) -> None:
        self.timeout = timeout

    def get_bytes(self, url: str) -> bytes:
        req = Request(url, headers={"User-Agent": "AstroDust-Spec/0.1 (research)"})
        with urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
            data: bytes = resp.read()
        return data


class BaseDownloader:
    """Base class handling SHA-256 caching and provenance registration."""

    source_name: str = ""
    license_name: str = ""
    citation: str = ""

    def __init__(
        self,
        cache: ContentCache,
        transport: HttpTransport | None = None,
    ) -> None:
        self.cache = cache
        self.transport: HttpTransport = transport or UrllibTransport()

    def _fetch_cached(
        self,
        cache_key: str,
        dataset_id: str,
        url: str,
        notes: str = "",
    ) -> tuple[bytes, ProvenanceRecord]:
        cached = self.cache.get_bytes(cache_key)
        if cached is not None:
            return cached

        payload = self.transport.get_bytes(url)
        prov = ProvenanceRecord(
            source_name=self.source_name,
            dataset_id=dataset_id,
            url=url,
            license=self.license_name,
            citation=self.citation,
            downloaded_utc=datetime.now(timezone.utc).isoformat(),
            sha256=sha256_bytes(payload),
            origin="real",
            notes=notes,
        )
        _, stored_prov = self.cache.put_bytes(cache_key, payload, prov)
        return payload, stored_prov

    @staticmethod
    def _parse_temp_bytes(
        payload: bytes,
        suffix: str,
        loader: Any,
        **loader_kwargs: Any,
    ) -> Spectrum:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(payload)
            tmp_path = Path(tmp.name)
        try:
            spec: Spectrum = loader(tmp_path, **loader_kwargs)
            return spec
        finally:
            tmp_path.unlink(missing_ok=True)


class PAHdbDownloader(BaseDownloader):
    """NASA Ames PAH IR Spectroscopic Database (PAHdb) spectral downloader."""

    source_name = "NASA Ames PAHdb"
    license_name = "NASA Ames PAHdb Terms of Use (public research/citation required)"
    citation = "Boersma et al. 2014, ApJS 211, 8; Bauschlicher et al. 2018, ApJS 234, 32"
    base_url = "https://www.astrochemistry.org/pahdb/theoretical/3.20/data"

    def fetch(self, uid: int | str, *, file_format: str = "csv") -> Spectrum:
        url = f"{self.base_url}/pahdb_{uid}.{file_format}"
        key = f"pahdb:{uid}:{file_format}"
        payload, prov = self._fetch_cached(key, dataset_id=str(uid), url=url)
        loader = load_fits if file_format == "fits" else load_csv
        return self._parse_temp_bytes(
            payload,
            suffix=f".{file_format}",
            loader=loader,
            spectral_kind="emission",
            regime="pah_emission",
            name=f"PAHdb_{uid}",
            provenance=prov,
        )


class NistWebBookDownloader(BaseDownloader):
    """NIST Chemistry WebBook IR JCAMP-DX spectrum downloader."""

    source_name = "NIST Chemistry WebBook"
    license_name = "NIST Standard Reference Data (public web access; attribution required)"
    citation = "Linstrom & Mallard (eds.), NIST Chemistry WebBook, NIST SRD 69"
    base_url = "https://webbook.nist.gov/cgi/cbook.cgi"

    def fetch(self, cas_or_id: str, *, index: int = 0) -> Spectrum:
        url = f"{self.base_url}?JCAMP={cas_or_id}&Index={index}&Type=IR"
        key = f"nist_ir:{cas_or_id}:{index}"
        payload, prov = self._fetch_cached(key, dataset_id=cas_or_id, url=url)
        return self._parse_temp_bytes(
            payload,
            suffix=".jdx",
            loader=load_jcamp,
            spectral_kind="absorbance",
            regime="pah_emission",
            name=f"NIST_{cas_or_id}",
            provenance=prov,
        )


class LidaDownloader(BaseDownloader):
    """Leiden Ice Database for Astrochemistry (LIDA) spectral downloader."""

    source_name = "Leiden Ice Database (LIDA)"
    license_name = "CC-BY 4.0 / LIDA Open Access"
    citation = "Rocha et al. 2022, A&A 668, A63"
    base_url = "https://icedb.strw.leidenuniv.nl/data"

    def fetch(self, spectrum_id: str) -> Spectrum:
        url = f"{self.base_url}/{spectrum_id}.txt"
        key = f"lida:{spectrum_id}"
        payload, prov = self._fetch_cached(key, dataset_id=spectrum_id, url=url)
        return self._parse_temp_bytes(
            payload,
            suffix=".txt",
            loader=load_csv,
            axis_unit="cm^-1",
            flux_unit="",
            spectral_kind="absorbance",
            regime="ice_absorption",
            name=f"LIDA_{spectrum_id}",
            provenance=prov,
        )


class IsoSwsDownloader(BaseDownloader):
    """ISO Short Wavelength Spectrometer (ISO-SWS) public atlas downloader."""

    source_name = "ISO-SWS Atlas"
    license_name = "ESA ISO Data Archive / Sloan et al. Public Atlas"
    citation = "Sloan et al. 2003, ApJS 147, 379"
    base_url = "https://users.physics.unc.edu/~gcsloan/library/sws"

    def fetch(self, target_id: str, *, file_format: str = "fits") -> Spectrum:
        url = f"{self.base_url}/{target_id}.{file_format}"
        key = f"iso_sws:{target_id}:{file_format}"
        payload, prov = self._fetch_cached(key, dataset_id=target_id, url=url)
        loader = load_fits if file_format == "fits" else load_csv
        return self._parse_temp_bytes(
            payload,
            suffix=f".{file_format}",
            loader=loader,
            spectral_kind="emission",
            regime="pah_emission",
            name=f"ISO_SWS_{target_id}",
            provenance=prov,
        )


class CassisDownloader(BaseDownloader):
    """Spitzer-IRS CASSIS spectral archive downloader."""

    source_name = "Spitzer-IRS CASSIS"
    license_name = "Cornell CASSIS Public Archive (Lebouteiller et al. citation required)"
    citation = "Lebouteiller et al. 2011, ApJS 196, 8"
    base_url = "https://cassis.sirtf.com/atlas/cgi/getspec.py"

    def fetch(self, aorkey: str, *, file_format: str = "fits") -> Spectrum:
        url = f"{self.base_url}?aorkey={aorkey}&format={file_format}"
        key = f"cassis:{aorkey}:{file_format}"
        payload, prov = self._fetch_cached(key, dataset_id=aorkey, url=url)
        loader = load_fits if file_format == "fits" else load_csv
        return self._parse_temp_bytes(
            payload,
            suffix=f".{file_format}",
            loader=loader,
            spectral_kind="emission",
            regime="pah_emission",
            name=f"CASSIS_{aorkey}",
            provenance=prov,
        )


class MastClientProtocol(Protocol):
    """Minimal protocol for injectable MAST observation downloaders."""

    def fetch_product_bytes(self, obs_id: str, product_filename: str) -> tuple[bytes, str]:
        """Return ``(payload_bytes, product_url)`` for a MAST observation product."""


class JwstMastDownloader:
    """JWST spectral downloader backed by optional ``astroquery.mast`` or injected client."""

    source_name = "JWST / MAST"
    license_name = "STScI MAST Public Archive (CC0 / JWST data acknowledgment)"
    citation = "STScI MAST Archive; JWST MIRI/NIRSpec Calibration Pipeline"

    def __init__(
        self,
        cache: ContentCache,
        mast_client: MastClientProtocol | None = None,
    ) -> None:
        self.cache = cache
        self.mast_client = mast_client

    def fetch(self, obs_id: str, product_filename: str) -> Spectrum:
        """Download or load from cache a JWST 1D spectral FITS product from MAST."""
        key = f"jwst_mast:{obs_id}:{product_filename}"
        cached = self.cache.get_bytes(key)
        if cached is not None:
            payload, prov = cached
        else:
            if self.mast_client is not None:
                payload, url = self.mast_client.fetch_product_bytes(obs_id, product_filename)
            else:
                try:
                    from astroquery.mast import Observations
                except ImportError as exc:
                    raise ImportError(
                        "astroquery is required for live JWST/MAST queries. "
                        "Install optional extra: pip install 'astrodust-spec[astro]'."
                    ) from exc

                obs_table = Observations.query_criteria(obs_id=obs_id, obs_collection="JWST")
                if len(obs_table) == 0:
                    raise ValueError(f"No JWST MAST observation found for obs_id={obs_id!r}.")
                products = Observations.get_product_list(obs_table)
                matching = products[products["productFilename"] == product_filename]
                if len(matching) == 0:
                    raise ValueError(
                        f"Product {product_filename!r} not found in MAST obs_id={obs_id!r}."
                    )
                with tempfile.TemporaryDirectory() as tmpdir:
                    manifest = Observations.download_products(matching[:1], download_dir=tmpdir)
                    local_file = Path(str(manifest["Local Path"][0]))
                    payload = local_file.read_bytes()
                    url = str(matching["dataURI"][0])

            prov = ProvenanceRecord(
                source_name=self.source_name,
                dataset_id=f"{obs_id}/{product_filename}",
                url=url,
                license=self.license_name,
                citation=self.citation,
                downloaded_utc=datetime.now(timezone.utc).isoformat(),
                sha256=sha256_bytes(payload),
                origin="real",
            )
            _, prov = self.cache.put_bytes(key, payload, prov)

        return BaseDownloader._parse_temp_bytes(
            payload,
            suffix=Path(product_filename).suffix or ".fits",
            loader=load_fits,
            spectral_kind="emission",
            regime="pah_emission",
            name=f"JWST_{obs_id}",
            provenance=prov,
        )


class AistSDBSLocalBridge:
    """Local-import-only bridge for AIST SDBS spectra (no automated web scraping)."""

    source_name = "AIST SDBS"
    license_name = "AIST SDBS Terms of Use (manual user download only; no redistribution)"
    citation = "National Institute of Advanced Industrial Science and Technology (AIST), SDBSWeb"

    def __init__(self, cache: ContentCache) -> None:
        self.cache = cache

    def download(self, sdbs_id: str) -> Spectrum:
        """Explicitly refuse automated downloads to respect AIST SDBS Terms of Use."""
        raise NotImplementedError(
            f"Automated download of SDBS-{sdbs_id} is disabled because AIST SDBS Terms of Use "
            "prohibit automated scraping. Download the spectrum manually in a browser and import "
            "it via AistSDBSLocalBridge.import_local_file(...)."
        )

    def import_local_file(
        self,
        local_path: str | Path,
        sdbs_id: str,
        *,
        disclaimer_acknowledged: bool = False,
        spectral_kind: SpectralKind = "absorbance",
        regime: Regime = "pah_emission",
        name: str | None = None,
    ) -> Spectrum:
        """Register and load a manually downloaded AIST SDBS spectral file with provenance."""
        if not disclaimer_acknowledged:
            raise ValueError(
                "You must pass disclaimer_acknowledged=True confirming manual retrieval "
                "under the AIST SDBS Terms of Use."
            )
        file_path = Path(local_path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Local AIST SDBS file not found: {file_path}")

        payload = file_path.read_bytes()
        prov = ProvenanceRecord(
            source_name=self.source_name,
            dataset_id=f"SDBS-{sdbs_id}",
            url=f"https://sdbs.db.aist.go.jp/sdbs/cgi-bin/direct_frame_top.cgi?sdbsno={sdbs_id}",
            license=self.license_name,
            citation=self.citation,
            downloaded_utc=datetime.now(timezone.utc).isoformat(),
            sha256=sha256_bytes(payload),
            origin="real",
            notes=f"Manually imported from {file_path.name}",
        )
        key = f"aist_sdbs:{sdbs_id}:{file_path.name}"
        self.cache.put_bytes(key, payload, prov)
        return load_spectrum(
            file_path,
            spectral_kind=spectral_kind,
            regime=regime,
            name=name or f"SDBS_{sdbs_id}",
            provenance=prov,
        )
