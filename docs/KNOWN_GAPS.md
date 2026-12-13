# Known Verification Gaps

This document tracks components that are implemented and covered by offline unit/fixture tests, but have not yet been verified against external live services or non-emission physical regimes.

## 1. Public Archive Downloaders (`src/astrodust_spec/io/downloaders.py`)

All remote archive downloaders were tested offline using recorded mock fixtures (`_MockTransport` and `_MockMastClient` in `tests/test_units_and_io.py`). **None have been executed against live remote endpoints in this environment.**

| Downloader | Target Service | Current Verification Status | Local Live Test |
| :--- | :--- | :--- | :--- |
| `PAHdbDownloader` | NASA Ames PAHdb | **Fixture-tested only; live endpoint unverified** | `tests/live/test_live_downloaders.py::test_live_pahdb` |
| `NistWebBookDownloader` | NIST Chemistry WebBook (IR JCAMP-DX) | **Fixture-tested only; live endpoint unverified** | `tests/live/test_live_downloaders.py::test_live_nist_webbook` |
| `LidaDownloader` | Leiden Ice Database (LIDA) | **Fixture-tested only; live endpoint unverified** | `tests/live/test_live_downloaders.py::test_live_lida` |
| `IsoSwsDownloader` | ISO-SWS Public Atlas | **Fixture-tested only; live endpoint unverified** | `tests/live/test_live_downloaders.py::test_live_iso_sws` |
| `CassisDownloader` | Spitzer-IRS CASSIS | **Fixture-tested only; live endpoint unverified** | `tests/live/test_live_downloaders.py::test_live_cassis` |
| `JwstMastDownloader` | JWST / STScI MAST (`astroquery`) | **Fixture-tested only; live endpoint unverified** (`astroquery` not installed in base venv) | `tests/live/test_live_downloaders.py::test_live_jwst_mast` |
| `AistSDBSLocalBridge` | AIST SDBS | **Local-import only** (automated download intentionally raises `NotImplementedError` due to SDBS Terms of Use) | N/A |

To run live network smoke tests locally (on a machine with unrestricted internet access and optional `astroquery` installed):

```bash
pytest tests/live -m network -v
```

## 2. Physical Regimes Beyond Mid-IR PAH Emission

- `ice_absorption` (`LIDA`, YSO absorption spectra) is supported by the schema and loaders, but matching and calibration benchmarks remain unvalidated outside mid-IR PAH emission (see [docs/LIMITATIONS.md](LIMITATIONS.md)).
