# AstroDust-Spec

Calibrated, falsifiable infrared spectral analysis for organic molecules (prioritising mid-IR PAH emission across $3\text{--}20\ \mu\text{m}$, with regime-agnostic support for future ice absorption studies) compared against astronomical observations (ISO-SWS, Spitzer-IRS, JWST).

> **Project Status:** Stage 1 (First principles, package scaffold, configuration, provenance manifest, and smoke tests).

## Design Principles

1. **Evidence, not bare identification:** Every match reports calibrated empirical $p$-values, FDR-controlled $q$-values, shift/broadening diagnostics, and matched vs. unmatched bands.
2. **Physical regime awareness:** Tolerates and explicitly reports systematic anharmonic shifts and broadening between lab/DFT spectra and astronomical emission.
3. **Falsifiability:** Every algorithmic choice is backed by quantitative benchmarks (flux conservation, SNR-vs.-distortion, mixture ground-truth recovery, and robustness breaking-point curves).

See [docs/METHODOLOGY.md](docs/METHODOLOGY.md) and [docs/LIMITATIONS.md](docs/LIMITATIONS.md) for details.

## Installation (Development)

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
.venv\Scripts\activate
pip install -e ".[dev]"
```

> **Proxy-only workaround:** If your environment sits behind an HTTPS inspection proxy where `pip`'s isolated build subprocess cannot reach PyPI certificates, pre-install build tools and disable build isolation:
> ```bash
> pip install setuptools wheel
> pip install --no-build-isolation -e ".[dev]"
> ```

## Quick Verification

```bash
ruff check src tests
mypy src
pytest
```
"# AstroDust" 
