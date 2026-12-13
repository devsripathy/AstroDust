"""Deterministic seeding and run provenance manifest utilities."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import random
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

CORE_TRACKED_PACKAGES = (
    "numpy",
    "scipy",
    "pandas",
    "astropy",
    "lmfit",
    "scikit-learn",
    "matplotlib",
    "pyyaml",
)


def set_global_seed(seed: int) -> np.random.Generator:
    """Set Python and NumPy RNG state deterministically and return a fresh Generator."""
    if seed < 0:
        raise ValueError("seed must be non-negative.")
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    return np.random.default_rng(seed)


def sha256_bytes(payload: bytes) -> str:
    """Compute hex SHA-256 digest of a byte buffer."""
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file using chunked reads."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {file_path}")
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_git_commit(repo_root: Path | None = None) -> str | None:
    """Return the current HEAD commit hash if inside a git repository, else None."""
    cwd = repo_root or Path.cwd()
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def collect_package_versions(
    packages: tuple[str, ...] = CORE_TRACKED_PACKAGES,
) -> dict[str, str]:
    """Return installed versions for tracked scientific dependencies."""
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


@dataclass(frozen=True)
class RunManifest:
    """Immutable provenance record emitted by every pipeline or benchmark execution."""

    created_utc: str
    seed: int
    config_sha256: str
    config: dict[str, Any]
    package_versions: dict[str, str]
    git_commit: str | None
    data_hashes: dict[str, str] = field(default_factory=dict)
    notes: str = ""

    def save_json(self, path: str | Path) -> Path:
        """Write manifest as formatted JSON, creating parent directories if needed."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True), encoding="utf-8")
        return out_path


def build_manifest(
    config_dict: dict[str, Any],
    seed: int,
    data_files: dict[str, str | Path] | None = None,
    notes: str = "",
) -> RunManifest:
    """Construct a RunManifest capturing config, versions, git commit, and input hashes."""
    canonical_cfg = json.dumps(config_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    data_hashes = {
        label: sha256_file(file_path) for label, file_path in (data_files or {}).items()
    }
    return RunManifest(
        created_utc=datetime.now(timezone.utc).isoformat(),
        seed=seed,
        config_sha256=sha256_bytes(canonical_cfg),
        config=config_dict,
        package_versions=collect_package_versions(),
        git_commit=get_git_commit(),
        data_hashes=data_hashes,
        notes=notes,
    )
