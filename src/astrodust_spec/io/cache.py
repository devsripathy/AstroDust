"""SHA-256 content cache and dataset provenance registry."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from astrodust_spec.manifest import sha256_bytes
from astrodust_spec.types import DataOrigin, ProvenanceRecord


class ContentCache:
    """Content-addressed disk cache with SHA-256 verification and provenance log."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.blobs_dir = self.cache_dir / "blobs"
        self.registry_path = self.cache_dir / "registry.json"
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self._registry: dict[str, dict[str, Any]] = self._load_registry()

    def _load_registry(self) -> dict[str, dict[str, Any]]:
        if not self.registry_path.is_file():
            return {}
        raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Corrupt provenance registry at {self.registry_path}.")
        return raw

    def _save_registry(self) -> None:
        self.registry_path.write_text(
            json.dumps(self._registry, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def _blob_path(self, digest: str) -> Path:
        return self.blobs_dir / digest[:2] / f"{digest}.bin"

    def put_bytes(
        self,
        key: str,
        payload: bytes,
        provenance: ProvenanceRecord,
    ) -> tuple[Path, ProvenanceRecord]:
        """Store payload by SHA-256 digest and record provenance."""
        digest = sha256_bytes(payload)
        if provenance.sha256 and provenance.sha256 != digest:
            raise ValueError(
                f"Provenance sha256 {provenance.sha256} does not match payload digest {digest}."
            )
        verified_prov = ProvenanceRecord(
            source_name=provenance.source_name,
            dataset_id=provenance.dataset_id,
            url=provenance.url,
            license=provenance.license,
            citation=provenance.citation,
            downloaded_utc=provenance.downloaded_utc,
            sha256=digest,
            origin=provenance.origin,
            notes=provenance.notes,
        )
        blob = self._blob_path(digest)
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(payload)

        entry = asdict(verified_prov)
        entry["blob_relpath"] = str(blob.relative_to(self.cache_dir).as_posix())
        self._registry[key] = entry
        self._save_registry()
        return blob, verified_prov

    def get_bytes(
        self,
        key: str,
        *,
        verify_checksum: bool = True,
    ) -> tuple[bytes, ProvenanceRecord] | None:
        """Retrieve cached payload and provenance for ``key``, verifying SHA-256."""
        entry = self._registry.get(key)
        if entry is None:
            return None

        blob = self.cache_dir / str(entry["blob_relpath"])
        if not blob.is_file():
            raise FileNotFoundError(f"Cached blob missing for key {key!r}: {blob}")

        payload = blob.read_bytes()
        expected_sha = str(entry["sha256"])
        if verify_checksum:
            actual_sha = sha256_bytes(payload)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Cache integrity check failed for {key!r}: "
                    f"expected {expected_sha}, got {actual_sha}."
                )

        origin_val: DataOrigin = entry.get("origin", "real")
        prov = ProvenanceRecord(
            source_name=str(entry["source_name"]),
            dataset_id=str(entry["dataset_id"]),
            url=str(entry["url"]),
            license=str(entry["license"]),
            citation=str(entry["citation"]),
            downloaded_utc=str(entry["downloaded_utc"]),
            sha256=expected_sha,
            origin=origin_val,
            notes=str(entry.get("notes", "")),
        )
        return payload, prov

    def has(self, key: str) -> bool:
        """Return True if ``key`` exists in the provenance registry."""
        return key in self._registry

    def list_provenance(self) -> dict[str, ProvenanceRecord]:
        """Return all registered provenance records keyed by cache key."""
        out: dict[str, ProvenanceRecord] = {}
        for key, entry in self._registry.items():
            origin_val: DataOrigin = entry.get("origin", "real")
            out[key] = ProvenanceRecord(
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
        return out
