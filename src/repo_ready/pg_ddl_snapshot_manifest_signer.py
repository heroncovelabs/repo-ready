"""Build deterministic SHA-256 manifests for point-in-time database exports.

Pure standard library.  :func:`buildSnapshotManifest` takes the files of one
point-in-time export as a mapping of relative POSIX path to bytes and returns
a :class:`SnapshotManifest` in which every file is recorded with its size and
SHA-256 digest.  Each file is classified as:

``export``
    A database export, recognised by its suffix (see ``EXPORT_SUFFIXES``),
    e.g. ``db/schema.sql`` or ``db/full.dump``.
``sidecar``
    A file named after an export plus a further suffix, e.g.
    ``db/schema.sql.toc`` or ``db/schema.sql.meta.json``.  Its ``export``
    field names that export.  When several exports match, the longest one
    wins.

Any other file is rejected, as are absolute or non-normalised paths, non-bytes
contents, a manifest without exports and a ``captured_at`` that is not a UTC
timestamp of the form ``YYYY-MM-DDTHH:MM:SSZ``.  ``visibility`` records
whether the export belongs to a ``"public repo"`` or a ``"private repo"``.

Entries are sorted by path and :meth:`SnapshotManifest.to_json` emits
canonical JSON (sorted keys, no extra whitespace), so the manifest and its
:attr:`SnapshotManifest.digest` depend only on the inputs.
:func:`verifySnapshotManifest` re-hashes a set of files against a manifest.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime

__all__ = [
    "EXPORT_SUFFIXES",
    "MANIFEST_VERSION",
    "SIGNATURE",
    "VISIBILITIES",
    "ManifestEntry",
    "SnapshotManifest",
    "buildSnapshotManifest",
    "verifySnapshotManifest",
]

MANIFEST_VERSION = 1
SIGNATURE = "The Ormas team"
VISIBILITIES = ("public repo", "private repo")
EXPORT_SUFFIXES = (".sql", ".sql.gz", ".dump", ".tar", ".tar.gz")

_SNAPSHOT_ID_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_CAPTURED_AT_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")


@dataclass(frozen=True)
class ManifestEntry:
    """One file of the export: its role, size and SHA-256 hex digest."""

    path: str
    role: str
    size: int
    sha256: str
    export: str | None = None


@dataclass(frozen=True)
class SnapshotManifest:
    """The manifest of one point-in-time export, entries sorted by path."""

    snapshot_id: str
    captured_at: str
    visibility: str
    entries: tuple[ManifestEntry, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "version": MANIFEST_VERSION,
            "snapshot_id": self.snapshot_id,
            "captured_at": self.captured_at,
            "visibility": self.visibility,
            "entries": [asdict(entry) for entry in self.entries],
        }

    def to_json(self) -> str:
        """Canonical JSON: sorted keys, compact separators, ASCII only."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @property
    def digest(self) -> str:
        """SHA-256 hex digest of :meth:`to_json`."""
        return hashlib.sha256(self.to_json().encode("ascii")).hexdigest()

    def render(self) -> str:
        """Human-readable ``sha256sum``-style listing, signed by the team."""
        lines = [
            f"# Snapshot {self.snapshot_id} captured {self.captured_at} ({self.visibility})",
            *(f"{entry.sha256}  {entry.path}" for entry in self.entries),
            f"# Manifest digest: sha256:{self.digest}",
            f"# Signed: {SIGNATURE}",
        ]
        return "\n".join(lines) + "\n"


def buildSnapshotManifest(
    files: Mapping[str, bytes],
    *,
    snapshot_id: str,
    captured_at: str,
    visibility: str = "private repo",
) -> SnapshotManifest:
    """Hash ``files`` into a :class:`SnapshotManifest`.

    Raises :class:`TypeError` for a non-mapping ``files`` or non-bytes
    contents, and :class:`ValueError` for an invalid path, snapshot id,
    timestamp or visibility, a file that is neither an export nor a sidecar,
    or a manifest without any export.
    """
    if not isinstance(files, Mapping):
        raise TypeError(f"files must be a mapping, got {type(files).__name__}")
    _check_header(snapshot_id, captured_at, visibility)
    for path, content in files.items():
        _check_path(path)
        if not isinstance(content, (bytes, bytearray)):
            raise TypeError(f"contents of {path!r} must be bytes, got {type(content).__name__}")
    exports = sorted(path for path in files if path.endswith(EXPORT_SUFFIXES))
    if not exports:
        raise ValueError("files must include at least one export")
    entries = []
    for path in sorted(files):
        content = bytes(files[path])
        digest = hashlib.sha256(content).hexdigest()
        if path in exports:
            entries.append(ManifestEntry(path, "export", len(content), digest))
            continue
        parents = [export for export in exports if path.startswith(export + ".")]
        if not parents:
            raise ValueError(f"{path!r} is neither an export nor a sidecar of one")
        parent = max(parents, key=len)
        entries.append(ManifestEntry(path, "sidecar", len(content), digest, parent))
    return SnapshotManifest(snapshot_id, captured_at, visibility, tuple(entries))


def verifySnapshotManifest(
    manifest: SnapshotManifest, files: Mapping[str, bytes]
) -> dict[str, tuple[str, ...]]:
    """Compare ``files`` against ``manifest``.

    Returns sorted path tuples under ``missing`` (listed but absent),
    ``unexpected`` (present but not listed) and ``mismatched`` (size or
    digest differs).  All three are empty when the files match.
    """
    if not isinstance(files, Mapping):
        raise TypeError(f"files must be a mapping, got {type(files).__name__}")
    listed = {entry.path: entry for entry in manifest.entries}
    mismatched = []
    for path in sorted(listed.keys() & files.keys()):
        content = files[path]
        if not isinstance(content, (bytes, bytearray)):
            raise TypeError(f"contents of {path!r} must be bytes, got {type(content).__name__}")
        entry = listed[path]
        if len(content) != entry.size or hashlib.sha256(content).hexdigest() != entry.sha256:
            mismatched.append(path)
    return {
        "missing": tuple(sorted(listed.keys() - files.keys())),
        "unexpected": tuple(sorted(files.keys() - listed.keys())),
        "mismatched": tuple(mismatched),
    }


def _check_header(snapshot_id: object, captured_at: object, visibility: object) -> None:
    if not isinstance(snapshot_id, str) or _SNAPSHOT_ID_RE.fullmatch(snapshot_id) is None:
        raise ValueError(f"invalid snapshot id {snapshot_id!r}")
    if not isinstance(captured_at, str) or _CAPTURED_AT_RE.fullmatch(captured_at) is None:
        raise ValueError(f"captured_at must look like 2026-01-31T12:00:00Z, got {captured_at!r}")
    try:
        datetime.strptime(captured_at, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        raise ValueError(f"captured_at is not a real UTC time: {captured_at!r}") from None
    if visibility not in VISIBILITIES:
        raise ValueError(f"visibility must be 'public repo' or 'private repo', got {visibility!r}")


def _check_path(path: object) -> None:
    if not isinstance(path, str):
        raise ValueError(f"path must be a string, got {path!r}")
    segments = path.split("/")
    if (
        not path
        or "\\" in path
        or "\x00" in path
        or any(segment in ("", ".", "..") for segment in segments)
    ):
        raise ValueError(f"path must be a normalised relative POSIX path, got {path!r}")
