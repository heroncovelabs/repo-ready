"""Canonical SHA-256 manifests of directory trees (variant d28c-246).

``build_manifest`` walks a directory and records every regular file as a
``ManifestEntry`` holding its relative POSIX path, size in bytes, and the
SHA-256 digest of its contents.  Entries are sorted by path, so the same tree
always yields the same ``TreeManifest`` and the same overall ``digest``, which
is the SHA-256 of the canonical text form (one ``"<sha256> <size> <path>\\n"``
line per entry; an empty tree hashes the empty string).

Exclusions are ``fnmatch`` glob patterns matched case-sensitively against the
relative POSIX path (``*`` also matches ``/``).  An excluded directory is not
descended into.  Symbolic links and other non-regular files that are not
excluded raise ``TreeDigestError`` rather than being followed or skipped.

``manifest_from_records`` rebuilds a manifest from plain mappings (for example
loaded JSON), validating every field, and ``diff_manifests`` reports added,
removed, and changed paths between two manifests in sorted order.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

__all__ = [
    "ManifestDiff",
    "ManifestEntry",
    "TreeDigestError",
    "TreeManifest",
    "build_manifest",
    "diff_manifests",
    "manifest_from_records",
]

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_RECORD_KEYS = frozenset({"path", "size", "sha256"})


class TreeDigestError(ValueError):
    """Raised for invalid arguments, unsupported tree contents, or bad records."""


@dataclass(frozen=True)
class ManifestEntry:
    """One regular file: relative POSIX path, size in bytes, content SHA-256."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if type(self.size) is not int or self.size < 0:
            raise TreeDigestError(f"size for {self.path!r} must be a non-negative int")
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise TreeDigestError(
                f"sha256 for {self.path!r} must be 64 lowercase hex characters"
            )

    def canonical_line(self) -> str:
        return f"{self.sha256} {self.size} {self.path}\n"


@dataclass(frozen=True)
class TreeManifest:
    """Path-sorted entries plus the SHA-256 of their canonical text form."""

    entries: tuple[ManifestEntry, ...]
    digest: str

    def canonical_text(self) -> str:
        return "".join(entry.canonical_line() for entry in self.entries)


@dataclass(frozen=True)
class ManifestDiff:
    """Sorted paths only in ``new`` (added), only in ``old`` (removed), or both
    with a different size or digest (changed)."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.changed)


def build_manifest(
    root: str | os.PathLike[str], exclude: Iterable[str] = ()
) -> TreeManifest:
    """Hash every regular file under ``root`` that no ``exclude`` glob matches."""
    if not isinstance(root, (str, os.PathLike)):
        raise TreeDigestError("root must be a str or os.PathLike")
    patterns = _validate_patterns(exclude)
    root_path = Path(root)
    if root_path.is_symlink():
        raise TreeDigestError("root must not be a symbolic link")
    if not root_path.is_dir():
        raise TreeDigestError("root must be an existing directory")

    entries: list[ManifestEntry] = []
    _walk(root_path, "", patterns, entries)
    return _make_manifest(entries)


def manifest_from_records(records: Iterable[Mapping[str, object]]) -> TreeManifest:
    """Validate mappings with exactly ``path``, ``size`` and ``sha256`` keys."""
    if not isinstance(records, Iterable) or isinstance(records, (str, bytes, Mapping)):
        raise TreeDigestError("records must be an iterable of mappings")
    entries: list[ManifestEntry] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TreeDigestError(f"record {index} must be a mapping")
        keys = set(record)
        if keys != _RECORD_KEYS:
            raise TreeDigestError(
                f"record {index} must have exactly the keys path, sha256, size"
            )
        entries.append(
            ManifestEntry(
                path=record["path"],  # type: ignore[arg-type]
                size=record["size"],  # type: ignore[arg-type]
                sha256=record["sha256"],  # type: ignore[arg-type]
            )
        )
    return _make_manifest(entries)


def diff_manifests(old: TreeManifest, new: TreeManifest) -> ManifestDiff:
    """Compare two manifests by path."""
    if not isinstance(old, TreeManifest) or not isinstance(new, TreeManifest):
        raise TreeDigestError("old and new must be TreeManifest instances")
    old_by_path = {entry.path: entry for entry in old.entries}
    new_by_path = {entry.path: entry for entry in new.entries}
    return ManifestDiff(
        added=tuple(sorted(new_by_path.keys() - old_by_path.keys())),
        removed=tuple(sorted(old_by_path.keys() - new_by_path.keys())),
        changed=tuple(
            sorted(
                path
                for path in old_by_path.keys() & new_by_path.keys()
                if old_by_path[path] != new_by_path[path]
            )
        ),
    )


def _validate_patterns(exclude: Iterable[str]) -> tuple[str, ...]:
    if isinstance(exclude, (str, bytes)):
        raise TreeDigestError("exclude must be an iterable of patterns, not a string")
    try:
        patterns = tuple(exclude)
    except TypeError:
        raise TreeDigestError("exclude must be an iterable of patterns") from None
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern:
            raise TreeDigestError("exclude patterns must be non-empty strings")
    return patterns


def _validate_path(path: object) -> None:
    if not isinstance(path, str) or not path:
        raise TreeDigestError("path must be a non-empty string")
    if "\n" in path or "\\" in path or path.startswith("/"):
        raise TreeDigestError(f"path {path!r} must be a relative POSIX path")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise TreeDigestError(f"path {path!r} must be normalized")


def _walk(
    directory: Path, prefix: str, patterns: tuple[str, ...], out: list[ManifestEntry]
) -> None:
    with os.scandir(directory) as iterator:
        children = sorted(iterator, key=lambda child: child.name)
    for child in children:
        relative = prefix + child.name
        if any(fnmatchcase(relative, pattern) for pattern in patterns):
            continue
        mode = child.stat(follow_symlinks=False).st_mode
        if stat.S_ISLNK(mode):
            raise TreeDigestError(f"symbolic link not allowed: {relative!r}")
        if stat.S_ISDIR(mode):
            _walk(Path(child.path), relative + "/", patterns, out)
        elif stat.S_ISREG(mode):
            out.append(_hash_file(Path(child.path), relative))
        else:
            raise TreeDigestError(f"unsupported file type: {relative!r}")


def _hash_file(path: Path, relative: str) -> ManifestEntry:
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            hasher.update(chunk)
            size += len(chunk)
    return ManifestEntry(path=relative, size=size, sha256=hasher.hexdigest())


def _make_manifest(entries: list[ManifestEntry]) -> TreeManifest:
    ordered = tuple(sorted(entries, key=lambda entry: entry.path))
    for previous, current in zip(ordered, ordered[1:]):
        if previous.path == current.path:
            raise TreeDigestError(f"duplicate path: {current.path!r}")
    text = "".join(entry.canonical_line() for entry in ordered)
    return TreeManifest(
        entries=ordered, digest=hashlib.sha256(text.encode("utf-8")).hexdigest()
    )
