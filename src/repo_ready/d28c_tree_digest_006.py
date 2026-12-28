"""Canonical SHA-256 manifests for directory trees (variant d28c-006).

``build_manifest`` walks a directory and records every entry (directories and
regular files) sorted by POSIX relative path.  Each regular file's content is
hashed with SHA-256.  The manifest ``digest`` is the SHA-256 of a canonical
serialisation of those records, so identical trees always yield identical
digests regardless of directory enumeration order.

Glob patterns passed as ``exclude`` are matched with :mod:`fnmatch` against
both the relative POSIX path and the entry's basename; excluded directories are
pruned and never descended into.

Symbolic links anywhere under the root (and the root itself) are rejected with
``TreeDigestError`` rather than followed or recorded, so a manifest always
describes exactly the bytes under the root.

``diff_manifests`` compares two manifests and reports added, removed, and
modified paths, each sorted.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from collections.abc import Iterable

KINDS = ("dir", "file")

_CHUNK_SIZE = 1 << 16


class TreeDigestError(ValueError):
    """Raised when a tree cannot be digested or an argument is malformed."""


@dataclass(frozen=True)
class ManifestEntry:
    """One directory or regular file under the manifest root."""

    path: str
    kind: str
    size: int
    sha256: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path:
            raise TreeDigestError("entry path must be a non-empty string")
        if self.kind not in KINDS:
            raise TreeDigestError(f"entry kind must be one of {KINDS}, got {self.kind!r}")
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0:
            raise TreeDigestError("entry size must be a non-negative int")
        if self.kind == "dir":
            if self.sha256 is not None or self.size != 0:
                raise TreeDigestError("directory entries carry no size or sha256")
        elif not isinstance(self.sha256, str) or len(self.sha256) != 64:
            raise TreeDigestError("file entries need a 64-character sha256 hex digest")


@dataclass(frozen=True)
class Manifest:
    """Sorted entries of a tree plus the canonical SHA-256 over them."""

    entries: tuple[ManifestEntry, ...]
    digest: str


@dataclass(frozen=True)
class ManifestDiff:
    """Paths that differ between two manifests; every tuple is sorted."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.modified)


def _validate_patterns(exclude: Iterable[str]) -> tuple[str, ...]:
    if isinstance(exclude, (str, bytes)):
        raise TypeError("exclude must be an iterable of glob strings, not a string")
    patterns = []
    for pattern in exclude:
        if not isinstance(pattern, str):
            raise TypeError("exclude patterns must be str")
        if not pattern or pattern.startswith("/") or "\\" in pattern:
            raise TreeDigestError(f"invalid exclude pattern: {pattern!r}")
        if ".." in PurePosixPath(pattern).parts:
            raise TreeDigestError(f"exclude pattern may not contain '..': {pattern!r}")
        patterns.append(pattern)
    return tuple(patterns)


def _is_excluded(rel: str, name: str, patterns: tuple[str, ...]) -> bool:
    return any(
        fnmatch.fnmatchcase(rel, pattern) or fnmatch.fnmatchcase(name, pattern)
        for pattern in patterns
    )


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_digest(entries: tuple[ManifestEntry, ...]) -> str:
    digest = hashlib.sha256()
    for entry in entries:
        sha = entry.sha256 or "-"
        digest.update(f"{entry.kind}\0{entry.path}\0{entry.size}\0{sha}\n".encode("utf-8"))
    return digest.hexdigest()


def build_manifest(root: str | os.PathLike[str], exclude: Iterable[str] = ()) -> Manifest:
    """Return the canonical manifest for the directory tree at ``root``.

    Raises ``TreeDigestError`` if ``root`` is missing, is not a directory, is a
    symlink, or if any symlink lies beneath it, or if an exclude pattern is
    malformed.  Raises ``TypeError`` for wrongly typed arguments.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError("root must be a path")
    patterns = _validate_patterns(exclude)
    root_path = Path(root)
    if os.path.islink(root_path):
        raise TreeDigestError("root must not be a symbolic link")
    if not root_path.is_dir():
        raise TreeDigestError(f"root is not an existing directory: {root_path}")

    entries: list[ManifestEntry] = []
    stack: list[tuple[Path, str]] = [(root_path, "")]
    while stack:
        current, prefix = stack.pop()
        with os.scandir(current) as it:
            children = sorted(it, key=lambda e: e.name)
        for child in children:
            rel = f"{prefix}{child.name}"
            if _is_excluded(rel, child.name, patterns):
                continue
            if child.is_symlink():
                raise TreeDigestError(f"symbolic links are not allowed: {rel}")
            if child.is_dir(follow_symlinks=False):
                entries.append(ManifestEntry(rel, "dir", 0, None))
                stack.append((Path(child.path), rel + "/"))
            elif child.is_file(follow_symlinks=False):
                entries.append(
                    ManifestEntry(rel, "file", child.stat(follow_symlinks=False).st_size,
                                  _hash_file(Path(child.path)))
                )
            else:
                raise TreeDigestError(f"unsupported file type: {rel}")

    ordered = tuple(sorted(entries, key=lambda e: e.path))
    return Manifest(entries=ordered, digest=_canonical_digest(ordered))


def diff_manifests(before: Manifest, after: Manifest) -> ManifestDiff:
    """Compare two manifests by path and report added, removed, and modified."""
    if not isinstance(before, Manifest) or not isinstance(after, Manifest):
        raise TypeError("diff_manifests expects two Manifest instances")
    old = {e.path: e for e in before.entries}
    new = {e.path: e for e in after.entries}
    added = tuple(sorted(p for p in new if p not in old))
    removed = tuple(sorted(p for p in old if p not in new))
    modified = tuple(
        sorted(p for p in old if p in new and old[p] != new[p])
    )
    return ManifestDiff(added=added, removed=removed, modified=modified)
