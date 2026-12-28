"""Canonical SHA-256 manifests for directory trees (variant d28c-066).

``compute_manifest`` walks a directory and records, for every regular file,
its POSIX path relative to the root, its size and the SHA-256 of its contents.
Paths matching any ``exclude`` glob are skipped; a glob matches the relative
POSIX path (``fnmatch`` rules, so ``*`` also crosses ``/``), and a matching
directory skips its whole subtree.

Symbolic links and other non-regular, non-directory entries are rejected with
``TreeDigestError`` rather than followed or silently ignored.

The manifest ``digest`` is the SHA-256 of a canonical JSON encoding of the
sorted ``[path, sha256, size]`` triples, so equal trees always produce equal
digests regardless of filesystem enumeration order.  ``diff_manifests``
reports which paths were added, removed or changed between two manifests.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

_CHUNK_SIZE = 1 << 16


class TreeDigestError(ValueError):
    """Raised for a missing root, a symlink, an unsupported entry or a bad glob."""


@dataclass(frozen=True)
class FileEntry:
    """One regular file: its relative POSIX path, byte size and SHA-256 hex digest."""

    path: str
    sha256: str
    size: int


@dataclass(frozen=True)
class TreeManifest:
    """Sorted file entries plus the canonical SHA-256 ``digest`` covering them."""

    entries: tuple[FileEntry, ...]
    digest: str


@dataclass(frozen=True)
class ManifestDiff:
    """Paths that differ between two manifests, each tuple sorted.

    ``added`` exists only in the second manifest, ``removed`` only in the first,
    and ``changed`` in both with different content (size or SHA-256).
    """

    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]

    @property
    def is_identical(self) -> bool:
        return not (self.added or self.removed or self.changed)


def _validate_excludes(exclude: Iterable[str]) -> tuple[str, ...]:
    if isinstance(exclude, (str, bytes)) or not isinstance(exclude, Iterable):
        raise TypeError("exclude must be an iterable of glob strings")
    patterns = []
    for pattern in exclude:
        if not isinstance(pattern, str):
            raise TypeError("exclude entries must be str")
        if not pattern or "\x00" in pattern:
            raise TreeDigestError(f"invalid exclude glob: {pattern!r}")
        patterns.append(pattern)
    return tuple(patterns)


def _hash_file(path: str) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _walk(
    current: str,
    root: str,
    patterns: tuple[str, ...],
    out: list[FileEntry],
) -> None:
    with os.scandir(current) as iterator:
        children = sorted(iterator, key=lambda entry: entry.name)
    for entry in children:
        rel = Path(entry.path).relative_to(root).as_posix()
        if any(fnmatch.fnmatchcase(rel, pattern) for pattern in patterns):
            continue
        if entry.is_symlink():
            raise TreeDigestError(f"symbolic links are not allowed: {rel}")
        if entry.is_dir(follow_symlinks=False):
            _walk(entry.path, root, patterns, out)
        elif entry.is_file(follow_symlinks=False):
            sha256, size = _hash_file(entry.path)
            out.append(FileEntry(path=rel, sha256=sha256, size=size))
        else:
            raise TreeDigestError(f"unsupported file type: {rel}")


def _canonical_digest(entries: tuple[FileEntry, ...]) -> str:
    triples = [[entry.path, entry.sha256, entry.size] for entry in entries]
    payload = json.dumps(triples, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def compute_manifest(
    root: str | os.PathLike[str],
    exclude: Iterable[str] = (),
) -> TreeManifest:
    """Hash every regular file under ``root`` that no ``exclude`` glob matches.

    Raises ``TypeError`` for a non-path ``root`` or malformed ``exclude`` values,
    and ``TreeDigestError`` if ``root`` is not an existing non-symlink directory,
    if a symlink or special file is found, or if a glob is empty.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError("root must be a str or path-like object")
    patterns = _validate_excludes(exclude)
    root_str = os.fspath(root)
    if os.path.islink(root_str):
        raise TreeDigestError(f"root must not be a symbolic link: {root_str}")
    if not os.path.isdir(root_str):
        raise TreeDigestError(f"root is not an existing directory: {root_str}")
    entries: list[FileEntry] = []
    _walk(root_str, root_str, patterns, entries)
    ordered = tuple(sorted(entries, key=lambda entry: entry.path))
    return TreeManifest(entries=ordered, digest=_canonical_digest(ordered))


def diff_manifests(before: TreeManifest, after: TreeManifest) -> ManifestDiff:
    """Compare two manifests and report added, removed and changed paths."""
    if not isinstance(before, TreeManifest) or not isinstance(after, TreeManifest):
        raise TypeError("diff_manifests expects two TreeManifest objects")
    old = {entry.path: entry for entry in before.entries}
    new = {entry.path: entry for entry in after.entries}
    added = sorted(new.keys() - old.keys())
    removed = sorted(old.keys() - new.keys())
    changed = sorted(
        path
        for path in old.keys() & new.keys()
        if old[path].sha256 != new[path].sha256 or old[path].size != new[path].size
    )
    return ManifestDiff(
        added=tuple(added),
        removed=tuple(removed),
        changed=tuple(changed),
    )
