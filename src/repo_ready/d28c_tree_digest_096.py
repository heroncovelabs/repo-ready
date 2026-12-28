"""Canonical SHA-256 directory manifests (variant d28c-096).

Stdlib-only. A manifest lists every regular file under a root directory as
``(relative posix path, sha256 hex digest, size in bytes)``, sorted by path.
The manifest digest is the SHA-256 of a canonical byte encoding of those
records, so two trees with identical relative paths and file contents yield
identical digests regardless of directory iteration order.

Symbolic links anywhere under the root (including the root itself) are
rejected with :class:`SymlinkError` instead of being followed or skipped.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

__all__ = [
    "DirectoryManifest",
    "ManifestDiff",
    "ManifestEntry",
    "SymlinkError",
    "TreeDigestError",
    "build_manifest",
    "compare_manifests",
]

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_CHUNK_SIZE = 1 << 16


class TreeDigestError(ValueError):
    """Raised for invalid input, malformed records, or unreadable trees."""


class SymlinkError(TreeDigestError):
    """Raised when a symbolic link is found inside (or as) the tree root."""


def _check_relpath(path: object) -> str:
    if type(path) is not str:
        raise TypeError(f"path must be str, got {type(path).__name__}")
    if not path:
        raise TreeDigestError("path must not be empty")
    if "\x00" in path:
        raise TreeDigestError("path must not contain NUL characters")
    if "\\" in path:
        raise TreeDigestError(f"path must use '/' separators: {path!r}")
    if path.startswith("/"):
        raise TreeDigestError(f"path must be relative: {path!r}")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise TreeDigestError(f"path has empty or dot components: {path!r}")
    return path


@dataclass(frozen=True)
class ManifestEntry:
    """One regular file in a manifest."""

    path: str
    sha256: str
    size: int

    def __post_init__(self) -> None:
        _check_relpath(self.path)
        if type(self.sha256) is not str:
            raise TypeError(f"sha256 must be str, got {type(self.sha256).__name__}")
        if not _HEX64.match(self.sha256):
            raise TreeDigestError(f"sha256 must be 64 lowercase hex characters: {self.sha256!r}")
        if type(self.size) is not int:
            raise TypeError(f"size must be int, got {type(self.size).__name__}")
        if self.size < 0:
            raise TreeDigestError(f"size must be >= 0, got {self.size}")


@dataclass(frozen=True)
class DirectoryManifest:
    """Sorted, duplicate-free listing of files plus a canonical digest."""

    entries: tuple[ManifestEntry, ...] = field(default=())

    def __post_init__(self) -> None:
        if type(self.entries) is not tuple:
            raise TypeError(f"entries must be tuple, got {type(self.entries).__name__}")
        for entry in self.entries:
            if type(entry) is not ManifestEntry:
                raise TypeError(f"entries must hold ManifestEntry, got {type(entry).__name__}")
        paths = [entry.path for entry in self.entries]
        if paths != sorted(paths):
            raise TreeDigestError("entries must be sorted by path")
        if len(set(paths)) != len(paths):
            raise TreeDigestError("entries must have unique paths")

    @property
    def digest(self) -> str:
        """SHA-256 over the canonical encoding ``path NUL sha NUL size LF`` per entry."""
        hasher = hashlib.sha256()
        for entry in self.entries:
            record = f"{entry.path}\x00{entry.sha256}\x00{entry.size}\n"
            hasher.update(record.encode("utf-8"))
        return hasher.hexdigest()

    def paths(self) -> tuple[str, ...]:
        return tuple(entry.path for entry in self.entries)


@dataclass(frozen=True)
class ManifestDiff:
    """Difference between two manifests, each tuple sorted by path."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.modified)


def _validate_patterns(exclude: Sequence[str] | None) -> tuple[str, ...]:
    if exclude is None:
        return ()
    if isinstance(exclude, (str, bytes)) or not isinstance(exclude, (list, tuple, frozenset, set)):
        raise TypeError("exclude must be a list, tuple, or set of str patterns")
    patterns: list[str] = []
    for pattern in exclude:
        if type(pattern) is not str:
            raise TypeError(f"exclude patterns must be str, got {type(pattern).__name__}")
        if not pattern or "\x00" in pattern or pattern.startswith("/") or "\\" in pattern:
            raise TreeDigestError(f"invalid exclude pattern: {pattern!r}")
        patterns.append(pattern)
    return tuple(sorted(set(patterns)))


def _is_excluded(relpath: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(relpath, pattern) for pattern in patterns)


def _hash_file(path: str) -> tuple[str, int]:
    hasher = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
            size += len(chunk)
    return hasher.hexdigest(), size


def build_manifest(
    root: str | os.PathLike[str],
    exclude: Sequence[str] | None = None,
) -> DirectoryManifest:
    """Hash every regular file under ``root`` that is not excluded.

    ``exclude`` holds glob patterns matched (``fnmatch`` semantics, ``*``
    also crosses ``/``) against the relative posix path of each file. A
    pattern that matches a directory's relative path prunes that directory.
    Excluded entries are never inspected, so a symlink that is itself
    excluded is ignored; every non-excluded symlink is rejected.

    Raises :class:`SymlinkError` if the root or a non-excluded entry beneath
    it is a symbolic link, and :class:`TreeDigestError` if ``root`` is not a directory.
    """
    if isinstance(root, bytes) or not isinstance(root, (str, os.PathLike)):
        raise TypeError(f"root must be str or PathLike, got {type(root).__name__}")
    root_str = os.fspath(root)
    if type(root_str) is not str:
        raise TypeError("root must resolve to a str path")
    if not root_str or "\x00" in root_str:
        raise TreeDigestError("root must be a non-empty path without NUL characters")
    if os.path.islink(root_str):
        raise SymlinkError(f"root is a symbolic link: {root_str}")
    if not os.path.isdir(root_str):
        raise TreeDigestError(f"root is not a directory: {root_str}")
    patterns = _validate_patterns(exclude)

    records: list[ManifestEntry] = []
    for dirpath, dirnames, filenames in os.walk(root_str, followlinks=False):
        rel_dir = os.path.relpath(dirpath, root_str)
        rel_dir = "" if rel_dir == os.curdir else rel_dir.replace(os.sep, "/")
        for name in list(dirnames):
            rel = f"{rel_dir}/{name}" if rel_dir else name
            if _is_excluded(rel, patterns):
                dirnames.remove(name)
                continue
            if os.path.islink(os.path.join(dirpath, name)):
                raise SymlinkError(f"symbolic link in tree: {rel}")
        for name in filenames:
            full = os.path.join(dirpath, name)
            rel = f"{rel_dir}/{name}" if rel_dir else name
            if _is_excluded(rel, patterns):
                continue
            if os.path.islink(full):
                raise SymlinkError(f"symbolic link in tree: {rel}")
            if not os.path.isfile(full):
                raise TreeDigestError(f"not a regular file: {rel}")
            digest, size = _hash_file(full)
            records.append(ManifestEntry(path=rel, sha256=digest, size=size))
    records.sort(key=lambda entry: entry.path)
    return DirectoryManifest(entries=tuple(records))


def compare_manifests(old: DirectoryManifest, new: DirectoryManifest) -> ManifestDiff:
    """Report paths added in ``new``, removed from ``old``, or with changed content."""
    if type(old) is not DirectoryManifest or type(new) is not DirectoryManifest:
        raise TypeError("both arguments must be DirectoryManifest instances")
    old_map = {entry.path: entry for entry in old.entries}
    new_map = {entry.path: entry for entry in new.entries}
    added = sorted(set(new_map) - set(old_map))
    removed = sorted(set(old_map) - set(new_map))
    modified = sorted(
        path
        for path in set(old_map) & set(new_map)
        if old_map[path].sha256 != new_map[path].sha256 or old_map[path].size != new_map[path].size
    )
    return ManifestDiff(added=tuple(added), removed=tuple(removed), modified=tuple(modified))
