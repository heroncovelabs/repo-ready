"""Canonical SHA-256 manifests of directory trees (variant d28c-046).

``build_manifest`` walks a directory and records, for every regular file, its
POSIX-style path relative to the root, its size and its SHA-256 digest.  Entries
are sorted by the UTF-8 bytes of their path, so the same tree content always
yields the same ``DirectoryManifest.digest``.

- ``exclude`` takes glob patterns (``fnmatch`` semantics, case-sensitive, where
  ``*`` also matches ``/``).  A pattern is tested against the relative path of
  each file and each directory; a matching directory is pruned with its content.
- Symbolic links anywhere under the root, and the root itself, are rejected with
  ``TreeDigestError``; they are never followed.  Other non-regular files
  (FIFOs, sockets, devices) are rejected as well.
- ``diff_manifests`` compares two manifests and reports added, removed and
  changed paths (a path is changed when its digest or size differs).

Every public argument is type-checked before use.  Failures raise
``TreeDigestError`` (a ``ValueError``) whose message names the offending
argument or relative path, never file contents.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from os import PathLike

__all__ = [
    "DirectoryManifest",
    "ManifestDiff",
    "ManifestEntry",
    "TreeDigestError",
    "build_manifest",
    "diff_manifests",
]

_CHUNK_SIZE = 1 << 16
_HEX64 = re.compile(r"[0-9a-f]{64}")


class TreeDigestError(ValueError):
    """Raised for invalid arguments, malformed records, symlinks or unreadable files."""


def _check_text(value: object, what: str) -> str:
    if type(value) is not str:  # noqa: E721 - reject str subclasses and other types
        raise TreeDigestError(f"{what} must be a str, not {type(value).__name__}")
    return value


def _check_relpath(value: object, what: str) -> str:
    path = _check_text(value, what)
    if not path:
        raise TreeDigestError(f"{what} must not be empty")
    if path.startswith("/") or "\\" in path or "\x00" in path or "\n" in path or "\r" in path:
        raise TreeDigestError(f"{what} is not a canonical relative path: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise TreeDigestError(f"{what} is not a canonical relative path: {path!r}")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise TreeDigestError(f"{what} is not valid UTF-8 text") from exc
    return path


def _check_size(value: object, what: str) -> int:
    if type(value) is not int:  # bool and int subclasses are rejected
        raise TreeDigestError(f"{what} must be an int, not {type(value).__name__}")
    if value < 0:
        raise TreeDigestError(f"{what} must be >= 0, got {value}")
    return value


@dataclass(frozen=True)
class ManifestEntry:
    """One regular file: relative POSIX path, byte size and SHA-256 hex digest."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _check_relpath(self.path, "ManifestEntry.path")
        _check_size(self.size, "ManifestEntry.size")
        if type(self.sha256) is not str or _HEX64.fullmatch(self.sha256) is None:
            raise TreeDigestError("ManifestEntry.sha256 must be 64 lowercase hex characters")


def _sort_key(path: str) -> bytes:
    return path.encode("utf-8")


@dataclass(frozen=True)
class DirectoryManifest:
    """Sorted, duplicate-free file entries plus their canonical digest."""

    entries: tuple[ManifestEntry, ...]

    def __post_init__(self) -> None:
        if type(self.entries) is not tuple:
            raise TreeDigestError(
                f"DirectoryManifest.entries must be a tuple, not {type(self.entries).__name__}"
            )
        for entry in self.entries:
            if type(entry) is not ManifestEntry:
                raise TreeDigestError("DirectoryManifest.entries must hold ManifestEntry records")
        keys = [_sort_key(entry.path) for entry in self.entries]
        if any(a >= b for a, b in zip(keys, keys[1:])):
            raise TreeDigestError("DirectoryManifest.entries must be sorted and unique by path")

    @property
    def digest(self) -> str:
        """SHA-256 over one ``"<sha256>  <size>  <path>\\n"`` line per entry."""
        h = hashlib.sha256()
        for entry in self.entries:
            h.update(f"{entry.sha256}  {entry.size}  {entry.path}\n".encode("utf-8"))
        return h.hexdigest()

    def paths(self) -> tuple[str, ...]:
        """Relative paths of all entries, in manifest order."""
        return tuple(entry.path for entry in self.entries)


@dataclass(frozen=True)
class ManifestDiff:
    """Differences between two manifests; all tuples are sorted by path bytes."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]

    @property
    def identical(self) -> bool:
        """True when no path was added, removed or changed."""
        return not (self.added or self.removed or self.changed)


def _normalize_excludes(exclude: object) -> tuple[str, ...]:
    if exclude is None:
        return ()
    if isinstance(exclude, (str, bytes)) or not isinstance(exclude, Iterable):
        raise TreeDigestError("exclude must be an iterable of glob strings")
    patterns: list[str] = []
    for pattern in exclude:
        if type(pattern) is not str:
            raise TreeDigestError(
                f"exclude patterns must be str, not {type(pattern).__name__}"
            )
        if not pattern:
            raise TreeDigestError("exclude patterns must not be empty")
        patterns.append(pattern)
    return tuple(patterns)


def _is_excluded(relpath: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(relpath, pattern) for pattern in patterns)


def _hash_file(path: str) -> tuple[int, str]:
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            size += len(chunk)
            h.update(chunk)
    return size, h.hexdigest()


def build_manifest(
    root: str | PathLike[str], exclude: Iterable[str] | None = None
) -> DirectoryManifest:
    """Hash every regular file under ``root`` (excluding glob matches).

    ``root`` must be an existing, non-symlink directory.  Raises
    ``TreeDigestError`` for a bad argument, a symlink, a non-regular file, or an
    unreadable file.
    """
    if not isinstance(root, (str, PathLike)):
        raise TreeDigestError(f"root must be a str or path-like, not {type(root).__name__}")
    root_path = os.fspath(root)
    if type(root_path) is not str or not root_path:
        raise TreeDigestError("root must be a non-empty str path")
    patterns = _normalize_excludes(exclude)
    try:
        root_stat = os.lstat(root_path)
    except OSError as exc:
        raise TreeDigestError(f"root cannot be inspected: {exc.strerror}") from exc
    if stat.S_ISLNK(root_stat.st_mode):
        raise TreeDigestError("root must not be a symbolic link")
    if not stat.S_ISDIR(root_stat.st_mode):
        raise TreeDigestError("root must be a directory")

    found: list[ManifestEntry] = []
    stack: list[tuple[str, str]] = [(root_path, "")]
    while stack:
        directory, prefix = stack.pop()
        try:
            with os.scandir(directory) as scan:
                children = sorted(scan, key=lambda e: _sort_key(e.name))
        except OSError as exc:
            raise TreeDigestError(f"cannot list directory {prefix or '.'!r}: {exc.strerror}") from exc
        for child in children:
            relpath = f"{prefix}{child.name}"
            if "\n" in child.name or "\r" in child.name:
                raise TreeDigestError(f"unsupported file name in tree: {relpath!r}")
            _check_relpath(relpath, "tree path")
            if _is_excluded(relpath, patterns):
                continue
            try:
                mode = child.stat(follow_symlinks=False).st_mode
            except OSError as exc:
                raise TreeDigestError(f"cannot inspect {relpath!r}: {exc.strerror}") from exc
            if stat.S_ISLNK(mode):
                raise TreeDigestError(f"symbolic link rejected: {relpath!r}")
            if stat.S_ISDIR(mode):
                stack.append((child.path, relpath + "/"))
            elif stat.S_ISREG(mode):
                try:
                    size, digest = _hash_file(child.path)
                except OSError as exc:
                    raise TreeDigestError(f"cannot read {relpath!r}: {exc.strerror}") from exc
                found.append(ManifestEntry(relpath, size, digest))
            else:
                raise TreeDigestError(f"non-regular file rejected: {relpath!r}")
    found.sort(key=lambda entry: _sort_key(entry.path))
    return DirectoryManifest(tuple(found))


def diff_manifests(a: DirectoryManifest, b: DirectoryManifest) -> ManifestDiff:
    """Compare two manifests by path; both arguments must be ``DirectoryManifest``."""
    for name, value in (("a", a), ("b", b)):
        if type(value) is not DirectoryManifest:
            raise TreeDigestError(
                f"{name} must be a DirectoryManifest, not {type(value).__name__}"
            )
    left = {entry.path: entry for entry in a.entries}
    right = {entry.path: entry for entry in b.entries}
    added = sorted(set(right) - set(left), key=_sort_key)
    removed = sorted(set(left) - set(right), key=_sort_key)
    changed = sorted(
        (p for p in set(left) & set(right) if left[p] != right[p]), key=_sort_key
    )
    return ManifestDiff(tuple(added), tuple(removed), tuple(changed))
