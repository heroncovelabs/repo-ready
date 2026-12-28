"""Canonical SHA-256 manifests for directory trees (variant d28c-026).

``build_manifest`` walks a directory, hashes every regular file with SHA-256
and returns a ``Manifest`` whose entries are sorted by their POSIX relative
path.  ``Manifest.digest`` is a SHA-256 over a canonical, length-delimited
encoding of those entries, so the same tree contents always give the same
digest regardless of directory-listing order or the absolute location.

- ``exclude`` takes glob patterns (``fnmatch`` semantics, case-sensitive).  A
  pattern is tested against the relative POSIX path and against the basename
  of every file and directory; a match skips that entry and everything below
  it.
- Symbolic links are rejected with ``TreeDigestError`` (including a symlink
  given as the root), as are other non-regular, non-directory entries.
- ``diff_manifests`` reports paths added, removed or whose content digest
  changed between two manifests.

Wrong argument types raise ``TypeError``.  Wrong values, malformed records and
filesystem problems raise ``TreeDigestError``, a ``ValueError`` subclass whose
message never includes file contents.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import stat
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "FileDigest",
    "Manifest",
    "ManifestDiff",
    "TreeDigestError",
    "build_manifest",
    "diff_manifests",
]

_CHUNK_SIZE = 1 << 16
_HEX = frozenset("0123456789abcdef")
_DIGEST_HEADER = b"repo_ready.d28c_tree_digest_026/v1\n"

PathInput = str | os.PathLike[str]


class TreeDigestError(ValueError):
    """Raised for invalid values, malformed records or unreadable trees."""


def _validate_relpath(path: object) -> str:
    if type(path) is not str:
        raise TypeError("path must be str")
    if not path:
        raise TreeDigestError("path must not be empty")
    if "\x00" in path or "\\" in path:
        raise TreeDigestError("path must not contain NUL or backslash")
    if path.startswith("/"):
        raise TreeDigestError("path must be relative")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise TreeDigestError("path must be normalised and contain no '.' or '..' parts")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise TreeDigestError("path must be valid UTF-8") from exc
    return path


def _validate_sha256(value: object) -> str:
    if type(value) is not str:
        raise TypeError("sha256 must be str")
    if len(value) != 64 or not set(value) <= _HEX:
        raise TreeDigestError("sha256 must be 64 lowercase hex digits")
    return value


@dataclass(frozen=True)
class FileDigest:
    """One regular file: its relative POSIX path, byte size and SHA-256 hex."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _validate_relpath(self.path)
        if type(self.size) is not int:
            raise TypeError("size must be int")
        if self.size < 0:
            raise TreeDigestError("size must be non-negative")
        _validate_sha256(self.sha256)


@dataclass(frozen=True)
class Manifest:
    """Entries sorted by path, with unique paths, and a canonical ``digest``."""

    entries: tuple[FileDigest, ...]

    def __post_init__(self) -> None:
        if type(self.entries) is not tuple:
            raise TypeError("entries must be a tuple of FileDigest")
        for entry in self.entries:
            if type(entry) is not FileDigest:
                raise TypeError("entries must contain only FileDigest")
        paths = [entry.path for entry in self.entries]
        if paths != sorted(paths, key=_sort_key):
            raise TreeDigestError("entries must be sorted by path")
        if len(set(paths)) != len(paths):
            raise TreeDigestError("entries must have unique paths")

    @property
    def digest(self) -> str:
        """SHA-256 hex over the canonical encoding of all entries."""
        hasher = hashlib.sha256(_DIGEST_HEADER)
        for entry in self.entries:
            hasher.update(
                b"F\x00"
                + entry.path.encode("utf-8")
                + b"\x00"
                + str(entry.size).encode("ascii")
                + b"\x00"
                + entry.sha256.encode("ascii")
                + b"\n"
            )
        return hasher.hexdigest()


@dataclass(frozen=True)
class ManifestDiff:
    """Paths that differ between two manifests, each tuple sorted by path."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]

    @property
    def identical(self) -> bool:
        return not (self.added or self.removed or self.modified)


def _sort_key(path: str) -> bytes:
    return path.encode("utf-8")


def _validate_exclude(exclude: object) -> tuple[str, ...]:
    if exclude is None:
        return ()
    if isinstance(exclude, (str, bytes)) or not isinstance(exclude, Iterable):
        raise TypeError("exclude must be an iterable of str patterns or None")
    patterns = tuple(exclude)
    for pattern in patterns:
        if type(pattern) is not str:
            raise TypeError("exclude patterns must be str")
        if not pattern or "\x00" in pattern:
            raise TreeDigestError("exclude patterns must be non-empty and NUL-free")
    return patterns


def _is_excluded(rel: str, name: str, patterns: tuple[str, ...]) -> bool:
    return any(
        fnmatch.fnmatchcase(rel, pattern) or fnmatch.fnmatchcase(name, pattern)
        for pattern in patterns
    )


def _hash_file(path: str) -> tuple[int, str]:
    hasher = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            size += len(chunk)
            hasher.update(chunk)
    return size, hasher.hexdigest()


def _walk(
    base: str, rel_dir: str, patterns: tuple[str, ...], out: list[FileDigest]
) -> None:
    try:
        with os.scandir(os.path.join(base, rel_dir) if rel_dir else base) as it:
            entries = sorted(it, key=lambda e: e.name)
    except OSError as exc:
        raise TreeDigestError(f"cannot list directory {rel_dir or '.'!r}") from exc
    for entry in entries:
        rel = f"{rel_dir}/{entry.name}" if rel_dir else entry.name
        if _is_excluded(rel, entry.name, patterns):
            continue
        try:
            _validate_relpath(rel)
        except (TypeError, TreeDigestError) as exc:
            raise TreeDigestError(f"unsupported file name under {rel_dir or '.'!r}") from exc
        try:
            if entry.is_symlink():
                raise TreeDigestError(f"symbolic link rejected: {rel!r}")
            mode = entry.stat(follow_symlinks=False).st_mode
        except OSError as exc:
            raise TreeDigestError(f"cannot stat {rel!r}") from exc
        if stat.S_ISDIR(mode):
            _walk(base, rel, patterns, out)
        elif stat.S_ISREG(mode):
            try:
                size, sha = _hash_file(entry.path)
            except OSError as exc:
                raise TreeDigestError(f"cannot read {rel!r}") from exc
            out.append(FileDigest(path=rel, size=size, sha256=sha))
        else:
            raise TreeDigestError(f"non-regular file rejected: {rel!r}")


def build_manifest(root: PathInput, exclude: Iterable[str] | None = None) -> Manifest:
    """Hash every regular file under ``root`` and return a canonical manifest.

    ``root`` must be an existing, non-symlink directory given as ``str`` or
    ``os.PathLike``.  ``exclude`` is an optional iterable of glob patterns.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError("root must be str or os.PathLike")
    base = os.fspath(root)
    if type(base) is not str:
        raise TypeError("root must be str or os.PathLike")
    if not base or "\x00" in base:
        raise TreeDigestError("root must be a non-empty, NUL-free path")
    patterns = _validate_exclude(exclude)
    if os.path.islink(base):
        raise TreeDigestError("root must not be a symbolic link")
    if not os.path.isdir(base):
        raise TreeDigestError("root must be an existing directory")
    out: list[FileDigest] = []
    _walk(base, "", patterns, out)
    out.sort(key=lambda entry: _sort_key(entry.path))
    return Manifest(entries=tuple(out))


def diff_manifests(before: Manifest, after: Manifest) -> ManifestDiff:
    """Compare two manifests by path and content digest."""
    if type(before) is not Manifest or type(after) is not Manifest:
        raise TypeError("diff_manifests arguments must be Manifest instances")
    old = {entry.path: entry.sha256 for entry in before.entries}
    new = {entry.path: entry.sha256 for entry in after.entries}
    added = sorted(new.keys() - old.keys(), key=_sort_key)
    removed = sorted(old.keys() - new.keys(), key=_sort_key)
    modified = sorted(
        (p for p in old.keys() & new.keys() if old[p] != new[p]), key=_sort_key
    )
    return ManifestDiff(added=tuple(added), removed=tuple(removed), modified=tuple(modified))
