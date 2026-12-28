"""Canonical SHA-256 manifests of directory trees (tree_digest, variant d28c-156).

``build_manifest`` walks a directory and records, for every regular file, its
POSIX path relative to the root, its size and its SHA-256 digest.  Entries are
always sorted by path, so the same tree content always yields the same
manifest, the same canonical text and the same manifest digest.

Exclusion patterns are ``/``-separated glob patterns matched segment by segment
against relative paths (``*``, ``?`` and ``[...]`` inside a segment, ``**`` as a
whole segment for "any number of directories").  A pattern excludes a path when
it matches the path itself or any of its parent directories, so ``build``
excludes both a ``build`` file and everything under a ``build`` directory.

Symbolic links, and special files such as FIFOs or sockets, found in the walked
tree are rejected with :class:`TreeDigestError` instead of being followed or
silently skipped.  Excluded paths are pruned before they are inspected, so an
excluded directory's contents (including any symlinks in it) are never read.

``diff_manifests`` compares two manifests and reports added, removed and
changed paths, each sorted.

The module depends only on the standard library.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path

__all__ = [
    "DirectoryManifest",
    "FileDigest",
    "ManifestDiff",
    "TreeDigestError",
    "build_manifest",
    "diff_manifests",
    "manifest_digest",
    "render_manifest",
]

_HEX_DIGITS = frozenset("0123456789abcdef")
_SHA256_HEX_LENGTH = 64
_CHUNK_SIZE = 1 << 16


class TreeDigestError(ValueError):
    """Raised for invalid arguments, malformed records or rejected tree entries."""


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    if "\x00" in value:
        raise TreeDigestError(f"{name} must not contain NUL characters")
    return value


def _check_relative_path(value: object, name: str) -> str:
    """Validate a canonical relative POSIX path used as a manifest key."""
    text = _check_text(value, name)
    if not text:
        raise TreeDigestError(f"{name} must not be empty")
    if text.startswith("/") or "\\" in text:
        raise TreeDigestError(f"{name} must be a relative POSIX path: {text!r}")
    segments = text.split("/")
    if any(segment in ("", ".", "..") for segment in segments):
        raise TreeDigestError(f"{name} contains an empty, '.' or '..' segment: {text!r}")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text):
        raise TreeDigestError(f"{name} must not contain control characters: {text!r}")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise TreeDigestError(f"{name} is not valid UTF-8 text: {text!r}") from exc
    return text


def _check_pattern(value: object) -> str:
    text = _check_text(value, "exclude pattern")
    if not text:
        raise TreeDigestError("exclude pattern must not be empty")
    if text.startswith("/"):
        raise TreeDigestError(f"exclude pattern must be relative: {text!r}")
    if any(segment == "" for segment in text.split("/")):
        raise TreeDigestError(f"exclude pattern has an empty segment: {text!r}")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text):
        raise TreeDigestError(f"exclude pattern must not contain control characters: {text!r}")
    return text


@dataclass(frozen=True, slots=True)
class FileDigest:
    """Digest record for one regular file of a tree."""

    path: str
    sha256: str
    size: int

    def __post_init__(self) -> None:
        _check_relative_path(self.path, "path")
        if not isinstance(self.sha256, str):
            raise TypeError(f"sha256 must be a str, not {type(self.sha256).__name__}")
        if len(self.sha256) != _SHA256_HEX_LENGTH or not set(self.sha256) <= _HEX_DIGITS:
            raise TreeDigestError(f"sha256 must be 64 lowercase hex digits: {self.sha256!r}")
        if not isinstance(self.size, int) or isinstance(self.size, bool):
            raise TypeError(f"size must be an int, not {type(self.size).__name__}")
        if self.size < 0:
            raise TreeDigestError(f"size must be non-negative: {self.size}")


@dataclass(frozen=True, slots=True)
class DirectoryManifest:
    """Immutable, path-sorted collection of :class:`FileDigest` records."""

    entries: tuple[FileDigest, ...] = field(default=())

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise TypeError(f"entries must be a tuple, not {type(self.entries).__name__}")
        for entry in self.entries:
            if not isinstance(entry, FileDigest):
                raise TypeError(f"entries must hold FileDigest, not {type(entry).__name__}")
        paths = [entry.path for entry in self.entries]
        if paths != sorted(paths):
            raise TreeDigestError("entries must be sorted by path")
        if len(set(paths)) != len(paths):
            raise TreeDigestError("entries must have unique paths")

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self) -> Iterator[FileDigest]:
        return iter(self.entries)

    def get(self, path: str) -> FileDigest | None:
        """Return the record for ``path`` or ``None`` when absent."""
        _check_relative_path(path, "path")
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None


@dataclass(frozen=True, slots=True)
class ManifestDiff:
    """Sorted differences between an old and a new manifest."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    changed: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        """True when the two manifests describe identical trees."""
        return not (self.added or self.removed or self.changed)


def _segment_match(pattern: list[str], parts: list[str]) -> bool:
    if not pattern:
        return not parts
    head = pattern[0]
    if head == "**":
        # "**" matches zero or more whole path segments.
        return any(_segment_match(pattern[1:], parts[i:]) for i in range(len(parts) + 1))
    if not parts:
        return False
    return fnmatch.fnmatchcase(parts[0], head) and _segment_match(pattern[1:], parts[1:])


def _is_excluded(relative: str, patterns: tuple[str, ...]) -> bool:
    """Return True when ``relative`` or one of its parent directories matches."""
    parts = relative.split("/")
    for pattern in patterns:
        pattern_parts = pattern.split("/")
        for depth in range(1, len(parts) + 1):
            if _segment_match(pattern_parts, parts[:depth]):
                return True
    return False


def _hash_file(path: str) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _walk(
    directory: str,
    relative_prefix: str,
    patterns: tuple[str, ...],
    out: list[FileDigest],
) -> None:
    with os.scandir(directory) as iterator:
        entries = sorted(iterator, key=lambda entry: entry.name)
    for entry in entries:
        relative = f"{relative_prefix}{entry.name}"
        _check_relative_path(relative, "path")
        if entry.is_symlink():
            raise TreeDigestError(f"symbolic links are not allowed: {relative}")
        if patterns and _is_excluded(relative, patterns):
            continue
        if entry.is_dir(follow_symlinks=False):
            _walk(entry.path, f"{relative}/", patterns, out)
        elif entry.is_file(follow_symlinks=False):
            sha, size = _hash_file(entry.path)
            out.append(FileDigest(path=relative, sha256=sha, size=size))
        else:
            raise TreeDigestError(f"special files are not allowed: {relative}")


def build_manifest(
    root: str | PathLike[str],
    exclude: Iterable[str] = (),
) -> DirectoryManifest:
    """Hash every regular file below ``root`` and return a sorted manifest.

    ``exclude`` holds glob patterns (see module docstring).  ``None`` is not
    accepted for ``exclude``; pass an empty iterable instead.
    """
    if not isinstance(root, (str, PathLike)):
        raise TypeError(f"root must be a path, not {type(root).__name__}")
    root_text = os.fspath(root)
    if not isinstance(root_text, str):
        raise TypeError("root must be a str path, not bytes")
    if "\x00" in root_text:
        raise TreeDigestError("root must not contain NUL characters")
    if isinstance(exclude, (str, bytes)) or not isinstance(exclude, Iterable):
        raise TypeError("exclude must be an iterable of glob patterns, not a single string")
    patterns = tuple(_check_pattern(pattern) for pattern in exclude)

    root_path = Path(root_text)
    if not os.path.lexists(root_path):
        raise TreeDigestError(f"root does not exist: {root_text}")
    if os.path.islink(root_path):
        raise TreeDigestError(f"symbolic links are not allowed: {root_text}")
    if not os.path.isdir(root_path):
        raise TreeDigestError(f"root is not a directory: {root_text}")

    out: list[FileDigest] = []
    _walk(root_text, "", patterns, out)
    out.sort(key=lambda record: record.path)
    return DirectoryManifest(entries=tuple(out))


def render_manifest(manifest: DirectoryManifest) -> str:
    """Return the canonical text form: one ``sha256  size  path`` line per file."""
    if not isinstance(manifest, DirectoryManifest):
        raise TypeError(f"manifest must be a DirectoryManifest, not {type(manifest).__name__}")
    return "".join(f"{entry.sha256}  {entry.size}  {entry.path}\n" for entry in manifest.entries)


def manifest_digest(manifest: DirectoryManifest) -> str:
    """Return the SHA-256 hex digest of the canonical manifest text."""
    return hashlib.sha256(render_manifest(manifest).encode("utf-8")).hexdigest()


def diff_manifests(old: DirectoryManifest, new: DirectoryManifest) -> ManifestDiff:
    """Compare two manifests by path and content digest."""
    if not isinstance(old, DirectoryManifest):
        raise TypeError(f"old must be a DirectoryManifest, not {type(old).__name__}")
    if not isinstance(new, DirectoryManifest):
        raise TypeError(f"new must be a DirectoryManifest, not {type(new).__name__}")
    old_by_path = {entry.path: entry for entry in old.entries}
    new_by_path = {entry.path: entry for entry in new.entries}
    added = sorted(set(new_by_path) - set(old_by_path))
    removed = sorted(set(old_by_path) - set(new_by_path))
    changed = sorted(
        path
        for path in set(old_by_path) & set(new_by_path)
        if old_by_path[path].sha256 != new_by_path[path].sha256
        or old_by_path[path].size != new_by_path[path].size
    )
    return ManifestDiff(added=tuple(added), removed=tuple(removed), changed=tuple(changed))
