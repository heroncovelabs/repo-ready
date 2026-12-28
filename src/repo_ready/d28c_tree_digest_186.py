"""Canonical SHA-256 manifests for directory trees (variant d28c-186).

``build_manifest`` walks a directory and records, for every regular file, its
POSIX-style path relative to the root, its byte size and the SHA-256 digest of
its contents.  Entries are always sorted by path, so the same tree content
always yields the same ``Manifest``.  ``tree_digest`` hashes the canonical
text form of that manifest into a single hex digest, and ``diff_manifests``
reports which paths were added, removed or changed between two manifests.

Rules:

- ``exclude`` is a sequence of glob patterns matched with ``fnmatch.fnmatchcase``
  against each file's and directory's relative POSIX path.  A matching
  directory's whole subtree is skipped.  ``None`` means no exclusions.
- Any symbolic link found in the walked tree raises ``SymlinkRejectedError``,
  including one whose path matches an exclusion pattern.  Special files (FIFOs,
  sockets, devices) raise ``TreeDigestError``.  The root itself must be a real
  directory, not a symlink.
- Empty directories contribute nothing; only regular files are recorded.
- Paths containing a newline, carriage return, NUL or backslash character
  cannot be represented in the canonical form and raise ``TreeDigestError``.

Only the standard library is used.  Invalid arguments raise ``TypeError`` for
wrong types and ``ValueError`` (or its subclass ``TreeDigestError``) for
wrong values.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
from dataclasses import dataclass
from typing import Final

__all__ = [
    "MANIFEST_VERSION",
    "Manifest",
    "ManifestDiff",
    "ManifestEntry",
    "SymlinkRejectedError",
    "TreeDigestError",
    "build_manifest",
    "diff_manifests",
    "manifest_digest",
    "tree_digest",
]

MANIFEST_VERSION: Final[str] = "d28c-186"

_CHUNK_SIZE: Final[int] = 1 << 16
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{64}")
_FORBIDDEN_PATH_CHARS: Final[tuple[str, ...]] = ("\n", "\r", "\0")


class TreeDigestError(ValueError):
    """Raised for invalid arguments, malformed records or unsupported files."""


class SymlinkRejectedError(TreeDigestError):
    """Raised when a symbolic link is found inside the tree being digested."""


@dataclass(frozen=True)
class ManifestEntry:
    """One regular file: relative POSIX ``path``, byte ``size``, ``sha256``."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _check_relative_path(self.path)
        if type(self.size) is not int:
            raise TypeError("size must be an int")
        if self.size < 0:
            raise TreeDigestError("size must be non-negative")
        if type(self.sha256) is not str:
            raise TypeError("sha256 must be a str")
        if _SHA256_RE.fullmatch(self.sha256) is None:
            raise TreeDigestError("sha256 must be 64 lowercase hex characters")


@dataclass(frozen=True)
class Manifest:
    """Immutable, path-sorted collection of ``ManifestEntry`` records."""

    entries: tuple[ManifestEntry, ...]

    def __post_init__(self) -> None:
        if type(self.entries) is not tuple:
            raise TypeError("entries must be a tuple")
        previous: str | None = None
        for entry in self.entries:
            if type(entry) is not ManifestEntry:
                raise TypeError("entries must contain only ManifestEntry objects")
            if previous is not None:
                if entry.path == previous:
                    raise TreeDigestError(f"duplicate path in manifest: {entry.path!r}")
                if entry.path < previous:
                    raise TreeDigestError("manifest entries must be sorted by path")
            previous = entry.path

    def __len__(self) -> int:
        return len(self.entries)


@dataclass(frozen=True)
class ManifestDiff:
    """Paths added, removed or changed (content or size) between two manifests."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]

    @property
    def identical(self) -> bool:
        return not (self.added or self.removed or self.changed)


def _check_relative_path(path: object) -> None:
    if type(path) is not str:
        raise TypeError("path must be a str")
    if not path:
        raise TreeDigestError("path must not be empty")
    if any(ch in path for ch in _FORBIDDEN_PATH_CHARS):
        raise TreeDigestError("path must not contain newline or NUL characters")
    if path.startswith("/") or "\\" in path:
        raise TreeDigestError(f"path must be relative and use '/' separators: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise TreeDigestError(f"path has an empty, '.' or '..' segment: {path!r}")


def _check_exclude(exclude: object) -> tuple[str, ...]:
    if exclude is None:
        return ()
    if type(exclude) not in (list, tuple):
        raise TypeError("exclude must be a list or tuple of str, or None")
    patterns: list[str] = []
    for pattern in exclude:
        if type(pattern) is not str:
            raise TypeError("each exclude pattern must be a str")
        if not pattern:
            raise TreeDigestError("exclude patterns must not be empty")
        if any(ch in pattern for ch in _FORBIDDEN_PATH_CHARS):
            raise TreeDigestError("exclude patterns must not contain newline or NUL")
        patterns.append(pattern)
    return tuple(patterns)


def _check_root(root: object) -> str:
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError("root must be a str or path-like object")
    text = os.fspath(root)
    if type(text) is not str:
        raise TypeError("root must be a str or path-like object")
    if not text:
        raise TreeDigestError("root must not be empty")
    if os.path.islink(text):
        raise SymlinkRejectedError("root must not be a symbolic link")
    if not os.path.isdir(text):
        raise TreeDigestError("root must be an existing directory")
    return text


def _is_excluded(rel: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(rel, pattern) for pattern in patterns)


def _hash_file(path: str) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _walk(
    base: str,
    rel_dir: str,
    patterns: tuple[str, ...],
    out: list[ManifestEntry],
) -> None:
    with os.scandir(os.path.join(base, rel_dir) if rel_dir else base) as it:
        children = sorted(it, key=lambda entry: entry.name)
    for child in children:
        rel = f"{rel_dir}/{child.name}" if rel_dir else child.name
        _check_relative_path(rel)
        if child.is_symlink():
            raise SymlinkRejectedError(f"symbolic link rejected: {rel!r}")
        if _is_excluded(rel, patterns):
            continue
        if child.is_dir(follow_symlinks=False):
            _walk(base, rel, patterns, out)
        elif child.is_file(follow_symlinks=False):
            size, sha = _hash_file(child.path)
            out.append(ManifestEntry(path=rel, size=size, sha256=sha))
        else:
            raise TreeDigestError(f"unsupported special file: {rel!r}")


def build_manifest(root: object, exclude: object = None) -> Manifest:
    """Return the canonical ``Manifest`` of the regular files under ``root``.

    ``exclude`` is an optional list/tuple of glob patterns (see module docs).
    """
    base = _check_root(root)
    patterns = _check_exclude(exclude)
    entries: list[ManifestEntry] = []
    _walk(base, "", patterns, entries)
    entries.sort(key=lambda entry: entry.path)
    return Manifest(entries=tuple(entries))


def manifest_digest(manifest: object) -> str:
    """Return the SHA-256 hex digest of the canonical text form of ``manifest``.

    Each entry becomes one line ``"<sha256> <size> <path>\\n"`` in path order,
    preceded by a ``"# d28c-186"`` header line.
    """
    if type(manifest) is not Manifest:
        raise TypeError("manifest must be a Manifest")
    digest = hashlib.sha256()
    digest.update(f"# {MANIFEST_VERSION}\n".encode("utf-8"))
    for entry in manifest.entries:
        line = f"{entry.sha256} {entry.size} {entry.path}\n"
        digest.update(line.encode("utf-8"))
    return digest.hexdigest()


def tree_digest(root: object, exclude: object = None) -> str:
    """Return the canonical SHA-256 digest of the tree under ``root``."""
    return manifest_digest(build_manifest(root, exclude))


def diff_manifests(old: object, new: object) -> ManifestDiff:
    """Compare two manifests and report added, removed and changed paths.

    A path is ``changed`` when its size or SHA-256 differs.  All three result
    tuples are sorted.
    """
    if type(old) is not Manifest or type(new) is not Manifest:
        raise TypeError("old and new must be Manifest objects")
    old_map = {entry.path: entry for entry in old.entries}
    new_map = {entry.path: entry for entry in new.entries}
    added = sorted(p for p in new_map if p not in old_map)
    removed = sorted(p for p in old_map if p not in new_map)
    changed = sorted(
        p
        for p in old_map.keys() & new_map.keys()
        if old_map[p].sha256 != new_map[p].sha256 or old_map[p].size != new_map[p].size
    )
    return ManifestDiff(added=tuple(added), removed=tuple(removed), changed=tuple(changed))
