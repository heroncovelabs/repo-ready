"""Canonical SHA-256 manifests of directory trees (variant d28c-136).

``build_manifest`` walks a directory and records one ``ManifestEntry`` per
regular file: its POSIX-style path relative to the root, its size in bytes and
the SHA-256 digest of its contents.  Directories themselves are not recorded,
so empty directories do not affect the manifest.

Exclusions are ``fnmatch`` glob patterns (case-sensitive).  A pattern is
matched against the full relative path; a pattern without ``/`` is also
matched against the entry's base name, so ``"*.pyc"`` excludes such files at
any depth.  Excluding a directory skips its whole subtree.  Note that ``*``
also matches ``/`` in ``fnmatch``.

Symbolic links are rejected with ``TreeDigestError`` (as are sockets, FIFOs
and other non-regular files) unless an exclusion pattern skips them first.

The canonical text form has one line per entry, sorted by path::

    <sha256> <size> <path>\\n

``TreeManifest.digest`` is the SHA-256 of that text encoded as UTF-8, so equal
trees always produce identical digests.  ``parse_manifest`` reads the text
form back and rejects malformed, unsorted or duplicate records, and
``diff_manifests`` reports added, removed and changed paths between two
manifests.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterable
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_SIZE_RE = re.compile(r"0|[1-9][0-9]*")


class TreeDigestError(ValueError):
    """Raised for invalid arguments, malformed manifests or unsupported trees."""


def _validate_path(path: object) -> str:
    if not isinstance(path, str):
        raise TreeDigestError(f"path must be a str, got {type(path).__name__}")
    if not path:
        raise TreeDigestError("path must not be empty")
    if "\n" in path or "\r" in path or "\x00" in path:
        raise TreeDigestError(f"path contains a forbidden control character: {path!r}")
    if path.startswith("/"):
        raise TreeDigestError(f"path must be relative: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise TreeDigestError(f"path has an empty, '.' or '..' component: {path!r}")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError:
        raise TreeDigestError(f"path is not valid UTF-8: {path!r}") from None
    return path


@dataclass(frozen=True)
class ManifestEntry:
    """One regular file: relative POSIX path, size in bytes and SHA-256 hex."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if isinstance(self.size, bool) or not isinstance(self.size, int):
            raise TreeDigestError(f"size must be an int, got {type(self.size).__name__}")
        if self.size < 0:
            raise TreeDigestError(f"size must be non-negative, got {self.size}")
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise TreeDigestError(f"sha256 must be 64 lowercase hex digits: {self.sha256!r}")

    def to_line(self) -> str:
        """Return the canonical manifest line for this entry, newline included."""
        return f"{self.sha256} {self.size} {self.path}\n"


@dataclass(frozen=True)
class TreeManifest:
    """Entries of a tree, stored sorted by path; duplicate paths are rejected."""

    entries: tuple[ManifestEntry, ...] = field(default=())

    def __post_init__(self) -> None:
        entries = tuple(self.entries)
        for entry in entries:
            if not isinstance(entry, ManifestEntry):
                raise TreeDigestError(
                    f"entries must be ManifestEntry, got {type(entry).__name__}"
                )
        ordered = tuple(sorted(entries, key=lambda entry: entry.path))
        for previous, current in zip(ordered, ordered[1:]):
            if previous.path == current.path:
                raise TreeDigestError(f"duplicate path: {current.path!r}")
        object.__setattr__(self, "entries", ordered)

    def to_text(self) -> str:
        """Return the canonical text form (empty string for an empty manifest)."""
        return "".join(entry.to_line() for entry in self.entries)

    @property
    def digest(self) -> str:
        """SHA-256 hex digest of the canonical text form."""
        return hashlib.sha256(self.to_text().encode("utf-8")).hexdigest()

    def by_path(self) -> dict[str, ManifestEntry]:
        """Return a mapping from path to entry, in sorted path order."""
        return {entry.path: entry for entry in self.entries}


@dataclass(frozen=True)
class ManifestDiff:
    """Sorted paths that were added, removed or changed between two manifests."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.changed)


def _validate_patterns(exclude: Iterable[str]) -> tuple[str, ...]:
    if isinstance(exclude, (str, bytes)):
        raise TreeDigestError("exclude must be an iterable of patterns, not a single string")
    try:
        patterns = tuple(exclude)
    except TypeError:
        raise TreeDigestError("exclude must be an iterable of patterns") from None
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern:
            raise TreeDigestError(f"exclude patterns must be non-empty str: {pattern!r}")
    return patterns


def _is_excluded(rel_path: str, name: str, patterns: tuple[str, ...]) -> bool:
    return any(
        fnmatchcase(rel_path, pattern) or ("/" not in pattern and fnmatchcase(name, pattern))
        for pattern in patterns
    )


def _hash_file(path: str) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def _walk(directory: str, prefix: str, patterns: tuple[str, ...]) -> Iterable[ManifestEntry]:
    with os.scandir(directory) as iterator:
        children = sorted(iterator, key=lambda child: child.name)
    for child in children:
        rel_path = prefix + child.name
        if _is_excluded(rel_path, child.name, patterns):
            continue
        if child.is_symlink():
            raise TreeDigestError(f"symbolic links are not supported: {rel_path!r}")
        if child.is_dir(follow_symlinks=False):
            yield from _walk(child.path, rel_path + "/", patterns)
        elif child.is_file(follow_symlinks=False):
            size, sha256 = _hash_file(child.path)
            yield ManifestEntry(_validate_path(rel_path), size, sha256)
        else:
            raise TreeDigestError(f"unsupported file type: {rel_path!r}")


def build_manifest(root: str | os.PathLike[str], exclude: Iterable[str] = ()) -> TreeManifest:
    """Hash every regular file under ``root`` that no ``exclude`` pattern skips."""
    if not isinstance(root, (str, os.PathLike)):
        raise TreeDigestError(f"root must be a path, got {type(root).__name__}")
    patterns = _validate_patterns(exclude)
    root_path = Path(root)
    try:
        mode = os.lstat(root_path).st_mode
    except OSError:
        raise TreeDigestError(f"root does not exist: {str(root_path)!r}") from None
    if stat.S_ISLNK(mode):
        raise TreeDigestError(f"root must not be a symbolic link: {str(root_path)!r}")
    if not stat.S_ISDIR(mode):
        raise TreeDigestError(f"root is not a directory: {str(root_path)!r}")
    try:
        return TreeManifest(tuple(_walk(os.fspath(root_path), "", patterns)))
    except OSError as error:
        raise TreeDigestError(f"cannot read tree: {error.strerror}") from None


def tree_digest(root: str | os.PathLike[str], exclude: Iterable[str] = ()) -> str:
    """Return the SHA-256 digest of the canonical manifest of ``root``."""
    return build_manifest(root, exclude).digest


def parse_manifest(text: str) -> TreeManifest:
    """Parse canonical manifest text; records must be well formed and sorted."""
    if not isinstance(text, str):
        raise TreeDigestError(f"manifest text must be a str, got {type(text).__name__}")
    if text and not text.endswith("\n"):
        raise TreeDigestError("manifest text must end with a newline")
    entries: list[ManifestEntry] = []
    for number, line in enumerate(text.split("\n")[:-1], start=1):
        parts = line.split(" ", 2)
        if len(parts) != 3:
            raise TreeDigestError(f"line {number}: expected '<sha256> <size> <path>'")
        sha256, size, path = parts
        if not _SIZE_RE.fullmatch(size):
            raise TreeDigestError(f"line {number}: size must be a non-negative integer")
        try:
            entry = ManifestEntry(path, int(size), sha256)
        except TreeDigestError as error:
            raise TreeDigestError(f"line {number}: {error}") from None
        if entries and entry.path <= entries[-1].path:
            raise TreeDigestError(f"line {number}: path is duplicate or out of order")
        entries.append(entry)
    return TreeManifest(tuple(entries))


def diff_manifests(old: TreeManifest, new: TreeManifest) -> ManifestDiff:
    """Compare two manifests; a path is changed when its size or digest differs."""
    for name, value in (("old", old), ("new", new)):
        if not isinstance(value, TreeManifest):
            raise TreeDigestError(f"{name} must be a TreeManifest, got {type(value).__name__}")
    old_entries = old.by_path()
    new_entries = new.by_path()
    return ManifestDiff(
        added=tuple(sorted(new_entries.keys() - old_entries.keys())),
        removed=tuple(sorted(old_entries.keys() - new_entries.keys())),
        changed=tuple(
            sorted(
                path
                for path in old_entries.keys() & new_entries.keys()
                if old_entries[path] != new_entries[path]
            )
        ),
    )
