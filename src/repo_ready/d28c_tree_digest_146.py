"""Canonical SHA-256 manifests of directory trees (variant d28c-146).

``build_manifest`` walks a directory and records one ``FileEntry`` per regular
file: its POSIX path relative to the root, its size in bytes, and the SHA-256
digest of its contents.  Entries are sorted by path, so the same tree always
yields the same manifest regardless of filesystem enumeration order.

Glob patterns passed as ``exclude`` are matched with ``fnmatch.fnmatchcase``.
A pattern containing ``/`` is matched against the full relative path; any
other pattern is matched against the entry's base name.  Excluded directories
are not descended into.  Symlinks and other non-regular files that are not
excluded raise ``TreeDigestError`` rather than being silently followed.

A manifest serialises to canonical text, one ``<sha256>  <size>  <path>`` line
per entry, and its ``digest`` is the SHA-256 of that text.  ``parse_manifest``
reads the text back with strict validation, and ``diff_manifests`` reports the
paths added, removed, and changed between two manifests.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

_CHUNK_SIZE = 1 << 16
_SEPARATOR = "  "
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_SIZE_RE = re.compile(r"0|[1-9][0-9]*")


class TreeDigestError(ValueError):
    """Raised for invalid arguments, unsupported tree entries, or malformed manifests."""


def _validate_path(path: object) -> str:
    if not isinstance(path, str) or not path:
        raise TreeDigestError("path must be a non-empty string")
    if "\n" in path or "\r" in path or "\\" in path:
        raise TreeDigestError(f"path contains a forbidden character: {path!r}")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise TreeDigestError(f"path is not a normalised relative POSIX path: {path!r}")
    return path


@dataclass(frozen=True)
class FileEntry:
    """One regular file in a manifest."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0:
            raise TreeDigestError(f"size must be a non-negative int: {self.size!r}")
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise TreeDigestError(f"sha256 must be 64 lowercase hex digits: {self.sha256!r}")

    def to_line(self) -> str:
        return f"{self.sha256}{_SEPARATOR}{self.size}{_SEPARATOR}{self.path}"


@dataclass(frozen=True)
class Manifest:
    """A set of file entries with unique paths, held in sorted path order."""

    entries: tuple[FileEntry, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple) or not all(
            isinstance(entry, FileEntry) for entry in self.entries
        ):
            raise TreeDigestError("entries must be a tuple of FileEntry")
        paths = [entry.path for entry in self.entries]
        if len(set(paths)) != len(paths):
            raise TreeDigestError("manifest contains duplicate paths")
        if paths != sorted(paths):
            raise TreeDigestError("manifest entries must be sorted by path")

    @classmethod
    def from_entries(cls, entries: Iterable[FileEntry]) -> Manifest:
        """Build a manifest from entries in any order."""
        return cls(tuple(sorted(entries, key=lambda entry: entry.path)))

    def to_text(self) -> str:
        """Return the canonical text form: one newline-terminated line per entry."""
        return "".join(entry.to_line() + "\n" for entry in self.entries)

    @property
    def digest(self) -> str:
        """SHA-256 of the canonical text form."""
        return hashlib.sha256(self.to_text().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ManifestDiff:
    """Sorted paths that differ between an old and a new manifest."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.changed)


def _validate_patterns(exclude: Iterable[str]) -> tuple[str, ...]:
    if isinstance(exclude, str):
        raise TreeDigestError("exclude must be an iterable of patterns, not a string")
    patterns = tuple(exclude)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern:
            raise TreeDigestError(f"exclude pattern must be a non-empty string: {pattern!r}")
    return patterns


def _is_excluded(rel_path: str, patterns: tuple[str, ...]) -> bool:
    name = rel_path.rsplit("/", 1)[-1]
    return any(
        fnmatch.fnmatchcase(rel_path if "/" in pattern else name, pattern)
        for pattern in patterns
    )


def _hash_file(path: str) -> tuple[int, str]:
    hasher = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            hasher.update(chunk)
            size += len(chunk)
    return size, hasher.hexdigest()


def build_manifest(root: str | os.PathLike[str], exclude: Iterable[str] = ()) -> Manifest:
    """Hash every regular file under ``root`` that no ``exclude`` pattern matches."""
    patterns = _validate_patterns(exclude)
    root_path = Path(root)
    if root_path.is_symlink():
        raise TreeDigestError(f"root must not be a symlink: {root_path}")
    if not root_path.is_dir():
        raise TreeDigestError(f"root is not a directory: {root_path}")

    entries: list[FileEntry] = []
    pending: list[tuple[str, str]] = [(os.fspath(root_path), "")]
    while pending:
        directory, prefix = pending.pop()
        with os.scandir(directory) as iterator:
            children = sorted(iterator, key=lambda child: child.name)
        for child in children:
            rel_path = prefix + child.name
            if _is_excluded(rel_path, patterns):
                continue
            mode = child.stat(follow_symlinks=False).st_mode
            if stat.S_ISLNK(mode):
                raise TreeDigestError(f"symlinks are not supported: {rel_path}")
            if stat.S_ISDIR(mode):
                pending.append((child.path, rel_path + "/"))
            elif stat.S_ISREG(mode):
                size, digest = _hash_file(child.path)
                entries.append(FileEntry(rel_path, size, digest))
            else:
                raise TreeDigestError(f"unsupported file type: {rel_path}")
    return Manifest.from_entries(entries)


def parse_manifest(text: str) -> Manifest:
    """Parse canonical manifest text, rejecting malformed or unordered records."""
    if not isinstance(text, str):
        raise TreeDigestError("manifest text must be a string")
    if not text:
        return Manifest(())
    if not text.endswith("\n"):
        raise TreeDigestError("manifest text must end with a newline")
    entries = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        fields = line.split(_SEPARATOR, 2)
        if len(fields) != 3 or not _SIZE_RE.fullmatch(fields[1]):
            raise TreeDigestError(f"malformed manifest record on line {number}")
        sha256, size, path = fields
        try:
            entries.append(FileEntry(path, int(size), sha256))
        except TreeDigestError as exc:
            raise TreeDigestError(f"invalid manifest record on line {number}: {exc}") from None
    return Manifest(tuple(entries))


def diff_manifests(old: Manifest, new: Manifest) -> ManifestDiff:
    """Compare two manifests; a path is changed when its size or digest differs."""
    if not isinstance(old, Manifest) or not isinstance(new, Manifest):
        raise TreeDigestError("diff_manifests expects two Manifest instances")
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
