"""Canonical SHA-256 manifests of a directory tree (variant d28c-196).

``build_manifest`` walks a directory and records every regular file as a
``FileEntry`` (POSIX relative path, size in bytes, SHA-256 of its contents).
Entries are always sorted by path, so the same tree yields the same manifest
regardless of filesystem enumeration order.  The manifest digest is the
SHA-256 of its canonical text form, one ``<sha256>  <size>  <path>`` line per
entry.

Exclusions are ``fnmatch`` glob patterns matched case-sensitively against the
POSIX relative path; ``*`` also matches ``/`` so ``*.pyc`` excludes nested
files.  A matching directory is pruned along with everything beneath it.

Symbolic links (including a symlinked root) and special files such as FIFOs
are rejected with ``TreeDigestError`` rather than followed or skipped, so a
manifest never silently depends on content outside the tree.

``parse_manifest`` reads the canonical text back, rejecting malformed,
unsorted, or duplicate records, and ``diff_manifests`` compares two manifests.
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
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_SIZE_RE = re.compile(r"0|[1-9][0-9]*")
_SEPARATOR = "  "


class TreeDigestError(ValueError):
    """Raised for invalid arguments, unsupported tree contents, or bad manifests."""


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
            raise TreeDigestError(f"sha256 must be 64 lowercase hex characters: {self.sha256!r}")

    def to_line(self) -> str:
        """Return the canonical manifest line for this entry (no newline)."""
        return f"{self.sha256}{_SEPARATOR}{self.size}{_SEPARATOR}{self.path}"


@dataclass(frozen=True)
class TreeManifest:
    """Path-sorted file entries plus the digest of their canonical text."""

    entries: tuple[FileEntry, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple) or not all(isinstance(e, FileEntry) for e in self.entries):
            raise TreeDigestError("entries must be a tuple of FileEntry")
        paths = [entry.path for entry in self.entries]
        for previous, current in zip(paths, paths[1:]):
            if previous == current:
                raise TreeDigestError(f"duplicate path: {current!r}")
            if previous > current:
                raise TreeDigestError(f"entries are not sorted by path: {current!r}")

    def render(self) -> str:
        """Return the canonical text form: one line per entry, each newline-terminated."""
        return "".join(entry.to_line() + "\n" for entry in self.entries)

    @property
    def digest(self) -> str:
        """SHA-256 hex digest of ``render()`` encoded as UTF-8."""
        return hashlib.sha256(self.render().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ManifestDiff:
    """Sorted paths that differ between an ``old`` and a ``new`` manifest."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.changed)


def build_manifest(root: str | os.PathLike[str], exclude: Iterable[str] = ()) -> TreeManifest:
    """Hash every regular file under ``root`` that no ``exclude`` pattern matches."""
    if not isinstance(root, (str, os.PathLike)):
        raise TreeDigestError(f"root must be a path: {root!r}")
    patterns = _validate_patterns(exclude)
    root_path = Path(root)
    if root_path.is_symlink():
        raise TreeDigestError(f"root is a symlink: {str(root_path)!r}")
    if not root_path.is_dir():
        raise TreeDigestError(f"root is not a directory: {str(root_path)!r}")

    entries: list[FileEntry] = []
    _walk(root_path, "", patterns, entries)
    entries.sort(key=lambda entry: entry.path)
    return TreeManifest(tuple(entries))


def parse_manifest(text: str) -> TreeManifest:
    """Parse the output of ``TreeManifest.render`` back into a manifest."""
    if not isinstance(text, str):
        raise TreeDigestError(f"manifest text must be a str: {type(text).__name__}")
    if not text:
        return TreeManifest(())
    if not text.endswith("\n"):
        raise TreeDigestError("manifest text must end with a newline")

    entries: list[FileEntry] = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        parts = line.split(_SEPARATOR, 2)
        if len(parts) != 3 or not _SIZE_RE.fullmatch(parts[1]):
            raise TreeDigestError(f"malformed manifest line {number}")
        digest, size, path = parts
        try:
            entries.append(FileEntry(path=path, size=int(size), sha256=digest))
        except TreeDigestError as exc:
            raise TreeDigestError(f"malformed manifest line {number}: {exc}") from None
    return TreeManifest(tuple(entries))


def diff_manifests(old: TreeManifest, new: TreeManifest) -> ManifestDiff:
    """Report paths added, removed, or whose size or content changed."""
    if not isinstance(old, TreeManifest) or not isinstance(new, TreeManifest):
        raise TreeDigestError("diff_manifests expects two TreeManifest instances")
    old_by_path = {entry.path: entry for entry in old.entries}
    new_by_path = {entry.path: entry for entry in new.entries}
    return ManifestDiff(
        added=tuple(sorted(new_by_path.keys() - old_by_path.keys())),
        removed=tuple(sorted(old_by_path.keys() - new_by_path.keys())),
        changed=tuple(
            sorted(path for path in old_by_path.keys() & new_by_path.keys() if old_by_path[path] != new_by_path[path])
        ),
    )


def _walk(directory: Path, prefix: str, patterns: tuple[str, ...], entries: list[FileEntry]) -> None:
    with os.scandir(directory) as scanner:
        children = sorted(scanner, key=lambda child: child.name)
    for child in children:
        relative = prefix + child.name
        if any(fnmatch.fnmatchcase(relative, pattern) for pattern in patterns):
            continue
        mode = child.stat(follow_symlinks=False).st_mode
        if stat.S_ISLNK(mode):
            raise TreeDigestError(f"symlinks are not supported: {relative!r}")
        if stat.S_ISDIR(mode):
            _walk(Path(child.path), relative + "/", patterns, entries)
        elif stat.S_ISREG(mode):
            entries.append(_hash_file(Path(child.path), relative))
        else:
            raise TreeDigestError(f"unsupported file type: {relative!r}")


def _hash_file(path: Path, relative: str) -> FileEntry:
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            hasher.update(chunk)
            size += len(chunk)
    return FileEntry(path=relative, size=size, sha256=hasher.hexdigest())


def _validate_patterns(exclude: Iterable[str]) -> tuple[str, ...]:
    if isinstance(exclude, (str, bytes)):
        raise TreeDigestError("exclude must be an iterable of patterns, not a single string")
    try:
        patterns = tuple(exclude)
    except TypeError:
        raise TreeDigestError(f"exclude must be an iterable of patterns: {exclude!r}") from None
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip() or "\x00" in pattern:
            raise TreeDigestError(f"invalid exclude pattern: {pattern!r}")
    return patterns


def _validate_path(path: object) -> None:
    if not isinstance(path, str) or not path:
        raise TreeDigestError(f"path must be a non-empty str: {path!r}")
    if any(char in path for char in "\n\r\x00\\"):
        raise TreeDigestError(f"path contains an unsupported character: {path!r}")
    if path.startswith("/") or any(part in ("", ".", "..") for part in path.split("/")):
        raise TreeDigestError(f"path must be a normalized relative POSIX path: {path!r}")
