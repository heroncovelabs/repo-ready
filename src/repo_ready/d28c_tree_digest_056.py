"""Canonical SHA-256 manifests of directory trees (variant d28c-056).

``build_manifest`` walks a directory and records every regular file as a
``FileEntry`` (POSIX relative path, size in bytes, SHA-256 of its contents).
Entries are sorted by path, so the same tree always yields the same
``Manifest`` and the same ``Manifest.digest`` regardless of filesystem
iteration order or modification times.

Exclusion patterns use ``fnmatch`` syntax.  A pattern without ``/`` is matched
against each file or directory name (``*.pyc``, ``__pycache__``); a pattern
containing ``/`` is matched against the whole relative path (``docs/*.tmp``;
as in ``fnmatch``, ``*`` also matches ``/``).  Excluded directories are not
descended into.  Symbolic links anywhere in the tree (including the root
itself) are rejected rather than followed, unless an exclusion pattern skips
them first.

Manifests serialise to one line per file (``<sha256> <size> <path>``) via
``Manifest.to_text`` and parse back with ``parse_manifest``; ``diff_manifests``
reports added, removed and changed paths between two manifests.  All invalid
input raises ``TreeDigestError``.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_SIZE_RE = re.compile(r"0|[1-9][0-9]*")


class TreeDigestError(ValueError):
    """Raised for invalid arguments, unsupported tree contents or malformed manifests."""


def _validate_path(path: object) -> str:
    if not isinstance(path, str) or not path:
        raise TreeDigestError("path must be a non-empty string")
    if any(ch in path for ch in "\\\n\r\x00"):
        raise TreeDigestError(f"path contains a forbidden character: {path!r}")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError:
        raise TreeDigestError(f"path is not valid UTF-8: {path!r}") from None
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise TreeDigestError(f"path must be a normalised relative POSIX path: {path!r}")
    return path


@dataclass(frozen=True)
class FileEntry:
    """One regular file: relative POSIX path, size in bytes and content SHA-256."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0:
            raise TreeDigestError(f"size must be a non-negative integer: {self.size!r}")
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise TreeDigestError(f"sha256 must be 64 lowercase hex characters: {self.sha256!r}")

    def to_line(self) -> str:
        return f"{self.sha256} {self.size} {self.path}"


@dataclass(frozen=True)
class Manifest:
    """Path-sorted, duplicate-free collection of ``FileEntry`` records."""

    entries: tuple[FileEntry, ...] = field(default=())

    def __post_init__(self) -> None:
        if isinstance(self.entries, (str, bytes)) or not isinstance(self.entries, Iterable):
            raise TreeDigestError("entries must be an iterable of FileEntry")
        entries = tuple(self.entries)
        for entry in entries:
            if not isinstance(entry, FileEntry):
                raise TreeDigestError(f"entries must be FileEntry instances, got {type(entry).__name__}")
        entries = tuple(sorted(entries, key=lambda entry: entry.path))
        for previous, current in zip(entries, entries[1:]):
            if previous.path == current.path:
                raise TreeDigestError(f"duplicate path in manifest: {current.path!r}")
        object.__setattr__(self, "entries", entries)

    def to_text(self) -> str:
        """Return the canonical serialisation: one ``\\n``-terminated line per entry."""
        return "".join(entry.to_line() + "\n" for entry in self.entries)

    @property
    def digest(self) -> str:
        """SHA-256 of ``to_text()``; identifies the whole tree."""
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


def _validate_patterns(exclude: object) -> tuple[str, ...]:
    if isinstance(exclude, (str, bytes)) or not isinstance(exclude, Sequence):
        raise TreeDigestError("exclude must be a sequence of glob patterns, not a single string")
    for pattern in exclude:
        if not isinstance(pattern, str) or not pattern.strip():
            raise TreeDigestError(f"exclude patterns must be non-empty strings: {pattern!r}")
    return tuple(exclude)


def _is_excluded(rel_path: str, name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatchcase(rel_path if "/" in pattern else name, pattern) for pattern in patterns)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(root: str | os.PathLike[str], exclude: Sequence[str] = ()) -> Manifest:
    """Hash every regular file under ``root`` that no ``exclude`` pattern matches."""
    if not isinstance(root, (str, os.PathLike)):
        raise TreeDigestError("root must be a path")
    patterns = _validate_patterns(exclude)
    root_path = Path(root)
    if root_path.is_symlink():
        raise TreeDigestError(f"root must not be a symlink: {os.fspath(root)!r}")
    if not root_path.is_dir():
        raise TreeDigestError(f"root is not a directory: {os.fspath(root)!r}")

    entries: list[FileEntry] = []
    pending: list[tuple[Path, str]] = [(root_path, "")]
    try:
        while pending:
            directory, prefix = pending.pop()
            for child in directory.iterdir():
                rel_path = prefix + child.name
                if _is_excluded(rel_path, child.name, patterns):
                    continue
                mode = child.lstat().st_mode
                if stat.S_ISLNK(mode):
                    raise TreeDigestError(f"symlinks are not allowed: {rel_path!r}")
                if stat.S_ISDIR(mode):
                    pending.append((child, rel_path + "/"))
                elif stat.S_ISREG(mode):
                    entries.append(FileEntry(rel_path, child.stat().st_size, _hash_file(child)))
                else:
                    raise TreeDigestError(f"unsupported file type: {rel_path!r}")
    except OSError as exc:
        raise TreeDigestError(f"cannot read tree: {exc.strerror or exc}") from exc
    return Manifest(tuple(entries))


def parse_manifest(text: str) -> Manifest:
    """Parse ``Manifest.to_text`` output; blank input yields an empty manifest."""
    if not isinstance(text, str):
        raise TreeDigestError("manifest text must be a string")
    if text and not text.endswith("\n"):
        raise TreeDigestError("manifest text must end with a newline")
    entries: list[FileEntry] = []
    for number, line in enumerate(text[:-1].split("\n") if text else (), start=1):
        parts = line.split(" ", 2)
        if len(parts) != 3 or not _SIZE_RE.fullmatch(parts[1]):
            raise TreeDigestError(f"malformed manifest line {number}")
        sha256, size, path = parts
        try:
            entries.append(FileEntry(path, int(size), sha256))
        except TreeDigestError as exc:
            raise TreeDigestError(f"malformed manifest line {number}: {exc}") from exc
    return Manifest(tuple(entries))


def diff_manifests(old: Manifest, new: Manifest) -> ManifestDiff:
    """Compare two manifests; ``changed`` lists paths whose size or hash differ."""
    if not isinstance(old, Manifest) or not isinstance(new, Manifest):
        raise TreeDigestError("diff_manifests expects two Manifest instances")
    old_by_path = {entry.path: entry for entry in old.entries}
    new_by_path = {entry.path: entry for entry in new.entries}
    return ManifestDiff(
        added=tuple(sorted(new_by_path.keys() - old_by_path.keys())),
        removed=tuple(sorted(old_by_path.keys() - new_by_path.keys())),
        changed=tuple(
            sorted(path for path in old_by_path.keys() & new_by_path.keys() if old_by_path[path] != new_by_path[path])
        ),
    )
