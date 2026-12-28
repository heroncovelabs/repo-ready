"""Canonical SHA-256 manifests of directory trees (variant d28c-036).

``build_manifest`` walks a directory and records every regular file as a
``FileEntry`` holding its POSIX-style relative path, byte size and SHA-256
digest.  Entries are always sorted by path, so the same tree yields the same
``TreeManifest`` and the same ``TreeManifest.digest`` on every platform.

Exclusions are ``fnmatch`` glob patterns matched case-sensitively against the
relative path (``*`` also matches ``/``); a pattern without ``/`` is also
matched against the final path component.  An excluded directory is skipped
entirely.  Symlinks that are not excluded, and any other non-regular file,
are rejected with ``TreeDigestError`` instead of being silently followed or
dropped.

A manifest renders to one ``"<sha256>  <size>  <path>"`` line per file;
``parse_manifest`` reads that text back with strict validation, and
``diff_manifests`` reports added, removed and changed paths between two
manifests.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_SIZE_RE = re.compile(r"0|[1-9][0-9]*")
_SEPARATOR = "  "


class TreeDigestError(ValueError):
    """Raised for invalid arguments, unsupported tree contents or malformed manifests."""


def _validate_path(path: object) -> str:
    if not isinstance(path, str):
        raise TreeDigestError(f"path must be a string, got {type(path).__name__}")
    if not path:
        raise TreeDigestError("path must not be empty")
    if any(ch in path for ch in "\n\r\0\\"):
        raise TreeDigestError(f"path contains a forbidden character: {path!r}")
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
class FileEntry:
    """One regular file: relative POSIX path, size in bytes and SHA-256 hex digest."""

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
            raise TreeDigestError(f"sha256 must be 64 lowercase hex characters: {self.sha256!r}")

    def to_line(self) -> str:
        """Return the canonical manifest line for this entry (without newline)."""
        return f"{self.sha256}{_SEPARATOR}{self.size}{_SEPARATOR}{self.path}"


@dataclass(frozen=True)
class TreeManifest:
    """Every file in a tree, sorted by path with no duplicates.

    Entries may be given in any order; they are stored sorted.
    """

    entries: tuple[FileEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise TreeDigestError("entries must be a tuple of FileEntry")
        for entry in self.entries:
            if not isinstance(entry, FileEntry):
                raise TreeDigestError(f"entries must be FileEntry, got {type(entry).__name__}")
        ordered = tuple(sorted(self.entries, key=lambda entry: entry.path))
        for previous, current in zip(ordered, ordered[1:]):
            if previous.path == current.path:
                raise TreeDigestError(f"duplicate path in manifest: {current.path!r}")
        object.__setattr__(self, "entries", ordered)

    def render(self) -> str:
        """Return the canonical text form: one line per entry, each ending in ``\\n``."""
        return "".join(entry.to_line() + "\n" for entry in self.entries)

    @property
    def digest(self) -> str:
        """SHA-256 hex digest of ``render()`` encoded as UTF-8."""
        return hashlib.sha256(self.render().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ManifestDiff:
    """Paths that differ between two manifests, each tuple sorted by path."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]

    @property
    def is_empty(self) -> bool:
        """True when both manifests describe identical trees."""
        return not (self.added or self.removed or self.changed)


def _validate_patterns(exclude: Iterable[str]) -> tuple[str, ...]:
    if isinstance(exclude, (str, bytes)):
        raise TreeDigestError("exclude must be an iterable of patterns, not a single string")
    try:
        patterns = tuple(exclude)
    except TypeError:
        raise TreeDigestError("exclude must be an iterable of patterns") from None
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip():
            raise TreeDigestError(f"exclude patterns must be non-empty strings: {pattern!r}")
        if "\n" in pattern or "\0" in pattern:
            raise TreeDigestError(f"exclude pattern contains a forbidden character: {pattern!r}")
    return patterns


def _is_excluded(rel_path: str, patterns: tuple[str, ...]) -> bool:
    name = rel_path.rsplit("/", 1)[-1]
    return any(
        fnmatchcase(rel_path, pattern) or ("/" not in pattern and fnmatchcase(name, pattern))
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


def _walk(directory: str, prefix: str, patterns: tuple[str, ...]) -> Iterable[FileEntry]:
    with os.scandir(directory) as scanner:
        items = sorted(scanner, key=lambda item: item.name)
    for item in items:
        rel_path = f"{prefix}{item.name}"
        if _is_excluded(rel_path, patterns):
            continue
        if item.is_symlink():
            raise TreeDigestError(f"symlinks are not allowed: {rel_path!r}")
        if item.is_dir(follow_symlinks=False):
            yield from _walk(item.path, f"{rel_path}/", patterns)
        elif item.is_file(follow_symlinks=False):
            size, digest = _hash_file(item.path)
            yield FileEntry(path=_validate_path(rel_path), size=size, sha256=digest)
        else:
            raise TreeDigestError(f"unsupported file type: {rel_path!r}")


def build_manifest(root: str | os.PathLike[str], exclude: Iterable[str] = ()) -> TreeManifest:
    """Hash every regular file under ``root`` that no ``exclude`` pattern matches.

    Raises ``TreeDigestError`` when ``root`` is not a real directory, when the
    tree contains a non-excluded symlink or special file, or when a file
    cannot be read.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TreeDigestError(f"root must be a path, got {type(root).__name__}")
    patterns = _validate_patterns(exclude)
    root_path = Path(root)
    if root_path.is_symlink():
        raise TreeDigestError(f"root must not be a symlink: {str(root_path)!r}")
    if not root_path.is_dir():
        raise TreeDigestError(f"root is not a directory: {str(root_path)!r}")
    try:
        entries = tuple(_walk(str(root_path), "", patterns))
    except OSError as exc:
        raise TreeDigestError(f"cannot read tree under {str(root_path)!r}: {exc.strerror}") from exc
    return TreeManifest(entries)


def parse_manifest(text: str) -> TreeManifest:
    """Parse canonical manifest text as produced by ``TreeManifest.render``.

    Blank input yields an empty manifest.  Every non-empty line must be a
    valid ``"<sha256>  <size>  <path>"`` record; the first malformed line
    raises ``TreeDigestError`` naming its 1-based line number.
    """
    if not isinstance(text, str):
        raise TreeDigestError(f"manifest text must be a string, got {type(text).__name__}")
    entries = []
    for number, line in enumerate(text.split("\n"), start=1):
        if not line:
            continue
        fields = line.split(_SEPARATOR, 2)
        if len(fields) != 3 or not _SIZE_RE.fullmatch(fields[1]):
            raise TreeDigestError(f"malformed manifest line {number}")
        sha256, size, path = fields
        try:
            entries.append(FileEntry(path=path, size=int(size), sha256=sha256))
        except TreeDigestError as exc:
            raise TreeDigestError(f"malformed manifest line {number}: {exc}") from None
    return TreeManifest(tuple(entries))


def diff_manifests(old: TreeManifest, new: TreeManifest) -> ManifestDiff:
    """Compare two manifests; a path is changed when its size or digest differs."""
    if not isinstance(old, TreeManifest) or not isinstance(new, TreeManifest):
        raise TreeDigestError("diff_manifests expects two TreeManifest instances")
    old_by_path = {entry.path: entry for entry in old.entries}
    new_by_path = {entry.path: entry for entry in new.entries}
    shared = old_by_path.keys() & new_by_path.keys()
    return ManifestDiff(
        added=tuple(sorted(new_by_path.keys() - old_by_path.keys())),
        removed=tuple(sorted(old_by_path.keys() - new_by_path.keys())),
        changed=tuple(sorted(path for path in shared if old_by_path[path] != new_by_path[path])),
    )
