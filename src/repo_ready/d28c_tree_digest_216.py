"""Canonical SHA-256 manifests of directory trees (variant d28c-216).

:func:`build_manifest` walks a directory and records one :class:`FileEntry`
(relative POSIX path, size in bytes and SHA-256 of the contents) per regular
file.  Entries are always sorted by path, so the canonical text rendered by
:meth:`TreeManifest.canonical_text` -- and the tree digest derived from it --
depends only on the files' names and contents, never on filesystem ordering.

Exclusion patterns use :mod:`fnmatch` syntax.  A pattern without ``/`` is
matched against the name of every file and directory (``*.pyc``,
``__pycache__``); a pattern containing ``/`` is matched against the full
relative path (``build/*``).  Excluded directories are not descended into.
Symbolic links and other non-regular files are rejected with
:class:`TreeDigestError` unless they are excluded.

Manifests round-trip through :func:`parse_manifest` and can be compared with
:func:`diff_manifests`.  All functions use the standard library only.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LINE_RE = re.compile(r"^(?P<sha256>[0-9a-f]{64}) (?P<size>0|[1-9][0-9]*) (?P<path>.+)$")
_CHUNK_SIZE = 1 << 16


class TreeDigestError(ValueError):
    """Raised for invalid arguments, malformed manifests or unsupported trees."""


@dataclass(frozen=True)
class FileEntry:
    """One regular file in a manifest.

    ``path`` is relative, ``/``-separated and free of empty, ``.`` and ``..``
    segments and of line breaks; ``sha256`` is 64 lower-case hex digits.
    """

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0:
            raise TreeDigestError(f"size must be a non-negative integer: {self.size!r}")
        if not isinstance(self.sha256, str) or not _SHA256_RE.match(self.sha256):
            raise TreeDigestError(f"sha256 must be 64 lower-case hex digits: {self.sha256!r}")

    def canonical_line(self) -> str:
        """Return the entry as ``"<sha256> <size> <path>"``."""
        return f"{self.sha256} {self.size} {self.path}"


@dataclass(frozen=True)
class TreeManifest:
    """An ordered, duplicate-free collection of :class:`FileEntry` records.

    Entries may be given in any order; they are stored sorted by path.
    """

    entries: tuple[FileEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise TreeDigestError("entries must be a tuple of FileEntry")
        for entry in self.entries:
            if not isinstance(entry, FileEntry):
                raise TreeDigestError(f"entries must be FileEntry instances: {entry!r}")
        ordered = tuple(sorted(self.entries, key=lambda entry: entry.path))
        for previous, current in zip(ordered, ordered[1:]):
            if previous.path == current.path:
                raise TreeDigestError(f"duplicate path in manifest: {current.path!r}")
        object.__setattr__(self, "entries", ordered)

    def canonical_text(self) -> str:
        """Return one canonical line per entry, each terminated by ``\\n``."""
        return "".join(entry.canonical_line() + "\n" for entry in self.entries)

    @property
    def digest(self) -> str:
        """SHA-256 hex digest of :meth:`canonical_text` (UTF-8 encoded)."""
        return hashlib.sha256(self.canonical_text().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ManifestDiff:
    """Paths that differ between two manifests, each tuple sorted."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]

    @property
    def is_empty(self) -> bool:
        """``True`` when both manifests describe identical trees."""
        return not (self.added or self.removed or self.changed)


def build_manifest(root: str | os.PathLike[str], exclude: Iterable[str] = ()) -> TreeManifest:
    """Build the manifest of every regular file below ``root``.

    Raises :class:`TreeDigestError` when ``root`` is not a real directory,
    when a pattern is invalid, or when a non-excluded symlink or other
    non-regular file is found.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TreeDigestError(f"root must be a path: {root!r}")
    patterns = _validate_patterns(exclude)
    root_path = Path(root)
    if root_path.is_symlink():
        raise TreeDigestError(f"root must not be a symlink: {str(root_path)!r}")
    if not root_path.is_dir():
        raise TreeDigestError(f"root is not a directory: {str(root_path)!r}")
    entries: list[FileEntry] = []
    _walk(root_path, "", patterns, entries)
    return TreeManifest(tuple(entries))


def parse_manifest(text: str) -> TreeManifest:
    """Parse the output of :meth:`TreeManifest.canonical_text`.

    Every non-empty input must end with a newline and consist solely of
    well-formed lines; any malformed record raises :class:`TreeDigestError`
    naming its 1-based line number.
    """
    if not isinstance(text, str):
        raise TreeDigestError("manifest text must be a string")
    if text and not text.endswith("\n"):
        raise TreeDigestError("manifest text must end with a newline")
    entries: list[FileEntry] = []
    for number, line in enumerate(text.split("\n")[:-1], start=1):
        match = _LINE_RE.match(line)
        if match is None:
            raise TreeDigestError(f"line {number}: malformed manifest record: {line!r}")
        try:
            entries.append(FileEntry(match["path"], int(match["size"]), match["sha256"]))
        except TreeDigestError as exc:
            raise TreeDigestError(f"line {number}: {exc}") from None
    try:
        return TreeManifest(tuple(entries))
    except TreeDigestError as exc:
        raise TreeDigestError(f"invalid manifest: {exc}") from None


def diff_manifests(before: TreeManifest, after: TreeManifest) -> ManifestDiff:
    """Compare two manifests by path, size and content hash."""
    if not isinstance(before, TreeManifest) or not isinstance(after, TreeManifest):
        raise TreeDigestError("diff_manifests expects two TreeManifest instances")
    old = {entry.path: entry for entry in before.entries}
    new = {entry.path: entry for entry in after.entries}
    return ManifestDiff(
        added=tuple(sorted(new.keys() - old.keys())),
        removed=tuple(sorted(old.keys() - new.keys())),
        changed=tuple(sorted(path for path in old.keys() & new.keys() if old[path] != new[path])),
    )


def _validate_path(path: object) -> None:
    if not isinstance(path, str) or not path:
        raise TreeDigestError(f"path must be a non-empty string: {path!r}")
    if "\n" in path or "\r" in path:
        raise TreeDigestError(f"path must not contain line breaks: {path!r}")
    if any(segment in ("", ".", "..") for segment in path.split("/")):
        raise TreeDigestError(f"path must be relative and normalised: {path!r}")


def _validate_patterns(exclude: Iterable[str]) -> tuple[str, ...]:
    if isinstance(exclude, (str, bytes)):
        raise TreeDigestError("exclude must be an iterable of patterns, not a single string")
    try:
        patterns = tuple(exclude)
    except TypeError:
        raise TreeDigestError(f"exclude must be an iterable of patterns: {exclude!r}") from None
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern:
            raise TreeDigestError(f"exclude patterns must be non-empty strings: {pattern!r}")
    return patterns


def _is_excluded(rel_path: str, name: str, patterns: tuple[str, ...]) -> bool:
    return any(
        fnmatchcase(rel_path if "/" in pattern else name, pattern) for pattern in patterns
    )


def _walk(directory: Path, prefix: str, patterns: tuple[str, ...], entries: list[FileEntry]) -> None:
    with os.scandir(directory) as scanner:
        children = sorted(scanner, key=lambda child: child.name)
    for child in children:
        rel_path = prefix + child.name
        if _is_excluded(rel_path, child.name, patterns):
            continue
        mode = child.stat(follow_symlinks=False).st_mode
        if stat.S_ISLNK(mode):
            raise TreeDigestError(f"symlinks are not supported: {rel_path!r}")
        if stat.S_ISDIR(mode):
            _walk(Path(child.path), rel_path + "/", patterns, entries)
        elif stat.S_ISREG(mode):
            size, sha256 = _hash_file(Path(child.path))
            entries.append(FileEntry(rel_path, size, sha256))
        else:
            raise TreeDigestError(f"unsupported file type: {rel_path!r}")


def _hash_file(path: Path) -> tuple[int, str]:
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            hasher.update(chunk)
            size += len(chunk)
    return size, hasher.hexdigest()
