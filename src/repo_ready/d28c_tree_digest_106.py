"""Canonical SHA-256 manifests of directory trees (variant d28c-106).

:func:`build_manifest` walks a directory and records every regular file as a
:class:`FileEntry` (relative POSIX path, size in bytes, SHA-256 of the
content).  Entries are always held in sorted path order, so a
:class:`TreeManifest` and its :attr:`TreeManifest.digest` depend only on the
file contents and names, never on filesystem iteration order.

Exclusion patterns are :func:`fnmatch.fnmatchcase` globs.  A pattern that
contains ``/`` is matched against the whole relative path (``*`` may cross
``/``); a pattern without ``/`` is matched against the final path segment.
An excluded directory is pruned together with its whole subtree.

Symbolic links (to files or directories) and special files such as FIFOs are
rejected with :class:`TreeDigestError` instead of being followed or skipped,
unless they are excluded.  Empty directories contribute nothing.

The canonical text form is one ``"<sha256> <size> <path>\\n"`` line per entry;
:meth:`TreeManifest.to_text` and :func:`parse_manifest` round-trip it, and
:func:`diff_manifests` compares two manifests.
"""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

_CHUNK_SIZE = 1 << 16
_HEX_DIGITS = frozenset("0123456789abcdef")


class TreeDigestError(ValueError):
    """Raised for invalid inputs, malformed records or unsupported files."""


def _validate_path(path: object) -> str:
    if not isinstance(path, str) or not path:
        raise TreeDigestError("path must be a non-empty string")
    if "\\" in path or "\n" in path or "\r" in path or "\0" in path:
        raise TreeDigestError(f"path contains a forbidden character: {path!r}")
    if path.startswith("/"):
        raise TreeDigestError(f"path must be relative: {path!r}")
    for segment in path.split("/"):
        if segment in ("", ".", ".."):
            raise TreeDigestError(f"path is not normalized: {path!r}")
    return path


@dataclass(frozen=True)
class FileEntry:
    """One regular file: relative POSIX ``path``, ``size`` and ``sha256``."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0:
            raise TreeDigestError(f"size must be a non-negative integer: {self.size!r}")
        if (
            not isinstance(self.sha256, str)
            or len(self.sha256) != 64
            or not set(self.sha256) <= _HEX_DIGITS
        ):
            raise TreeDigestError(
                f"sha256 must be 64 lowercase hex digits: {self.sha256!r}"
            )

    def to_line(self) -> str:
        """Return the canonical manifest line, without a trailing newline."""
        return f"{self.sha256} {self.size} {self.path}"


@dataclass(frozen=True)
class TreeManifest:
    """An immutable set of :class:`FileEntry` objects, sorted by path.

    Entries are sorted at construction time; duplicate paths raise
    :class:`TreeDigestError`.
    """

    entries: tuple[FileEntry, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.entries, (str, bytes)) or not isinstance(self.entries, Iterable):
            raise TreeDigestError("entries must be an iterable of FileEntry")
        entries = tuple(self.entries)
        for entry in entries:
            if not isinstance(entry, FileEntry):
                raise TreeDigestError(f"entries must be FileEntry objects: {entry!r}")
        ordered = tuple(sorted(entries, key=lambda entry: entry.path))
        for previous, current in zip(ordered, ordered[1:]):
            if previous.path == current.path:
                raise TreeDigestError(f"duplicate path in manifest: {current.path!r}")
        object.__setattr__(self, "entries", ordered)

    def to_text(self) -> str:
        """Return the canonical text form (empty string for an empty tree)."""
        return "".join(f"{entry.to_line()}\n" for entry in self.entries)

    @property
    def digest(self) -> str:
        """SHA-256 hex digest of :meth:`to_text` encoded as UTF-8."""
        return hashlib.sha256(self.to_text().encode("utf-8")).hexdigest()

    @property
    def total_size(self) -> int:
        """Sum of all entry sizes in bytes."""
        return sum(entry.size for entry in self.entries)


@dataclass(frozen=True)
class ManifestDiff:
    """Sorted paths that were added, removed or changed between manifests."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    changed: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        """True when both manifests describe identical trees."""
        return not (self.added or self.removed or self.changed)


def _validate_patterns(exclude: Iterable[str]) -> tuple[str, ...]:
    if isinstance(exclude, (str, bytes)) or not isinstance(exclude, Iterable):
        raise TreeDigestError("exclude must be an iterable of glob strings")
    patterns = tuple(exclude)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip():
            raise TreeDigestError(f"exclude patterns must be non-empty strings: {pattern!r}")
    return patterns


def is_excluded(path: str, patterns: Iterable[str]) -> bool:
    """Return True if relative POSIX ``path`` matches any exclusion pattern."""
    _validate_path(path)
    name = path.rsplit("/", 1)[-1]
    for pattern in _validate_patterns(patterns):
        target = path if "/" in pattern else name
        if fnmatchcase(target, pattern):
            return True
    return False


def _hash_file(path: Path) -> tuple[int, str]:
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            hasher.update(chunk)
            size += len(chunk)
    return size, hasher.hexdigest()


def build_manifest(root: str | os.PathLike[str], exclude: Iterable[str] = ()) -> TreeManifest:
    """Hash every regular file under ``root`` into a :class:`TreeManifest`.

    Raises :class:`TreeDigestError` if ``root`` is not a real directory, if
    ``exclude`` is malformed, or if a non-excluded symlink or special file
    is found.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TreeDigestError(f"root must be a path: {root!r}")
    patterns = _validate_patterns(exclude)
    base = Path(root)
    if base.is_symlink():
        raise TreeDigestError(f"root must not be a symlink: {str(base)!r}")
    if not base.is_dir():
        raise TreeDigestError(f"root is not a directory: {str(base)!r}")

    entries: list[FileEntry] = []
    pending: list[tuple[Path, str]] = [(base, "")]
    while pending:
        directory, prefix = pending.pop()
        with os.scandir(directory) as iterator:
            children = sorted(iterator, key=lambda child: child.name)
        for child in children:
            relative = f"{prefix}{child.name}"
            if is_excluded(relative, patterns):
                continue
            mode = child.stat(follow_symlinks=False).st_mode
            if stat.S_ISLNK(mode):
                raise TreeDigestError(f"symlinks are not supported: {relative!r}")
            if stat.S_ISDIR(mode):
                pending.append((Path(child.path), f"{relative}/"))
            elif stat.S_ISREG(mode):
                size, digest = _hash_file(Path(child.path))
                entries.append(FileEntry(relative, size, digest))
            else:
                raise TreeDigestError(f"unsupported file type: {relative!r}")
    return TreeManifest(tuple(entries))


def parse_manifest(text: str) -> TreeManifest:
    """Parse the canonical text form produced by :meth:`TreeManifest.to_text`.

    Blank lines are not allowed; any malformed record raises
    :class:`TreeDigestError` naming its 1-based line number.
    """
    if not isinstance(text, str):
        raise TreeDigestError("manifest text must be a string")
    if text and not text.endswith("\n"):
        raise TreeDigestError("manifest text must end with a newline")
    # Split on newlines only: str.splitlines() would also break on characters
    # such as form feed or the Unicode line separator, which are legal in paths.
    lines = text[:-1].split("\n") if text else []
    entries: list[FileEntry] = []
    for number, line in enumerate(lines, start=1):
        fields = line.split(" ", 2)
        if len(fields) != 3:
            raise TreeDigestError(f"line {number}: expected '<sha256> <size> <path>'")
        sha256, size_text, path = fields
        if not size_text.isascii() or not size_text.isdigit():
            raise TreeDigestError(f"line {number}: size is not a decimal integer")
        if len(size_text) > 1 and size_text.startswith("0"):
            raise TreeDigestError(f"line {number}: size has leading zeros")
        try:
            entries.append(FileEntry(path, int(size_text), sha256))
        except TreeDigestError as error:
            raise TreeDigestError(f"line {number}: {error}") from None
    try:
        return TreeManifest(tuple(entries))
    except TreeDigestError as error:
        raise TreeDigestError(f"invalid manifest: {error}") from None


def diff_manifests(old: TreeManifest, new: TreeManifest) -> ManifestDiff:
    """Compare two manifests; an entry is changed if its size or hash differs."""
    if not isinstance(old, TreeManifest) or not isinstance(new, TreeManifest):
        raise TreeDigestError("diff_manifests expects two TreeManifest objects")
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
