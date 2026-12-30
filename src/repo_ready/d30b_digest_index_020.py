"""Canonical SHA-256 file indexes: build, serialize, parse, and diff them.

An index is a sorted, duplicate-free tuple of :class:`DigestEntry` records, one
per regular file under a root directory.  Each record holds the POSIX relative
path, the SHA-256 of the file contents, the permission bits (``st_mode & 0o7777``)
and the byte size.

Canonical text form (one record per line, ``\\n`` terminated)::

    <sha256> <mode as 4 octal digits> <size in decimal> <path>

Paths are compared as Python strings, so the order is deterministic across
platforms.  Symbolic links are not followed and are left out of an index.

:func:`diff_indexes` reports added, removed, content-modified and mode-changed
paths, and pairs a removed path with an added path that has the same digest
(and, when ``check_mode`` is true, the same mode) as a rename.

Error policy: a value of the wrong Python type raises :class:`TypeError`; a
str or path that is well typed but malformed raises :class:`DigestIndexError`,
a :class:`ValueError` subclass.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "DigestEntry",
    "DigestIndex",
    "DigestIndexError",
    "IndexDiff",
    "RenamePair",
    "build_index",
    "diff_indexes",
    "format_index",
    "index_sha256",
    "parse_index",
]

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_MODE_RE = re.compile(r"[0-7]{4}")
_SIZE_RE = re.compile(r"[0-9]{1,20}")
_MAX_MODE = 0o7777
_MAX_SIZE = 2**63 - 1


class DigestIndexError(ValueError):
    """Raised for malformed paths, digests, modes, sizes, or index text."""


@dataclass(frozen=True)
class DigestEntry:
    """One file in an index."""

    path: str
    sha256: str
    mode: int
    size: int

    def __post_init__(self) -> None:
        _check_path(self.path)
        if not isinstance(self.sha256, str):
            raise TypeError("sha256 must be a str")
        if _SHA256_RE.fullmatch(self.sha256) is None:
            raise DigestIndexError("sha256 must be 64 lowercase hex digits")
        if not isinstance(self.mode, int) or isinstance(self.mode, bool):
            raise TypeError("mode must be an int")
        if not 0 <= self.mode <= _MAX_MODE:
            raise DigestIndexError("mode must be between 0 and 0o7777")
        if not isinstance(self.size, int) or isinstance(self.size, bool):
            raise TypeError("size must be an int")
        if not 0 <= self.size <= _MAX_SIZE:
            raise DigestIndexError("size must be between 0 and 2**63 - 1")


@dataclass(frozen=True)
class DigestIndex:
    """A canonical index: entries sorted by path with unique paths."""

    entries: tuple[DigestEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise TypeError("entries must be a tuple of DigestEntry")
        for entry in self.entries:
            if not isinstance(entry, DigestEntry):
                raise TypeError("entries must contain only DigestEntry values")
        paths = [entry.path for entry in self.entries]
        if paths != sorted(paths):
            raise DigestIndexError("entries must be sorted by path")
        if len(set(paths)) != len(paths):
            raise DigestIndexError("entries must have unique paths")

    @classmethod
    def from_entries(cls, entries: Iterable[DigestEntry]) -> DigestIndex:
        """Build an index from any iterable of entries, sorting them by path."""
        if isinstance(entries, (str, bytes, DigestEntry)) or not isinstance(entries, Iterable):
            raise TypeError("entries must be an iterable of DigestEntry")
        collected = list(entries)
        for entry in collected:
            if not isinstance(entry, DigestEntry):
                raise TypeError("entries must contain only DigestEntry values")
        collected.sort(key=lambda entry: entry.path)
        return cls(tuple(collected))

    def get(self, path: str) -> DigestEntry | None:
        """Return the entry for ``path`` or ``None`` when it is absent."""
        _check_path(path)
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self) -> Iterator[DigestEntry]:
        return iter(self.entries)


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path holding identical content."""

    old_path: str
    new_path: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences from an old index to a new one; every tuple is sorted."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[str, ...]
    renamed: tuple[RenamePair, ...]

    @property
    def is_clean(self) -> bool:
        """True when the two indexes have no differences at all."""
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def _check_path(path: object) -> None:
    """Require a normalized, relative, POSIX path made of ordinary components."""
    if not isinstance(path, str):
        raise TypeError("path must be a str")
    if not path:
        raise DigestIndexError("path must not be empty")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in path):
        raise DigestIndexError("path must not contain control characters")
    if "\\" in path or path.startswith("/") or path.endswith("/"):
        raise DigestIndexError(f"path must be relative and use '/': {path!r}")
    for part in path.split("/"):
        if part in ("", ".", ".."):
            raise DigestIndexError(f"path has an invalid component: {path!r}")


def _normalize_ignore(ignore: object) -> tuple[str, ...]:
    if ignore is None:
        return ()
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise TypeError("ignore must be an iterable of glob strings")
    patterns = []
    for pattern in ignore:
        if not isinstance(pattern, str):
            raise TypeError("each ignore pattern must be a str")
        if not pattern or "\x00" in pattern:
            raise DigestIndexError("ignore patterns must be non-empty and NUL-free")
        patterns.append(pattern)
    return tuple(patterns)


def _ignored(relpath: str, patterns: tuple[str, ...]) -> bool:
    """A pattern matches the full relative path, or the basename if it has no ``/``.

    Matching uses :func:`fnmatch.fnmatchcase`, so ``*`` also matches ``/``.
    """
    base = relpath.rsplit("/", 1)[-1]
    for pattern in patterns:
        if fnmatch.fnmatchcase(relpath, pattern):
            return True
        if "/" not in pattern and fnmatch.fnmatchcase(base, pattern):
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


def build_index(root: str | os.PathLike[str], ignore: Iterable[str] | None = None) -> DigestIndex:
    """Hash every regular file under ``root`` that no ignore glob matches.

    A directory whose path matches an ignore glob is skipped with its subtree.
    Symbolic links are neither followed nor indexed.  Raises
    :class:`DigestIndexError` if ``root`` is not an existing directory or a
    file name cannot be encoded as UTF-8.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError("root must be a str or path-like")
    patterns = _normalize_ignore(ignore)
    root_path = Path(root)
    if not root_path.is_dir():
        raise DigestIndexError("root must be an existing directory")

    entries: list[DigestEntry] = []
    for current, dirnames, filenames in os.walk(root_path, followlinks=False):
        rel_dir = os.path.relpath(current, root_path)
        rel_dir = "" if rel_dir == os.curdir else rel_dir.replace(os.sep, "/")
        kept_dirs = []
        for name in sorted(dirnames):
            rel = f"{rel_dir}/{name}" if rel_dir else name
            if not _ignored(rel, patterns):
                kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            full = os.path.join(current, name)
            if os.path.islink(full) or not os.path.isfile(full):
                continue
            rel = f"{rel_dir}/{name}" if rel_dir else name
            if _ignored(rel, patterns):
                continue
            try:
                rel.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise DigestIndexError("file name is not valid UTF-8") from exc
            digest, size = _hash_file(full)
            mode = stat.S_IMODE(os.stat(full).st_mode)
            entries.append(DigestEntry(rel, digest, mode, size))
    return DigestIndex.from_entries(entries)


def format_index(index: DigestIndex) -> str:
    """Serialize ``index`` to its canonical text form."""
    if not isinstance(index, DigestIndex):
        raise TypeError("index must be a DigestIndex")
    return "".join(
        f"{entry.sha256} {entry.mode:04o} {entry.size} {entry.path}\n" for entry in index.entries
    )


def parse_index(text: str) -> DigestIndex:
    """Parse canonical text produced by :func:`format_index`, validating every line."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if text and not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    lines = text.split("\n")[:-1] if text else []
    entries: list[DigestEntry] = []
    for number, line in enumerate(lines, start=1):
        fields = line.split(" ", 3)
        if len(fields) != 4:
            raise DigestIndexError(f"line {number}: expected 4 fields")
        sha, mode_text, size_text, path = fields
        if _SHA256_RE.fullmatch(sha) is None:
            raise DigestIndexError(f"line {number}: bad sha256")
        if _MODE_RE.fullmatch(mode_text) is None:
            raise DigestIndexError(f"line {number}: bad mode")
        if _SIZE_RE.fullmatch(size_text) is None:
            raise DigestIndexError(f"line {number}: bad size")
        entries.append(DigestEntry(path, sha, int(mode_text, 8), int(size_text)))
    paths = [entry.path for entry in entries]
    if paths != sorted(paths) or len(set(paths)) != len(paths):
        raise DigestIndexError("index lines must be sorted by path with unique paths")
    return DigestIndex(tuple(entries))


def index_sha256(index: DigestIndex) -> str:
    """SHA-256 hex digest of the canonical text form of ``index``."""
    return hashlib.sha256(format_index(index).encode("utf-8")).hexdigest()


def diff_indexes(old: DigestIndex, new: DigestIndex, *, check_mode: bool = True) -> IndexDiff:
    """Compare two indexes.

    ``modified`` lists paths in both whose digest differs.  ``mode_changed``
    lists paths in both whose mode differs, only when ``check_mode`` is true.
    ``renamed`` pairs removed and added paths with equal digests (and modes when
    ``check_mode``), matched in sorted order; paired paths are left out of
    ``added`` and ``removed``.
    """
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise TypeError("old and new must be DigestIndex values")
    if not isinstance(check_mode, bool):
        raise TypeError("check_mode must be a bool")

    old_map = {entry.path: entry for entry in old.entries}
    new_map = {entry.path: entry for entry in new.entries}
    common = sorted(old_map.keys() & new_map.keys())
    modified = tuple(p for p in common if old_map[p].sha256 != new_map[p].sha256)
    mode_changed = (
        tuple(p for p in common if old_map[p].mode != new_map[p].mode) if check_mode else ()
    )

    removed = sorted(old_map.keys() - new_map.keys())
    added = sorted(new_map.keys() - old_map.keys())

    def key(entry: DigestEntry) -> tuple[str, int | None]:
        return (entry.sha256, entry.mode if check_mode else None)

    unpaired_added: dict[tuple[str, int | None], list[str]] = {}
    for path in added:
        unpaired_added.setdefault(key(new_map[path]), []).append(path)
    renamed: list[RenamePair] = []
    paired_removed: set[str] = set()
    paired_added: set[str] = set()
    for path in removed:
        candidates = unpaired_added.get(key(old_map[path]))
        if candidates:
            target = candidates.pop(0)
            renamed.append(RenamePair(path, target))
            paired_removed.add(path)
            paired_added.add(target)

    return IndexDiff(
        added=tuple(p for p in added if p not in paired_added),
        removed=tuple(p for p in removed if p not in paired_removed),
        modified=modified,
        mode_changed=mode_changed,
        renamed=tuple(renamed),
    )
