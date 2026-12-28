"""Build and diff canonical SHA-256 file indexes (variant d28f-050).

``build_index`` walks a directory tree and records, for every regular file not
excluded by an ignore glob, its POSIX-style relative path, SHA-256 digest, size
and permission bits.  ``index_from_records`` builds the same structure from
plain mappings (for example parsed JSON) with strict validation.

A ``DigestIndex`` is always sorted by path, so its ``canonical_text`` (one
``<sha256> <mode> <size> <path>`` line per entry) and ``digest`` are stable for
the same set of files.  ``diff_indexes`` compares two indexes and reports added,
removed and modified paths, permission changes, and renames: a removed and an
added path with identical content are paired, in sorted path order when several
share one digest.

Symbolic links and other non-regular files are never followed or recorded.
Invalid input raises ``DigestIndexError``.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import stat
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

MAX_MODE = 0o7777

_CHUNK_SIZE = 1 << 16
_HEX_DIGITS = frozenset("0123456789abcdef")
_RECORD_KEYS = frozenset({"path", "sha256", "size", "mode"})


class DigestIndexError(ValueError):
    """Raised when an index, record, path or ignore pattern is invalid."""


@dataclass(frozen=True)
class IndexEntry:
    """One regular file: relative POSIX path, content digest, size and mode."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.sha256, str) or not _is_sha256(self.sha256):
            raise DigestIndexError(
                f"sha256 for {self.path!r} must be 64 lowercase hex characters"
            )
        if not _is_int(self.size) or self.size < 0:
            raise DigestIndexError(
                f"size for {self.path!r} must be a non-negative integer"
            )
        if not _is_int(self.mode) or not 0 <= self.mode <= MAX_MODE:
            raise DigestIndexError(
                f"mode for {self.path!r} must be an integer in 0..0o7777"
            )


@dataclass(frozen=True)
class DigestIndex:
    """Entries sorted by path, with each path appearing at most once."""

    entries: tuple[IndexEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple) or not all(
            isinstance(entry, IndexEntry) for entry in self.entries
        ):
            raise DigestIndexError("entries must be a tuple of IndexEntry")
        paths = [entry.path for entry in self.entries]
        for previous, current in zip(paths, paths[1:]):
            if previous == current:
                raise DigestIndexError(f"duplicate path {current!r}")
            if previous > current:
                raise DigestIndexError("entries must be sorted by path")

    @classmethod
    def from_entries(cls, entries: Iterable[IndexEntry]) -> DigestIndex:
        """Sort ``entries`` by path and build an index, rejecting duplicates."""
        return cls(tuple(sorted(entries, key=lambda entry: entry.path)))

    def by_path(self) -> dict[str, IndexEntry]:
        return {entry.path: entry for entry in self.entries}

    def canonical_text(self) -> str:
        """One ``<sha256> <mode> <size> <path>`` line per entry, mode in octal."""
        return "".join(
            f"{e.sha256} {e.mode:04o} {e.size} {e.path}\n" for e in self.entries
        )

    @property
    def digest(self) -> str:
        """SHA-256 of ``canonical_text`` encoded as UTF-8."""
        return hashlib.sha256(self.canonical_text().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ModeChange:
    """A path present in both indexes whose permission bits differ."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class Rename:
    """A removed path paired with an added path holding identical content."""

    old_path: str
    new_path: str


@dataclass(frozen=True)
class IndexDiff:
    """Every difference between two indexes; all fields are sorted by path."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[ModeChange, ...]
    renamed: tuple[Rename, ...]

    @property
    def identical(self) -> bool:
        return not (
            self.added
            or self.removed
            or self.modified
            or self.mode_changed
            or self.renamed
        )


def build_index(root: Path, ignore: Sequence[str] = ()) -> DigestIndex:
    """Index every regular file below ``root`` not matched by an ``ignore`` glob.

    A pattern matches a relative POSIX path (``fnmatch`` semantics, so ``*``
    also crosses ``/``); a matched directory excludes everything beneath it.
    """
    patterns = _validate_patterns(ignore)
    root = Path(root)
    if not root.is_dir():
        raise DigestIndexError("root must be an existing directory")

    entries: list[IndexEntry] = []
    for dirpath, dirnames, filenames in os.walk(root):
        base = Path(dirpath).relative_to(root)
        dirnames[:] = sorted(
            name for name in dirnames if not _ignored(_join(base, name), patterns)
        )
        for name in sorted(filenames):
            rel = _join(base, name)
            if _ignored(rel, patterns):
                continue
            full = Path(dirpath, name)
            info = full.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            mode = stat.S_IMODE(info.st_mode)
            entries.append(IndexEntry(rel, _file_digest(full), info.st_size, mode))
    return DigestIndex.from_entries(entries)


def index_from_records(records: Iterable[Mapping[str, object]]) -> DigestIndex:
    """Build an index from mappings with exactly ``path``, ``sha256``, ``size``, ``mode``."""
    entries: list[IndexEntry] = []
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DigestIndexError(f"record {position} must be a mapping")
        keys = set(record.keys())
        if keys != _RECORD_KEYS:
            missing = sorted(_RECORD_KEYS - keys)
            extra = sorted(str(key) for key in keys - _RECORD_KEYS)
            raise DigestIndexError(
                f"record {position} has missing keys {missing} and unknown keys {extra}"
            )
        entries.append(
            IndexEntry(
                path=record["path"],  # type: ignore[arg-type]
                sha256=record["sha256"],  # type: ignore[arg-type]
                size=record["size"],  # type: ignore[arg-type]
                mode=record["mode"],  # type: ignore[arg-type]
            )
        )
    return DigestIndex.from_entries(entries)


def diff_indexes(
    old: DigestIndex, new: DigestIndex, *, check_mode: bool = True
) -> IndexDiff:
    """Compare ``old`` to ``new``; ``check_mode=False`` ignores permission bits."""
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("old and new must be DigestIndex instances")
    old_entries = old.by_path()
    new_entries = new.by_path()

    modified: list[str] = []
    mode_changed: list[ModeChange] = []
    for path in sorted(old_entries.keys() & new_entries.keys()):
        before, after = old_entries[path], new_entries[path]
        if (before.sha256, before.size) != (after.sha256, after.size):
            modified.append(path)
        if check_mode and before.mode != after.mode:
            mode_changed.append(ModeChange(path, before.mode, after.mode))

    removed = sorted(old_entries.keys() - new_entries.keys())
    added = sorted(new_entries.keys() - old_entries.keys())
    renamed = _pair_renames(
        [old_entries[path] for path in removed], [new_entries[path] for path in added]
    )
    paired_old = {rename.old_path for rename in renamed}
    paired_new = {rename.new_path for rename in renamed}

    return IndexDiff(
        added=tuple(path for path in added if path not in paired_new),
        removed=tuple(path for path in removed if path not in paired_old),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )


def _pair_renames(
    removed: list[IndexEntry], added: list[IndexEntry]
) -> list[Rename]:
    """Pair removed and added entries with the same content, in path order."""
    candidates: dict[tuple[str, int], list[str]] = {}
    for entry in added:
        candidates.setdefault((entry.sha256, entry.size), []).append(entry.path)
    renames: list[Rename] = []
    for entry in removed:
        targets = candidates.get((entry.sha256, entry.size))
        if targets:
            renames.append(Rename(entry.path, targets.pop(0)))
    return sorted(renames, key=lambda rename: (rename.old_path, rename.new_path))


def _validate_path(path: object) -> None:
    if not isinstance(path, str) or not path:
        raise DigestIndexError("path must be a non-empty string")
    if "\x00" in path or "\\" in path:
        raise DigestIndexError(f"path {path!r} contains a NUL or backslash")
    if path.startswith("/"):
        raise DigestIndexError(f"path {path!r} must be relative")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"path {path!r} must be normalized")


def _validate_patterns(ignore: Sequence[str]) -> tuple[str, ...]:
    if isinstance(ignore, str):
        raise DigestIndexError("ignore must be a sequence of glob strings, not a string")
    patterns = tuple(ignore)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern:
            raise DigestIndexError("ignore patterns must be non-empty strings")
    return patterns


def _ignored(path: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)


def _join(base: Path, name: str) -> str:
    return (base / name).as_posix()


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and set(value) <= _HEX_DIGITS


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()
