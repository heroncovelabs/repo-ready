"""Canonical SHA-256 file indexes and their diffs (variant d28f-130).

:func:`build_index` walks a directory and records every regular file as an
:class:`IndexEntry` (relative POSIX path, SHA-256 hex digest, size and
permission bits).  Symlinks and other non-regular files are skipped and never
followed.  Ignore globs are matched with :func:`fnmatch.fnmatchcase`: a pattern
containing ``/`` is matched against the whole relative path, any other pattern
against each path segment, so ``build`` ignores ``build/out.bin`` and ``*.pyc``
ignores ``pkg/mod.pyc``.

A :class:`DigestIndex` is always sorted by path and serializes to one
canonical line per entry (``<sha256> <mode> <size> <path>``, mode in four-digit
octal); :func:`parse_index` reads that text back and rejects malformed records.

:func:`diff_indexes` compares two indexes.  Files that disappear from one path
and appear at another with the same digest and size are paired as renames;
when several candidates share a digest they are paired in sorted path order,
so the result is deterministic.  Permission-only changes are reported
separately unless ``check_mode`` is false.
"""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

_HEX_DIGITS = frozenset("0123456789abcdef")
_DIGEST_LENGTH = 64
_MAX_MODE = 0o7777
_CHUNK_SIZE = 1 << 16


class DigestIndexError(ValueError):
    """Raised for malformed entries, index text, ignore patterns or roots."""


def _validate_path(path: object) -> str:
    if not isinstance(path, str) or not path:
        raise DigestIndexError("path must be a non-empty string")
    if "\n" in path or "\r" in path or "\0" in path:
        raise DigestIndexError(f"path contains a forbidden character: {path!r}")
    if "\\" in path:
        raise DigestIndexError(f"path must use '/' separators: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"path is not normalized: {path!r}")
    return path


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class IndexEntry:
    """One indexed file; fields are validated at construction time."""

    path: str
    sha256: str
    size: int
    mode: int = 0o644

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if (
            not isinstance(self.sha256, str)
            or len(self.sha256) != _DIGEST_LENGTH
            or not set(self.sha256) <= _HEX_DIGITS
        ):
            raise DigestIndexError(
                f"sha256 must be 64 lowercase hex characters for {self.path!r}"
            )
        if not _is_int(self.size) or self.size < 0:
            raise DigestIndexError(f"size must be a non-negative int for {self.path!r}")
        if not _is_int(self.mode) or not 0 <= self.mode <= _MAX_MODE:
            raise DigestIndexError(
                f"mode must be an int between 0 and 0o7777 for {self.path!r}"
            )

    def to_line(self) -> str:
        return f"{self.sha256} {self.mode:04o} {self.size} {self.path}"


@dataclass(frozen=True)
class DigestIndex:
    """A path-sorted collection of :class:`IndexEntry` with unique paths."""

    entries: tuple[IndexEntry, ...] = ()

    def __post_init__(self) -> None:
        entries = tuple(self.entries)
        if not all(isinstance(entry, IndexEntry) for entry in entries):
            raise DigestIndexError("entries must be IndexEntry instances")
        ordered = tuple(sorted(entries, key=lambda entry: entry.path))
        for previous, current in zip(ordered, ordered[1:]):
            if previous.path == current.path:
                raise DigestIndexError(f"duplicate path in index: {current.path!r}")
        object.__setattr__(self, "entries", ordered)

    def __len__(self) -> int:
        return len(self.entries)

    def paths(self) -> tuple[str, ...]:
        return tuple(entry.path for entry in self.entries)

    def get(self, path: str) -> IndexEntry | None:
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None

    def to_text(self) -> str:
        """Return the canonical serialization (empty string for no entries)."""
        return "".join(entry.to_line() + "\n" for entry in self.entries)

    def digest(self) -> str:
        """Return the SHA-256 of :meth:`to_text`, identifying the whole index."""
        return hashlib.sha256(self.to_text().encode("utf-8")).hexdigest()


def parse_index(text: str) -> DigestIndex:
    """Parse canonical index text; blank lines are ignored."""
    if not isinstance(text, str):
        raise DigestIndexError("index text must be a string")
    entries = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split(" ", 3)
        if len(fields) != 4:
            raise DigestIndexError(f"line {number}: expected 4 fields, got {line!r}")
        sha256, mode_text, size_text, path = fields
        if len(mode_text) != 4 or not set(mode_text) <= set("01234567"):
            raise DigestIndexError(f"line {number}: invalid mode {mode_text!r}")
        if not size_text.isdigit() or not size_text.isascii():
            raise DigestIndexError(f"line {number}: invalid size {size_text!r}")
        try:
            entries.append(IndexEntry(path, sha256, int(size_text), int(mode_text, 8)))
        except DigestIndexError as error:
            raise DigestIndexError(f"line {number}: {error}") from None
    try:
        return DigestIndex(tuple(entries))
    except DigestIndexError as error:
        raise DigestIndexError(f"invalid index: {error}") from None


def _validate_patterns(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, str):
        raise DigestIndexError("ignore must be an iterable of patterns, not a string")
    patterns = tuple(ignore)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip("/"):
            raise DigestIndexError(f"invalid ignore pattern: {pattern!r}")
    return tuple(pattern.strip("/") for pattern in patterns)


def is_ignored(path: str, patterns: Iterable[str]) -> bool:
    """Return whether ``path`` matches any ignore pattern (see module docs)."""
    _validate_path(path)
    segments = path.split("/")
    for pattern in _validate_patterns(patterns):
        if "/" in pattern:
            if fnmatchcase(path, pattern):
                return True
        elif any(fnmatchcase(segment, pattern) for segment in segments):
            return True
    return False


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> DigestIndex:
    """Index every regular file under ``root`` that no ignore pattern matches."""
    patterns = _validate_patterns(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not a directory: {base}")
    entries = []
    for directory, dirnames, filenames in os.walk(base):
        current = Path(directory)
        relative_dir = current.relative_to(base).as_posix()
        prefix = "" if relative_dir == "." else relative_dir + "/"
        dirnames[:] = sorted(
            name
            for name in dirnames
            if not (current / name).is_symlink()
            and not is_ignored(prefix + name, patterns)
        )
        for name in sorted(filenames):
            relative = prefix + name
            if is_ignored(relative, patterns):
                continue
            file_path = current / name
            info = file_path.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            entries.append(
                IndexEntry(
                    path=relative,
                    sha256=_hash_file(file_path),
                    size=info.st_size,
                    mode=stat.S_IMODE(info.st_mode),
                )
            )
    return DigestIndex(tuple(entries))


@dataclass(frozen=True)
class EntryChange:
    """The same path in both indexes with differing content or mode."""

    old: IndexEntry
    new: IndexEntry

    @property
    def path(self) -> str:
        return self.new.path


@dataclass(frozen=True)
class RenamePair:
    """Identical content that moved from ``old.path`` to ``new.path``."""

    old: IndexEntry
    new: IndexEntry

    @property
    def mode_changed(self) -> bool:
        return self.old.mode != self.new.mode


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes, each group sorted by path."""

    added: tuple[IndexEntry, ...] = ()
    removed: tuple[IndexEntry, ...] = ()
    modified: tuple[EntryChange, ...] = ()
    mode_changed: tuple[EntryChange, ...] = ()
    renamed: tuple[RenamePair, ...] = ()

    @property
    def is_clean(self) -> bool:
        return not (
            self.added or self.removed or self.modified or self.mode_changed or self.renamed
        )


def diff_indexes(
    old: DigestIndex, new: DigestIndex, *, check_mode: bool = True
) -> IndexDiff:
    """Compare ``old`` to ``new``, pairing renames by digest and size."""
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("diff_indexes expects two DigestIndex instances")
    old_by_path = {entry.path: entry for entry in old.entries}
    new_by_path = {entry.path: entry for entry in new.entries}

    modified = []
    mode_changed = []
    for path in sorted(old_by_path.keys() & new_by_path.keys()):
        before, after = old_by_path[path], new_by_path[path]
        if (before.sha256, before.size) != (after.sha256, after.size):
            modified.append(EntryChange(before, after))
        elif check_mode and before.mode != after.mode:
            mode_changed.append(EntryChange(before, after))

    removed = [old_by_path[path] for path in sorted(old_by_path.keys() - new_by_path.keys())]
    added = [new_by_path[path] for path in sorted(new_by_path.keys() - old_by_path.keys())]

    candidates: dict[tuple[str, int], list[IndexEntry]] = {}
    for entry in added:
        candidates.setdefault((entry.sha256, entry.size), []).append(entry)
    renamed = []
    unmatched_removed = []
    for entry in removed:
        targets = candidates.get((entry.sha256, entry.size))
        if targets:
            renamed.append(RenamePair(entry, targets.pop(0)))
        else:
            unmatched_removed.append(entry)
    paired = {pair.new.path for pair in renamed}

    return IndexDiff(
        added=tuple(entry for entry in added if entry.path not in paired),
        removed=tuple(unmatched_removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
