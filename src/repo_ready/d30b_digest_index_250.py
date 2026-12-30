"""Build and diff canonical SHA-256 file indexes (variant d30b-250).

``build_index`` walks a directory tree without following symlinks and records
the SHA-256 digest, permission bits, and size of every regular file, skipping
paths matched by ignore globs.  ``format_index``/``parse_index`` convert an
index to and from its canonical text form, one record per line, sorted by
path::

    <sha256> <mode as 4 octal digits> <size> <relative/posix/path>\\n

``diff_indexes`` compares two indexes and reports added, removed, and modified
paths, permission changes, and renames (a removed and an added path with the
same digest).  Every result is sorted so identical inputs always produce
identical output.  Invalid values raise ``DigestIndexError`` (a ``ValueError``)
or ``TypeError``; parse errors name the line number, never its contents.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

MAX_MODE = 0o7777

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_RECORD_RE = re.compile(
    r"(?P<sha256>[0-9a-f]{64}) (?P<mode>[0-7]{4}) (?P<size>0|[1-9][0-9]*) (?P<path>.+)"
)
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}]")


class DigestIndexError(ValueError):
    """Raised for malformed paths, records, patterns, or unreadable trees."""


@dataclass(frozen=True)
class IndexEntry:
    """One regular file: relative POSIX path, digest, permission bits, size."""

    path: str
    sha256: str
    mode: int
    size: int

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.sha256, str):
            raise TypeError("sha256 must be a string")
        if not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError("sha256 must be 64 lowercase hex digits")
        _validate_int("mode", self.mode, MAX_MODE)
        _validate_int("size", self.size, None)


@dataclass(frozen=True)
class DigestIndex:
    """A set of ``IndexEntry`` values with unique paths, stored sorted by path."""

    entries: tuple[IndexEntry, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.entries, (str, bytes)) or not isinstance(
            self.entries, Iterable
        ):
            raise TypeError("entries must be an iterable of IndexEntry")
        entries = tuple(self.entries)
        for entry in entries:
            if not isinstance(entry, IndexEntry):
                raise TypeError("entries must contain only IndexEntry values")
        ordered = tuple(sorted(entries, key=lambda entry: entry.path))
        for previous, current in zip(ordered, ordered[1:]):
            if previous.path == current.path:
                raise DigestIndexError(f"duplicate path: {current.path}")
        object.__setattr__(self, "entries", ordered)

    def paths(self) -> tuple[str, ...]:
        """All indexed paths in sorted order."""
        return tuple(entry.path for entry in self.entries)

    def by_path(self) -> dict[str, IndexEntry]:
        """A mapping from path to entry, iterated in sorted path order."""
        return {entry.path: entry for entry in self.entries}


@dataclass(frozen=True)
class ModeChange:
    """Permission bits of ``path`` (the new path for renames) changed."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class Rename:
    """A file whose contents moved from ``old_path`` to ``new_path``."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every field is sorted.

    ``added``/``removed``/``modified`` hold paths; ``renamed`` is sorted by
    old path; ``mode_changed`` is sorted by path.
    """

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    renamed: tuple[Rename, ...] = ()
    mode_changed: tuple[ModeChange, ...] = ()

    @property
    def identical(self) -> bool:
        """True when the indexes describe the same files."""
        return not (
            self.added
            or self.removed
            or self.modified
            or self.renamed
            or self.mode_changed
        )


def build_index(root: Path | str, ignore: Sequence[str] = ()) -> DigestIndex:
    """Index every regular file under ``root`` that no ignore glob matches.

    A pattern containing ``/`` is matched against the whole relative path, one
    segment at a time; a pattern without ``/`` is matched against each file or
    directory name.
    Ignored directories are not descended into.  Symlinks and other
    non-regular files are skipped.
    """
    patterns = validate_ignore_patterns(ignore)
    base = Path(root)
    if not base.is_dir() or base.is_symlink():
        raise DigestIndexError("root must be an existing directory")

    entries: list[IndexEntry] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        current = Path(dirpath)
        prefix = current.relative_to(base).as_posix()
        prefix = "" if prefix == "." else prefix + "/"
        dirnames[:] = sorted(
            name for name in dirnames if not is_ignored(prefix + name, patterns)
        )
        for name in sorted(filenames):
            relative = prefix + name
            if is_ignored(relative, patterns):
                continue
            entry = _index_file(current / name, relative)
            if entry is not None:
                entries.append(entry)
    return DigestIndex(tuple(entries))


def validate_ignore_patterns(patterns: Sequence[str]) -> tuple[str, ...]:
    """Return ``patterns`` as a tuple, rejecting malformed globs."""
    if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence):
        raise TypeError("ignore must be a sequence of glob strings")
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise TypeError("ignore patterns must be strings")
        if not pattern or _CONTROL_RE.search(pattern):
            raise DigestIndexError("ignore pattern must be non-empty printable text")
        if pattern.startswith("/") or pattern.endswith("/") or "//" in pattern:
            raise DigestIndexError(f"ignore pattern has an empty segment: {pattern}")
    return tuple(patterns)


def is_ignored(path: str, patterns: Sequence[str]) -> bool:
    """True when a relative POSIX ``path`` matches any of ``patterns``.

    Patterns with ``/`` match segment by segment, so ``*`` never crosses ``/``.
    """
    segments = path.split("/")
    for pattern in patterns:
        if "/" not in pattern:
            if fnmatchcase(segments[-1], pattern):
                return True
            continue
        parts = pattern.split("/")
        if len(parts) == len(segments) and all(
            fnmatchcase(segment, part) for segment, part in zip(segments, parts)
        ):
            return True
    return False


def format_index(index: DigestIndex) -> str:
    """Render ``index`` in canonical text form (empty string when empty)."""
    if not isinstance(index, DigestIndex):
        raise TypeError("index must be a DigestIndex")
    return "".join(
        f"{entry.sha256} {entry.mode:04o} {entry.size} {entry.path}\n"
        for entry in index.entries
    )


def parse_index(text: str) -> DigestIndex:
    """Parse canonical text form; records must be sorted with unique paths."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text:
        return DigestIndex()
    if not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")

    entries: list[IndexEntry] = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        match = _RECORD_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"line {number}: malformed record")
        try:
            entry = IndexEntry(
                path=match["path"],
                sha256=match["sha256"],
                mode=int(match["mode"], 8),
                size=int(match["size"]),
            )
        except DigestIndexError as exc:
            raise DigestIndexError(f"line {number}: {exc}") from None
        if entries and entry.path <= entries[-1].path:
            raise DigestIndexError(f"line {number}: paths must be sorted and unique")
        entries.append(entry)
    return DigestIndex(tuple(entries))


def diff_indexes(
    old: DigestIndex,
    new: DigestIndex,
    *,
    check_modes: bool = True,
    detect_renames: bool = True,
) -> IndexDiff:
    """Compare ``old`` against ``new``.

    Removed and added paths sharing a digest are paired as renames: within
    each digest, sorted old paths pair with sorted new paths in order and any
    surplus stays removed or added.  With ``check_modes``, permission changes
    are reported for kept paths and for renames (under the new path).
    """
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise TypeError("old and new must be DigestIndex values")
    old_map = old.by_path()
    new_map = new.by_path()

    removed = sorted(old_map.keys() - new_map.keys())
    added = sorted(new_map.keys() - old_map.keys())
    kept = sorted(old_map.keys() & new_map.keys())
    modified = [path for path in kept if old_map[path].sha256 != new_map[path].sha256]
    mode_pairs = [(path, old_map[path], new_map[path]) for path in kept]

    renamed: list[Rename] = []
    if detect_renames:
        renamed = _pair_renames(
            [old_map[path] for path in removed], [new_map[path] for path in added]
        )
        moved_from = {rename.old_path for rename in renamed}
        moved_to = {rename.new_path for rename in renamed}
        removed = [path for path in removed if path not in moved_from]
        added = [path for path in added if path not in moved_to]
        mode_pairs += [
            (rename.new_path, old_map[rename.old_path], new_map[rename.new_path])
            for rename in renamed
        ]

    mode_changed: list[ModeChange] = []
    if check_modes:
        mode_changed = sorted(
            (
                ModeChange(path, before.mode, after.mode)
                for path, before, after in mode_pairs
                if before.mode != after.mode
            ),
            key=lambda change: change.path,
        )

    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        renamed=tuple(renamed),
        mode_changed=tuple(mode_changed),
    )


def _pair_renames(
    removed: list[IndexEntry], added: list[IndexEntry]
) -> list[Rename]:
    """Pair sorted removed and added entries that share a digest."""
    candidates: dict[str, list[str]] = {}
    for entry in added:
        candidates.setdefault(entry.sha256, []).append(entry.path)
    renames: list[Rename] = []
    for entry in removed:
        targets = candidates.get(entry.sha256)
        if targets:
            renames.append(Rename(entry.path, targets.pop(0), entry.sha256))
    return renames


def _index_file(path: Path, relative: str) -> IndexEntry | None:
    """Digest one file, or return ``None`` when it is not a regular file."""
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            return None
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(_CHUNK_SIZE):
                digest.update(chunk)
    except OSError as exc:
        raise DigestIndexError(f"cannot read file: {relative}") from exc
    return IndexEntry(relative, digest.hexdigest(), stat.S_IMODE(info.st_mode), info.st_size)


def _validate_path(path: str) -> None:
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    if not path or _CONTROL_RE.search(path) or "\\" in path:
        raise DigestIndexError("path must be non-empty printable text without '\\'")
    if any(segment in ("", ".", "..") for segment in path.split("/")):
        raise DigestIndexError("path must be relative with no empty, '.' or '..' parts")


def _validate_int(name: str, value: int, maximum: int | None) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0 or (maximum is not None and value > maximum):
        raise DigestIndexError(f"{name} is out of range")
