"""Build and diff canonical SHA-256 file indexes (variant d30a-230).

An index records, for every regular file below a root directory, its
canonical relative POSIX path, the SHA-256 digest of its contents, its size
in bytes, and its permission bits.  Entries are always sorted by path, so the
same tree always yields an identical ``DigestIndex``.

- ``build_index`` walks a directory without following symlinks, skipping
  anything that is not a regular file and anything matched by an ignore glob.
- ``format_index``/``parse_index`` convert to and from a canonical text form,
  one ``<sha256> <mode> <size> <path>`` line per entry.
- ``index_from_records``/``index_to_records`` convert to and from plain
  mappings with exactly the keys ``path``, ``sha256``, ``size`` and ``mode``.
- ``diff_indexes`` reports added, removed, modified and mode-changed files,
  pairing removed and added files with identical contents as renames.
- ``check_modes`` lists entries whose permission bits are not allowed.

Ignore globs use ``fnmatch`` syntax and are case-sensitive.  A glob without
``/`` matches any single path segment (``*.pyc``, ``__pycache__``); a glob
containing ``/`` matches the full relative path or any ancestor directory of
it (``build/*``, ``docs/_build``).  Ignoring a directory ignores everything
below it.  Every malformed input raises ``DigestIndexError``.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

RECORD_KEYS = frozenset({"path", "sha256", "size", "mode"})
MAX_MODE = 0o7777

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_LINE_RE = re.compile(r"([0-9a-f]{64}) ([0-7]{4}) (0|[1-9][0-9]*) (.+)")
_FORBIDDEN_CHARS_RE = re.compile(r"[\x00-\x1f\x7f\\]")


class DigestIndexError(ValueError):
    """Raised when an input value, record, pattern or directory is invalid."""


def _check_relative_path(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise DigestIndexError(f"{what} must be a string")
    if not value:
        raise DigestIndexError(f"{what} must not be empty")
    if _FORBIDDEN_CHARS_RE.search(value):
        raise DigestIndexError(f"{what} contains a control character or backslash: {value!r}")
    if value.startswith("/"):
        raise DigestIndexError(f"{what} must be relative: {value!r}")
    for segment in value.split("/"):
        if segment in ("", ".", ".."):
            raise DigestIndexError(f"{what} has an empty, '.' or '..' segment: {value!r}")
    return value


def _check_int(value: object, what: str, low: int, high: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DigestIndexError(f"{what} must be an integer")
    if value < low or (high is not None and value > high):
        raise DigestIndexError(f"{what} out of range: {value}")
    return value


@dataclass(frozen=True)
class IndexEntry:
    """One regular file: canonical path, content digest, size and mode bits."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _check_relative_path(self.path, "path")
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(
                f"sha256 for {self.path!r} must be 64 lowercase hex characters"
            )
        _check_int(self.size, f"size for {self.path!r}", 0)
        _check_int(self.mode, f"mode for {self.path!r}", 0, MAX_MODE)


@dataclass(frozen=True)
class DigestIndex:
    """Entries sorted by path, with no path occurring twice."""

    entries: tuple[IndexEntry, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise DigestIndexError("entries must be a tuple")
        previous: str | None = None
        for entry in self.entries:
            if not isinstance(entry, IndexEntry):
                raise DigestIndexError("entries must be IndexEntry instances")
            if previous is not None and entry.path <= previous:
                raise DigestIndexError(
                    f"entries must be sorted with unique paths: {entry.path!r}"
                )
            previous = entry.path

    @classmethod
    def from_entries(cls, entries: Iterable[IndexEntry]) -> DigestIndex:
        """Sort ``entries`` by path, rejecting duplicate paths."""
        ordered = sorted(entries, key=_entry_path)
        for first, second in zip(ordered, ordered[1:]):
            if first.path == second.path:
                raise DigestIndexError(f"duplicate path: {first.path!r}")
        return cls(tuple(ordered))

    def paths(self) -> tuple[str, ...]:
        return tuple(entry.path for entry in self.entries)

    def get(self, path: str) -> IndexEntry | None:
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None


def _entry_path(entry: object) -> str:
    if not isinstance(entry, IndexEntry):
        raise DigestIndexError("entries must be IndexEntry instances")
    return entry.path


@dataclass(frozen=True)
class Change:
    """A path present in both indexes whose digest or mode differs."""

    path: str
    old: IndexEntry
    new: IndexEntry


@dataclass(frozen=True)
class Rename:
    """A removed file and an added file with identical contents."""

    old: IndexEntry
    new: IndexEntry


@dataclass(frozen=True)
class IndexDiff:
    """Every difference between two indexes, each tuple sorted by path.

    ``modified`` holds paths whose digest changed (whatever their mode);
    ``mode_changed`` holds paths with identical contents but different mode
    bits; ``renamed`` is sorted by old path, then new path.
    """

    added: tuple[IndexEntry, ...]
    removed: tuple[IndexEntry, ...]
    modified: tuple[Change, ...]
    mode_changed: tuple[Change, ...]
    renamed: tuple[Rename, ...]

    @property
    def is_empty(self) -> bool:
        return not (
            self.added or self.removed or self.modified or self.mode_changed or self.renamed
        )


def validate_ignore_patterns(patterns: Iterable[str]) -> tuple[str, ...]:
    """Return ``patterns`` as a tuple after checking each is a well-formed glob."""
    if isinstance(patterns, (str, bytes)):
        raise DigestIndexError("ignore patterns must be a collection of strings, not a string")
    return tuple(_check_relative_path(pattern, "ignore pattern") for pattern in patterns)


def is_ignored(path: str, patterns: Iterable[str]) -> bool:
    """Return whether ``path`` or any of its ancestors matches an ignore glob."""
    _check_relative_path(path, "path")
    checked = validate_ignore_patterns(patterns)
    return _matches(path, checked)


def _matches(path: str, patterns: tuple[str, ...]) -> bool:
    segments = path.split("/")
    prefixes = ["/".join(segments[: i + 1]) for i in range(len(segments))]
    for pattern in patterns:
        candidates = segments if "/" not in pattern else prefixes
        if any(fnmatchcase(candidate, pattern) for candidate in candidates):
            return True
    return False


def _hash_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def build_index(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> DigestIndex:
    """Index every regular file below ``root`` not matched by ``ignore``.

    Symlinks are neither followed nor recorded; other non-regular files are
    skipped.  Raises ``DigestIndexError`` if ``root`` is not a directory, a
    pattern is malformed, a file name cannot be represented canonically, or
    a file cannot be read.
    """
    patterns = validate_ignore_patterns(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not a directory: {str(base)!r}")

    entries: list[IndexEntry] = []
    pending = [""]
    while pending:
        rel_dir = pending.pop()
        try:
            with os.scandir(base / rel_dir) as listing:
                children = sorted(listing, key=lambda child: child.name)
        except OSError as exc:
            raise DigestIndexError(f"cannot list directory {rel_dir or '.'!r}") from exc
        for child in children:
            rel = f"{rel_dir}/{child.name}" if rel_dir else child.name
            if _matches(rel, patterns):
                continue
            _check_relative_path(rel, "file path")
            try:
                info = child.stat(follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    pending.append(rel)
                elif stat.S_ISREG(info.st_mode):
                    sha256, size = _hash_file(base / rel)
                    entries.append(IndexEntry(rel, sha256, size, stat.S_IMODE(info.st_mode)))
            except OSError as exc:
                raise DigestIndexError(f"cannot read {rel!r}") from exc
    return DigestIndex.from_entries(entries)


def index_from_records(records: Iterable[Mapping[str, object]]) -> DigestIndex:
    """Build an index from mappings with exactly the keys in ``RECORD_KEYS``."""
    if isinstance(records, (str, bytes, Mapping)):
        raise DigestIndexError("records must be a collection of mappings")
    entries: list[IndexEntry] = []
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DigestIndexError(f"record {position} is not a mapping")
        keys = set(record)
        if keys != RECORD_KEYS:
            missing = sorted(RECORD_KEYS - keys, key=str)
            extra = sorted(keys - RECORD_KEYS, key=str)
            raise DigestIndexError(
                f"record {position} has missing keys {missing} and unexpected keys {extra}"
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


def index_to_records(index: DigestIndex) -> list[dict[str, object]]:
    """Return the entries of ``index`` as plain dictionaries, sorted by path."""
    return [
        {"path": e.path, "sha256": e.sha256, "size": e.size, "mode": e.mode}
        for e in index.entries
    ]


def format_index(index: DigestIndex) -> str:
    """Render ``index`` canonically: one newline-terminated line per entry."""
    return "".join(
        f"{e.sha256} {e.mode:04o} {e.size} {e.path}\n" for e in index.entries
    )


def parse_index(text: str) -> DigestIndex:
    """Parse the exact output of ``format_index``; anything else is rejected."""
    if not isinstance(text, str):
        raise DigestIndexError("index text must be a string")
    if not text:
        return DigestIndex(())
    if not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    entries: list[IndexEntry] = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"line {number} is malformed")
        sha256, mode, size, path = match.groups()
        entries.append(IndexEntry(path, sha256, int(size), int(mode, 8)))
    index = DigestIndex.from_entries(entries)
    if index.entries != tuple(entries):
        raise DigestIndexError("index lines must be sorted by path")
    return index


def check_modes(index: DigestIndex, allowed: Iterable[int]) -> tuple[IndexEntry, ...]:
    """Return the entries whose mode is not in ``allowed``, sorted by path."""
    if not isinstance(index, DigestIndex):
        raise DigestIndexError("index must be a DigestIndex")
    allowed_modes = frozenset(_check_int(mode, "allowed mode", 0, MAX_MODE) for mode in allowed)
    if not allowed_modes:
        raise DigestIndexError("allowed modes must not be empty")
    return tuple(entry for entry in index.entries if entry.mode not in allowed_modes)


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes, pairing removed and added files with equal contents.

    When several removed and added files share a digest, they are paired in
    path order; unpaired files stay in ``removed``/``added``.
    """
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("old and new must be DigestIndex instances")
    old_by_path = {entry.path: entry for entry in old.entries}
    new_by_path = {entry.path: entry for entry in new.entries}

    modified: list[Change] = []
    mode_changed: list[Change] = []
    for path in sorted(old_by_path.keys() & new_by_path.keys()):
        before, after = old_by_path[path], new_by_path[path]
        if before.sha256 != after.sha256:
            modified.append(Change(path, before, after))
        elif before.mode != after.mode:
            mode_changed.append(Change(path, before, after))

    removed = [e for e in old.entries if e.path not in new_by_path]
    added = [e for e in new.entries if e.path not in old_by_path]
    added_by_digest: dict[str, list[IndexEntry]] = {}
    for entry in added:
        added_by_digest.setdefault(entry.sha256, []).append(entry)

    renamed: list[Rename] = []
    paired: set[str] = set()
    unpaired_removed: list[IndexEntry] = []
    for entry in removed:
        candidates = added_by_digest.get(entry.sha256)
        if candidates:
            target = candidates.pop(0)
            renamed.append(Rename(entry, target))
            paired.add(target.path)
        else:
            unpaired_removed.append(entry)

    return IndexDiff(
        added=tuple(e for e in added if e.path not in paired),
        removed=tuple(unpaired_removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
