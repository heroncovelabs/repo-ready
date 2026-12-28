"""Canonical SHA-256 file indexes and their diffs (variant d28f-060).

An index is a set of :class:`FileEntry` records, one per file, keyed by a
normalised relative POSIX path and always held in path order.  Indexes can be
built from in-memory records (:func:`build_index`), from a directory tree
(:func:`index_directory`) or from their canonical text form
(:func:`parse_canonical`).  The canonical form has one line per file::

    <sha256> <mode as 4 octal digits> <size> <path>

and :func:`index_digest` hashes that text, so two indexes with the same
entries always produce the same digest.

:func:`diff_indexes` reports added, removed, modified and mode-changed files,
pairing removed and added files with identical content into renames.
:func:`check_modes` lists files whose permission bits are not allowed.

All inputs are validated strictly: malformed records raise
:class:`DigestIndexError` instead of being skipped.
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

MAX_MODE = 0o7777
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CANONICAL_LINE_RE = re.compile(r"^(?P<sha256>[0-9a-f]{64}) (?P<mode>[0-7]{4}) (?P<size>0|[1-9][0-9]*) (?P<path>.+)$")
_RECORD_KEYS = frozenset({"path", "sha256", "size", "mode"})
_CHUNK_SIZE = 1 << 16


class DigestIndexError(ValueError):
    """Raised for malformed paths, records, patterns or canonical text."""


def _require_int(value: object, name: str, upper: int | None = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise DigestIndexError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0 or (upper is not None and value > upper):
        raise DigestIndexError(f"{name} out of range: {value}")
    return value


def normalize_path(path: object) -> str:
    """Return ``path`` as a validated relative POSIX path.

    Leading ``./`` segments are dropped; absolute paths, backslashes, empty
    segments, ``.``/``..`` segments and control characters are rejected.
    """
    if not isinstance(path, str):
        raise DigestIndexError(f"path must be a str, got {type(path).__name__}")
    if not path:
        raise DigestIndexError("path must not be empty")
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in path):
        raise DigestIndexError(f"path contains control characters: {path!r}")
    if "\\" in path:
        raise DigestIndexError(f"path must use '/' separators: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    while path.startswith("./"):
        path = path[2:]
    segments = path.split("/")
    if any(segment in ("", ".", "..") for segment in segments):
        raise DigestIndexError(f"path has empty, '.' or '..' segments: {path!r}")
    return path


@dataclass(frozen=True)
class FileEntry:
    """One indexed file: its path, content digest, size and permission bits."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", normalize_path(self.path))
        if not isinstance(self.sha256, str) or not _SHA256_RE.match(self.sha256):
            raise DigestIndexError(f"sha256 must be 64 lowercase hex digits for {self.path!r}")
        _require_int(self.size, f"size of {self.path!r}")
        _require_int(self.mode, f"mode of {self.path!r}", MAX_MODE)

    def canonical_line(self) -> str:
        """Return the entry's line in the canonical index text (no newline)."""
        return f"{self.sha256} {self.mode:04o} {self.size} {self.path}"


@dataclass(frozen=True)
class DigestIndex:
    """An immutable collection of entries with unique paths, sorted by path."""

    entries: tuple[FileEntry, ...] = ()

    def __post_init__(self) -> None:
        entries = tuple(self.entries)
        for entry in entries:
            if not isinstance(entry, FileEntry):
                raise DigestIndexError(f"index entries must be FileEntry, got {type(entry).__name__}")
        ordered = tuple(sorted(entries, key=lambda entry: entry.path))
        for previous, current in zip(ordered, ordered[1:]):
            if previous.path == current.path:
                raise DigestIndexError(f"duplicate path: {current.path!r}")
        object.__setattr__(self, "entries", ordered)

    def __len__(self) -> int:
        return len(self.entries)

    def paths(self) -> tuple[str, ...]:
        return tuple(entry.path for entry in self.entries)

    def get(self, path: str) -> FileEntry | None:
        """Return the entry for ``path``, or ``None`` when it is not indexed."""
        normalized = normalize_path(path)
        return next((entry for entry in self.entries if entry.path == normalized), None)

    def to_canonical(self) -> str:
        """Return the canonical text form: one newline-terminated line per entry."""
        return "".join(entry.canonical_line() + "\n" for entry in self.entries)


@dataclass(frozen=True)
class Rename:
    """A removed file paired with an added file holding identical content."""

    old: FileEntry
    new: FileEntry

    @property
    def mode_changed(self) -> bool:
        return self.old.mode != self.new.mode


@dataclass(frozen=True)
class Change:
    """A file present in both indexes whose content or mode differs."""

    old: FileEntry
    new: FileEntry

    @property
    def path(self) -> str:
        return self.new.path


@dataclass(frozen=True)
class IndexDiff:
    """The difference between two indexes; every tuple is in path order."""

    added: tuple[FileEntry, ...] = ()
    removed: tuple[FileEntry, ...] = ()
    modified: tuple[Change, ...] = ()
    mode_changed: tuple[Change, ...] = ()
    renamed: tuple[Rename, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def _validate_patterns(patterns: Iterable[str]) -> tuple[str, ...]:
    if isinstance(patterns, str):
        raise DigestIndexError("ignore patterns must be an iterable of str, not a str")
    validated = tuple(patterns)
    for pattern in validated:
        if not isinstance(pattern, str) or not pattern.strip():
            raise DigestIndexError(f"ignore pattern must be a non-empty str: {pattern!r}")
    return validated


def is_ignored(path: str, patterns: Iterable[str]) -> bool:
    """Return whether ``path`` matches any of the glob ``patterns``.

    Patterns containing ``/`` are matched against the whole path (``*`` also
    crosses ``/``); patterns without ``/`` are matched against every segment,
    so ``__pycache__`` or ``*.pyc`` apply at any depth.  Matching is
    case-sensitive.
    """
    normalized = normalize_path(path)
    segments = normalized.split("/")
    for pattern in _validate_patterns(patterns):
        if "/" in pattern:
            if fnmatchcase(normalized, pattern.strip("/")):
                return True
        elif any(fnmatchcase(segment, pattern) for segment in segments):
            return True
    return False


def _entry_from_record(record: object, position: int) -> FileEntry:
    if isinstance(record, FileEntry):
        return record
    if not isinstance(record, Mapping):
        raise DigestIndexError(f"record {position} must be a mapping or FileEntry, got {type(record).__name__}")
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        unknown = sorted(map(str, keys - _RECORD_KEYS))
        raise DigestIndexError(f"record {position} has missing keys {missing} and unknown keys {unknown}")
    return FileEntry(path=record["path"], sha256=record["sha256"], size=record["size"], mode=record["mode"])


def build_index(records: Iterable[Mapping[str, object] | FileEntry], ignore: Iterable[str] = ()) -> DigestIndex:
    """Build an index from records, dropping paths that match ``ignore``.

    Each record is a :class:`FileEntry` or a mapping with exactly the keys
    ``path``, ``sha256``, ``size`` and ``mode``.  Duplicate paths are rejected.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise DigestIndexError("records must be an iterable of records")
    patterns = _validate_patterns(ignore)
    entries = [_entry_from_record(record, position) for position, record in enumerate(records)]
    return DigestIndex(tuple(entry for entry in entries if not is_ignored(entry.path, patterns)))


def hash_file(path: str | os.PathLike[str]) -> str:
    """Return the SHA-256 hex digest of the file at ``path``."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def index_directory(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> DigestIndex:
    """Index every regular file below ``root``.

    Ignored directories are not descended into.  Symbolic links and other
    non-regular files are skipped, so the walk never leaves ``root``.
    """
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"not a directory: {base}")
    patterns = _validate_patterns(ignore)
    entries: list[FileEntry] = []
    for directory, dirnames, filenames in os.walk(base):
        relative_dir = Path(directory).relative_to(base).as_posix()
        prefix = "" if relative_dir == "." else relative_dir + "/"
        dirnames[:] = sorted(
            name
            for name in dirnames
            if not os.path.islink(os.path.join(directory, name)) and not is_ignored(prefix + name, patterns)
        )
        for name in sorted(filenames):
            relative = prefix + name
            if is_ignored(relative, patterns):
                continue
            full = os.path.join(directory, name)
            info = os.lstat(full)
            if not stat.S_ISREG(info.st_mode):
                continue
            entries.append(FileEntry(relative, hash_file(full), info.st_size, stat.S_IMODE(info.st_mode)))
    return DigestIndex(tuple(entries))


def parse_canonical(text: str) -> DigestIndex:
    """Parse the canonical text form produced by :meth:`DigestIndex.to_canonical`.

    Every non-final line must be newline-terminated and well formed; errors
    name the offending 1-based line number.
    """
    if not isinstance(text, str):
        raise DigestIndexError(f"canonical text must be a str, got {type(text).__name__}")
    if text and not text.endswith("\n"):
        raise DigestIndexError("canonical text must end with a newline")
    entries: list[FileEntry] = []
    for number, line in enumerate(text.splitlines(), start=1):
        match = _CANONICAL_LINE_RE.match(line)
        if match is None:
            raise DigestIndexError(f"line {number}: malformed index record")
        try:
            entries.append(
                FileEntry(match["path"], match["sha256"], int(match["size"]), int(match["mode"], 8))
            )
        except DigestIndexError as exc:
            raise DigestIndexError(f"line {number}: {exc}") from exc
    index = DigestIndex(tuple(entries))
    if index.to_canonical() != text:
        raise DigestIndexError("canonical text is not sorted by path or not in normalised form")
    return index


def index_digest(index: DigestIndex) -> str:
    """Return the SHA-256 hex digest of the index's canonical text."""
    if not isinstance(index, DigestIndex):
        raise DigestIndexError(f"expected a DigestIndex, got {type(index).__name__}")
    return hashlib.sha256(index.to_canonical().encode("utf-8")).hexdigest()


def check_modes(index: DigestIndex, allowed: Iterable[int]) -> tuple[FileEntry, ...]:
    """Return the entries whose mode is not in ``allowed``, in path order."""
    if not isinstance(index, DigestIndex):
        raise DigestIndexError(f"expected a DigestIndex, got {type(index).__name__}")
    allowed_modes = frozenset(_require_int(mode, "allowed mode", MAX_MODE) for mode in allowed)
    if not allowed_modes:
        raise DigestIndexError("allowed modes must not be empty")
    return tuple(entry for entry in index.entries if entry.mode not in allowed_modes)


def diff_indexes(old: DigestIndex, new: DigestIndex, *, detect_renames: bool = True) -> IndexDiff:
    """Diff two indexes.

    Paths in both indexes are ``modified`` when their content differs (even if
    the mode also changed) and ``mode_changed`` when only the mode differs.
    With ``detect_renames``, removed and added files sharing a digest are
    paired into renames in path order; unpaired ones stay added or removed.
    """
    for name, value in (("old", old), ("new", new)):
        if not isinstance(value, DigestIndex):
            raise DigestIndexError(f"{name} must be a DigestIndex, got {type(value).__name__}")
    old_by_path = {entry.path: entry for entry in old.entries}
    new_by_path = {entry.path: entry for entry in new.entries}
    removed = [entry for entry in old.entries if entry.path not in new_by_path]
    added = [entry for entry in new.entries if entry.path not in old_by_path]
    modified: list[Change] = []
    mode_changed: list[Change] = []
    for entry in new.entries:
        before = old_by_path.get(entry.path)
        if before is None:
            continue
        if before.sha256 != entry.sha256 or before.size != entry.size:
            modified.append(Change(before, entry))
        elif before.mode != entry.mode:
            mode_changed.append(Change(before, entry))

    renamed: list[Rename] = []
    if detect_renames:
        pending: dict[str, list[FileEntry]] = {}
        for entry in added:
            pending.setdefault(entry.sha256, []).append(entry)
        unmatched_removed: list[FileEntry] = []
        for entry in removed:
            candidates = pending.get(entry.sha256)
            if candidates:
                renamed.append(Rename(entry, candidates.pop(0)))
            else:
                unmatched_removed.append(entry)
        paired = {rename.new.path for rename in renamed}
        removed = unmatched_removed
        added = [entry for entry in added if entry.path not in paired]

    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
