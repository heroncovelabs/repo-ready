"""Canonical SHA-256 file indexes: build, serialise, and diff (variant d29a-070).

``build_index`` walks a directory tree and records, for every regular file, its
POSIX relative path, SHA-256 digest, permission bits, and size.  Files matching
any ignore glob are left out, and directories matching a glob are pruned.

``DigestIndex.canonical_text`` renders an index as one line per file, sorted by
path, so equal trees always yield byte-identical text and ``index_digest`` is a
stable fingerprint of the whole tree.  ``parse_canonical`` reverses that text.

``diff_indexes`` compares two indexes and reports added, removed, modified,
mode-changed (only when ``check_mode`` is true), and renamed files.  A rename is
a removed path and an added path with the same digest and size, paired in
sorted order so the result is deterministic.

Only the standard library is used.  Invalid arguments raise
``DigestIndexError`` (a ``ValueError``); its messages name the offending
argument or path but never file contents.

Ignore globs: ``*`` and ``?`` match within one path segment, ``[...]`` is a
character class, and a ``**`` segment matches zero or more directories.  A glob
also matches everything below a path it matches, so ``build`` ignores
``build/x.o``.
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
    "DigestIndex",
    "DigestIndexError",
    "FileRecord",
    "IndexDiff",
    "ModeChange",
    "RenamePair",
    "build_index",
    "diff_indexes",
    "parse_canonical",
]

_CHUNK_SIZE = 1 << 16
_MAX_MODE = 0o7777
_MAX_SIZE = (1 << 63) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_LINE_RE = re.compile(r"([0-9a-f]{64})  ([0-7]{4})  (0|[1-9][0-9]*)  (.+)")


class DigestIndexError(ValueError):
    """Raised for malformed arguments, records, glob patterns, or unreadable trees."""


@dataclass(frozen=True)
class FileRecord:
    """One regular file: POSIX relative ``path``, lowercase hex ``sha256``, ``mode`` bits, ``size``."""

    path: str
    sha256: str
    mode: int
    size: int

    def __post_init__(self) -> None:
        _check_rel_path(self.path, "path")
        _check_digest(self.sha256, "sha256")
        _check_int(self.mode, "mode", 0, _MAX_MODE)
        _check_int(self.size, "size", 0, _MAX_SIZE)


@dataclass(frozen=True)
class DigestIndex:
    """Immutable, canonically ordered collection of ``FileRecord`` with unique paths."""

    entries: tuple[FileRecord, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise DigestIndexError("entries must be a tuple of FileRecord")
        previous: str | None = None
        for entry in self.entries:
            if not isinstance(entry, FileRecord):
                raise DigestIndexError("entries must contain only FileRecord values")
            if previous is not None and entry.path <= previous:
                raise DigestIndexError(
                    "entries must be sorted by path with no duplicate paths"
                )
            previous = entry.path

    @classmethod
    def from_records(cls, records: Iterable[FileRecord]) -> DigestIndex:
        """Build an index from records in any order; duplicate paths are rejected."""
        items = _as_list(records, "records")
        for item in items:
            if not isinstance(item, FileRecord):
                raise DigestIndexError("records must contain only FileRecord values")
        items.sort(key=lambda record: record.path)
        return cls(tuple(items))

    @property
    def paths(self) -> tuple[str, ...]:
        """Sorted relative paths of every entry."""
        return tuple(entry.path for entry in self.entries)

    def get(self, path: str) -> FileRecord | None:
        """Return the record for ``path``, or ``None`` when absent."""
        _check_rel_path(path, "path")
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None

    def canonical_text(self) -> str:
        """Render one ``sha256  mode  size  path`` line per entry, newline-terminated."""
        return "".join(
            f"{e.sha256}  {e.mode:04o}  {e.size}  {e.path}\n" for e in self.entries
        )

    def index_digest(self) -> str:
        """SHA-256 hex digest of ``canonical_text`` encoded as UTF-8."""
        return hashlib.sha256(self.canonical_text().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ModeChange:
    """A file whose permission bits differ between two indexes."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path that hold identical content."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences between an old and a new index; every tuple is sorted."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[ModeChange, ...]
    renamed: tuple[RenamePair, ...]

    @property
    def identical(self) -> bool:
        """True when no path was added, removed, modified, mode-changed, or renamed."""
        return not (
            self.added
            or self.removed
            or self.modified
            or self.mode_changed
            or self.renamed
        )


def build_index(
    root: str | os.PathLike[str],
    ignore: Iterable[str] = (),
) -> DigestIndex:
    """Hash every regular file under ``root`` that no ``ignore`` glob matches.

    Symbolic links and special files are rejected, because following or
    skipping them would make the index depend on the environment.
    """
    if isinstance(root, (bytes, bytearray)) or not isinstance(root, (str, os.PathLike)):
        raise DigestIndexError("root must be a str or os.PathLike path")
    root_path = Path(os.fspath(root))
    patterns = _check_patterns(ignore)
    try:
        root_stat = os.lstat(root_path)
    except OSError as exc:
        raise DigestIndexError(f"root is not accessible: {root_path.name!r}") from exc
    if not stat.S_ISDIR(root_stat.st_mode):
        raise DigestIndexError("root must be an existing directory, not a link or file")

    records: list[FileRecord] = []
    for rel, full in _walk(root_path, patterns):
        records.append(_hash_file(rel, full))
    return DigestIndex.from_records(records)


def diff_indexes(
    old: DigestIndex,
    new: DigestIndex,
    *,
    check_mode: bool = False,
) -> IndexDiff:
    """Compare two indexes; mode differences are reported only when ``check_mode``."""
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("old and new must be DigestIndex values")
    if not isinstance(check_mode, bool):
        raise DigestIndexError("check_mode must be a bool")

    old_map = {e.path: e for e in old.entries}
    new_map = {e.path: e for e in new.entries}
    common = sorted(old_map.keys() & new_map.keys())
    removed_paths = sorted(old_map.keys() - new_map.keys())
    added_paths = sorted(new_map.keys() - old_map.keys())

    modified: list[str] = []
    mode_changed: list[ModeChange] = []
    for path in common:
        before, after = old_map[path], new_map[path]
        if before.sha256 != after.sha256 or before.size != after.size:
            modified.append(path)
        if check_mode and before.mode != after.mode:
            mode_changed.append(ModeChange(path, before.mode, after.mode))

    # Pair renames deterministically: each removed path (sorted) takes the first
    # unpaired added path (sorted) with the same digest and size.
    available: dict[tuple[str, int], list[str]] = {}
    for path in added_paths:
        key = (new_map[path].sha256, new_map[path].size)
        available.setdefault(key, []).append(path)
    renamed: list[RenamePair] = []
    paired_removed: set[str] = set()
    paired_added: set[str] = set()
    for path in removed_paths:
        key = (old_map[path].sha256, old_map[path].size)
        candidates = available.get(key)
        if candidates:
            target = candidates.pop(0)
            renamed.append(RenamePair(path, target, old_map[path].sha256))
            paired_removed.add(path)
            paired_added.add(target)

    return IndexDiff(
        added=tuple(p for p in added_paths if p not in paired_added),
        removed=tuple(p for p in removed_paths if p not in paired_removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )


def parse_canonical(text: str) -> DigestIndex:
    """Parse text produced by ``DigestIndex.canonical_text`` back into an index."""
    if not isinstance(text, str):
        raise DigestIndexError("text must be a str")
    if text and not text.endswith("\n"):
        raise DigestIndexError("canonical text must end with a newline")
    records: list[FileRecord] = []
    for number, line in enumerate(text.splitlines(), start=1):
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"malformed canonical line {number}")
        digest, mode, size, path = match.groups()
        records.append(FileRecord(path, digest, int(mode, 8), int(size)))
    index = DigestIndex.from_records(records)
    if index.canonical_text() != text:
        raise DigestIndexError("canonical text is not in canonical order")
    return index


# --- helpers -----------------------------------------------------------------


def _as_list(values: Iterable[object], name: str) -> list:
    if isinstance(values, (str, bytes, bytearray)):
        raise DigestIndexError(f"{name} must be an iterable of values, not a string")
    try:
        return list(values)
    except TypeError as exc:
        raise DigestIndexError(f"{name} must be iterable") from exc


def _check_int(value: object, name: str, low: int, high: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DigestIndexError(f"{name} must be an int")
    if not low <= value <= high:
        raise DigestIndexError(f"{name} must be between {low} and {high}")


def _check_digest(value: object, name: str) -> None:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise DigestIndexError(f"{name} must be 64 lowercase hex characters")


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise DigestIndexError(f"{name} must be a str")
    if not value:
        raise DigestIndexError(f"{name} must not be empty")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise DigestIndexError(f"{name} must not contain control characters")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DigestIndexError(f"{name} must be valid UTF-8 text") from exc
    return value


def _check_rel_path(value: object, name: str) -> None:
    text = _check_text(value, name)
    if text.startswith("/") or text.endswith("/"):
        raise DigestIndexError(f"{name} must be a relative POSIX path")
    for segment in text.split("/"):
        if segment in ("", ".", ".."):
            raise DigestIndexError(f"{name} must not contain empty, '.', or '..' segments")


def _check_patterns(ignore: object) -> tuple[tuple[str, ...], ...]:
    patterns = []
    for item in _as_list(ignore, "ignore"):
        text = _check_text(item, "ignore pattern")
        if text.startswith("/") or text.endswith("/"):
            raise DigestIndexError("ignore pattern must be a relative POSIX glob")
        segments = tuple(text.split("/"))
        if any(seg == "" for seg in segments):
            raise DigestIndexError("ignore pattern must not contain empty segments")
        patterns.append(segments)
    return tuple(patterns)


def _segments_match(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    if not pattern:
        return not path
    head, rest = pattern[0], pattern[1:]
    if head == "**":
        return any(_segments_match(rest, path[i:]) for i in range(len(path) + 1))
    if not path:
        return False
    return fnmatch.fnmatchcase(path[0], head) and _segments_match(rest, path[1:])


def _ignored(rel: str, patterns: tuple[tuple[str, ...], ...]) -> bool:
    """True when a pattern matches ``rel`` or any directory prefix of it."""
    segments = tuple(rel.split("/"))
    return any(
        _segments_match(pattern, segments[:k])
        for pattern in patterns
        for k in range(1, len(segments) + 1)
    )


def _walk(root: Path, patterns: tuple[tuple[str, ...], ...]) -> Iterator[tuple[str, Path]]:
    """Yield (relative posix path, full path) for files, in sorted order."""
    stack: list[tuple[str, Path]] = [("", root)]
    while stack:
        prefix, directory = stack.pop()
        try:
            names = sorted(os.listdir(directory))
        except OSError as exc:
            raise DigestIndexError(f"cannot list directory: {directory.name!r}") from exc
        subdirs: list[tuple[str, Path]] = []
        for name in names:
            rel = f"{prefix}/{name}" if prefix else name
            if _ignored(rel, patterns):
                continue
            full = directory / name
            try:
                st = os.lstat(full)
            except OSError as exc:
                raise DigestIndexError(f"cannot stat path: {name!r}") from exc
            if stat.S_ISDIR(st.st_mode):
                subdirs.append((rel, full))
            elif stat.S_ISREG(st.st_mode):
                yield rel, full
            else:
                raise DigestIndexError(f"symlinks and special files are not allowed: {rel!r}")
        # Reverse so the stack pops subdirectories in sorted order.
        stack.extend(reversed(subdirs))


def _hash_file(rel: str, full: Path) -> FileRecord:
    digest = hashlib.sha256()
    size = 0
    try:
        with open(full, "rb") as handle:
            for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
                digest.update(chunk)
                size += len(chunk)
        mode = stat.S_IMODE(os.lstat(full).st_mode)
    except OSError as exc:
        raise DigestIndexError(f"cannot read file: {rel!r}") from exc
    return FileRecord(rel, digest.hexdigest(), mode, size)
