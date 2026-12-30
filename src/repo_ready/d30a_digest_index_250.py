"""Canonical SHA-256 file indexes: build, serialize, parse and diff.

A :class:`DigestIndex` records, for every regular file under a directory, its
POSIX relative path, SHA-256 digest, size in bytes and permission bits.
:func:`build_index` scans a directory (skipping paths matched by ignore
globs), :meth:`DigestIndex.to_text` and :func:`parse_index` round-trip the
canonical text form, and :func:`diff_indexes` reports added, removed,
modified, mode-changed and renamed files.

The canonical text form is one line per file, sorted by path::

    <sha256> <mode as 4 octal digits> <size> <path>\\n

Ignore globs are matched one path segment at a time (``*``, ``?`` and
``[...]`` never cross ``/``); a segment that is exactly ``**`` matches zero or
more segments.  A pattern without ``/`` matches any single segment, so
``__pycache__`` or ``*.pyc`` apply at every depth.  A pattern that matches a
directory also ignores everything below it.  Symbolic links and other
non-regular files are never indexed.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterable
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_LINE_RE = re.compile(r"([0-9a-f]{64}) ([0-7]{4}) (0|[1-9][0-9]*) (.+)")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_MAX_MODE = 0o7777
_RECURSIVE = "**"
_CHUNK_SIZE = 1 << 16


class DigestIndexError(ValueError):
    """Raised for malformed entries, paths, patterns or index text."""


def _check_segments(value: str, kind: str) -> tuple[str, ...]:
    if not isinstance(value, str) or not value:
        raise DigestIndexError(f"{kind} must be a non-empty string")
    if _CONTROL_RE.search(value):
        raise DigestIndexError(f"{kind} {value!r} contains control characters")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise DigestIndexError(f"{kind} {value!r} is not valid UTF-8") from None
    if "\\" in value:
        raise DigestIndexError(f"{kind} {value!r} must use '/' separators")
    if value.startswith("/"):
        raise DigestIndexError(f"{kind} {value!r} must be relative")
    segments = tuple(value.split("/"))
    for segment in segments:
        if segment in ("", ".", ".."):
            raise DigestIndexError(
                f"{kind} {value!r} has an empty, '.' or '..' segment"
            )
    return segments


def validate_path(path: str) -> str:
    """Return ``path`` if it is a normalized relative POSIX file path."""
    _check_segments(path, "path")
    return path


@dataclass(frozen=True, order=True)
class FileEntry:
    """One indexed file; fields are validated at construction time."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        validate_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(
                f"{self.path}: sha256 must be 64 lowercase hex characters"
            )
        if type(self.size) is not int or self.size < 0:
            raise DigestIndexError(f"{self.path}: size must be a non-negative int")
        if type(self.mode) is not int or not 0 <= self.mode <= _MAX_MODE:
            raise DigestIndexError(
                f"{self.path}: mode must be an int between 0 and 0o7777"
            )

    def to_line(self) -> str:
        """Return the canonical line for this entry, without a newline."""
        return f"{self.sha256} {self.mode:04o} {self.size} {self.path}"


@dataclass(frozen=True)
class DigestIndex:
    """An immutable set of :class:`FileEntry`, sorted by path.

    Duplicate paths raise :class:`DigestIndexError`.
    """

    entries: tuple[FileEntry, ...] = ()
    _by_path: dict[str, FileEntry] = field(
        init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        if isinstance(self.entries, (str, bytes)):
            raise DigestIndexError("entries must be a sequence of FileEntry")
        try:
            entries = tuple(self.entries)
        except TypeError:
            raise DigestIndexError("entries must be a sequence of FileEntry") from None
        by_path: dict[str, FileEntry] = {}
        for entry in entries:
            if not isinstance(entry, FileEntry):
                raise DigestIndexError(f"expected FileEntry, got {type(entry).__name__}")
            if entry.path in by_path:
                raise DigestIndexError(f"duplicate path {entry.path!r}")
            by_path[entry.path] = entry
        object.__setattr__(self, "entries", tuple(sorted(entries)))
        object.__setattr__(self, "_by_path", by_path)

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, path: object) -> bool:
        return path in self._by_path

    def get(self, path: str) -> FileEntry | None:
        """Return the entry for ``path``, or ``None`` if it is not indexed."""
        return self._by_path.get(path)

    def paths(self) -> tuple[str, ...]:
        """Return all indexed paths in canonical order."""
        return tuple(entry.path for entry in self.entries)

    def to_text(self) -> str:
        """Return the canonical text form (empty string for an empty index)."""
        return "".join(entry.to_line() + "\n" for entry in self.entries)

    def digest(self) -> str:
        """Return the SHA-256 hex digest of :meth:`to_text`."""
        return hashlib.sha256(self.to_text().encode("utf-8")).hexdigest()


def parse_index(text: str) -> DigestIndex:
    """Parse the canonical text form produced by :meth:`DigestIndex.to_text`.

    Every line, including the last, must end with ``\\n``; blank lines,
    malformed fields and duplicate paths raise :class:`DigestIndexError`.
    """
    if not isinstance(text, str):
        raise DigestIndexError("index text must be a string")
    if not text:
        return DigestIndex()
    if not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    entries = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"line {number}: malformed record {line!r}")
        sha256, mode, size, path = match.groups()
        try:
            entries.append(FileEntry(path, sha256, int(size), int(mode, 8)))
        except DigestIndexError as exc:
            raise DigestIndexError(f"line {number}: {exc}") from None
    return DigestIndex(tuple(entries))


def validate_pattern(pattern: str) -> tuple[str, ...]:
    """Validate an ignore glob and return its segments."""
    return _check_segments(pattern, "ignore pattern")


def _match_segments(pattern: tuple[str, ...], segments: tuple[str, ...]) -> bool:
    if not pattern:
        return not segments
    head, rest = pattern[0], pattern[1:]
    if head == _RECURSIVE:
        return any(
            _match_segments(rest, segments[skip:]) for skip in range(len(segments) + 1)
        )
    return (
        bool(segments)
        and fnmatchcase(segments[0], head)
        and _match_segments(rest, segments[1:])
    )


def is_ignored(path: str, patterns: Iterable[str]) -> bool:
    """Return True if ``path`` or one of its parent directories matches a pattern."""
    if isinstance(patterns, str):
        raise DigestIndexError("patterns must be a sequence of patterns, not a string")
    segments = _check_segments(path, "path")
    for pattern in patterns:
        parts = validate_pattern(pattern)
        if len(parts) == 1 and parts[0] != _RECURSIVE:
            if any(fnmatchcase(segment, parts[0]) for segment in segments):
                return True
        elif any(
            _match_segments(parts, segments[:end])
            for end in range(1, len(segments) + 1)
        ):
            return True
    return False


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> DigestIndex:
    """Index every regular file under ``root`` not matched by ``ignore``."""
    if isinstance(ignore, str):
        raise DigestIndexError("ignore must be a sequence of patterns, not a string")
    patterns = tuple(ignore)
    for pattern in patterns:
        validate_pattern(pattern)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root {str(base)!r} is not a directory")
    entries = []
    for dirpath, dirnames, filenames in os.walk(base):
        rel_dir = Path(dirpath).relative_to(base).as_posix()
        prefix = "" if rel_dir == "." else rel_dir + "/"
        dirnames[:] = sorted(
            name for name in dirnames if not is_ignored(prefix + name, patterns)
        )
        for name in sorted(filenames):
            rel_path = prefix + name
            if is_ignored(rel_path, patterns):
                continue
            full_path = Path(dirpath, name)
            info = full_path.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            entries.append(
                FileEntry(
                    path=rel_path,
                    sha256=_hash_file(full_path),
                    size=info.st_size,
                    mode=stat.S_IMODE(info.st_mode),
                )
            )
    return DigestIndex(tuple(entries))


@dataclass(frozen=True, order=True)
class EntryChange:
    """A file present in both indexes whose content or mode differs."""

    old: FileEntry
    new: FileEntry

    @property
    def path(self) -> str:
        return self.new.path


@dataclass(frozen=True, order=True)
class Rename:
    """A removed file paired with an added file of identical content."""

    old: FileEntry
    new: FileEntry

    @property
    def mode_changed(self) -> bool:
        return self.old.mode != self.new.mode


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted by path."""

    added: tuple[FileEntry, ...] = ()
    removed: tuple[FileEntry, ...] = ()
    modified: tuple[EntryChange, ...] = ()
    mode_changed: tuple[EntryChange, ...] = ()
    renamed: tuple[Rename, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (
            self.added or self.removed or self.modified or self.mode_changed or self.renamed
        )


def _pair_renames(
    removed: list[FileEntry], added: list[FileEntry]
) -> tuple[list[Rename], list[FileEntry], list[FileEntry]]:
    pending: dict[tuple[str, int], list[FileEntry]] = {}
    for entry in removed:
        pending.setdefault((entry.sha256, entry.size), []).append(entry)
    renames = []
    unmatched_added = []
    for entry in added:
        candidates = pending.get((entry.sha256, entry.size))
        if candidates:
            renames.append(Rename(old=candidates.pop(0), new=entry))
        else:
            unmatched_added.append(entry)
    unmatched_removed = [entry for group in pending.values() for entry in group]
    return renames, sorted(unmatched_removed), unmatched_added


def diff_indexes(
    old: DigestIndex,
    new: DigestIndex,
    *,
    check_mode: bool = True,
    pair_renames: bool = True,
) -> IndexDiff:
    """Compare two indexes.

    A path in both indexes with a different digest or size is ``modified``;
    with equal content but different permission bits it is ``mode_changed``
    (only when ``check_mode`` is true).  With ``pair_renames``, removed and
    added files with the same digest and size are paired in path order and
    reported as ``renamed`` instead of ``removed``/``added``.
    """
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("diff_indexes expects two DigestIndex values")
    removed = [entry for entry in old.entries if entry.path not in new]
    added = [entry for entry in new.entries if entry.path not in old]
    modified = []
    mode_changed = []
    for entry in new.entries:
        before = old.get(entry.path)
        if before is None:
            continue
        if (before.sha256, before.size) != (entry.sha256, entry.size):
            modified.append(EntryChange(old=before, new=entry))
        elif check_mode and before.mode != entry.mode:
            mode_changed.append(EntryChange(old=before, new=entry))
    renamed: list[Rename] = []
    if pair_renames:
        renamed, removed, added = _pair_renames(removed, added)
    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
