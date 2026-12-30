"""Canonical SHA-256 file indexes (variant d30b-170).

An index records, for every regular file below a root directory, its relative
POSIX path, SHA-256 digest, size in bytes and permission bits.  Indexes are
always sorted by path and have a canonical text form, one record per line::

    <64 lower-case hex digest> <4-digit octal mode> <size> <path>\\n

Two indexes can be diffed into added, removed, modified, mode-changed and
renamed files.  A rename pairs a removed file with an added file of identical
content; empty files are never paired because all of them share one digest.

Ignore globs use :func:`fnmatch.fnmatchcase` against the relative path, where
``*`` also matches ``/``.  A pattern ignores a path when it matches the path
itself or any of its parent directories, so ``build`` ignores ``build/a.o``.

All inputs are validated strictly; anything malformed raises
:class:`DigestIndexError`.  Only the standard library is used.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections import defaultdict
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

MAX_MODE = 0o7777
_CHUNK_SIZE = 1 << 16
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_FORBIDDEN_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\\\ud800-\udfff]")
_RECORD_RE = re.compile(
    r"(?P<digest>[0-9a-f]{64}) (?P<mode>[0-7]{4}) (?P<size>0|[1-9][0-9]*) (?P<path>.+)"
)


class DigestIndexError(ValueError):
    """Raised for malformed entries, records, patterns or index roots."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_relative_path(value: object, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise DigestIndexError(f"{what} must be a non-empty string: {value!r}")
    if _FORBIDDEN_CHARS_RE.search(value):
        raise DigestIndexError(
            f"{what} contains a control character, surrogate or backslash: {value!r}"
        )
    if value.startswith("/"):
        raise DigestIndexError(f"{what} must be relative: {value!r}")
    if any(part in ("", ".", "..") for part in value.split("/")):
        raise DigestIndexError(f"{what} has an empty, '.' or '..' segment: {value!r}")
    return value


@dataclass(frozen=True)
class IndexEntry:
    """One indexed file."""

    path: str
    digest: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _check_relative_path(self.path, "path")
        if not isinstance(self.digest, str) or not _DIGEST_RE.fullmatch(self.digest):
            raise DigestIndexError(
                f"digest must be 64 lower-case hex characters: {self.digest!r}"
            )
        if not _is_int(self.size) or self.size < 0:
            raise DigestIndexError(f"size must be a non-negative integer: {self.size!r}")
        if not _is_int(self.mode) or not 0 <= self.mode <= MAX_MODE:
            raise DigestIndexError(f"mode must be an integer in 0..0o7777: {self.mode!r}")

    def to_record(self) -> str:
        """Return the canonical record line, without the trailing newline."""
        return f"{self.digest} {self.mode:04o} {self.size} {self.path}"


@dataclass(frozen=True)
class DigestIndex:
    """An immutable index whose entries are strictly sorted by path."""

    entries: tuple[IndexEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise DigestIndexError("entries must be a tuple")
        previous: str | None = None
        for entry in self.entries:
            if not isinstance(entry, IndexEntry):
                raise DigestIndexError(f"entries must be IndexEntry objects: {entry!r}")
            if previous is not None and entry.path <= previous:
                raise DigestIndexError(
                    f"entries must be strictly sorted by path: {entry.path!r}"
                )
            previous = entry.path

    @classmethod
    def from_entries(cls, entries: Iterable[IndexEntry]) -> DigestIndex:
        """Build an index from entries in any order, rejecting duplicate paths."""
        items = list(entries)
        for entry in items:
            if not isinstance(entry, IndexEntry):
                raise DigestIndexError(f"entries must be IndexEntry objects: {entry!r}")
        items.sort(key=lambda entry: entry.path)
        for first, second in zip(items, items[1:]):
            if first.path == second.path:
                raise DigestIndexError(f"duplicate path: {first.path!r}")
        return cls(tuple(items))

    def to_text(self) -> str:
        """Return the canonical text form (empty for an empty index)."""
        return "".join(entry.to_record() + "\n" for entry in self.entries)

    def fingerprint(self) -> str:
        """Return the SHA-256 hex digest of the canonical text form."""
        return hashlib.sha256(self.to_text().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EntryPair:
    """The same file before and after a change (paths differ for renames)."""

    before: IndexEntry
    after: IndexEntry


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes, each group sorted by path.

    ``modified`` holds files whose content changed (their mode may also have
    changed); ``mode_changed`` holds files with identical content and a new
    mode; ``renamed`` holds content-identical moves, sorted by old path.
    """

    added: tuple[IndexEntry, ...] = ()
    removed: tuple[IndexEntry, ...] = ()
    modified: tuple[EntryPair, ...] = ()
    mode_changed: tuple[EntryPair, ...] = ()
    renamed: tuple[EntryPair, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (
            self.added or self.removed or self.modified or self.mode_changed or self.renamed
        )


def validate_ignore_patterns(patterns: Sequence[str]) -> tuple[str, ...]:
    """Validate ignore globs and return them as a tuple.

    A pattern must be a non-empty relative path glob without control
    characters, backslashes, a trailing ``/`` or empty, ``.`` or ``..``
    segments.
    """
    if isinstance(patterns, str) or not isinstance(patterns, Sequence):
        raise DigestIndexError("ignore patterns must be a sequence of strings")
    return tuple(_check_relative_path(pattern, "ignore pattern") for pattern in patterns)


def is_ignored(path: str, patterns: Sequence[str]) -> bool:
    """Return whether ``path`` or one of its parent directories matches a pattern."""
    _check_relative_path(path, "path")
    checked = validate_ignore_patterns(patterns)
    return _is_ignored(path, checked)


def _is_ignored(path: str, patterns: tuple[str, ...]) -> bool:
    parts = path.split("/")
    prefixes = ["/".join(parts[: index + 1]) for index in range(len(parts))]
    return any(fnmatchcase(prefix, pattern) for prefix in prefixes for pattern in patterns)


def _hash_file(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            sha.update(chunk)
    return sha.hexdigest()


def build_index(root: str | os.PathLike[str], ignore: Sequence[str] = ()) -> DigestIndex:
    """Index every regular file below ``root`` that no ignore glob matches.

    Ignored directories are not descended into.  Symbolic links and other
    non-regular files that are not ignored raise :class:`DigestIndexError`, as
    do file names that are not valid index paths.
    """
    patterns = validate_ignore_patterns(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"index root is not a directory: {str(base)!r}")
    entries: list[IndexEntry] = []
    for dirpath, dirnames, filenames in os.walk(base):
        current = Path(dirpath)
        prefix = current.relative_to(base).as_posix()
        prefix = "" if prefix == "." else prefix + "/"
        kept_dirs = []
        for name in dirnames:
            relative = _check_relative_path(prefix + name, "path")
            if _is_ignored(relative, patterns):
                continue
            if (current / name).is_symlink():
                raise DigestIndexError(f"refusing to index symbolic link: {relative!r}")
            kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in filenames:
            relative = _check_relative_path(prefix + name, "path")
            if _is_ignored(relative, patterns):
                continue
            info = (current / name).lstat()
            if not stat.S_ISREG(info.st_mode):
                raise DigestIndexError(f"refusing to index non-regular file: {relative!r}")
            entries.append(
                IndexEntry(
                    path=relative,
                    digest=_hash_file(current / name),
                    size=info.st_size,
                    mode=stat.S_IMODE(info.st_mode),
                )
            )
    return DigestIndex.from_entries(entries)


def parse_index(text: str) -> DigestIndex:
    """Parse the canonical text form produced by :meth:`DigestIndex.to_text`.

    Every record must end with a newline, records must be strictly sorted by
    path, and blank lines or stray whitespace are rejected.
    """
    if not isinstance(text, str):
        raise DigestIndexError("index text must be a string")
    if not text:
        return DigestIndex()
    if not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    entries = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        match = _RECORD_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"line {number}: malformed record: {line!r}")
        try:
            entries.append(
                IndexEntry(
                    path=match["path"],
                    digest=match["digest"],
                    size=int(match["size"]),
                    mode=int(match["mode"], 8),
                )
            )
        except DigestIndexError as error:
            raise DigestIndexError(f"line {number}: {error}") from None
    return DigestIndex(tuple(entries))


def check_modes(index: DigestIndex, allowed_modes: Collection[int]) -> tuple[IndexEntry, ...]:
    """Return the entries, in path order, whose mode is not in ``allowed_modes``."""
    if not isinstance(index, DigestIndex):
        raise DigestIndexError("index must be a DigestIndex")
    if isinstance(allowed_modes, (str, bytes)) or not isinstance(allowed_modes, Collection):
        raise DigestIndexError("allowed modes must be a collection of integers")
    if not allowed_modes:
        raise DigestIndexError("allowed modes must not be empty")
    for mode in allowed_modes:
        if not _is_int(mode) or not 0 <= mode <= MAX_MODE:
            raise DigestIndexError(f"allowed mode must be an integer in 0..0o7777: {mode!r}")
    allowed = frozenset(allowed_modes)
    return tuple(entry for entry in index.entries if entry.mode not in allowed)


def diff_indexes(
    before: DigestIndex, after: DigestIndex, *, detect_renames: bool = True
) -> IndexDiff:
    """Diff two indexes.

    With ``detect_renames``, removed and added non-empty files with the same
    digest and size are paired as renames.  When several candidates share a
    digest, they are paired in path order and any surplus stays added or
    removed.
    """
    if not isinstance(before, DigestIndex) or not isinstance(after, DigestIndex):
        raise DigestIndexError("before and after must be DigestIndex objects")
    if not isinstance(detect_renames, bool):
        raise DigestIndexError("detect_renames must be a bool")
    old = {entry.path: entry for entry in before.entries}
    new = {entry.path: entry for entry in after.entries}
    modified = []
    mode_changed = []
    for path in sorted(old.keys() & new.keys()):
        first, second = old[path], new[path]
        if (first.digest, first.size) != (second.digest, second.size):
            modified.append(EntryPair(first, second))
        elif first.mode != second.mode:
            mode_changed.append(EntryPair(first, second))
    removed = [old[path] for path in sorted(old.keys() - new.keys())]
    added = [new[path] for path in sorted(new.keys() - old.keys())]
    renamed: list[EntryPair] = []
    if detect_renames:
        candidates: defaultdict[tuple[str, int], list[IndexEntry]] = defaultdict(list)
        for entry in added:
            if entry.size:
                candidates[(entry.digest, entry.size)].append(entry)
        for entry in removed:
            matches = candidates.get((entry.digest, entry.size))
            if matches:
                renamed.append(EntryPair(entry, matches.pop(0)))
        paired_old = {pair.before.path for pair in renamed}
        paired_new = {pair.after.path for pair in renamed}
        removed = [entry for entry in removed if entry.path not in paired_old]
        added = [entry for entry in added if entry.path not in paired_new]
    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
