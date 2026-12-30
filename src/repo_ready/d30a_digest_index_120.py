"""Canonical SHA-256 file indexes: build, serialize, check modes and diff.

A :class:`DigestIndex` is a sorted, duplicate-free set of :class:`IndexEntry`
records, one per regular file, holding the file's repository-relative POSIX
path, SHA-256 digest, size in bytes and permission bits.  :func:`build_index`
walks a directory tree (skipping paths matched by ignore globs),
:meth:`DigestIndex.to_text` and :func:`parse_index` round-trip the canonical
text form, :func:`find_mode_violations` reports files with unexpected modes,
and :func:`diff_indexes` compares two indexes, pairing removed and added
files with identical content as renames.

Canonical text has one line per entry, ordered by path, each ending in
``"\\n"``::

    <mode as 4 octal digits> <size> <64 lowercase hex digest> <path>

An empty index serializes to the empty string.

Ignore globs are matched with :func:`fnmatch.fnmatchcase`.  A pattern without
``/`` is matched against every path segment (``*.pyc``, ``__pycache__``); a
pattern with ``/`` is matched against the full path and each of its ancestor
directories (``docs/*.md``, ``build/out``).  Ignoring a directory ignores its
whole subtree.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

MAX_MODE = 0o7777
DEFAULT_ALLOWED_MODES = frozenset({0o644, 0o755})

_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_LINE_RE = re.compile(r"([0-7]{4}) (0|[1-9][0-9]*) ([0-9a-f]{64}) (\S(?:.*\S)?)")
_CHUNK_SIZE = 1 << 16


class DigestIndexError(ValueError):
    """Raised for malformed entries, paths, patterns, modes or index text."""


def _check_relative_path(value: object, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise DigestIndexError(f"{what} must be a non-empty string")
    if "\\" in value or not value.isprintable():
        raise DigestIndexError(f"{what} {value!r} contains a forbidden character")
    if value != value.strip():
        raise DigestIndexError(f"{what} {value!r} has leading or trailing whitespace")
    if value.startswith("/"):
        raise DigestIndexError(f"{what} {value!r} must be relative")
    for segment in value.split("/"):
        if segment in ("", ".", ".."):
            raise DigestIndexError(f"{what} {value!r} has an empty, '.' or '..' segment")
    return value


def _check_mode(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_MODE:
        raise DigestIndexError(f"mode must be an int in 0..0o{MAX_MODE:o}, got {value!r}")
    return value


@dataclass(frozen=True, order=True)
class IndexEntry:
    """One file: relative POSIX ``path``, SHA-256 ``digest``, ``size`` and ``mode``."""

    path: str
    digest: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _check_relative_path(self.path, "path")
        if not isinstance(self.digest, str) or not _DIGEST_RE.fullmatch(self.digest):
            raise DigestIndexError(
                f"digest for {self.path!r} must be 64 lowercase hex characters"
            )
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0:
            raise DigestIndexError(f"size for {self.path!r} must be a non-negative int")
        _check_mode(self.mode)

    def to_line(self) -> str:
        """Return the canonical text line for this entry, without the newline."""
        return f"{self.mode:04o} {self.size} {self.digest} {self.path}"


@dataclass(frozen=True)
class DigestIndex:
    """A canonical file index; ``entries`` are sorted by path at construction."""

    entries: tuple[IndexEntry, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.entries, (str, bytes)):
            raise DigestIndexError("entries must be an iterable of IndexEntry")
        try:
            entries = tuple(self.entries)
        except TypeError:
            raise DigestIndexError("entries must be an iterable of IndexEntry") from None
        for entry in entries:
            if not isinstance(entry, IndexEntry):
                raise DigestIndexError(f"expected IndexEntry, got {type(entry).__name__}")
        ordered = tuple(sorted(entries, key=lambda entry: entry.path))
        for previous, current in zip(ordered, ordered[1:]):
            if previous.path == current.path:
                raise DigestIndexError(f"duplicate path {current.path!r}")
        object.__setattr__(self, "entries", ordered)

    def by_path(self) -> dict[str, IndexEntry]:
        """Return a mapping from path to entry."""
        return {entry.path: entry for entry in self.entries}

    def to_text(self) -> str:
        """Return the canonical text form (empty string for an empty index)."""
        return "".join(entry.to_line() + "\n" for entry in self.entries)

    def digest(self) -> str:
        """Return the SHA-256 hex digest of the canonical text form."""
        return hashlib.sha256(self.to_text().encode("utf-8")).hexdigest()


def parse_index(text: str) -> DigestIndex:
    """Parse canonical index text, rejecting anything not in canonical form.

    Every line must match the canonical format and end in ``"\\n"``; lines
    must be in strictly increasing path order.
    """
    if not isinstance(text, str):
        raise DigestIndexError("index text must be a string")
    if not text:
        return DigestIndex()
    if not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    entries: list[IndexEntry] = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"line {number}: malformed record {line!r}")
        mode, size, digest, path = match.groups()
        entry = IndexEntry(path=path, digest=digest, size=int(size), mode=int(mode, 8))
        if entries and entry.path <= entries[-1].path:
            raise DigestIndexError(f"line {number}: path {path!r} is out of order or duplicated")
        entries.append(entry)
    return DigestIndex(tuple(entries))


def validate_ignore_patterns(patterns: Iterable[str]) -> tuple[str, ...]:
    """Return ``patterns`` as a tuple after checking each is a valid glob."""
    if isinstance(patterns, (str, bytes)):
        raise DigestIndexError("ignore patterns must be an iterable of strings")
    try:
        items = tuple(patterns)
    except TypeError:
        raise DigestIndexError("ignore patterns must be an iterable of strings") from None
    for pattern in items:
        _check_relative_path(pattern, "ignore pattern")
    return items


def is_ignored(path: str, patterns: Iterable[str]) -> bool:
    """Return whether ``path`` or one of its ancestor directories matches a pattern."""
    _check_relative_path(path, "path")
    checked = validate_ignore_patterns(patterns)
    segments = path.split("/")
    for depth, segment in enumerate(segments, start=1):
        prefix = "/".join(segments[:depth])
        for pattern in checked:
            target = prefix if "/" in pattern else segment
            if fnmatchcase(target, pattern):
                return True
    return False


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: str | os.PathLike[str], *, ignore: Iterable[str] = ()) -> DigestIndex:
    """Index every regular file under ``root`` not matched by ``ignore``.

    Ignored directories are not descended into.  Symbolic links and other
    non-regular files that are not ignored raise :class:`DigestIndexError`.
    """
    patterns = validate_ignore_patterns(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root {str(base)!r} is not a directory")
    entries: list[IndexEntry] = []
    for current, dirnames, filenames in os.walk(base):
        rel_dir = Path(current).relative_to(base).as_posix()
        kept: list[str] = []
        for name in sorted(dirnames + filenames):
            rel = name if rel_dir == "." else f"{rel_dir}/{name}"
            if is_ignored(rel, patterns):
                continue
            full = Path(current, name)
            info = full.lstat()
            if stat.S_ISDIR(info.st_mode):
                kept.append(name)
            elif stat.S_ISREG(info.st_mode):
                entries.append(
                    IndexEntry(
                        path=rel,
                        digest=_hash_file(full),
                        size=info.st_size,
                        mode=stat.S_IMODE(info.st_mode),
                    )
                )
            else:
                raise DigestIndexError(f"{rel!r} is not a regular file or directory")
        dirnames[:] = kept
    return DigestIndex(tuple(entries))


def find_mode_violations(
    index: DigestIndex, allowed_modes: Iterable[int] = DEFAULT_ALLOWED_MODES
) -> tuple[IndexEntry, ...]:
    """Return entries (sorted by path) whose mode is not in ``allowed_modes``."""
    if not isinstance(index, DigestIndex):
        raise DigestIndexError("index must be a DigestIndex")
    if isinstance(allowed_modes, (str, bytes)):
        raise DigestIndexError("allowed_modes must be an iterable of ints")
    try:
        allowed = frozenset(_check_mode(mode) for mode in allowed_modes)
    except TypeError:
        raise DigestIndexError("allowed_modes must be an iterable of ints") from None
    if not allowed:
        raise DigestIndexError("allowed_modes must not be empty")
    return tuple(entry for entry in index.entries if entry.mode not in allowed)


@dataclass(frozen=True, order=True)
class ModeChange:
    """A file kept at the same path and content whose mode changed."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True, order=True)
class Rename:
    """A removed and an added file with identical content, paired as a move."""

    old_path: str
    new_path: str
    digest: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[ModeChange, ...] = ()
    renamed: tuple[Rename, ...] = ()

    @property
    def is_empty(self) -> bool:
        """Return whether the two indexes were identical."""
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def diff_indexes(old: DigestIndex, new: DigestIndex, *, pair_renames: bool = True) -> IndexDiff:
    """Compare ``old`` with ``new``.

    A path in both indexes is ``modified`` when its digest differs (whatever
    its mode) and in ``mode_changed`` when only its mode differs.  With
    ``pair_renames``, removed and added files sharing a digest are paired in
    sorted path order and reported as ``renamed``; unpaired files stay in
    ``removed``/``added``.  Empty files are never paired, since any two of
    them share a digest.
    """
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("old and new must be DigestIndex instances")
    if not isinstance(pair_renames, bool):
        raise DigestIndexError("pair_renames must be a bool")
    old_map, new_map = old.by_path(), new.by_path()
    removed = [old_map[path] for path in sorted(old_map.keys() - new_map.keys())]
    added = [new_map[path] for path in sorted(new_map.keys() - old_map.keys())]
    modified: list[str] = []
    mode_changed: list[ModeChange] = []
    for path in sorted(old_map.keys() & new_map.keys()):
        before, after = old_map[path], new_map[path]
        if before.digest != after.digest:
            modified.append(path)
        elif before.mode != after.mode:
            mode_changed.append(ModeChange(path, before.mode, after.mode))

    renamed: list[Rename] = []
    if pair_renames:
        removed_by_digest: dict[str, list[IndexEntry]] = defaultdict(list)
        for entry in removed:
            if entry.size:
                removed_by_digest[entry.digest].append(entry)
        paired: set[str] = set()
        for entry in added:
            candidates = removed_by_digest.get(entry.digest)
            if entry.size and candidates:
                source = candidates.pop(0)
                renamed.append(Rename(source.path, entry.path, entry.digest, source.mode, entry.mode))
                paired.update((source.path, entry.path))
        removed = [entry for entry in removed if entry.path not in paired]
        added = [entry for entry in added if entry.path not in paired]

    return IndexDiff(
        added=tuple(entry.path for entry in added),
        removed=tuple(entry.path for entry in removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(sorted(renamed)),
    )
