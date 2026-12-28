"""Build and diff canonical SHA-256 file indexes (variant d28f-020).

``build_index`` walks a directory tree and records, for every regular file not
excluded by an ignore glob, its POSIX-style relative path, SHA-256 digest,
size in bytes and permission bits.  Symbolic links are never followed or
recorded.  ``index_from_records`` rebuilds an index from plain mappings (for
example parsed JSON) and rejects malformed records; ``canonical_json`` renders
an index as a byte-stable JSON document.

``diff_indexes`` compares two indexes and reports added, removed and modified
paths, permission changes, and renames.  A rename pairs a removed path with an
added path holding identical content (same digest and size); when several
candidates share content they are paired in sorted path order so the result is
always deterministic.

Ignore globs use ``fnmatch`` case-sensitive matching.  A pattern containing
``/`` is matched against the whole relative path; any other pattern is matched
against the file or directory name, so ``__pycache__`` or ``*.pyc`` exclude
matching names at any depth.  An ignored directory is skipped entirely.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

RECORD_FIELDS = ("path", "sha256", "size", "mode")
MAX_MODE = 0o7777

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class DigestIndexError(ValueError):
    """Raised when an input root, ignore pattern or index record is invalid."""


@dataclass(frozen=True)
class IndexEntry:
    """One regular file: relative POSIX path, content digest, size and mode."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(f"{self.path}: sha256 must be 64 lowercase hex characters")
        if not _is_int(self.size) or self.size < 0:
            raise DigestIndexError(f"{self.path}: size must be a non-negative integer")
        if not _is_int(self.mode) or not 0 <= self.mode <= MAX_MODE:
            raise DigestIndexError(f"{self.path}: mode must be an integer in 0..0o7777")


@dataclass(frozen=True)
class DigestIndex:
    """Entries sorted by path, with each path appearing at most once."""

    entries: tuple[IndexEntry, ...] = ()

    def __post_init__(self) -> None:
        ordered = tuple(sorted(self.entries, key=lambda entry: entry.path))
        for previous, current in zip(ordered, ordered[1:]):
            if previous.path == current.path:
                raise DigestIndexError(f"duplicate path: {current.path}")
        object.__setattr__(self, "entries", ordered)

    def by_path(self) -> dict[str, IndexEntry]:
        return {entry.path: entry for entry in self.entries}


@dataclass(frozen=True)
class ContentChange:
    """A path present in both indexes whose content digest differs."""

    path: str
    old_sha256: str
    new_sha256: str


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
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes, each tuple sorted by path.

    Paths that took part in a rename are excluded from ``added``/``removed``.
    """

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[ContentChange, ...] = ()
    mode_changed: tuple[ModeChange, ...] = ()
    renamed: tuple[Rename, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def build_index(root: str | os.PathLike[str], ignore: Sequence[str] = ()) -> DigestIndex:
    """Index every regular file under ``root`` not matched by an ``ignore`` glob."""
    patterns = _validate_patterns(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not a directory: {base}")

    entries = []
    for dirpath, dirnames, filenames in os.walk(base):
        current = Path(dirpath)
        rel_dir = current.relative_to(base).as_posix()
        prefix = "" if rel_dir == "." else rel_dir + "/"
        dirnames[:] = sorted(
            name
            for name in dirnames
            if not (current / name).is_symlink() and not _is_ignored(prefix + name, patterns)
        )
        for name in sorted(filenames):
            rel_path = prefix + name
            if _is_ignored(rel_path, patterns):
                continue
            file_path = current / name
            info = file_path.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            entries.append(
                IndexEntry(
                    path=rel_path,
                    sha256=_hash_file(file_path),
                    size=info.st_size,
                    mode=stat.S_IMODE(info.st_mode),
                )
            )
    return DigestIndex(tuple(entries))


def index_from_records(records: Iterable[Mapping[str, object]]) -> DigestIndex:
    """Build an index from mappings holding exactly the keys in ``RECORD_FIELDS``."""
    if isinstance(records, (str, bytes, Mapping)):
        raise DigestIndexError("records must be an iterable of mappings")
    entries = []
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DigestIndexError(f"record {position}: expected a mapping")
        keys = set(record)
        if keys != set(RECORD_FIELDS):
            missing = sorted(set(RECORD_FIELDS) - keys, key=str)
            extra = sorted(keys - set(RECORD_FIELDS), key=str)
            raise DigestIndexError(f"record {position}: missing fields {missing}, unexpected fields {extra}")
        entries.append(IndexEntry(**{field: record[field] for field in RECORD_FIELDS}))
    return DigestIndex(tuple(entries))


def index_to_records(index: DigestIndex) -> list[dict[str, object]]:
    """Return the index as plain dictionaries, sorted by path."""
    return [{field: getattr(entry, field) for field in RECORD_FIELDS} for entry in index.entries]


def canonical_json(index: DigestIndex) -> str:
    """Render the index as compact JSON with sorted keys and entries."""
    return json.dumps(index_to_records(index), sort_keys=True, separators=(",", ":"))


def diff_indexes(old: DigestIndex, new: DigestIndex, *, check_modes: bool = True) -> IndexDiff:
    """Compare ``old`` to ``new``; ``check_modes=False`` ignores permission bits."""
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("old and new must be DigestIndex instances")
    old_map = old.by_path()
    new_map = new.by_path()

    modified = []
    mode_changed = []
    for path in sorted(old_map.keys() & new_map.keys()):
        before, after = old_map[path], new_map[path]
        if before.sha256 != after.sha256:
            modified.append(ContentChange(path, before.sha256, after.sha256))
        if check_modes and before.mode != after.mode:
            mode_changed.append(ModeChange(path, before.mode, after.mode))

    removed = sorted(old_map.keys() - new_map.keys())
    added = sorted(new_map.keys() - old_map.keys())
    renamed = _pair_renames(
        [old_map[path] for path in removed],
        [new_map[path] for path in added],
    )
    paired_old = {rename.old_path for rename in renamed}
    paired_new = {rename.new_path for rename in renamed}

    return IndexDiff(
        added=tuple(path for path in added if path not in paired_new),
        removed=tuple(path for path in removed if path not in paired_old),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=renamed,
    )


def _pair_renames(removed: list[IndexEntry], added: list[IndexEntry]) -> tuple[Rename, ...]:
    """Pair sorted removed and added entries that share digest and size."""
    candidates: dict[tuple[str, int], list[IndexEntry]] = {}
    for entry in added:
        candidates.setdefault((entry.sha256, entry.size), []).append(entry)
    renames = []
    for entry in removed:
        pool = candidates.get((entry.sha256, entry.size))
        if pool:
            renames.append(Rename(entry.path, pool.pop(0).path, entry.sha256))
    return tuple(sorted(renames, key=lambda rename: (rename.old_path, rename.new_path)))


def _validate_path(path: object) -> None:
    if not isinstance(path, str) or not path:
        raise DigestIndexError("path must be a non-empty string")
    if "\\" in path or "\x00" in path:
        raise DigestIndexError(f"path must use '/' separators and no NUL bytes: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"path must be normalized: {path!r}")


def _validate_patterns(ignore: Sequence[str]) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)):
        raise DigestIndexError("ignore must be a sequence of glob strings, not a single string")
    patterns = tuple(ignore)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern:
            raise DigestIndexError("ignore patterns must be non-empty strings")
    return patterns


def _is_ignored(rel_path: str, patterns: tuple[str, ...]) -> bool:
    name = rel_path.rsplit("/", 1)[-1]
    for pattern in patterns:
        target = rel_path if "/" in pattern else name
        if fnmatchcase(target, pattern):
            return True
    return False


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
