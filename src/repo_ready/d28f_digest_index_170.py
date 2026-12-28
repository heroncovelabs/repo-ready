"""Build and diff canonical SHA-256 file indexes.

Pure standard library.  :func:`build_index` walks a directory tree and records,
for every regular file that is not excluded by an ignore glob, its POSIX-style
relative path, SHA-256 digest, size and permission bits (``mode``).  Paths are
always relative to the root and use ``/`` separators, and the resulting
:class:`DigestIndex` lists its entries sorted by path, so the same tree always
produces an identical index.

:func:`diff_indexes` compares two indexes and reports:

- ``added`` / ``removed``: paths only present on one side, unless the pair is
  recognised as a rename;
- ``renamed``: :class:`RenamePair` records for a removed path and an added path
  with the same digest and size (paired by sorted order, one-to-one);
- ``modified``: paths present on both sides whose digest differs;
- ``mode_changed``: paths present on both sides whose permission bits differ
  (checked independently of digest changes; ``mode_check=False`` disables it).

All output tuples are sorted, making results deterministic.  Malformed input
raises :class:`DigestIndexError`, a ``ValueError`` subclass.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "DigestEntry",
    "DigestIndex",
    "DigestIndexError",
    "DigestDiff",
    "RenamePair",
    "build_index",
    "diff_indexes",
    "index_from_records",
]

_CHUNK_SIZE = 1 << 16
_HEX_DIGITS = frozenset("0123456789abcdef")
_PERMISSION_MASK = 0o7777


class DigestIndexError(ValueError):
    """Raised for malformed indexes, records, globs or unreadable roots."""


@dataclass(frozen=True)
class DigestEntry:
    """One regular file: relative POSIX ``path``, lowercase hex ``sha256``,
    byte ``size`` and permission bits ``mode`` (e.g. ``0o644``)."""

    path: str
    sha256: str
    size: int
    mode: int


@dataclass(frozen=True)
class DigestIndex:
    """Entries sorted by path with unique paths."""

    entries: tuple[DigestEntry, ...] = ()

    def by_path(self) -> dict[str, DigestEntry]:
        return {entry.path: entry for entry in self.entries}


@dataclass(frozen=True)
class RenamePair:
    """A path removed on the old side and added on the new side with the same content."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class DigestDiff:
    """Result of :func:`diff_indexes`; every tuple is sorted."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    renamed: tuple[RenamePair, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[str, ...] = ()

    @property
    def identical(self) -> bool:
        return not (self.added or self.removed or self.renamed or self.modified or self.mode_changed)


def _validate_glob(pattern: object) -> str:
    if not isinstance(pattern, str):
        raise DigestIndexError(f"ignore glob must be a string, got {type(pattern).__name__}")
    if not pattern.strip():
        raise DigestIndexError("ignore glob must not be empty")
    return pattern.strip()


def _is_ignored(rel_path: str, patterns: tuple[str, ...]) -> bool:
    name = rel_path.rsplit("/", 1)[-1]
    for pattern in patterns:
        if fnmatch.fnmatchcase(rel_path, pattern) or fnmatch.fnmatchcase(name, pattern):
            return True
    return False


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> DigestIndex:
    """Return the canonical SHA-256 index of regular files under ``root``.

    ``ignore`` holds glob patterns matched against each file's relative path
    and its basename; matching files and anything under ignored directories
    are skipped.  Symbolic links are not followed and are not indexed.

    Raises :class:`DigestIndexError` when ``root`` is not an existing
    directory or a glob is not a non-empty string.
    """
    root_path = Path(root)
    if not root_path.is_dir():
        raise DigestIndexError(f"root is not a directory: {root_path}")
    patterns = tuple(_validate_glob(p) for p in ignore)

    entries: list[DigestEntry] = []
    for dirpath, dirnames, filenames in os.walk(root_path):
        current = Path(dirpath)
        kept_dirs = []
        for dirname in sorted(dirnames):
            rel_dir = (current / dirname).relative_to(root_path).as_posix()
            if not _is_ignored(rel_dir, patterns):
                kept_dirs.append(dirname)
        dirnames[:] = kept_dirs
        for filename in sorted(filenames):
            full = current / filename
            rel = full.relative_to(root_path).as_posix()
            if _is_ignored(rel, patterns):
                continue
            st = os.lstat(full)
            if not stat.S_ISREG(st.st_mode):
                continue
            entries.append(
                DigestEntry(
                    path=rel,
                    sha256=_sha256_file(full),
                    size=st.st_size,
                    mode=stat.S_IMODE(st.st_mode) & _PERMISSION_MASK,
                )
            )
    return DigestIndex(entries=tuple(sorted(entries, key=lambda e: e.path)))


def _record_str(record: Mapping[str, object], key: str, index: int) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise DigestIndexError(f"record {index} has invalid {key}: {value!r}")
    return value


def _record_int(record: Mapping[str, object], key: str, index: int) -> int:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DigestIndexError(f"record {index} has invalid {key}: {value!r}")
    return value


def index_from_records(records: Iterable[Mapping[str, object]]) -> DigestIndex:
    """Build a :class:`DigestIndex` from ``path``/``sha256``/``size``/``mode`` mappings.

    ``sha256`` must be 64 lowercase hex characters, ``size`` and ``mode``
    non-negative integers (``mode`` at most ``0o7777``), and ``path`` a
    non-empty relative POSIX path without ``..`` or a leading ``/``.  Duplicate
    paths raise :class:`DigestIndexError`.
    """
    entries: dict[str, DigestEntry] = {}
    for i, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DigestIndexError(f"record {i} is not a mapping")
        path = _record_str(record, "path", i)
        if path.startswith("/") or "\\" in path or any(p in ("", "..", ".") for p in path.split("/")):
            raise DigestIndexError(f"record {i} has unsafe path: {path!r}")
        digest = _record_str(record, "sha256", i)
        if len(digest) != 64 or not set(digest) <= _HEX_DIGITS:
            raise DigestIndexError(f"record {i} has invalid sha256: {digest!r}")
        size = _record_int(record, "size", i)
        mode = _record_int(record, "mode", i)
        if mode > _PERMISSION_MASK:
            raise DigestIndexError(f"record {i} has invalid mode: {mode!r}")
        if path in entries:
            raise DigestIndexError(f"duplicate path in index: {path!r}")
        entries[path] = DigestEntry(path=path, sha256=digest, size=size, mode=mode)
    return DigestIndex(entries=tuple(sorted(entries.values(), key=lambda e: e.path)))


def _check_index(value: object, label: str) -> DigestIndex:
    if not isinstance(value, DigestIndex):
        raise DigestIndexError(f"{label} must be a DigestIndex, got {type(value).__name__}")
    return value


def diff_indexes(
    old: DigestIndex, new: DigestIndex, *, detect_renames: bool = True, mode_check: bool = True
) -> DigestDiff:
    """Compare two indexes; see the module docstring for the categories.

    With ``detect_renames`` a removed and an added path that share digest and
    size are paired (sorted order, one-to-one) into :class:`RenamePair` and
    excluded from ``added``/``removed``.  With ``mode_check`` permission-bit
    changes on common paths are reported in ``mode_changed``.
    """
    old = _check_index(old, "old")
    new = _check_index(new, "new")
    old_map = old.by_path()
    new_map = new.by_path()

    removed_paths = sorted(p for p in old_map if p not in new_map)
    added_paths = sorted(p for p in new_map if p not in old_map)

    renamed: list[RenamePair] = []
    if detect_renames and removed_paths and added_paths:
        available: dict[tuple[str, int], list[str]] = {}
        for path in added_paths:
            entry = new_map[path]
            available.setdefault((entry.sha256, entry.size), []).append(path)
        matched_old: set[str] = set()
        matched_new: set[str] = set()
        for path in removed_paths:
            entry = old_map[path]
            candidates = available.get((entry.sha256, entry.size))
            if candidates:
                new_path = candidates.pop(0)
                matched_old.add(path)
                matched_new.add(new_path)
                renamed.append(RenamePair(old_path=path, new_path=new_path, sha256=entry.sha256))
        removed_paths = [p for p in removed_paths if p not in matched_old]
        added_paths = [p for p in added_paths if p not in matched_new]

    common = sorted(p for p in old_map if p in new_map)
    modified = [p for p in common if old_map[p].sha256 != new_map[p].sha256]
    mode_changed = (
        [p for p in common if old_map[p].mode != new_map[p].mode] if mode_check else []
    )
    renamed.sort(key=lambda r: (r.old_path, r.new_path))
    return DigestDiff(
        added=tuple(added_paths),
        removed=tuple(removed_paths),
        renamed=tuple(renamed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
    )
