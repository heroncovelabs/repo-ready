"""Build and diff canonical SHA-256 file indexes.

Pure standard library.  :func:`build_index` walks a directory and returns one
:class:`FileRecord` per regular file, sorted by POSIX relative path.  Each
record holds the lowercase hex SHA-256 of the file bytes, the permission bits
(``0o000``-``0o777``) and the size in bytes.

Ignore globs are :mod:`fnmatch` patterns (case-sensitive).  A file is ignored
when a pattern matches its full relative POSIX path or its base name.
Symbolic links are never followed and never indexed.

:func:`diff_indexes` compares two indexes by path and reports:

- ``added`` / ``removed``: paths present on one side only, after rename pairing;
- ``modified``: same path, different SHA-256;
- ``mode_changed``: same path, different permission bits;
- ``renamed``: a removed path and an added path with the same SHA-256, paired
  one-to-one in sorted order (the k-th removed path with the k-th added path
  for each digest).

All outputs are sorted, so results are deterministic.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "FileRecord",
    "IndexDiff",
    "RenamePair",
    "build_index",
    "diff_indexes",
]

_HEX64 = re.compile(r"[0-9a-f]{64}")
_CHUNK_SIZE = 1 << 16
_MAX_MODE = 0o777


@dataclass(frozen=True)
class FileRecord:
    """One indexed file: POSIX relative ``path``, digest, mode bits and size."""

    path: str
    sha256: str
    mode: int
    size: int

    def __post_init__(self) -> None:
        _check_path(self.path)
        if not isinstance(self.sha256, str) or not _HEX64.fullmatch(self.sha256):
            raise ValueError(f"sha256 must be 64 lowercase hex characters, got {self.sha256!r}")
        if isinstance(self.mode, bool) or not isinstance(self.mode, int):
            raise ValueError(f"mode must be an int, got {self.mode!r}")
        if not 0 <= self.mode <= _MAX_MODE:
            raise ValueError(f"mode must be between 0o000 and 0o777, got {self.mode:o}")
        if isinstance(self.size, bool) or not isinstance(self.size, int):
            raise ValueError(f"size must be an int, got {self.size!r}")
        if self.size < 0:
            raise ValueError(f"size must not be negative, got {self.size}")


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path that carry the same SHA-256."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Result of :func:`diff_indexes`; every tuple is sorted."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[str, ...]
    renamed: tuple[RenamePair, ...]


def _check_path(path: object) -> None:
    if not isinstance(path, str) or not path:
        raise ValueError(f"path must be a non-empty string, got {path!r}")
    if "\\" in path or "\x00" in path or path.startswith("/"):
        raise ValueError(f"path must be a relative POSIX path, got {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise ValueError(f"path has empty or dot segments: {path!r}")


def _validate_globs(patterns: Iterable[str]) -> tuple[str, ...]:
    if isinstance(patterns, str):
        raise ValueError("ignore must be a sequence of glob strings, not a single string")
    result: list[str] = []
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip():
            raise ValueError(f"ignore patterns must be non-empty strings, got {pattern!r}")
        result.append(pattern)
    return tuple(result)


def _is_ignored(rel_path: str, patterns: tuple[str, ...]) -> bool:
    name = rel_path.rsplit("/", 1)[-1]
    return any(
        fnmatch.fnmatchcase(rel_path, pattern) or fnmatch.fnmatchcase(name, pattern)
        for pattern in patterns
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> tuple[FileRecord, ...]:
    """Return the canonical index of regular files under ``root``.

    ``ignore`` is an iterable of glob patterns.  Raises :class:`ValueError` when
    ``root`` is not an existing directory or a pattern is empty or not a string.
    Empty directories yield an empty tuple.
    """
    patterns = _validate_globs(ignore)
    if not isinstance(root, (str, os.PathLike)):
        raise ValueError(f"root must be a path, got {root!r}")
    base = Path(root)
    if not base.is_dir():
        raise ValueError(f"root is not a directory: {root}")

    records: list[FileRecord] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames.sort()
        for name in sorted(filenames):
            full = Path(dirpath) / name
            if full.is_symlink() or not full.is_file():
                continue
            rel = full.relative_to(base).as_posix()
            if _is_ignored(rel, patterns):
                continue
            st = full.stat()
            records.append(
                FileRecord(
                    path=rel,
                    sha256=_sha256_file(full),
                    mode=stat.S_IMODE(st.st_mode) & _MAX_MODE,
                    size=st.st_size,
                )
            )
    return tuple(sorted(records, key=lambda record: record.path))


def _index_by_path(records: Iterable[FileRecord], label: str) -> dict[str, FileRecord]:
    indexed: dict[str, FileRecord] = {}
    for record in records:
        if not isinstance(record, FileRecord):
            raise ValueError(f"{label} index must contain FileRecord items, got {record!r}")
        if record.path in indexed:
            raise ValueError(f"{label} index has duplicate path: {record.path!r}")
        indexed[record.path] = record
    return indexed


def diff_indexes(
    old: Iterable[FileRecord], new: Iterable[FileRecord]
) -> IndexDiff:
    """Compare two indexes and report added, removed, modified, mode-changed
    and renamed files.

    Raises :class:`ValueError` for non-:class:`FileRecord` items or for an
    index that lists the same path twice.
    """
    old_by_path = _index_by_path(old, "old")
    new_by_path = _index_by_path(new, "new")

    removed = set(old_by_path) - set(new_by_path)
    added = set(new_by_path) - set(old_by_path)
    common = set(old_by_path) & set(new_by_path)

    modified = sorted(p for p in common if old_by_path[p].sha256 != new_by_path[p].sha256)
    mode_changed = sorted(p for p in common if old_by_path[p].mode != new_by_path[p].mode)

    removed_by_sha: dict[str, list[str]] = defaultdict(list)
    for path in sorted(removed):
        removed_by_sha[old_by_path[path].sha256].append(path)
    added_by_sha: dict[str, list[str]] = defaultdict(list)
    for path in sorted(added):
        added_by_sha[new_by_path[path].sha256].append(path)

    renamed: list[RenamePair] = []
    for sha in sorted(set(removed_by_sha) & set(added_by_sha)):
        for old_path, new_path in zip(removed_by_sha[sha], added_by_sha[sha]):
            renamed.append(RenamePair(old_path=old_path, new_path=new_path, sha256=sha))
            removed.discard(old_path)
            added.discard(new_path)

    return IndexDiff(
        added=tuple(sorted(added)),
        removed=tuple(sorted(removed)),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(sorted(renamed, key=lambda pair: (pair.old_path, pair.new_path))),
    )
