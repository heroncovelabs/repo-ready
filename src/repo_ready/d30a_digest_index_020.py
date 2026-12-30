"""Canonical SHA-256 file indexes and deterministic diffs between them.

:func:`build_index` walks a directory and returns one :class:`FileEntry` per
regular file, sorted by POSIX relative path.  Each entry carries the SHA-256 of
the file content and its permission bits (``mode & 0o777``).  Files matching any
ignore glob are skipped.  A glob is matched against the full relative path and
against the final path component, using :mod:`fnmatch` semantics.  Symlinks and
other non-regular files are not indexed.

:func:`diff_indexes` compares two indexes and returns a sorted list of
:class:`IndexChange` records.  A file that disappeared from one path and
appeared at another with the same content hash and mode is reported as a
``renamed`` change instead of a separate ``added`` and ``removed`` pair.
Pairing is deterministic: paths are considered in sorted order.

Invalid input raises ``TypeError`` or ``ValueError`` rather than being skipped.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ChangeKind = Literal["added", "removed", "modified", "mode_changed", "renamed"]

_HEX_DIGITS = frozenset("0123456789abcdef")
_SHA256_LENGTH = 64
_MAX_MODE = 0o777
_CHUNK_SIZE = 1 << 20


@dataclass(frozen=True)
class FileEntry:
    """A single indexed file.

    ``path`` is a relative POSIX path with no empty, ``.`` or ``..`` segments.
    ``sha256`` is a lower-case hex digest.  ``mode`` holds the permission bits.
    """

    path: str
    sha256: str
    mode: int = 0o644

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.sha256, str):
            raise TypeError("sha256 must be a str")
        if len(self.sha256) != _SHA256_LENGTH or not set(self.sha256) <= _HEX_DIGITS:
            raise ValueError(f"sha256 must be 64 lower-case hex digits: {self.sha256!r}")
        if isinstance(self.mode, bool) or not isinstance(self.mode, int):
            raise TypeError("mode must be an int")
        if not 0 <= self.mode <= _MAX_MODE:
            raise ValueError(f"mode must be between 0 and 0o777: {self.mode!r}")


@dataclass(frozen=True)
class IndexChange:
    """One difference between two indexes.

    ``path`` is the path in the *after* index, or in the *before* index for
    ``removed``.  ``old_path`` is set only for ``renamed`` changes.
    """

    kind: ChangeKind
    path: str
    old_path: str | None = None


def build_index(
    root: str | os.PathLike[str], ignore_globs: Iterable[str] = ()
) -> list[FileEntry]:
    """Index every regular file below ``root``, sorted by relative path.

    Raises ``NotADirectoryError`` if ``root`` is not an existing directory and
    ``TypeError`` or ``ValueError`` for malformed ``ignore_globs``.
    """
    base = Path(root)
    if not base.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")
    patterns = _validate_globs(ignore_globs)

    entries: list[FileEntry] = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames.sort()
        for name in sorted(filenames):
            full = Path(dirpath) / name
            rel = full.relative_to(base).as_posix()
            if _is_ignored(rel, patterns):
                continue
            st = os.lstat(full)
            if not stat.S_ISREG(st.st_mode):
                continue
            entries.append(
                FileEntry(rel, _sha256_file(full), stat.S_IMODE(st.st_mode) & _MAX_MODE)
            )
    entries.sort(key=lambda entry: entry.path)
    return entries


def diff_indexes(
    before: Iterable[FileEntry], after: Iterable[FileEntry]
) -> list[IndexChange]:
    """Return the sorted differences between two indexes.

    Raises ``TypeError`` for non-``FileEntry`` items and ``ValueError`` when an
    index contains the same path twice.
    """
    old = _as_mapping(before, "before")
    new = _as_mapping(after, "after")

    removed = {path: entry for path, entry in old.items() if path not in new}
    added = [path for path in sorted(new) if path not in old]

    # Pair removals with additions by (sha256, mode), in sorted path order.
    pending: dict[tuple[str, int], list[str]] = {}
    for path in sorted(removed):
        key = (removed[path].sha256, removed[path].mode)
        pending.setdefault(key, []).append(path)

    changes: list[IndexChange] = []
    for path in added:
        key = (new[path].sha256, new[path].mode)
        candidates = pending.get(key)
        if candidates:
            old_path = candidates.pop(0)
            del removed[old_path]
            changes.append(IndexChange("renamed", path, old_path))
        else:
            changes.append(IndexChange("added", path))

    for path in removed:
        changes.append(IndexChange("removed", path))

    for path in sorted(set(old) & set(new)):
        before_entry, after_entry = old[path], new[path]
        if before_entry.sha256 != after_entry.sha256:
            changes.append(IndexChange("modified", path))
        elif before_entry.mode != after_entry.mode:
            changes.append(IndexChange("mode_changed", path))

    changes.sort(key=lambda change: (change.path, change.kind))
    return changes


def _validate_path(path: object) -> None:
    if not isinstance(path, str):
        raise TypeError("path must be a str")
    if not path or "\\" in path or "\x00" in path or path.startswith("/"):
        raise ValueError(f"invalid relative path: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise ValueError(f"invalid relative path: {path!r}")


def _validate_globs(ignore_globs: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore_globs, (str, bytes)):
        raise TypeError("ignore_globs must be an iterable of str, not a single string")
    patterns: list[str] = []
    for pattern in ignore_globs:
        if not isinstance(pattern, str):
            raise TypeError("ignore glob must be a str")
        if not pattern.strip():
            raise ValueError("ignore glob must not be empty")
        patterns.append(pattern)
    return tuple(patterns)


def _is_ignored(rel: str, patterns: tuple[str, ...]) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return any(
        fnmatch.fnmatchcase(rel, pattern) or fnmatch.fnmatchcase(name, pattern)
        for pattern in patterns
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_mapping(entries: Iterable[FileEntry], label: str) -> dict[str, FileEntry]:
    index: dict[str, FileEntry] = {}
    for entry in entries:
        if not isinstance(entry, FileEntry):
            raise TypeError(f"{label} must contain FileEntry items, got {type(entry).__name__}")
        if entry.path in index:
            raise ValueError(f"duplicate path in {label} index: {entry.path!r}")
        index[entry.path] = entry
    return index
