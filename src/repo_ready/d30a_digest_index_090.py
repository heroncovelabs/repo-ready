"""Canonical SHA-256 file indexes, with ignore globs, mode checks and rename pairing.

``build_index`` walks a directory tree and records, for every regular file,
its POSIX relative path, SHA-256 content digest (lowercase hex), permission
bits and size.  Symlinks and other non-regular files are not followed and are
skipped.  Paths matched by any ignore glob are skipped; a glob matches a file
when it matches the file's relative path or any of its parent directories, so
``"build"`` skips the whole ``build`` tree and ``"*.pyc"`` skips ``.pyc``
files at any depth.  Globs use ``fnmatch.fnmatchcase`` semantics, where ``*``
also matches ``/``.

``diff_indexes`` compares two indexes and reports added, removed, modified
(content digest or size changed), mode-changed (permission bits changed, when
``check_mode`` is true) and renamed paths.  A rename is a removed path and an
added path that share a SHA-256 digest and size; they are paired in sorted
order, so the same inputs always give the same result.

All public functions validate their arguments before use.  A wrong type raises
``TypeError``; a well-typed value that is malformed or out of range raises
``DigestIndexError``, a ``ValueError`` subclass.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "DigestIndexError",
    "FileRecord",
    "DigestIndex",
    "IndexDiff",
    "RenamePair",
    "build_index",
    "make_index",
    "diff_indexes",
    "index_digest",
    "is_ignored",
]

MAX_MODE = 0o7777
_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class DigestIndexError(ValueError):
    """Raised when a value is well typed but malformed or out of range."""


def _check_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def _check_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be bool, not {type(value).__name__}")
    return value


def _check_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, not {type(value).__name__}")
    return value


def _check_pattern(value: object, name: str) -> str:
    text = _check_str(value, name)
    if not text.strip():
        raise DigestIndexError(f"{name} must not be empty or blank")
    if "\x00" in text:
        raise DigestIndexError(f"{name} must not contain NUL characters")
    return text


def _check_relative_path(value: object) -> str:
    text = _check_str(value, "path")
    if not text:
        raise DigestIndexError("path must not be empty")
    if "\x00" in text or "\\" in text:
        raise DigestIndexError(f"path has forbidden characters: {text!r}")
    if text.startswith("/"):
        raise DigestIndexError(f"path must be relative: {text!r}")
    parts = text.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise DigestIndexError(f"path has empty, '.' or '..' components: {text!r}")
    return text


def _check_patterns(value: object, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"{name} must be an iterable of str, not {type(value).__name__}")
    return tuple(_check_pattern(item, f"{name} item") for item in value)


@dataclass(frozen=True)
class FileRecord:
    """One regular file: POSIX relative path, SHA-256 hex digest, permission bits, size."""

    path: str
    sha256: str
    mode: int
    size: int

    def __post_init__(self) -> None:
        _check_relative_path(self.path)
        digest = _check_str(self.sha256, "sha256")
        if not _SHA256_RE.fullmatch(digest):
            raise DigestIndexError("sha256 must be 64 lowercase hex characters")
        mode = _check_int(self.mode, "mode")
        if not 0 <= mode <= MAX_MODE:
            raise DigestIndexError(f"mode must be between 0 and {MAX_MODE:o}")
        size = _check_int(self.size, "size")
        if size < 0:
            raise DigestIndexError("size must not be negative")


@dataclass(frozen=True)
class DigestIndex:
    """Immutable index: records sorted by path with unique paths."""

    records: tuple[FileRecord, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.records, tuple):
            raise TypeError(f"records must be tuple, not {type(self.records).__name__}")
        for record in self.records:
            if not isinstance(record, FileRecord):
                raise TypeError(
                    f"records items must be FileRecord, not {type(record).__name__}"
                )
        paths = [record.path for record in self.records]
        if paths != sorted(set(paths)):
            raise DigestIndexError("records must be sorted by path with unique paths")

    def __len__(self) -> int:
        return len(self.records)

    def get(self, path: str) -> FileRecord | None:
        """Return the record for ``path`` or ``None`` when absent."""
        _check_str(path, "path")
        for record in self.records:
            if record.path == path:
                return record
        return None


@dataclass(frozen=True)
class RenamePair:
    """A file that moved from ``old_path`` to ``new_path`` with identical content."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes, every tuple sorted by path."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[str, ...]
    renamed: tuple[RenamePair, ...]

    @property
    def identical(self) -> bool:
        return not (
            self.added or self.removed or self.modified or self.mode_changed or self.renamed
        )


def is_ignored(path: str, patterns: Iterable[str]) -> bool:
    """Return True when ``path`` or one of its parent directories matches a pattern."""
    rel = _check_relative_path(path)
    globs = _check_patterns(patterns, "patterns")
    parts = rel.split("/")
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    return any(fnmatch.fnmatchcase(prefix, glob) for glob in globs for prefix in prefixes)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> DigestIndex:
    """Index every regular file under ``root`` that no ignore glob matches."""
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError(f"root must be str or PathLike, not {type(root).__name__}")
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not an existing directory: {str(root)!r}")
    globs = _check_patterns(ignore, "ignore")

    records: list[FileRecord] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        current = Path(dirpath)
        kept_dirs = []
        for name in sorted(dirnames):
            rel_dir = (current / name).relative_to(base).as_posix()
            if not is_ignored(rel_dir, globs):
                kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            full = current / name
            rel = full.relative_to(base).as_posix()
            if is_ignored(rel, globs):
                continue
            st = os.lstat(full)
            if not stat.S_ISREG(st.st_mode):
                continue
            records.append(
                FileRecord(
                    path=rel,
                    sha256=_hash_file(full),
                    mode=stat.S_IMODE(st.st_mode),
                    size=st.st_size,
                )
            )
    return make_index(records)


def make_index(records: Iterable[FileRecord]) -> DigestIndex:
    """Build a canonical index from records in any order; duplicate paths are an error."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError(f"records must be an iterable of FileRecord, not {type(records).__name__}")
    items = list(records)
    for item in items:
        if not isinstance(item, FileRecord):
            raise TypeError(f"records items must be FileRecord, not {type(item).__name__}")
    items.sort(key=lambda record: record.path)
    for before, after in zip(items, items[1:]):
        if before.path == after.path:
            raise DigestIndexError(f"duplicate path: {after.path!r}")
    return DigestIndex(tuple(items))


def index_digest(index: DigestIndex) -> str:
    """SHA-256 over a canonical JSON rendering of the index (stable across runs)."""
    if not isinstance(index, DigestIndex):
        raise TypeError(f"index must be DigestIndex, not {type(index).__name__}")
    payload = [
        {"path": r.path, "sha256": r.sha256, "mode": r.mode, "size": r.size}
        for r in index.records
    ]
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def diff_indexes(
    old: DigestIndex, new: DigestIndex, *, check_mode: bool = True
) -> IndexDiff:
    """Compare two indexes; ``old`` is the baseline and ``new`` the current state."""
    if not isinstance(old, DigestIndex):
        raise TypeError(f"old must be DigestIndex, not {type(old).__name__}")
    if not isinstance(new, DigestIndex):
        raise TypeError(f"new must be DigestIndex, not {type(new).__name__}")
    check = _check_bool(check_mode, "check_mode")

    old_map = {r.path: r for r in old.records}
    new_map = {r.path: r for r in new.records}
    common = sorted(old_map.keys() & new_map.keys())
    modified: list[str] = []
    mode_changed: list[str] = []
    for path in common:
        before, after = old_map[path], new_map[path]
        if before.sha256 != after.sha256 or before.size != after.size:
            modified.append(path)
        if check and before.mode != after.mode:
            mode_changed.append(path)

    removed_paths = sorted(old_map.keys() - new_map.keys())
    added_paths = sorted(new_map.keys() - old_map.keys())
    renamed: list[RenamePair] = []
    unmatched_added: list[str] = []
    available: dict[tuple[str, int], list[str]] = {}
    for path in removed_paths:
        record = old_map[path]
        available.setdefault((record.sha256, record.size), []).append(path)
    for path in added_paths:
        record = new_map[path]
        candidates = available.get((record.sha256, record.size))
        if candidates:
            old_path = candidates.pop(0)
            renamed.append(RenamePair(old_path, path, record.sha256))
        else:
            unmatched_added.append(path)
    renamed.sort(key=lambda pair: (pair.old_path, pair.new_path))
    paired_old = {pair.old_path for pair in renamed}
    unmatched_removed = [path for path in removed_paths if path not in paired_old]

    return IndexDiff(
        added=tuple(unmatched_added),
        removed=tuple(unmatched_removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
