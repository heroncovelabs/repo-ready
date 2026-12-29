"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

An index is a sorted, duplicate-free tuple of :class:`FileEntry` records, one
per regular file, keyed by a relative POSIX path.  :func:`build_index` walks a
directory tree (never following symlinks), :func:`index_digest` produces a
stable digest of an index, and :func:`diff_indexes` compares two indexes.

Diffs are deterministic: every collection is sorted, and rename pairing pairs
removed and added files with identical ``(sha256, mode)`` in sorted order.
Invalid input raises :class:`TypeError` or :class:`ValueError`; nothing is
silently skipped.  Only the standard library is used.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CHUNK_SIZE = 1024 * 1024
_MAX_MODE = 0o777


def _check_int(name: str, value: object, minimum: int, maximum: int | None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} out of range: {value}")
    return value


def validate_relpath(path: object) -> str:
    """Return ``path`` if it is a safe relative POSIX path, else raise."""
    if not isinstance(path, str):
        raise TypeError(f"path must be a str, got {type(path).__name__}")
    if not path:
        raise ValueError("path must not be empty")
    if "\\" in path or "\x00" in path:
        raise ValueError(f"path contains forbidden characters: {path!r}")
    if path.startswith("/"):
        raise ValueError(f"path must be relative: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise ValueError(f"path has empty or dot segments: {path!r}")
    return path


@dataclass(frozen=True)
class FileEntry:
    """One regular file: relative POSIX path, lowercase hex SHA-256, permission bits and size."""

    path: str
    sha256: str
    mode: int
    size: int

    def __post_init__(self) -> None:
        validate_relpath(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.match(self.sha256):
            raise ValueError(f"sha256 must be 64 lowercase hex chars: {self.sha256!r}")
        _check_int("mode", self.mode, 0, _MAX_MODE)
        _check_int("size", self.size, 0, None)


@dataclass(frozen=True)
class DigestIndex:
    """A canonical index: entries sorted by path, with no duplicate paths."""

    entries: tuple[FileEntry, ...] = field(default=())

    def __post_init__(self) -> None:
        entries = tuple(self.entries)
        for entry in entries:
            if not isinstance(entry, FileEntry):
                raise TypeError(f"entries must be FileEntry, got {type(entry).__name__}")
        entries = tuple(sorted(entries, key=lambda e: e.path))
        for prev, cur in zip(entries, entries[1:]):
            if prev.path == cur.path:
                raise ValueError(f"duplicate path in index: {cur.path!r}")
        object.__setattr__(self, "entries", entries)

    def paths(self) -> tuple[str, ...]:
        return tuple(e.path for e in self.entries)

    def get(self, path: str) -> FileEntry | None:
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None


@dataclass(frozen=True)
class ModeChange:
    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class Rename:
    old_path: str
    new_path: str
    sha256: str
    mode: int


@dataclass(frozen=True)
class IndexDiff:
    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[ModeChange, ...]
    renamed: tuple[Rename, ...]

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_ignore(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)):
        raise TypeError("ignore must be an iterable of glob strings, not a single string")
    patterns = []
    for pattern in ignore:
        if not isinstance(pattern, str):
            raise TypeError(f"ignore pattern must be a str, got {type(pattern).__name__}")
        if not pattern.strip():
            raise ValueError("ignore pattern must not be empty")
        patterns.append(pattern)
    return tuple(patterns)


def _is_ignored(rel: str, patterns: tuple[str, ...]) -> bool:
    """Match a relative path, any of its ancestor directories, or its basename."""
    parts = rel.split("/")
    candidates = {rel, parts[-1]}
    for i in range(1, len(parts)):
        candidates.add("/".join(parts[:i]))
    return any(fnmatchcase(c, p) for p in patterns for c in candidates)


def build_index(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> DigestIndex:
    """Hash every regular file under ``root`` that is not matched by ``ignore`` globs.

    Symlinks are skipped, directories are walked in sorted order, and a glob
    matches a file's relative path, its basename, or any ancestor directory.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError(f"root must be a path, got {type(root).__name__}")
    base = Path(root)
    if not base.exists():
        raise FileNotFoundError(f"root does not exist: {base}")
    if not base.is_dir():
        raise NotADirectoryError(f"root is not a directory: {base}")
    patterns = _validate_ignore(ignore)

    entries: list[FileEntry] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames.sort()
        current = Path(dirpath)
        dirnames[:] = [
            d for d in dirnames
            if not _is_ignored(current.joinpath(d).relative_to(base).as_posix(), patterns)
        ]
        for name in sorted(filenames):
            full = current / name
            if full.is_symlink() or not full.is_file():
                continue
            rel = full.relative_to(base).as_posix()
            if _is_ignored(rel, patterns):
                continue
            stat = full.stat()
            entries.append(
                FileEntry(
                    path=rel,
                    sha256=_sha256_file(full),
                    mode=stat.st_mode & _MAX_MODE,
                    size=stat.st_size,
                )
            )
    return DigestIndex(tuple(entries))


def entry_from_record(record: Mapping[str, object]) -> FileEntry:
    """Build a :class:`FileEntry` from a mapping with ``path``, ``sha256``, ``mode`` and ``size``."""
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, got {type(record).__name__}")
    missing = [k for k in ("path", "sha256", "mode", "size") if k not in record]
    if missing:
        raise ValueError(f"record missing keys: {', '.join(missing)}")
    return FileEntry(
        path=record["path"],  # type: ignore[arg-type]
        sha256=record["sha256"],  # type: ignore[arg-type]
        mode=record["mode"],  # type: ignore[arg-type]
        size=record["size"],  # type: ignore[arg-type]
    )


def index_from_records(records: Iterable[Mapping[str, object]]) -> DigestIndex:
    """Build a canonical :class:`DigestIndex` from mapping records."""
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of mappings")
    return DigestIndex(tuple(entry_from_record(r) for r in records))


def index_digest(index: DigestIndex) -> str:
    """Return a SHA-256 over the canonical text form of ``index``; equal indexes give equal digests."""
    if not isinstance(index, DigestIndex):
        raise TypeError(f"index must be a DigestIndex, got {type(index).__name__}")
    text = "".join(f"{e.mode:04o} {e.sha256} {e.size} {e.path}\n" for e in index.entries)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def diff_indexes(old: DigestIndex, new: DigestIndex, detect_renames: bool = True) -> IndexDiff:
    """Compare two indexes.

    ``modified`` lists paths whose content changed; ``mode_changed`` lists paths
    whose permission bits changed.  When ``detect_renames`` is true, removed and
    added files sharing ``(sha256, mode)`` are paired in sorted order and
    reported as :class:`Rename` instead of removal plus addition.
    """
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise TypeError("old and new must be DigestIndex instances")
    if not isinstance(detect_renames, bool):
        raise TypeError("detect_renames must be a bool")

    old_map = {e.path: e for e in old.entries}
    new_map = {e.path: e for e in new.entries}
    removed_paths = sorted(p for p in old_map if p not in new_map)
    added_paths = sorted(p for p in new_map if p not in old_map)
    common = sorted(p for p in old_map if p in new_map)

    modified = []
    mode_changed = []
    for path in common:
        a, b = old_map[path], new_map[path]
        if a.sha256 != b.sha256:
            modified.append(path)
        if a.mode != b.mode:
            mode_changed.append(ModeChange(path, a.mode, b.mode))

    renamed: list[Rename] = []
    if detect_renames:
        removed_by_key: dict[tuple[str, int], list[str]] = {}
        for p in removed_paths:
            removed_by_key.setdefault((old_map[p].sha256, old_map[p].mode), []).append(p)
        added_by_key: dict[tuple[str, int], list[str]] = {}
        for p in added_paths:
            added_by_key.setdefault((new_map[p].sha256, new_map[p].mode), []).append(p)
        paired_old: set[str] = set()
        paired_new: set[str] = set()
        for key in sorted(removed_by_key.keys() & added_by_key.keys()):
            for old_path, new_path in zip(removed_by_key[key], added_by_key[key]):
                renamed.append(Rename(old_path, new_path, key[0], key[1]))
                paired_old.add(old_path)
                paired_new.add(new_path)
        renamed.sort(key=lambda r: (r.old_path, r.new_path))
        removed_paths = [p for p in removed_paths if p not in paired_old]
        added_paths = [p for p in added_paths if p not in paired_new]

    return IndexDiff(
        added=tuple(added_paths),
        removed=tuple(removed_paths),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
