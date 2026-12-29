"""Build canonical SHA-256 file indexes and diff them.

``build_index`` walks a directory tree and records, for every regular file
that is not matched by an ignore glob, its POSIX relative path, size,
permission bits (``stat.S_IMODE``) and SHA-256 digest.  The result is a
``DigestIndex`` whose records are always sorted by path, so the same tree
always yields the same index and the same ``index_digest``.

``diff_indexes`` compares two indexes and reports added, removed, modified
(content changed), and mode-changed paths.  A removed path and an added path
with the same SHA-256 digest are paired as a rename instead of being reported
as an addition and a removal.

Ignore globs are matched with ``fnmatch.fnmatchcase`` against the relative
POSIX path and against each of its leading directory prefixes, so ``build``
ignores everything under ``build/`` and ``*.pyc`` ignores ``.pyc`` files at any
depth.  Symbolic links that are not ignored are rejected rather than followed.

Wrong argument types raise ``TypeError``; invalid values, malformed records,
and unreadable files raise ``DigestIndexError`` (a ``ValueError``) whose
message names the offending argument or path, never file contents.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import stat
from collections.abc import Iterable, Sequence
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
    "find_mode_violations",
    "index_digest",
]

_CHUNK_SIZE = 1 << 16
_HEX_DIGITS = frozenset("0123456789abcdef")
_MAX_MODE = 0o7777


class DigestIndexError(ValueError):
    """Raised for invalid values, malformed records, and unreadable files."""


def _is_control(text: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text)


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    return value


def _check_relpath(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    if not value:
        raise DigestIndexError(f"{name} must not be empty")
    if _is_control(value) or "\\" in value:
        raise DigestIndexError(f"{name} contains a control character or backslash")
    if value.startswith("/") or value.endswith("/"):
        raise DigestIndexError(f"{name} must be a relative path without a trailing slash")
    for segment in value.split("/"):
        if segment in ("", ".", ".."):
            raise DigestIndexError(f"{name} contains an empty, '.' or '..' segment")
    return value


@dataclass(frozen=True)
class FileRecord:
    """One indexed regular file."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _check_relpath("path", self.path)
        if not isinstance(self.sha256, str):
            raise TypeError(f"sha256 must be a str, not {type(self.sha256).__name__}")
        if len(self.sha256) != 64 or not set(self.sha256) <= _HEX_DIGITS:
            raise DigestIndexError("sha256 must be 64 lowercase hexadecimal characters")
        size = _check_int("size", self.size)
        if size < 0:
            raise DigestIndexError("size must not be negative")
        mode = _check_int("mode", self.mode)
        if not 0 <= mode <= _MAX_MODE:
            raise DigestIndexError("mode must be permission bits between 0 and 0o7777")


@dataclass(frozen=True)
class DigestIndex:
    """An immutable set of file records, sorted by path with unique paths."""

    entries: tuple[FileRecord, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise TypeError(f"entries must be a tuple, not {type(self.entries).__name__}")
        for record in self.entries:
            if not isinstance(record, FileRecord):
                raise TypeError(f"entries must hold FileRecord, not {type(record).__name__}")
        ordered = tuple(sorted(self.entries, key=lambda r: r.path))
        seen: set[str] = set()
        for record in ordered:
            if record.path in seen:
                raise DigestIndexError(f"duplicate path in index: {record.path}")
            seen.add(record.path)
        object.__setattr__(self, "entries", ordered)

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, path: str) -> FileRecord | None:
        """Return the record for ``path`` or ``None`` when it is not indexed."""
        _check_relpath("path", path)
        for record in self.entries:
            if record.path == path:
                return record
        return None


@dataclass(frozen=True)
class ModeChange:
    """A path present in both indexes whose permission bits differ."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path holding identical content."""

    old_path: str
    new_path: str
    sha256: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    renamed: tuple[RenamePair, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[ModeChange, ...]

    @property
    def identical(self) -> bool:
        return not (self.added or self.removed or self.renamed or self.modified or self.mode_changed)


def _check_ignore(ignore: object) -> tuple[str, ...]:
    if ignore is None:
        return ()
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise TypeError("ignore must be an iterable of str patterns or None")
    patterns: list[str] = []
    for pattern in ignore:
        if not isinstance(pattern, str):
            raise TypeError(f"ignore patterns must be str, not {type(pattern).__name__}")
        if not pattern or _is_control(pattern):
            raise DigestIndexError("ignore patterns must be non-empty and free of control characters")
        patterns.append(pattern)
    return tuple(patterns)


def _is_ignored(relpath: str, patterns: Sequence[str]) -> bool:
    if not patterns:
        return False
    parts = relpath.split("/")
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    return any(fnmatch.fnmatchcase(prefix, pattern) for pattern in patterns for prefix in prefixes)


def _hash_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: str | os.PathLike[str], ignore: Iterable[str] | None = None) -> DigestIndex:
    """Index every regular file under ``root`` that no ignore glob matches."""
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError(f"root must be a path, not {type(root).__name__}")
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError("root must be an existing directory")
    patterns = _check_ignore(ignore)

    records: list[FileRecord] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        rel_dir = Path(dirpath).relative_to(base).as_posix()
        prefix = "" if rel_dir == "." else rel_dir + "/"
        dirnames[:] = sorted(
            d for d in dirnames if not _is_ignored(prefix + d, patterns)
        )
        for name in sorted(filenames):
            relpath = prefix + name
            if _is_ignored(relpath, patterns):
                continue
            full = os.path.join(dirpath, name)
            if os.path.islink(full):
                raise DigestIndexError(f"symbolic links are not supported: {relpath}")
            try:
                info = os.stat(full)
                if not stat.S_ISREG(info.st_mode):
                    raise DigestIndexError(f"not a regular file: {relpath}")
                records.append(
                    FileRecord(
                        path=relpath,
                        sha256=_hash_file(full),
                        size=info.st_size,
                        mode=stat.S_IMODE(info.st_mode),
                    )
                )
            except OSError as exc:
                raise DigestIndexError(f"cannot read file: {relpath}") from exc
    return DigestIndex(tuple(records))


def _check_index(name: str, value: object) -> DigestIndex:
    if not isinstance(value, DigestIndex):
        raise TypeError(f"{name} must be a DigestIndex, not {type(value).__name__}")
    return value


def canonical_bytes(index: DigestIndex) -> bytes:
    """Return the canonical text form: one ``mode size sha256 path`` line per record."""
    _check_index("index", index)
    lines = [
        f"{r.mode:o} {r.size} {r.sha256} {r.path}\n"
        for r in index.entries
    ]
    return "".join(lines).encode("utf-8")


def index_digest(index: DigestIndex) -> str:
    """SHA-256 hex digest of the canonical form of ``index``."""
    return hashlib.sha256(canonical_bytes(index)).hexdigest()


def find_mode_violations(index: DigestIndex, allowed_modes: Iterable[int]) -> tuple[str, ...]:
    """Return sorted paths whose permission bits are not in ``allowed_modes``."""
    _check_index("index", index)
    if isinstance(allowed_modes, (str, bytes)) or not isinstance(allowed_modes, Iterable):
        raise TypeError("allowed_modes must be an iterable of ints")
    allowed: set[int] = set()
    for mode in allowed_modes:
        allowed.add(_check_int("allowed mode", mode))
    for mode in allowed:
        if not 0 <= mode <= _MAX_MODE:
            raise DigestIndexError("allowed modes must be permission bits between 0 and 0o7777")
    return tuple(r.path for r in index.entries if r.mode not in allowed)


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes, pairing removed and added files with equal content as renames."""
    _check_index("old", old)
    _check_index("new", new)
    old_map = {r.path: r for r in old.entries}
    new_map = {r.path: r for r in new.entries}

    removed_paths = sorted(p for p in old_map if p not in new_map)
    added_paths = sorted(p for p in new_map if p not in old_map)

    unmatched_added: dict[str, list[str]] = {}
    for path in added_paths:
        unmatched_added.setdefault(new_map[path].sha256, []).append(path)

    renamed: list[RenamePair] = []
    still_removed: list[str] = []
    for path in removed_paths:
        record = old_map[path]
        candidates = unmatched_added.get(record.sha256)
        if candidates:
            new_path = candidates.pop(0)
            renamed.append(
                RenamePair(
                    old_path=path,
                    new_path=new_path,
                    sha256=record.sha256,
                    old_mode=record.mode,
                    new_mode=new_map[new_path].mode,
                )
            )
        else:
            still_removed.append(path)
    renamed_new = {pair.new_path for pair in renamed}
    still_added = [p for p in added_paths if p not in renamed_new]

    modified: list[str] = []
    mode_changed: list[ModeChange] = []
    for path in sorted(p for p in old_map if p in new_map):
        before, after = old_map[path], new_map[path]
        if before.sha256 != after.sha256:
            modified.append(path)
        if before.mode != after.mode:
            mode_changed.append(ModeChange(path, before.mode, after.mode))

    return IndexDiff(
        added=tuple(still_added),
        removed=tuple(still_removed),
        renamed=tuple(sorted(renamed, key=lambda p: (p.old_path, p.new_path))),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
    )
