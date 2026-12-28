"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

Variant ``d28f-040`` of the digest index utility.  The module is stdlib-only and
deterministic: entries are always sorted by their POSIX relative path, the
manifest text has a fixed layout, and rename pairs are chosen by a fixed rule.

Public API
----------
``FileRecord``      in-memory file: relative path, content bytes, permission bits.
``FileEntry``       one indexed file: path, sha256 hex digest, size, permission bits.
``DigestIndex``     immutable, sorted, duplicate-free collection of ``FileEntry``.
``RenamePair``      a removed path and an added path with identical content.
``IndexDiff``       result of :func:`diff_indexes`.
``build_index``     build a ``DigestIndex`` from ``FileRecord`` values.
``index_directory`` build a ``DigestIndex`` from a directory tree on disk.
``diff_indexes``    compare two indexes.
``is_ignored``      test one relative path against ignore globs.

Errors: a value of the wrong Python type raises ``TypeError``; a value of the
right type that breaks a documented rule raises ``DigestIndexError`` (a
``ValueError`` subclass).
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import stat
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath

__all__ = [
    "DigestIndex",
    "DigestIndexError",
    "FileEntry",
    "FileRecord",
    "IndexDiff",
    "RenamePair",
    "build_index",
    "diff_indexes",
    "index_directory",
    "is_ignored",
]

MAX_MODE = 0o7777
_HEX_DIGITS = frozenset("0123456789abcdef")
_SHA256_HEX_LENGTH = 64


class DigestIndexError(ValueError):
    """Raised when a value has the right type but violates a documented rule."""


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def _check_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be int, not {type(value).__name__}")
    return value


def _check_bytes(value: object, name: str) -> bytes:
    if not isinstance(value, bytes):
        raise TypeError(f"{name} must be bytes, not {type(value).__name__}")
    return value


def _has_control_chars(text: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text)


def _validate_path(value: object, name: str = "path") -> str:
    """Return ``value`` if it is a canonical relative POSIX path, else raise."""
    path = _check_text(value, name)
    if not path:
        raise DigestIndexError(f"{name} must not be empty")
    if _has_control_chars(path):
        raise DigestIndexError(f"{name} must not contain control characters: {path!r}")
    if "\\" in path:
        raise DigestIndexError(f"{name} must use '/' separators: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"{name} must be relative: {path!r}")
    segments = path.split("/")
    if any(seg in ("", ".", "..") for seg in segments):
        raise DigestIndexError(f"{name} must be canonical (no empty, '.', or '..' parts): {path!r}")
    return path


def _validate_mode(value: object, name: str = "mode") -> int:
    mode = _check_int(value, name)
    if not 0 <= mode <= MAX_MODE:
        raise DigestIndexError(f"{name} must be between 0 and 0o7777, got {mode:#o}")
    return mode


def _validate_sha256(value: object, name: str = "sha256") -> str:
    digest = _check_text(value, name)
    if len(digest) != _SHA256_HEX_LENGTH or not set(digest) <= _HEX_DIGITS:
        raise DigestIndexError(f"{name} must be 64 lowercase hex characters: {digest!r}")
    return digest


def _validate_globs(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise TypeError(f"ignore_globs must be an iterable of str, not {type(value).__name__}")
    globs: list[str] = []
    for item in value:
        glob = _check_text(item, "ignore glob")
        if not glob:
            raise DigestIndexError("ignore glob must not be empty")
        if _has_control_chars(glob):
            raise DigestIndexError(f"ignore glob must not contain control characters: {glob!r}")
        globs.append(glob)
    return tuple(globs)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FileRecord:
    """A file to index: relative POSIX ``path``, its ``data`` and permission ``mode``."""

    path: str
    data: bytes
    mode: int = 0o644

    def __post_init__(self) -> None:
        _validate_path(self.path)
        _check_bytes(self.data, "data")
        _validate_mode(self.mode)


@dataclass(frozen=True)
class FileEntry:
    """One indexed file.  ``size`` is the byte length of the content."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _validate_path(self.path)
        _validate_sha256(self.sha256)
        size = _check_int(self.size, "size")
        if size < 0:
            raise DigestIndexError(f"size must be >= 0, got {size}")
        _validate_mode(self.mode)


@dataclass(frozen=True)
class DigestIndex:
    """Immutable index.  ``entries`` must be sorted by path with no duplicates."""

    entries: tuple[FileEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise TypeError(f"entries must be tuple, not {type(self.entries).__name__}")
        previous: str | None = None
        for entry in self.entries:
            if not isinstance(entry, FileEntry):
                raise TypeError(f"entries must hold FileEntry, not {type(entry).__name__}")
            if previous is not None:
                if entry.path == previous:
                    raise DigestIndexError(f"duplicate path in index: {entry.path!r}")
                if entry.path < previous:
                    raise DigestIndexError("entries must be sorted by path")
            previous = entry.path

    def __len__(self) -> int:
        return len(self.entries)

    def paths(self) -> tuple[str, ...]:
        return tuple(entry.path for entry in self.entries)

    def get(self, path: str) -> FileEntry | None:
        """Return the entry for ``path`` or ``None`` when it is not indexed."""
        _validate_path(path)
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None

    def to_manifest(self) -> str:
        """Canonical text: one ``sha256  mode  size  path`` line per entry."""
        lines = [f"{e.sha256}  {e.mode:04o}  {e.size}  {e.path}\n" for e in self.entries]
        return "".join(lines)

    def digest(self) -> str:
        """SHA-256 hex digest of the canonical manifest (UTF-8 encoded)."""
        return hashlib.sha256(self.to_manifest().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path holding identical content."""

    old_path: str
    new_path: str
    sha256: str
    mode_changed: bool = False


@dataclass(frozen=True)
class IndexDiff:
    """Differences between an old and a new :class:`DigestIndex`.

    ``added``, ``removed`` and ``modified`` hold paths.  ``modified`` lists paths
    present in both indexes with different content.  ``mode_changed`` lists paths
    present in both indexes with different permission bits (empty when the mode
    check is disabled).  ``renamed`` pairs removed and added paths with equal
    content; paired paths are not listed in ``added`` or ``removed``.
    """

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[str, ...] = ()
    renamed: tuple[RenamePair, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


# ---------------------------------------------------------------------------
# Ignore globs
# ---------------------------------------------------------------------------


def is_ignored(path: str, ignore_globs: Iterable[str] | None = ()) -> bool:
    """Return True when ``path`` matches any ignore glob.

    A glob containing ``/`` is matched against the whole relative path using
    :func:`fnmatch.fnmatchcase` (so ``*`` also crosses ``/``).  A glob without
    ``/`` is matched against every path component, so ``*.pyc`` ignores
    ``a/b/c.pyc``.
    """
    rel = _validate_path(path)
    globs = _validate_globs(ignore_globs)
    parts = rel.split("/")
    for glob in globs:
        if "/" in glob:
            if fnmatch.fnmatchcase(rel, glob):
                return True
        elif any(fnmatch.fnmatchcase(part, glob) for part in parts):
            return True
    return False


# ---------------------------------------------------------------------------
# Building indexes
# ---------------------------------------------------------------------------


def _entry_for(record: FileRecord) -> FileEntry:
    return FileEntry(
        path=record.path,
        sha256=hashlib.sha256(record.data).hexdigest(),
        size=len(record.data),
        mode=record.mode,
    )


def build_index(records: Iterable[FileRecord], ignore_globs: Sequence[str] | None = ()) -> DigestIndex:
    """Build a canonical index from in-memory records.

    Records whose path matches ``ignore_globs`` are dropped before the
    duplicate check.  Two records with the same path raise ``DigestIndexError``.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of FileRecord")
    globs = _validate_globs(ignore_globs)
    seen: dict[str, FileEntry] = {}
    for record in records:
        if not isinstance(record, FileRecord):
            raise TypeError(f"records must hold FileRecord, not {type(record).__name__}")
        if is_ignored(record.path, globs):
            continue
        if record.path in seen:
            raise DigestIndexError(f"duplicate path in records: {record.path!r}")
        seen[record.path] = _entry_for(record)
    return DigestIndex(entries=tuple(seen[path] for path in sorted(seen)))


def index_directory(root: str | os.PathLike[str], ignore_globs: Sequence[str] | None = ()) -> DigestIndex:
    """Index every regular file under ``root``.

    Paths are relative to ``root`` in POSIX form.  Symbolic links anywhere under
    ``root`` raise ``DigestIndexError`` because they make the index ambiguous.
    Directories and files matching ``ignore_globs`` are not descended into or read.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError(f"root must be str or PathLike, not {type(root).__name__}")
    root_str = os.fspath(root)
    if not isinstance(root_str, str):
        raise TypeError("root must be str or PathLike")
    if not os.path.isdir(root_str) or os.path.islink(root_str):
        raise DigestIndexError(f"root is not a directory: {root_str!r}")
    globs = _validate_globs(ignore_globs)

    records: list[FileRecord] = []
    for dirpath, dirnames, filenames in os.walk(root_str, followlinks=False):
        dirnames.sort()
        for name in sorted(dirnames):
            full = os.path.join(dirpath, name)
            if os.path.islink(full):
                raise DigestIndexError(f"symbolic links are not supported: {full!r}")
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            rel = PurePosixPath(os.path.relpath(full, root_str).replace(os.sep, "/")).as_posix()
            if is_ignored(rel, globs):
                continue
            if os.path.islink(full):
                raise DigestIndexError(f"symbolic links are not supported: {full!r}")
            st = os.stat(full)
            if not stat.S_ISREG(st.st_mode):
                raise DigestIndexError(f"not a regular file: {full!r}")
            with open(full, "rb") as handle:
                data = handle.read()
            records.append(FileRecord(path=rel, data=data, mode=stat.S_IMODE(st.st_mode)))
    return build_index(records, globs)


# ---------------------------------------------------------------------------
# Diffing
# ---------------------------------------------------------------------------


def _check_index(value: object, name: str) -> DigestIndex:
    if not isinstance(value, DigestIndex):
        raise TypeError(f"{name} must be DigestIndex, not {type(value).__name__}")
    return value


def diff_indexes(old: DigestIndex, new: DigestIndex, *, check_mode: bool = True) -> IndexDiff:
    """Compare two indexes and return a deterministic :class:`IndexDiff`.

    Rename pairing: each removed path is paired, in sorted order, with the first
    still-unpaired added path that has the same sha256.  Pairing is one-to-one.
    """
    old_index = _check_index(old, "old")
    new_index = _check_index(new, "new")
    if not isinstance(check_mode, bool):
        raise TypeError(f"check_mode must be bool, not {type(check_mode).__name__}")

    old_map = {e.path: e for e in old_index.entries}
    new_map = {e.path: e for e in new_index.entries}

    common = sorted(set(old_map) & set(new_map))
    modified = [p for p in common if old_map[p].sha256 != new_map[p].sha256]
    mode_changed = (
        [p for p in common if old_map[p].mode != new_map[p].mode] if check_mode else []
    )
    removed_paths = sorted(set(old_map) - set(new_map))
    added_paths = sorted(set(new_map) - set(old_map))

    added_by_sha: dict[str, list[str]] = {}
    for path in added_paths:
        added_by_sha.setdefault(new_map[path].sha256, []).append(path)

    renamed: list[RenamePair] = []
    paired_removed: set[str] = set()
    paired_added: set[str] = set()
    for old_path in removed_paths:
        sha = old_map[old_path].sha256
        candidates = added_by_sha.get(sha)
        if not candidates:
            continue
        new_path = candidates.pop(0)
        paired_removed.add(old_path)
        paired_added.add(new_path)
        mode_diff = check_mode and old_map[old_path].mode != new_map[new_path].mode
        renamed.append(RenamePair(old_path=old_path, new_path=new_path, sha256=sha, mode_changed=mode_diff))

    return IndexDiff(
        added=tuple(p for p in added_paths if p not in paired_added),
        removed=tuple(p for p in removed_paths if p not in paired_removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(sorted(renamed, key=lambda r: (r.old_path, r.new_path))),
    )
