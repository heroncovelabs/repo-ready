"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

Variant d30b-140 of the digest index utility.  The module is stdlib-only.

An index (:class:`DigestIndex`) is an immutable, path-sorted collection of
:class:`FileEntry` records.  Each entry holds a POSIX-style relative path, the
SHA-256 hex digest of the file content, the byte size and the permission bits.
:func:`build_index` walks a directory tree; :func:`build_index_from_records`
validates plain mappings instead.  :func:`diff_indexes` compares two indexes
and pairs removed and added paths that carry identical content as renames.

Error contract:

* ``TypeError`` when an argument or record field has the wrong Python type.
* :class:`DigestIndexError` (a ``ValueError``) when a value has the right type
  but is malformed or out of range, a path is unsafe, or the file system holds
  something the index cannot represent (for example a symbolic link).

Error messages name the offending field but never echo its value.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from os import PathLike
from typing import Any

__all__ = [
    "DIGEST_ALGORITHM",
    "DigestIndex",
    "DigestIndexError",
    "FileEntry",
    "IndexDiff",
    "RenamePair",
    "build_index",
    "build_index_from_records",
    "diff_indexes",
    "index_digest",
    "is_ignored",
]

DIGEST_ALGORITHM = "sha256"

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_MAX_MODE = 0o7777
_RECORD_KEYS = frozenset({"path", "sha256", "size", "mode"})
_CHUNK_SIZE = 1 << 16


class DigestIndexError(ValueError):
    """Raised for malformed values, unsafe paths and unrepresentable files."""


@dataclass(frozen=True, order=True)
class FileEntry:
    """One indexed file.

    ``path`` is a normalized POSIX relative path, ``sha256`` the lowercase hex
    digest of the content, ``size`` the byte length and ``mode`` the permission
    bits (``0o000``..``0o7777``).
    """

    path: str
    sha256: str
    size: int
    mode: int = 0o644

    def __post_init__(self) -> None:
        _check_path(self.path, "path")
        _check_sha256(self.sha256, "sha256")
        _check_size(self.size, "size")
        _check_mode(self.mode, "mode")


@dataclass(frozen=True)
class DigestIndex:
    """An immutable, path-sorted set of :class:`FileEntry` records."""

    entries: tuple[FileEntry, ...] = ()
    algorithm: str = field(default=DIGEST_ALGORITHM)

    def __post_init__(self) -> None:
        if type(self.entries) is not tuple:
            raise TypeError("entries must be a tuple of FileEntry")
        for entry in self.entries:
            if type(entry) is not FileEntry:
                raise TypeError("entries must contain only FileEntry values")
        if type(self.algorithm) is not str:
            raise TypeError("algorithm must be a str")
        if self.algorithm != DIGEST_ALGORITHM:
            raise DigestIndexError("unsupported digest algorithm")
        paths = [entry.path for entry in self.entries]
        if paths != sorted(paths):
            raise DigestIndexError("entries must be sorted by path")
        if len(set(paths)) != len(paths):
            raise DigestIndexError("duplicate path in index")

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self) -> Iterator[FileEntry]:
        return iter(self.entries)

    def get(self, path: str) -> FileEntry | None:
        """Return the entry for ``path`` or ``None`` when it is not indexed."""
        _check_path(path, "path")
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path holding identical content and mode."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """The difference between an old and a new :class:`DigestIndex`.

    ``added`` and ``removed`` hold paths only in the new or old index,
    ``modified`` paths whose content digest changed and ``mode_changed`` paths
    whose permission bits changed.  ``renamed`` lists pairs that were taken out
    of ``added`` and ``removed``.  All tuples are sorted.
    """

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[str, ...] = ()
    renamed: tuple[RenamePair, ...] = ()

    @property
    def is_clean(self) -> bool:
        """True when the two indexes are identical."""
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def is_ignored(path: str, ignore: Iterable[str] = ()) -> bool:
    """Return True when ``path`` or one of its parent directories matches a glob.

    Globs use :func:`fnmatch.fnmatchcase` syntax and are matched against
    the relative POSIX path of every prefix (``a``, ``a/b``, ``a/b/c.txt``).
    A glob without ``/`` also matches any single path component, so ``*.pyc``
    or ``__pycache__`` ignores files and directories at any depth.
    """
    _check_path(path, "path")
    patterns = _check_ignore(ignore)
    parts = path.split("/")
    for pattern in patterns:
        bare = "/" not in pattern
        for depth in range(1, len(parts) + 1):
            prefix = "/".join(parts[:depth])
            if fnmatch.fnmatchcase(prefix, pattern):
                return True
            if bare and fnmatch.fnmatchcase(parts[depth - 1], pattern):
                return True
    return False


def build_index(root: str | PathLike[str], ignore: Iterable[str] = ()) -> DigestIndex:
    """Hash every regular file below ``root`` that is not ignored.

    Directories are walked in sorted order and symbolic links are rejected
    with :class:`DigestIndexError`, so the index never leaves ``root``.  Files
    with names that are not valid UTF-8 are rejected as well.
    """
    if not isinstance(root, (str, PathLike)):
        raise TypeError("root must be a str or path-like object")
    root_text = os.fspath(root)
    if type(root_text) is not str or not root_text or "\x00" in root_text:
        raise DigestIndexError("root must be a non-empty path without NUL")
    if not os.path.isdir(root_text) or os.path.islink(root_text):
        raise DigestIndexError("root must be an existing directory")
    patterns = _check_ignore(ignore)

    entries: list[FileEntry] = []
    for dirpath, dirnames, filenames in os.walk(root_text, followlinks=False):
        rel_dir = os.path.relpath(dirpath, root_text)
        prefix = "" if rel_dir == "." else f"{_posix(rel_dir)}/"
        kept_dirs: list[str] = []
        for name in sorted(dirnames):
            rel = prefix + name
            _check_path(rel, "directory path")
            if is_ignored(rel, patterns):
                continue
            if os.path.islink(os.path.join(dirpath, name)):
                raise DigestIndexError("symbolic links cannot be indexed")
            kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            rel = prefix + name
            _check_path(rel, "file path")
            if is_ignored(rel, patterns):
                continue
            full = os.path.join(dirpath, name)
            if os.path.islink(full):
                raise DigestIndexError("symbolic links cannot be indexed")
            if not os.path.isfile(full):
                raise DigestIndexError("only regular files can be indexed")
            status = os.stat(full)
            entries.append(
                FileEntry(
                    path=rel,
                    sha256=_hash_file(full),
                    size=status.st_size,
                    mode=status.st_mode & _MAX_MODE,
                )
            )
    entries.sort(key=lambda entry: entry.path)
    return DigestIndex(entries=tuple(entries))


def build_index_from_records(records: Iterable[Mapping[str, Any]]) -> DigestIndex:
    """Build an index from plain mappings with keys ``path``, ``sha256``, ``size``, ``mode``.

    Records may be given in any order; the result is sorted by path.  Missing
    or unknown keys, duplicate paths and malformed values are rejected.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")
    entries: list[FileEntry] = []
    for record in records:
        if not isinstance(record, Mapping):
            raise TypeError("each record must be a mapping")
        keys = set(record.keys())
        if not all(type(key) is str for key in keys):
            raise TypeError("record keys must be str")
        missing = _RECORD_KEYS - keys
        if missing:
            raise DigestIndexError(f"record is missing field: {sorted(missing)[0]}")
        unknown = keys - _RECORD_KEYS
        if unknown:
            raise DigestIndexError(f"record has unknown field: {sorted(unknown)[0]}")
        entries.append(
            FileEntry(
                path=record["path"],
                sha256=record["sha256"],
                size=record["size"],
                mode=record["mode"],
            )
        )
    entries.sort(key=lambda entry: entry.path)
    return DigestIndex(entries=tuple(entries))


def diff_indexes(old: DigestIndex, new: DigestIndex, *, detect_renames: bool = True) -> IndexDiff:
    """Compare two indexes and return an :class:`IndexDiff`.

    When ``detect_renames`` is true, a removed and an added path with the same
    SHA-256 digest, size and mode are reported as a rename.  Candidates are
    paired in sorted path order, so the result is deterministic.
    """
    if type(old) is not DigestIndex or type(new) is not DigestIndex:
        raise TypeError("old and new must be DigestIndex values")
    if type(detect_renames) is not bool:
        raise TypeError("detect_renames must be a bool")

    old_map = {entry.path: entry for entry in old.entries}
    new_map = {entry.path: entry for entry in new.entries}

    removed = sorted(path for path in old_map if path not in new_map)
    added = sorted(path for path in new_map if path not in old_map)
    modified = sorted(
        path for path in old_map if path in new_map and old_map[path].sha256 != new_map[path].sha256
    )
    mode_changed = sorted(
        path for path in old_map if path in new_map and old_map[path].mode != new_map[path].mode
    )

    renamed: list[RenamePair] = []
    if detect_renames and removed and added:
        candidates: dict[tuple[str, int, int], list[str]] = {}
        for path in added:
            entry = new_map[path]
            candidates.setdefault((entry.sha256, entry.size, entry.mode), []).append(path)
        unpaired_removed: list[str] = []
        used_added: set[str] = set()
        for path in removed:
            entry = old_map[path]
            queue = candidates.get((entry.sha256, entry.size, entry.mode))
            if queue:
                new_path = queue.pop(0)
                used_added.add(new_path)
                renamed.append(RenamePair(old_path=path, new_path=new_path, sha256=entry.sha256))
            else:
                unpaired_removed.append(path)
        removed = unpaired_removed
        added = [path for path in added if path not in used_added]
        renamed.sort(key=lambda pair: (pair.old_path, pair.new_path))

    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )


def index_digest(index: DigestIndex) -> str:
    """Return a canonical SHA-256 hex digest of ``index``.

    The digest covers a sorted JSON array of path, sha256, size and mode, so
    two indexes with the same entries always yield the same value.
    """
    if type(index) is not DigestIndex:
        raise TypeError("index must be a DigestIndex")
    payload = [
        {"path": e.path, "sha256": e.sha256, "size": e.size, "mode": e.mode} for e in index.entries
    ]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


# --- validation helpers -------------------------------------------------------


def _check_path(value: object, field_name: str) -> None:
    if type(value) is not str:
        raise TypeError(f"{field_name} must be a str")
    if not value:
        raise DigestIndexError(f"{field_name} must not be empty")
    if "\x00" in value or "\\" in value:
        raise DigestIndexError(f"{field_name} contains an unsafe character")
    if value.startswith("/") or re.match(r"^[A-Za-z]:", value):
        raise DigestIndexError(f"{field_name} must be relative")
    for part in value.split("/"):
        if part in ("", ".", ".."):
            raise DigestIndexError(f"{field_name} is not normalized")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DigestIndexError(f"{field_name} is not valid UTF-8") from exc


def _check_sha256(value: object, field_name: str) -> None:
    if type(value) is not str:
        raise TypeError(f"{field_name} must be a str")
    if not _SHA256_RE.fullmatch(value):
        raise DigestIndexError(f"{field_name} must be 64 lowercase hex characters")


def _check_size(value: object, field_name: str) -> None:
    if type(value) is not int:
        raise TypeError(f"{field_name} must be an int")
    if value < 0:
        raise DigestIndexError(f"{field_name} must not be negative")


def _check_mode(value: object, field_name: str) -> None:
    if type(value) is not int:
        raise TypeError(f"{field_name} must be an int")
    if not 0 <= value <= _MAX_MODE:
        raise DigestIndexError(f"{field_name} must be between 0 and 0o7777")


def _check_ignore(ignore: object) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise TypeError("ignore must be an iterable of glob strings")
    patterns: list[str] = []
    for pattern in ignore:
        if type(pattern) is not str:
            raise TypeError("ignore globs must be str")
        if not pattern or "\x00" in pattern or pattern.startswith("/") or "\\" in pattern:
            raise DigestIndexError("ignore glob is empty or unsafe")
        patterns.append(pattern)
    return tuple(patterns)


def _hash_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _posix(rel_dir: str) -> str:
    return rel_dir.replace(os.sep, "/")
