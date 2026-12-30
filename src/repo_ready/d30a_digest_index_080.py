"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

Variant d30a-080 of the digest index utility.  The module is stdlib-only and
deterministic: entries are always sorted by their POSIX relative path, the
canonical JSON form uses sorted keys and fixed separators, and rename pairs
are assigned in sorted order.

Public API:

* :class:`FileDigest` - one indexed regular file (path, sha256, size, mode).
* :class:`DigestIndex` - an immutable, sorted collection of :class:`FileDigest`.
* :func:`build_index` - build an index from in-memory ``{path: bytes}`` data.
* :func:`index_directory` - build an index by walking a directory on disk.
* :func:`diff_indexes` - compare two indexes, pairing renames by content.
* :func:`matches_ignore` - test a path against ignore globs.

Errors: wrong argument types raise ``TypeError``; well-typed but invalid
values raise :class:`DigestIndexError`, a ``ValueError`` subclass.  Error
messages name the offending field and never echo file contents.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

__all__ = [
    "DEFAULT_MODE",
    "INDEX_VERSION",
    "DigestIndex",
    "DigestIndexError",
    "FileDigest",
    "IndexDiff",
    "ModeChange",
    "RenamePair",
    "build_index",
    "diff_indexes",
    "index_directory",
    "matches_ignore",
]

INDEX_VERSION = 1
DEFAULT_MODE = 0o644
_MAX_MODE = 0o7777
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class DigestIndexError(ValueError):
    """Raised for well-typed but invalid index data, paths, globs or modes."""


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _check_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    return value


def _check_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    return value


def _check_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, not {type(value).__name__}")
    return value


def _check_mode(value: object, name: str) -> int:
    mode = _check_int(value, name)
    if not 0 <= mode <= _MAX_MODE:
        raise DigestIndexError(f"{name} must be between 0 and 0o7777")
    return mode


def _validate_path(value: object, name: str = "path") -> str:
    """Return ``value`` if it is a canonical POSIX relative path, else raise."""
    path = _check_str(value, name)
    if not path:
        raise DigestIndexError(f"{name} must not be empty")
    if "\x00" in path or "\\" in path:
        raise DigestIndexError(f"{name} contains a forbidden character")
    if path.startswith("/") or path.endswith("/"):
        raise DigestIndexError(f"{name} must be relative and must not end with '/'")
    for segment in path.split("/"):
        if segment in ("", ".", ".."):
            raise DigestIndexError(f"{name} contains an invalid segment")
    return path


def _validate_sha256(value: object, name: str = "sha256") -> str:
    digest = _check_str(value, name)
    if not _SHA256_RE.fullmatch(digest):
        raise DigestIndexError(f"{name} must be 64 lowercase hex characters")
    return digest


def _validate_glob(value: object) -> str:
    pattern = _check_str(value, "ignore pattern")
    if not pattern.strip():
        raise DigestIndexError("ignore pattern must not be empty")
    if "\x00" in pattern or "\\" in pattern:
        raise DigestIndexError("ignore pattern contains a forbidden character")
    return pattern


def _globs(values: object, name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError(f"{name} must be an iterable of str")
    return tuple(_validate_glob(item) for item in values)


def matches_ignore(path: str, patterns: Iterable[str]) -> bool:
    """Return True when ``path`` matches any ignore glob in ``patterns``.

    Globs use :mod:`fnmatch` syntax (case-sensitive) against the full POSIX
    relative path.  A pattern starting with ``**/`` also matches with that
    prefix removed, so ``**/*.pyc`` matches ``a.pyc`` at the root.  A pattern
    without ``/`` is matched against the basename, so ``*.log`` matches
    ``logs/app.log``.
    """
    rel = _validate_path(path)
    for pattern in _globs(patterns, "patterns"):
        candidates = [pattern]
        while candidates:
            current = candidates.pop()
            if fnmatch.fnmatchcase(rel, current):
                return True
            if current.startswith("**/"):
                candidates.append(current[3:])
        if "/" not in pattern and fnmatch.fnmatchcase(rel.rsplit("/", 1)[-1], pattern):
            return True
    return False


# ---------------------------------------------------------------------------
# Public data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True, order=True)
class FileDigest:
    """One indexed regular file.

    ``path`` is a canonical POSIX relative path, ``sha256`` is 64 lowercase hex
    characters, ``size`` is the byte length (>= 0) and ``mode`` holds the
    permission bits (0 to 0o7777).
    """

    path: str
    sha256: str
    size: int
    mode: int = DEFAULT_MODE

    def __post_init__(self) -> None:
        _validate_path(self.path)
        _validate_sha256(self.sha256)
        size = _check_int(self.size, "size")
        if size < 0:
            raise DigestIndexError("size must be >= 0")
        _check_mode(self.mode, "mode")

    @property
    def executable(self) -> bool:
        """True when any execute permission bit is set."""
        return bool(self.mode & 0o111)

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "sha256": self.sha256, "size": self.size, "mode": self.mode}


@dataclass(frozen=True)
class DigestIndex:
    """An immutable index of :class:`FileDigest` entries sorted by path."""

    entries: tuple[FileDigest, ...] = field(default=())

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise TypeError("entries must be a tuple of FileDigest")
        for entry in self.entries:
            if not isinstance(entry, FileDigest):
                raise TypeError("entries must contain only FileDigest items")
        paths = [entry.path for entry in self.entries]
        if paths != sorted(paths):
            raise DigestIndexError("entries must be sorted by path")
        if len(set(paths)) != len(paths):
            raise DigestIndexError("entries must have unique paths")

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self.entries)

    def __contains__(self, path: object) -> bool:
        return self.get(path) is not None

    def get(self, path: object) -> FileDigest | None:
        """Return the entry for ``path`` or None when absent."""
        rel = _validate_path(path)
        for entry in self.entries:
            if entry.path == rel:
                return entry
        return None

    def paths(self) -> tuple[str, ...]:
        return tuple(entry.path for entry in self.entries)

    def to_dict(self) -> dict[str, Any]:
        return {"version": INDEX_VERSION, "files": [entry.to_dict() for entry in self.entries]}

    def to_json(self) -> str:
        """Canonical JSON: sorted keys, no whitespace, one trailing newline."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"

    def fingerprint(self) -> str:
        """SHA-256 hex digest of the canonical JSON form."""
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: object) -> DigestIndex:
        """Parse the mapping produced by :meth:`to_dict` with strict checks."""
        if not isinstance(data, Mapping):
            raise TypeError("index data must be a mapping")
        if set(data) != {"version", "files"}:
            raise DigestIndexError("index data must have exactly 'version' and 'files'")
        if _check_int(data["version"], "version") != INDEX_VERSION:
            raise DigestIndexError(f"unsupported index version (expected {INDEX_VERSION})")
        files = data["files"]
        if isinstance(files, (str, bytes)) or not isinstance(files, list):
            raise TypeError("files must be a list")
        entries = []
        for item in files:
            if not isinstance(item, Mapping):
                raise TypeError("each file record must be a mapping")
            if set(item) != {"path", "sha256", "size", "mode"}:
                raise DigestIndexError("file record must have path, sha256, size and mode")
            entries.append(
                FileDigest(item["path"], item["sha256"], item["size"], item["mode"])
            )
        return cls(tuple(sorted(entries, key=lambda e: e.path)))


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path holding identical content."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class ModeChange:
    """A path present in both indexes whose permission bits differ."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class IndexDiff:
    """Result of :func:`diff_indexes`; every list is sorted."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[ModeChange, ...] = ()
    renamed: tuple[RenamePair, ...] = ()

    @property
    def is_clean(self) -> bool:
        """True when the two indexes have no differences at all."""
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def build_index(
    contents: Mapping[str, bytes],
    modes: Mapping[str, int] | None = None,
    ignore: Iterable[str] = (),
) -> DigestIndex:
    """Build a :class:`DigestIndex` from ``{relative_path: content_bytes}``.

    ``modes`` optionally maps paths to permission bits; unlisted paths get
    :data:`DEFAULT_MODE`.  Paths matching any ``ignore`` glob are left out.
    ``modes`` keys must name a path in ``contents``, and ignored paths may not
    carry a mode, so a stray entry is reported instead of silently dropped.
    """
    if not isinstance(contents, Mapping):
        raise TypeError("contents must be a mapping of path to bytes")
    patterns = _globs(ignore, "ignore")
    if modes is None:
        mode_map: Mapping[str, int] = {}
    elif isinstance(modes, Mapping):
        mode_map = modes
    else:
        raise TypeError("modes must be a mapping of path to int or None")

    checked: dict[str, bytes] = {}
    for raw_path, content in contents.items():
        path = _validate_path(raw_path)
        if path in checked:
            raise DigestIndexError("duplicate path in contents")
        if not isinstance(content, (bytes, bytearray)):
            raise TypeError(f"content for {path!r} must be bytes")
        checked[path] = bytes(content)

    checked_modes: dict[str, int] = {}
    for raw_path, mode in mode_map.items():
        path = _validate_path(raw_path)
        checked_modes[path] = _check_mode(mode, f"mode for {path!r}")
        if path not in checked:
            raise DigestIndexError("modes names a path that is not in contents")

    entries = []
    for path in sorted(checked):
        if matches_ignore(path, patterns):
            if path in checked_modes:
                raise DigestIndexError("modes names a path that is ignored")
            continue
        data = checked[path]
        entries.append(
            FileDigest(
                path=path,
                sha256=hashlib.sha256(data).hexdigest(),
                size=len(data),
                mode=checked_modes.get(path, DEFAULT_MODE),
            )
        )
    return DigestIndex(tuple(entries))


def index_directory(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> DigestIndex:
    """Index the regular files under directory ``root``.

    Symbolic links and other non-regular files are skipped and directories are
    not followed.  Paths are relative to ``root`` in POSIX form.  Raises
    :class:`DigestIndexError` when ``root`` is not an existing directory.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError("root must be a str or path-like object")
    base = os.fspath(root)
    if not isinstance(base, str) or not base or "\x00" in base:
        raise DigestIndexError("root must be a non-empty path without NUL bytes")
    if not os.path.isdir(base):
        raise DigestIndexError("root must be an existing directory")
    patterns = _globs(ignore, "ignore")

    contents: dict[str, bytes] = {}
    modes: dict[str, int] = {}
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames.sort()
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            st = os.lstat(full)
            if not stat.S_ISREG(st.st_mode):
                continue
            rel = PurePosixPath(os.path.relpath(full, base).replace(os.sep, "/")).as_posix()
            if matches_ignore(rel, patterns):
                continue
            with open(full, "rb") as handle:
                contents[rel] = handle.read()
            modes[rel] = stat.S_IMODE(st.st_mode)
    return build_index(contents, modes)


# ---------------------------------------------------------------------------
# Diff
# ---------------------------------------------------------------------------


def diff_indexes(
    old: DigestIndex,
    new: DigestIndex,
    *,
    detect_renames: bool = True,
) -> IndexDiff:
    """Compare two indexes.

    * ``added`` / ``removed``: paths present in only one index.
    * ``modified``: same path, different sha256.
    * ``mode_changed``: same path, different permission bits (reported even
      when the content also changed).
    * ``renamed``: a removed and an added path with the same sha256.  Pairs
      are formed in sorted order, and each paired path leaves ``added`` or
      ``removed``.  Only computed when ``detect_renames`` is True.
    """
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise TypeError("old and new must be DigestIndex instances")
    _check_bool(detect_renames, "detect_renames")

    old_map = {entry.path: entry for entry in old.entries}
    new_map = {entry.path: entry for entry in new.entries}

    removed = sorted(p for p in old_map if p not in new_map)
    added = sorted(p for p in new_map if p not in old_map)
    modified = []
    mode_changed = []
    for path in sorted(set(old_map) & set(new_map)):
        before, after = old_map[path], new_map[path]
        if before.sha256 != after.sha256:
            modified.append(path)
        if before.mode != after.mode:
            mode_changed.append(ModeChange(path, before.mode, after.mode))

    renamed: list[RenamePair] = []
    if detect_renames and removed and added:
        added_by_hash: dict[tuple[str, int], list[str]] = {}
        for path in added:
            entry = new_map[path]
            added_by_hash.setdefault((entry.sha256, entry.size), []).append(path)
        paired_old: set[str] = set()
        paired_new: set[str] = set()
        for path in removed:
            entry = old_map[path]
            candidates = added_by_hash.get((entry.sha256, entry.size))
            if candidates:
                new_path = candidates.pop(0)
                paired_old.add(path)
                paired_new.add(new_path)
                renamed.append(RenamePair(path, new_path, entry.sha256))
        removed = [p for p in removed if p not in paired_old]
        added = [p for p in added if p not in paired_new]

    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(sorted(renamed, key=lambda r: (r.old_path, r.new_path))),
    )
