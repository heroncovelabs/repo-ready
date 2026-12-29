"""Canonical SHA-256 file indexes: build, check modes, render and diff.

Variant d29a-180 of the digest index utility.  Standard library only.

An index maps repository-relative POSIX paths to a SHA-256 digest, byte size
and permission mode.  Entries are always sorted by path, so the same set of
files always yields the same index and the same rendered manifest.

Public API
----------
* :class:`FileRecord` - one in-memory file (path, content, mode).
* :func:`build_index` - build a :class:`DigestIndex` from records.
* :func:`index_directory` - build a :class:`DigestIndex` from a directory tree.
* :func:`check_modes` - report files whose mode differs from an expectation.
* :func:`render_index` - canonical text manifest for an index.
* :func:`diff_indexes` - compare two indexes; pairs renames by digest.

Ignore patterns are glob patterns matched segment by segment against the
relative path.  ``*``, ``?`` and ``[...]`` never cross a ``/``; a whole
segment ``**`` matches zero or more directory levels.  A pattern matches a
file only when it matches the file's full path, so ``*.log`` matches only
top-level logs while ``**/*.log`` matches logs at any depth.

Errors: a wrong argument type raises :class:`TypeError`; a well-typed value
that breaks a rule raises :class:`DigestIndexError`, a :class:`ValueError`.
Error messages name the offending field and never echo file contents.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from functools import lru_cache

__all__ = [
    "DEFAULT_MODE",
    "DigestEntry",
    "DigestIndex",
    "DigestIndexError",
    "FileRecord",
    "IndexDiff",
    "ModeViolation",
    "ModifiedEntry",
    "RenamePair",
    "build_index",
    "check_modes",
    "diff_indexes",
    "index_directory",
    "render_index",
]

DEFAULT_MODE = 0o644
_MAX_MODE = 0o777
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")

class DigestIndexError(ValueError):
    """A value violates a digest index rule (bad path, mode, duplicate, ...)."""


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------


def _check_path(path: object, field_name: str = "path") -> str:
    """Return ``path`` if it is a canonical relative POSIX path, else raise."""
    if not isinstance(path, str):
        raise TypeError(f"{field_name} must be str, not {type(path).__name__}")
    if not path:
        raise DigestIndexError(f"{field_name} must not be empty")
    if _CONTROL_RE.search(path):
        raise DigestIndexError(f"{field_name} must not contain control characters")
    if "\\" in path:
        raise DigestIndexError(f"{field_name} must use '/' separators")
    if path.startswith("/"):
        raise DigestIndexError(f"{field_name} must be relative")
    for segment in path.split("/"):
        if segment in ("", ".", ".."):
            raise DigestIndexError(f"{field_name} has an empty, '.' or '..' segment")
    return path


def _check_mode(mode: object, field_name: str = "mode") -> int:
    """Return ``mode`` if it is an int permission value in 0o000..0o777."""
    if isinstance(mode, bool) or not isinstance(mode, int):
        raise TypeError(f"{field_name} must be int, not {type(mode).__name__}")
    if not 0 <= mode <= _MAX_MODE:
        raise DigestIndexError(f"{field_name} must be between 0o000 and 0o777")
    return mode


def _check_pattern(pattern: object) -> str:
    """Return ``pattern`` if it is a usable ignore glob, else raise."""
    if not isinstance(pattern, str):
        raise TypeError(f"ignore pattern must be str, not {type(pattern).__name__}")
    if not pattern:
        raise DigestIndexError("ignore pattern must not be empty")
    if _CONTROL_RE.search(pattern) or "\\" in pattern:
        raise DigestIndexError("ignore pattern must not contain control characters or '\\'")
    if pattern.startswith("/"):
        raise DigestIndexError("ignore pattern must be relative")
    for segment in pattern.split("/"):
        if segment in ("", ".", ".."):
            raise DigestIndexError("ignore pattern has an empty, '.' or '..' segment")
        if "**" in segment and segment != "**":
            raise DigestIndexError("'**' must be a whole path segment in ignore patterns")
    return pattern


def _check_ignore(ignore: object) -> tuple[str, ...]:
    """Validate the ignore argument: an iterable of patterns, never a bare str."""
    if ignore is None:
        return ()
    if isinstance(ignore, (str, bytes, bytearray)) or not isinstance(ignore, Iterable):
        raise TypeError("ignore must be an iterable of str patterns")
    return tuple(_check_pattern(p) for p in ignore)


def _check_digest(sha256: object) -> str:
    if not isinstance(sha256, str):
        raise TypeError(f"sha256 must be str, not {type(sha256).__name__}")
    if not _SHA256_RE.match(sha256):
        raise DigestIndexError("sha256 must be 64 lowercase hex characters")
    return sha256


def _check_content(content: object) -> bytes:
    if isinstance(content, bytearray):
        return bytes(content)
    if not isinstance(content, bytes):
        raise TypeError(f"content must be bytes, not {type(content).__name__}")
    return content


# ---------------------------------------------------------------------------
# glob matching
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4096)
def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    if not pattern:
        return not path
    head = pattern[0]
    if head == "**":
        return any(_match_segments(pattern[1:], path[i:]) for i in range(len(path) + 1))
    if not path:
        return False
    return fnmatchcase(path[0], head) and _match_segments(pattern[1:], path[1:])


def _glob_matches(pattern: str, path: str) -> bool:
    return _match_segments(tuple(pattern.split("/")), tuple(path.split("/")))


def _is_ignored(path: str, patterns: tuple[str, ...]) -> bool:
    return any(_glob_matches(p, path) for p in patterns)


# ---------------------------------------------------------------------------
# public dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FileRecord:
    """One file to index: relative POSIX path, raw content and permission mode."""

    path: str
    content: bytes
    mode: int = DEFAULT_MODE

    def __post_init__(self) -> None:
        _check_path(self.path)
        _check_content(self.content)
        _check_mode(self.mode)


@dataclass(frozen=True)
class DigestEntry:
    """Digest, size and mode of one indexed file."""

    path: str
    sha256: str
    size: int
    mode: int = DEFAULT_MODE

    def __post_init__(self) -> None:
        _check_path(self.path)
        _check_digest(self.sha256)
        if isinstance(self.size, bool) or not isinstance(self.size, int):
            raise TypeError(f"size must be int, not {type(self.size).__name__}")
        if self.size < 0:
            raise DigestIndexError("size must not be negative")
        _check_mode(self.mode)


@dataclass(frozen=True)
class DigestIndex:
    """Entries sorted by strictly increasing path, with no duplicate paths."""

    entries: tuple[DigestEntry, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise TypeError(f"entries must be tuple, not {type(self.entries).__name__}")
        previous: str | None = None
        for entry in self.entries:
            if not isinstance(entry, DigestEntry):
                raise TypeError(f"entries must hold DigestEntry, not {type(entry).__name__}")
            if previous is not None and entry.path <= previous:
                raise DigestIndexError("entries must be sorted by path with no duplicates")
            previous = entry.path

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, path: str) -> DigestEntry | None:
        """Return the entry for ``path``, or None when it is not indexed."""
        _check_path(path)
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None

    def paths(self) -> tuple[str, ...]:
        return tuple(entry.path for entry in self.entries)


@dataclass(frozen=True)
class ModeViolation:
    """A path whose mode differs from the expectation (``actual`` None = missing)."""

    path: str
    expected: int
    actual: int | None


@dataclass(frozen=True)
class ModifiedEntry:
    """A path present in both indexes whose content or mode changed."""

    path: str
    old: DigestEntry
    new: DigestEntry


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path that carry the same content digest."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences from an old index to a new index, each tuple sorted by path."""

    added: tuple[DigestEntry, ...] = ()
    removed: tuple[DigestEntry, ...] = ()
    modified: tuple[ModifiedEntry, ...] = ()
    mode_changed: tuple[ModifiedEntry, ...] = ()
    renamed: tuple[RenamePair, ...] = ()

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.removed or self.modified or self.mode_changed or self.renamed)


# ---------------------------------------------------------------------------
# building
# ---------------------------------------------------------------------------


def _entry_for(path: str, content: bytes, mode: int) -> DigestEntry:
    return DigestEntry(
        path=path,
        sha256=hashlib.sha256(content).hexdigest(),
        size=len(content),
        mode=mode,
    )


def build_index(records: Iterable[FileRecord], ignore: Iterable[str] | None = None) -> DigestIndex:
    """Build a canonical index from ``records``, dropping paths matched by ``ignore``.

    Raises :class:`DigestIndexError` when two records share a path.
    """
    if isinstance(records, (str, bytes, bytearray, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of FileRecord")
    patterns = _check_ignore(ignore)
    seen: dict[str, DigestEntry] = {}
    for record in records:
        if not isinstance(record, FileRecord):
            raise TypeError(f"records must hold FileRecord, not {type(record).__name__}")
        if _is_ignored(record.path, patterns):
            continue
        if record.path in seen:
            raise DigestIndexError(f"duplicate path in records: {record.path}")
        seen[record.path] = _entry_for(record.path, record.content, record.mode)
    return DigestIndex(tuple(seen[p] for p in sorted(seen)))


def index_directory(root: str | os.PathLike[str], ignore: Iterable[str] | None = None) -> DigestIndex:
    """Index every regular file under ``root``; symlinks are rejected.

    Paths are relative to ``root``, POSIX-separated, and filtered by ``ignore``.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError(f"root must be str or PathLike, not {type(root).__name__}")
    base = os.fspath(root)
    if not isinstance(base, str):
        raise TypeError("root must be str or PathLike")
    if not os.path.isdir(base) or os.path.islink(base):
        raise DigestIndexError("root must be an existing directory and not a symlink")
    patterns = _check_ignore(ignore)
    records: list[FileRecord] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames.sort()
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, base).replace(os.sep, "/")
            if os.path.islink(full):
                raise DigestIndexError(f"symlinks are not indexed: {rel}")
            if _is_ignored(rel, patterns):
                continue
            with open(full, "rb") as handle:
                content = handle.read()
            mode = os.stat(full).st_mode & _MAX_MODE
            records.append(FileRecord(rel, content, mode))
    return build_index(records)


# ---------------------------------------------------------------------------
# checking, rendering, diffing
# ---------------------------------------------------------------------------


def check_modes(index: DigestIndex, expected: Mapping[str, int]) -> tuple[ModeViolation, ...]:
    """Return violations for paths in ``expected`` whose mode differs or is missing.

    Results are sorted by path.  Indexed files that are not in ``expected``
    are not checked.
    """
    if not isinstance(index, DigestIndex):
        raise TypeError(f"index must be DigestIndex, not {type(index).__name__}")
    if not isinstance(expected, Mapping):
        raise TypeError(f"expected must be a mapping, not {type(expected).__name__}")
    checked = {_check_path(p): _check_mode(m, "expected mode") for p, m in expected.items()}
    violations = []
    for path in sorted(checked):
        entry = index.get(path)
        actual = None if entry is None else entry.mode
        if actual != checked[path]:
            violations.append(ModeViolation(path, checked[path], actual))
    return tuple(violations)


def render_index(index: DigestIndex) -> str:
    """Return the canonical manifest: ``sha256  mode  size  path`` per line, sorted.

    Mode is four-digit octal.  An empty index renders as the empty string.
    """
    if not isinstance(index, DigestIndex):
        raise TypeError(f"index must be DigestIndex, not {type(index).__name__}")
    return "".join(
        f"{e.sha256}  {e.mode:04o}  {e.size}  {e.path}\n" for e in index.entries
    )


def diff_indexes(old: DigestIndex, new: DigestIndex, detect_renames: bool = True) -> IndexDiff:
    """Compare ``old`` with ``new``.

    Paths in both indexes are ``modified`` when the digest differs and
    ``mode_changed`` when only the mode differs.  Paths present in only one
    index are ``removed`` or ``added``; when ``detect_renames`` is true, a
    removed and an added path with the same digest are paired as a rename
    (pairing is in path order, so it is deterministic) and dropped from
    ``added`` and ``removed``.
    """
    if not isinstance(old, DigestIndex):
        raise TypeError(f"old must be DigestIndex, not {type(old).__name__}")
    if not isinstance(new, DigestIndex):
        raise TypeError(f"new must be DigestIndex, not {type(new).__name__}")
    if not isinstance(detect_renames, bool):
        raise TypeError("detect_renames must be bool")

    old_map = {e.path: e for e in old.entries}
    new_map = {e.path: e for e in new.entries}
    removed_paths = sorted(set(old_map) - set(new_map))
    added_paths = sorted(set(new_map) - set(old_map))

    modified: list[ModifiedEntry] = []
    mode_changed: list[ModifiedEntry] = []
    for path in sorted(set(old_map) & set(new_map)):
        before, after = old_map[path], new_map[path]
        if before.sha256 != after.sha256:
            modified.append(ModifiedEntry(path, before, after))
        elif before.mode != after.mode:
            mode_changed.append(ModifiedEntry(path, before, after))

    renamed: list[RenamePair] = []
    if detect_renames:
        removed_by_sha: dict[str, list[str]] = defaultdict(list)
        added_by_sha: dict[str, list[str]] = defaultdict(list)
        for path in removed_paths:
            removed_by_sha[old_map[path].sha256].append(path)
        for path in added_paths:
            added_by_sha[new_map[path].sha256].append(path)
        paired_old: set[str] = set()
        paired_new: set[str] = set()
        for sha in sorted(set(removed_by_sha) & set(added_by_sha)):
            for old_path, new_path in zip(removed_by_sha[sha], added_by_sha[sha]):
                renamed.append(RenamePair(old_path, new_path, sha))
                paired_old.add(old_path)
                paired_new.add(new_path)
        removed_paths = [p for p in removed_paths if p not in paired_old]
        added_paths = [p for p in added_paths if p not in paired_new]

    return IndexDiff(
        added=tuple(new_map[p] for p in added_paths),
        removed=tuple(old_map[p] for p in removed_paths),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(sorted(renamed, key=lambda r: r.old_path)),
    )
