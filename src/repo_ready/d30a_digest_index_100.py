"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

Variant ``d30a-100`` of the digest index utility.  The module is stdlib-only and
deterministic:

* :func:`build_index` builds a :class:`DigestIndex` from in-memory
  :class:`FileRecord` values; :func:`build_index_from_directory` walks a
  directory tree (symlinks are skipped, never followed).
* Entries are always sorted by repository-relative POSIX path.
* :func:`index_to_text` renders the canonical text form and
  :func:`index_digest` hashes it, so two equal trees produce equal digests.
* :func:`diff_indexes` reports added, removed, content-modified and
  mode-changed paths, and pairs removed/added files with identical content as
  renames.

Errors: an argument of the wrong Python type raises :class:`TypeError`; a value
of the right type that is malformed (bad path, duplicate path, bad digest,
negative size, ...) raises :class:`DigestIndexError`, a :class:`ValueError`.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "DigestIndexError",
    "FileRecord",
    "FileDigest",
    "DigestIndex",
    "RenamePair",
    "IndexDiff",
    "build_index",
    "build_index_from_directory",
    "index_to_text",
    "index_digest",
    "diff_indexes",
]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class DigestIndexError(ValueError):
    """A value is malformed: bad path, duplicate, bad digest, bad size, bad glob."""


def _check_path(path: object) -> str:
    """Validate a repository-relative POSIX path and return it unchanged."""
    if not isinstance(path, str):
        raise TypeError(f"path must be str, not {type(path).__name__}")
    if not path:
        raise DigestIndexError("path must not be empty")
    if _CONTROL_RE.search(path):
        raise DigestIndexError(f"path contains control characters: {path!r}")
    if "\\" in path:
        raise DigestIndexError(f"path must use '/' separators: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise DigestIndexError(f"path has empty, '.' or '..' segments: {path!r}")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DigestIndexError(f"path is not valid UTF-8: {path!r}") from exc
    return path


def _check_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be bool, not {type(value).__name__}")
    return value


def _check_size(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"size must be int, not {type(value).__name__}")
    if value < 0:
        raise DigestIndexError(f"size must be >= 0, got {value}")
    return value


def _check_sha256(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"sha256 must be str, not {type(value).__name__}")
    if not _SHA256_RE.match(value):
        raise DigestIndexError(f"sha256 must be 64 lowercase hex characters: {value!r}")
    return value


def _check_data(value: object) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)
    raise TypeError(f"data must be bytes, not {type(value).__name__}")


def _check_ignore(ignore: object) -> tuple[str, ...]:
    """Validate ignore globs; a bare string is rejected to avoid char iteration."""
    if ignore is None:
        return ()
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise TypeError("ignore must be an iterable of str globs, not a single string")
    patterns: list[str] = []
    for pattern in ignore:
        if not isinstance(pattern, str):
            raise TypeError(f"ignore glob must be str, not {type(pattern).__name__}")
        if not pattern or _CONTROL_RE.search(pattern):
            raise DigestIndexError(f"invalid ignore glob: {pattern!r}")
        patterns.append(pattern)
    return tuple(sorted(set(patterns)))


def _ignored(path: str, patterns: tuple[str, ...]) -> bool:
    """Return True when ``path`` or one of its ancestor directories matches a glob.

    A glob containing ``/`` is matched against the path prefixes (anchored at the
    repository root).  A glob without ``/`` is matched against each path component,
    so ``*.pyc`` or ``build`` apply at any depth.
    """
    if not patterns:
        return False
    components = path.split("/")
    prefixes = ["/".join(components[: i + 1]) for i in range(len(components))]
    for pattern in patterns:
        if "/" in pattern:
            anchored = pattern.lstrip("/")
            if any(fnmatch.fnmatchcase(prefix, anchored) for prefix in prefixes):
                return True
        elif any(fnmatch.fnmatchcase(part, pattern) for part in components):
            return True
    return False


@dataclass(frozen=True)
class FileRecord:
    """An input file: repository-relative path, raw bytes and executable bit."""

    path: str
    data: bytes
    executable: bool = False

    def __post_init__(self) -> None:
        _check_path(self.path)
        object.__setattr__(self, "data", _check_data(self.data))
        _check_bool("executable", self.executable)


@dataclass(frozen=True)
class FileDigest:
    """One indexed file: path, SHA-256 of its content, size and executable bit."""

    path: str
    sha256: str
    size: int
    executable: bool = False

    def __post_init__(self) -> None:
        _check_path(self.path)
        _check_sha256(self.sha256)
        _check_size(self.size)
        _check_bool("executable", self.executable)


@dataclass(frozen=True)
class DigestIndex:
    """An immutable, canonical index: entries sorted by path with unique paths."""

    entries: tuple[FileDigest, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise TypeError(f"entries must be tuple, not {type(self.entries).__name__}")
        for entry in self.entries:
            if not isinstance(entry, FileDigest):
                raise TypeError(f"entries must hold FileDigest, not {type(entry).__name__}")
        paths = [entry.path for entry in self.entries]
        if paths != sorted(paths):
            raise DigestIndexError("entries must be sorted by path")
        if len(set(paths)) != len(paths):
            raise DigestIndexError("entries must have unique paths")

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, path: str) -> FileDigest | None:
        """Return the entry for ``path`` or ``None``."""
        _check_path(path)
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None


@dataclass(frozen=True)
class RenamePair:
    """A file removed at ``old_path`` and added at ``new_path`` with equal content."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences between an old and a new index, each list sorted by path."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[str, ...] = ()
    renamed: tuple[RenamePair, ...] = field(default=())

    @property
    def is_clean(self) -> bool:
        """True when the two indexes have no differences of any kind."""
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def build_index(records: Iterable[FileRecord], *, ignore: Iterable[str] | None = None) -> DigestIndex:
    """Build a canonical index from in-memory records, dropping ignored paths.

    Raises ``TypeError`` for non-record items and ``DigestIndexError`` for
    duplicate paths after ignore filtering is applied.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of FileRecord")
    patterns = _check_ignore(ignore)
    seen: dict[str, FileDigest] = {}
    for record in records:
        if not isinstance(record, FileRecord):
            raise TypeError(f"records must hold FileRecord, not {type(record).__name__}")
        if _ignored(record.path, patterns):
            continue
        if record.path in seen:
            raise DigestIndexError(f"duplicate path: {record.path!r}")
        seen[record.path] = FileDigest(
            path=record.path,
            sha256=hashlib.sha256(record.data).hexdigest(),
            size=len(record.data),
            executable=record.executable,
        )
    return DigestIndex(tuple(seen[path] for path in sorted(seen)))


def build_index_from_directory(root: str | os.PathLike[str], *, ignore: Iterable[str] | None = None) -> DigestIndex:
    """Walk ``root`` and index its regular files.

    Symlinks are skipped (never followed), directories are visited in sorted
    order, and ``ignore`` globs are applied to repository-relative POSIX paths.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError(f"root must be str or PathLike, not {type(root).__name__}")
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not a directory: {str(root)!r}")
    patterns = _check_ignore(ignore)
    records: list[FileRecord] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames.sort()
        for name in sorted(filenames):
            full = Path(dirpath) / name
            if full.is_symlink() or not full.is_file():
                continue
            rel = full.relative_to(base).as_posix()
            if _ignored(rel, patterns):
                continue
            mode = full.stat().st_mode
            records.append(
                FileRecord(
                    path=rel,
                    data=full.read_bytes(),
                    executable=bool(mode & 0o111),
                )
            )
    return build_index(records)


def index_to_text(index: DigestIndex) -> str:
    """Render the canonical text form: one ``sha256 mode size path`` line per entry."""
    if not isinstance(index, DigestIndex):
        raise TypeError(f"index must be DigestIndex, not {type(index).__name__}")
    lines = [
        f"{entry.sha256} {'x' if entry.executable else '-'} {entry.size} {entry.path}"
        for entry in index.entries
    ]
    return "".join(line + "\n" for line in lines)


def index_digest(index: DigestIndex) -> str:
    """Return the SHA-256 hex digest of the canonical text form of ``index``."""
    return hashlib.sha256(index_to_text(index).encode("utf-8")).hexdigest()


def _check_index(name: str, value: object) -> DigestIndex:
    if not isinstance(value, DigestIndex):
        raise TypeError(f"{name} must be DigestIndex, not {type(value).__name__}")
    return value


def diff_indexes(old: DigestIndex, new: DigestIndex, *, check_mode: bool = True) -> IndexDiff:
    """Compare two indexes.

    Paths only in ``old`` are removed, only in ``new`` are added, and paths in
    both with different digests are modified.  When ``check_mode`` is true, a
    path in both whose executable bit differs is reported as mode-changed.
    Removed/added files with equal SHA-256 are paired as renames (in path order,
    each file used at most once) and excluded from ``added``/``removed``.
    """
    old = _check_index("old", old)
    new = _check_index("new", new)
    check_mode = _check_bool("check_mode", check_mode)

    old_map = {entry.path: entry for entry in old.entries}
    new_map = {entry.path: entry for entry in new.entries}

    removed_paths = sorted(p for p in old_map if p not in new_map)
    added_paths = sorted(p for p in new_map if p not in old_map)
    modified: list[str] = []
    mode_changed: list[str] = []
    for path in sorted(old_map.keys() & new_map.keys()):
        before, after = old_map[path], new_map[path]
        if before.sha256 != after.sha256 or before.size != after.size:
            modified.append(path)
        if check_mode and before.executable != after.executable:
            mode_changed.append(path)

    available: dict[str, list[str]] = {}
    for path in added_paths:
        available.setdefault(new_map[path].sha256, []).append(path)
    renamed: list[RenamePair] = []
    paired_old: set[str] = set()
    paired_new: set[str] = set()
    for old_path in removed_paths:
        digest = old_map[old_path].sha256
        candidates = available.get(digest)
        if candidates:
            new_path = candidates.pop(0)
            renamed.append(RenamePair(old_path=old_path, new_path=new_path, sha256=digest))
            paired_old.add(old_path)
            paired_new.add(new_path)

    return IndexDiff(
        added=tuple(p for p in added_paths if p not in paired_new),
        removed=tuple(p for p in removed_paths if p not in paired_old),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(sorted(renamed, key=lambda pair: (pair.old_path, pair.new_path))),
    )
