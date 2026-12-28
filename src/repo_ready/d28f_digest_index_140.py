"""Canonical SHA-256 file indexes and their diffs (variant d28f-140).

An index is an immutable, path-sorted collection of :class:`FileRecord`
entries, each holding a relative POSIX path, the lowercase hex SHA-256 of the
file contents, the size in bytes and the permission bits.  Indexes can be built
from in-memory records or from a directory tree, filtered with ignore globs,
serialised to a canonical text form (one ``<sha256> <mode> <size> <path>`` line
per file) and parsed back.

:func:`diff_indexes` compares two indexes and reports added, removed, modified
and mode-changed files.  Removed and added files with identical content are
paired up as renames.  Every result is sorted, so the same inputs always give
the same output.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

__all__ = [
    "DEFAULT_ALLOWED_MODES",
    "DigestIndex",
    "DigestIndexError",
    "FileChange",
    "FileRecord",
    "IndexDiff",
    "Rename",
    "build_index",
    "diff_indexes",
    "format_index",
    "index_digest",
    "index_directory",
    "is_ignored",
    "mode_violations",
    "parse_index",
]

DEFAULT_ALLOWED_MODES: frozenset[int] = frozenset({0o644, 0o755})
MAX_MODE = 0o7777

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LINE_RE = re.compile(r"^(?P<sha256>\S+) (?P<mode>\S+) (?P<size>\S+) (?P<path>.+)$")
_RECORD_KEYS = frozenset({"path", "sha256", "size", "mode"})
_CHUNK_SIZE = 1 << 16


class DigestIndexError(ValueError):
    """Raised when records, globs or serialised indexes are malformed."""


def _check_path(path: object) -> str:
    if not isinstance(path, str):
        raise DigestIndexError(f"path must be a string, got {type(path).__name__}")
    if not path:
        raise DigestIndexError("path must not be empty")
    if any(ch in path for ch in ("\\", "\n", "\r", "\0")):
        raise DigestIndexError(f"path contains a forbidden character: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    if path != path.strip():
        raise DigestIndexError(f"path must not have surrounding whitespace: {path!r}")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise DigestIndexError(f"path is not canonical: {path!r}")
    return path


def _check_int(name: str, value: object, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DigestIndexError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0 or (maximum is not None and value > maximum):
        raise DigestIndexError(f"{name} out of range: {value}")
    return value


@dataclass(frozen=True, order=True)
class FileRecord:
    """One indexed file. Instances are validated on construction."""

    path: str
    sha256: str
    size: int
    mode: int = 0o644

    def __post_init__(self) -> None:
        _check_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.match(self.sha256):
            raise DigestIndexError(f"sha256 must be 64 lowercase hex digits for {self.path!r}")
        _check_int("size", self.size)
        _check_int("mode", self.mode, MAX_MODE)

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> FileRecord:
        """Build a record from a mapping with ``path``/``sha256``/``size`` and optional ``mode``."""
        if not isinstance(data, Mapping):
            raise DigestIndexError(f"record must be a mapping, got {type(data).__name__}")
        unknown = set(data) - _RECORD_KEYS
        if unknown:
            raise DigestIndexError(f"unknown record keys: {sorted(map(str, unknown))}")
        missing = {"path", "sha256", "size"} - set(data)
        if missing:
            raise DigestIndexError(f"missing record keys: {sorted(missing)}")
        return cls(
            path=data["path"],  # type: ignore[arg-type]
            sha256=data["sha256"],  # type: ignore[arg-type]
            size=data["size"],  # type: ignore[arg-type]
            mode=data.get("mode", 0o644),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class DigestIndex:
    """Immutable index of files, sorted by path with unique paths."""

    records: tuple[FileRecord, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.records, tuple) or not all(isinstance(r, FileRecord) for r in self.records):
            raise DigestIndexError("records must be a tuple of FileRecord")
        paths = [record.path for record in self.records]
        if paths != sorted(paths) or len(set(paths)) != len(paths):
            raise DigestIndexError("records must be sorted by path with unique paths")

    def __len__(self) -> int:
        return len(self.records)

    def paths(self) -> tuple[str, ...]:
        return tuple(record.path for record in self.records)

    def get(self, path: str) -> FileRecord | None:
        return next((record for record in self.records if record.path == path), None)


@dataclass(frozen=True)
class FileChange:
    """A file present in both indexes whose content or mode differs."""

    path: str
    old: FileRecord
    new: FileRecord


@dataclass(frozen=True)
class Rename:
    """A removed file paired with an added file of identical content."""

    old: FileRecord
    new: FileRecord

    @property
    def mode_changed(self) -> bool:
        return self.old.mode != self.new.mode


@dataclass(frozen=True)
class IndexDiff:
    """Sorted differences between two indexes."""

    added: tuple[FileRecord, ...] = ()
    removed: tuple[FileRecord, ...] = ()
    modified: tuple[FileChange, ...] = ()
    mode_changed: tuple[FileChange, ...] = ()
    renamed: tuple[Rename, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def _check_globs(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, str):
        raise DigestIndexError("ignore must be an iterable of glob strings, not a single string")
    globs = tuple(ignore)
    for glob in globs:
        if not isinstance(glob, str) or not glob.strip():
            raise DigestIndexError(f"ignore glob must be a non-empty string: {glob!r}")
    return globs


def is_ignored(path: str, ignore: Iterable[str]) -> bool:
    """Return whether ``path`` matches any ignore glob.

    Globs without ``/`` match any single path component (so ``*.pyc`` or
    ``__pycache__`` match at any depth); globs containing ``/`` match the full
    path.  A trailing ``/`` restricts a glob to directory components.
    """
    _check_path(path)
    parts = path.split("/")
    for glob in _check_globs(ignore):
        if glob.endswith("/"):
            dir_glob = glob.rstrip("/")
            if "/" in dir_glob:
                if any(fnmatchcase("/".join(parts[:i]), dir_glob) for i in range(1, len(parts))):
                    return True
            elif any(fnmatchcase(part, dir_glob) for part in parts[:-1]):
                return True
        elif "/" in glob:
            if fnmatchcase(path, glob):
                return True
        elif any(fnmatchcase(part, glob) for part in parts):
            return True
    return False


def build_index(
    records: Iterable[FileRecord | Mapping[str, object]],
    *,
    ignore: Iterable[str] = (),
) -> DigestIndex:
    """Validate ``records``, drop ignored paths and return a sorted index.

    Records may be :class:`FileRecord` instances or mappings accepted by
    :meth:`FileRecord.from_mapping`.  Duplicate paths raise
    :class:`DigestIndexError`.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise DigestIndexError("records must be an iterable of records")
    globs = _check_globs(ignore)
    by_path: dict[str, FileRecord] = {}
    for item in records:
        record = item if isinstance(item, FileRecord) else FileRecord.from_mapping(item)
        if record.path in by_path:
            raise DigestIndexError(f"duplicate path: {record.path!r}")
        by_path[record.path] = record
    kept = (record for path, record in by_path.items() if not is_ignored(path, globs))
    return DigestIndex(tuple(sorted(kept, key=lambda record: record.path)))


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def index_directory(root: str | os.PathLike[str], *, ignore: Iterable[str] = ()) -> DigestIndex:
    """Index every regular file below ``root``; symlinks and special files are skipped."""
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"not a directory: {str(base)!r}")
    globs = _check_globs(ignore)
    records: list[FileRecord] = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames.sort()
        for name in sorted(filenames):
            full = Path(dirpath) / name
            info = full.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            rel = full.relative_to(base).as_posix()
            if is_ignored(rel, globs):
                continue
            records.append(FileRecord(rel, _hash_file(full), info.st_size, stat.S_IMODE(info.st_mode)))
    return build_index(records)


def format_index(index: DigestIndex) -> str:
    """Serialise ``index`` to its canonical text form."""
    if not isinstance(index, DigestIndex):
        raise DigestIndexError("index must be a DigestIndex")
    return "".join(f"{r.sha256} {r.mode:04o} {r.size} {r.path}\n" for r in index.records)


def parse_index(text: str) -> DigestIndex:
    """Parse the canonical text form; malformed lines raise with their line number."""
    if not isinstance(text, str):
        raise DigestIndexError(f"index text must be a string, got {type(text).__name__}")
    records: list[FileRecord] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        match = _LINE_RE.match(line)
        if not match or not re.fullmatch(r"[0-7]{3,4}", match["mode"]) or not match["size"].isdigit():
            raise DigestIndexError(f"line {number}: malformed record: {line!r}")
        try:
            records.append(FileRecord(match["path"], match["sha256"], int(match["size"]), int(match["mode"], 8)))
        except DigestIndexError as exc:
            raise DigestIndexError(f"line {number}: {exc}") from None
    try:
        return build_index(records)
    except DigestIndexError as exc:
        raise DigestIndexError(f"invalid index: {exc}") from None


def index_digest(index: DigestIndex) -> str:
    """Return the SHA-256 of the canonical text form of ``index``."""
    return hashlib.sha256(format_index(index).encode("utf-8")).hexdigest()


def mode_violations(
    index: DigestIndex,
    allowed: Iterable[int] = DEFAULT_ALLOWED_MODES,
) -> tuple[FileRecord, ...]:
    """Return records whose mode is not in ``allowed``, sorted by path."""
    if not isinstance(index, DigestIndex):
        raise DigestIndexError("index must be a DigestIndex")
    allowed_modes = frozenset(_check_int("allowed mode", mode, MAX_MODE) for mode in allowed)
    if not allowed_modes:
        raise DigestIndexError("allowed modes must not be empty")
    return tuple(record for record in index.records if record.mode not in allowed_modes)


def _pair_renames(
    removed: list[FileRecord], added: list[FileRecord]
) -> tuple[list[Rename], list[FileRecord], list[FileRecord]]:
    """Pair removed and added records by content, in path order within each digest."""
    added_by_content: dict[tuple[str, int], list[FileRecord]] = {}
    for record in added:
        added_by_content.setdefault((record.sha256, record.size), []).append(record)
    renames: list[Rename] = []
    unpaired_removed: list[FileRecord] = []
    for record in removed:
        candidates = added_by_content.get((record.sha256, record.size))
        if candidates:
            renames.append(Rename(record, candidates.pop(0)))
        else:
            unpaired_removed.append(record)
    paired_new = {rename.new.path for rename in renames}
    unpaired_added = [record for record in added if record.path not in paired_new]
    return renames, unpaired_removed, unpaired_added


def diff_indexes(old: DigestIndex, new: DigestIndex, *, pair_renames: bool = True) -> IndexDiff:
    """Compare two indexes.

    A path whose content changed is reported in ``modified`` (even if its mode
    also changed); a path with identical content but different mode is in
    ``mode_changed``.  With ``pair_renames``, removed and added files sharing a
    digest and size are reported as ``renamed`` instead.
    """
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("old and new must be DigestIndex instances")
    if not isinstance(pair_renames, bool):
        raise DigestIndexError("pair_renames must be a bool")
    old_map = {record.path: record for record in old.records}
    new_map = {record.path: record for record in new.records}
    added = [new_map[path] for path in sorted(new_map.keys() - old_map.keys())]
    removed = [old_map[path] for path in sorted(old_map.keys() - new_map.keys())]
    modified: list[FileChange] = []
    mode_changed: list[FileChange] = []
    for path in sorted(old_map.keys() & new_map.keys()):
        before, after = old_map[path], new_map[path]
        if (before.sha256, before.size) != (after.sha256, after.size):
            modified.append(FileChange(path, before, after))
        elif before.mode != after.mode:
            mode_changed.append(FileChange(path, before, after))
    renames: list[Rename] = []
    if pair_renames:
        renames, removed, added = _pair_renames(removed, added)
    return IndexDiff(tuple(added), tuple(removed), tuple(modified), tuple(mode_changed), tuple(renames))
