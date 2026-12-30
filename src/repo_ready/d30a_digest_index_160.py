"""Canonical SHA-256 file indexes and index diffs (variant d30a-160).

An index is a tuple of :class:`FileRecord` values sorted by path, with unique
paths.  :func:`build_index` validates raw records (``FileRecord`` instances or
mappings with exactly the keys ``path``, ``sha256``, ``size`` and ``mode``),
drops paths matched by ignore globs and returns the canonical index.
:func:`index_directory` builds one from a directory tree.

The canonical text form, produced by :func:`render_index` and read back by
:func:`parse_index`, has one line per record::

    <mode as 6 octal digits> <sha256> <size>\\t<path>\\n

:func:`diff_indexes` compares two indexes and reports added, removed and
modified files, mode-only changes, and renames.  A rename pairs a removed and
an added file with the same digest and size; when several candidates share a
digest they are paired in path order, so the result is deterministic.

Ignore globs use :func:`fnmatch.fnmatchcase`.  A pattern containing ``/`` is
matched against the whole path; a pattern without ``/`` is matched against
every path segment, so ``*.pyc`` or ``__pycache__`` match at any depth.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

MODE_FILE = 0o100644
MODE_EXECUTABLE = 0o100755
MODE_SYMLINK = 0o120000
ALLOWED_MODES = frozenset({MODE_FILE, MODE_EXECUTABLE, MODE_SYMLINK})

MAX_PATH_LENGTH = 4096
MAX_SIZE = 2**63 - 1

_RECORD_KEYS = frozenset({"path", "sha256", "size", "mode"})
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_LINE_RE = re.compile(r"(?P<mode>[0-7]{6}) (?P<sha256>[0-9a-f]{64}) (?P<size>0|[1-9][0-9]{0,18})\t(?P<path>[^\t\n\r]+)")
_CHUNK_SIZE = 1 << 16


class DigestIndexError(ValueError):
    """Raised for malformed records, paths, patterns or index text."""


def _has_control_chars(text: str) -> bool:
    return any(ord(char) < 0x20 or ord(char) == 0x7F for char in text)


def validate_path(path: object) -> str:
    """Return ``path`` if it is a normalized, relative POSIX path."""
    if not isinstance(path, str):
        raise DigestIndexError(f"path must be a string, got {type(path).__name__}")
    if not path:
        raise DigestIndexError("path must not be empty")
    if len(path) > MAX_PATH_LENGTH:
        raise DigestIndexError(f"path longer than {MAX_PATH_LENGTH} characters")
    if _has_control_chars(path):
        raise DigestIndexError(f"path contains control characters: {path!r}")
    if any(0xD800 <= ord(char) <= 0xDFFF for char in path):
        raise DigestIndexError(f"path is not valid UTF-8 text: {path!r}")
    if "\\" in path:
        raise DigestIndexError(f"path must use '/' separators: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    for segment in path.split("/"):
        if segment in ("", ".", ".."):
            raise DigestIndexError(f"path is not normalized: {path!r}")
    return path


def validate_pattern(pattern: object) -> str:
    """Return ``pattern`` if it is a usable ignore glob."""
    if not isinstance(pattern, str):
        raise DigestIndexError(f"ignore pattern must be a string, got {type(pattern).__name__}")
    if not pattern or pattern != pattern.strip():
        raise DigestIndexError(f"ignore pattern must be non-empty without surrounding whitespace: {pattern!r}")
    if _has_control_chars(pattern) or "\\" in pattern:
        raise DigestIndexError(f"ignore pattern contains invalid characters: {pattern!r}")
    if pattern.startswith("/") or pattern.endswith("/") or "//" in pattern:
        raise DigestIndexError(f"ignore pattern has empty segments: {pattern!r}")
    return pattern


def _validate_patterns(ignore: Sequence[str]) -> tuple[str, ...]:
    if isinstance(ignore, str) or not isinstance(ignore, Sequence):
        raise DigestIndexError("ignore must be a sequence of glob strings")
    return tuple(validate_pattern(pattern) for pattern in ignore)


def is_ignored(path: str, ignore: Sequence[str]) -> bool:
    """Return whether ``path`` matches any of the ``ignore`` globs."""
    validate_path(path)
    return _matches(path, _validate_patterns(ignore))


def _matches(path: str, patterns: tuple[str, ...]) -> bool:
    segments = path.split("/")
    for pattern in patterns:
        if "/" in pattern:
            if fnmatchcase(path, pattern):
                return True
        elif any(fnmatchcase(segment, pattern) for segment in segments):
            return True
    return False


@dataclass(frozen=True)
class FileRecord:
    """One indexed file: its path, content digest, size in bytes and mode."""

    path: str
    sha256: str
    size: int
    mode: int = MODE_FILE

    def __post_init__(self) -> None:
        validate_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(f"sha256 must be 64 lowercase hex digits for {self.path!r}")
        if isinstance(self.size, bool) or not isinstance(self.size, int):
            raise DigestIndexError(f"size must be an integer for {self.path!r}")
        if not 0 <= self.size <= MAX_SIZE:
            raise DigestIndexError(f"size out of range for {self.path!r}: {self.size}")
        if isinstance(self.mode, bool) or not isinstance(self.mode, int):
            raise DigestIndexError(f"mode must be an integer for {self.path!r}")
        if self.mode not in ALLOWED_MODES:
            raise DigestIndexError(f"unsupported mode for {self.path!r}: {self.mode:o}")

    @classmethod
    def from_mapping(cls, raw: object) -> FileRecord:
        """Build a record from a mapping with exactly the record keys."""
        if not isinstance(raw, Mapping):
            raise DigestIndexError(f"record must be a mapping, got {type(raw).__name__}")
        keys = set(raw)
        if keys != _RECORD_KEYS:
            missing = sorted(_RECORD_KEYS - keys, key=str)
            extra = sorted(keys - _RECORD_KEYS, key=str)
            raise DigestIndexError(f"record keys mismatch (missing={missing}, unexpected={extra})")
        return cls(path=raw["path"], sha256=raw["sha256"], size=raw["size"], mode=raw["mode"])


@dataclass(frozen=True)
class FileChange:
    """A file present in both indexes, possibly under a different path."""

    old: FileRecord
    new: FileRecord

    @property
    def content_changed(self) -> bool:
        return (self.old.sha256, self.old.size) != (self.new.sha256, self.new.size)

    @property
    def mode_changed(self) -> bool:
        return self.old.mode != self.new.mode


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every field is sorted by path."""

    added: tuple[FileRecord, ...] = ()
    removed: tuple[FileRecord, ...] = ()
    modified: tuple[FileChange, ...] = ()
    mode_changed: tuple[FileChange, ...] = ()
    renamed: tuple[FileChange, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def digest_bytes(data: bytes) -> str:
    """Return the lowercase hex SHA-256 digest of ``data``."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise DigestIndexError(f"data must be bytes, got {type(data).__name__}")
    return hashlib.sha256(data).hexdigest()


def build_index(
    records: Iterable[FileRecord | Mapping[str, object]],
    *,
    ignore: Sequence[str] = (),
) -> tuple[FileRecord, ...]:
    """Validate ``records``, drop ignored paths and return the sorted index.

    Duplicate paths are rejected even when one of them is ignored.
    """
    patterns = _validate_patterns(ignore)
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise DigestIndexError("records must be an iterable of records")
    by_path: dict[str, FileRecord] = {}
    for raw in records:
        record = raw if isinstance(raw, FileRecord) else FileRecord.from_mapping(raw)
        if record.path in by_path:
            raise DigestIndexError(f"duplicate path: {record.path!r}")
        by_path[record.path] = record
    return tuple(by_path[path] for path in sorted(by_path) if not _matches(path, patterns))


def index_directory(root: str | os.PathLike[str], *, ignore: Sequence[str] = ()) -> tuple[FileRecord, ...]:
    """Index every regular file and symlink below ``root``.

    Symlinks are not followed: their digest covers the link target text.
    Ignored directories are not descended into.  Other entry types (sockets,
    devices, FIFOs) are skipped.
    """
    patterns = _validate_patterns(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not a directory: {str(base)!r}")
    records: list[FileRecord] = []
    for dirpath, dirnames, filenames in os.walk(base):
        current = Path(dirpath)
        kept_dirs = []
        for name in sorted(dirnames):
            entry = current / name
            rel = entry.relative_to(base).as_posix()
            if _matches(rel, patterns):
                continue
            if entry.is_symlink():
                filenames.append(name)
            else:
                kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            entry = current / name
            rel = entry.relative_to(base).as_posix()
            if not _matches(rel, patterns):
                record = _record_for(entry, rel)
                if record is not None:
                    records.append(record)
    return build_index(records)


def _record_for(entry: Path, rel: str) -> FileRecord | None:
    info = entry.lstat()
    if stat.S_ISLNK(info.st_mode):
        target = os.fsencode(os.readlink(entry))
        return FileRecord(rel, digest_bytes(target), len(target), MODE_SYMLINK)
    if not stat.S_ISREG(info.st_mode):
        return None
    digest = hashlib.sha256()
    size = 0
    with entry.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    mode = MODE_EXECUTABLE if info.st_mode & 0o111 else MODE_FILE
    return FileRecord(rel, digest.hexdigest(), size, mode)


def _canonical(index: Iterable[FileRecord], name: str) -> tuple[FileRecord, ...]:
    if isinstance(index, (str, bytes, Mapping)) or not isinstance(index, Iterable):
        raise DigestIndexError(f"{name} must be an iterable of FileRecord")
    records = tuple(index)
    for record in records:
        if not isinstance(record, FileRecord):
            raise DigestIndexError(f"{name} must contain only FileRecord values")
    return build_index(records)


def render_index(index: Iterable[FileRecord]) -> str:
    """Return the canonical text form of ``index``; empty for no records."""
    return "".join(
        f"{record.mode:06o} {record.sha256} {record.size}\t{record.path}\n"
        for record in _canonical(index, "index")
    )


def index_digest(index: Iterable[FileRecord]) -> str:
    """Return the SHA-256 of the canonical text form of ``index``."""
    return digest_bytes(render_index(index).encode("utf-8"))


def parse_index(text: str) -> tuple[FileRecord, ...]:
    """Parse canonical index text, rejecting anything :func:`render_index` would not emit."""
    if not isinstance(text, str):
        raise DigestIndexError(f"index text must be a string, got {type(text).__name__}")
    if not text:
        return ()
    if not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    records: list[FileRecord] = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"line {number}: malformed index line {line!r}")
        try:
            record = FileRecord(
                path=match["path"],
                sha256=match["sha256"],
                size=int(match["size"]),
                mode=int(match["mode"], 8),
            )
        except DigestIndexError as exc:
            raise DigestIndexError(f"line {number}: {exc}") from None
        if records and record.path <= records[-1].path:
            raise DigestIndexError(f"line {number}: paths must be unique and sorted, got {record.path!r}")
        records.append(record)
    return tuple(records)


def diff_indexes(
    old: Iterable[FileRecord],
    new: Iterable[FileRecord],
    *,
    detect_renames: bool = True,
) -> IndexDiff:
    """Compare two indexes.

    A path present in both is ``modified`` when its digest or size changed
    (whether or not its mode also changed) and ``mode_changed`` when only its
    mode changed.  With ``detect_renames`` a removed and an added file with
    the same digest and size are reported as a rename instead.
    """
    if not isinstance(detect_renames, bool):
        raise DigestIndexError("detect_renames must be a bool")
    old_by_path = {record.path: record for record in _canonical(old, "old")}
    new_by_path = {record.path: record for record in _canonical(new, "new")}

    modified: list[FileChange] = []
    mode_changed: list[FileChange] = []
    for path in sorted(old_by_path.keys() & new_by_path.keys()):
        change = FileChange(old_by_path[path], new_by_path[path])
        if change.content_changed:
            modified.append(change)
        elif change.mode_changed:
            mode_changed.append(change)

    removed = [old_by_path[path] for path in sorted(old_by_path.keys() - new_by_path.keys())]
    added = [new_by_path[path] for path in sorted(new_by_path.keys() - old_by_path.keys())]
    renamed: list[FileChange] = []
    if detect_renames:
        removed, added, renamed = _pair_renames(removed, added)

    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(sorted(renamed, key=lambda change: (change.old.path, change.new.path))),
    )


def _pair_renames(
    removed: list[FileRecord],
    added: list[FileRecord],
) -> tuple[list[FileRecord], list[FileRecord], list[FileChange]]:
    candidates: dict[tuple[str, int], list[FileRecord]] = {}
    for record in added:
        candidates.setdefault((record.sha256, record.size), []).append(record)
    paired_new: set[str] = set()
    still_removed: list[FileRecord] = []
    renamed: list[FileChange] = []
    for record in removed:
        pool = candidates.get((record.sha256, record.size))
        if pool:
            target = pool.pop(0)
            paired_new.add(target.path)
            renamed.append(FileChange(record, target))
        else:
            still_removed.append(record)
    still_added = [record for record in added if record.path not in paired_new]
    return still_removed, still_added, renamed
