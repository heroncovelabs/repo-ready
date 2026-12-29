"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

Variant d29a-140 of the digest index utility.  The module is stdlib-only and
deterministic: records are always ordered by repository-relative POSIX path,
and the canonical text rendering is byte-for-byte stable for equal inputs.

Public API
----------
* :class:`SourceFile` - one input file (path, content bytes, permission bits).
* :class:`FileRecord` - one indexed file (path, sha256 hex, size, mode).
* :class:`DigestIndex` - an immutable, path-sorted collection of records.
* :func:`build_index` - build a :class:`DigestIndex` with ignore globs applied.
* :func:`render_index` / :func:`parse_index` - canonical text round trip.
* :func:`index_sha256` - SHA-256 fingerprint of the canonical text.
* :func:`diff_indexes` - added / removed / modified / mode-changed / renamed.
* :func:`check_modes` - compare index permission bits with expected values.

Errors: wrong Python types raise :class:`TypeError`; well-typed but invalid
values (bad paths, digests, modes, duplicates, malformed text) raise
:class:`DigestIndexError`, a :class:`ValueError` subclass.
"""

from __future__ import annotations

import fnmatch
import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Optional

__all__ = [
    "DigestIndexError",
    "SourceFile",
    "FileRecord",
    "DigestIndex",
    "ModeChange",
    "RenamePair",
    "IndexDiff",
    "ModeViolation",
    "normalize_path",
    "build_index",
    "render_index",
    "parse_index",
    "index_sha256",
    "diff_indexes",
    "check_modes",
]

DEFAULT_MODE = 0o644
MAX_MODE = 0o7777
_HEX = frozenset("0123456789abcdef")
_FORBIDDEN_PATH_CHARS = frozenset(chr(c) for c in range(0x20)) | {chr(0x7F), "\\"}


class DigestIndexError(ValueError):
    """Raised for well-typed but invalid index inputs or malformed index text."""


def _check_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def _check_int(value: object, name: str) -> int:
    # bool is a subclass of int; reject it explicitly.
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, not {type(value).__name__}")
    return value


def normalize_path(path: object) -> str:
    """Validate a repository-relative POSIX path and return it unchanged.

    Rejects non-str values, empty paths, absolute paths, backslashes, control
    characters, and any ``.``, ``..`` or empty components.
    """
    text = _check_str(path, "path")
    if not text:
        raise DigestIndexError("path must not be empty")
    if any(ch in _FORBIDDEN_PATH_CHARS for ch in text):
        raise DigestIndexError(f"path contains forbidden characters: {text!r}")
    if text.startswith("/"):
        raise DigestIndexError(f"path must be relative: {text!r}")
    parts = text.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise DigestIndexError(f"path has empty, '.' or '..' component: {text!r}")
    return text


def _check_mode(value: object, name: str = "mode") -> int:
    mode = _check_int(value, name)
    if not 0 <= mode <= MAX_MODE:
        raise DigestIndexError(f"{name} must be between 0 and 0o7777, got {mode:#o}")
    return mode


def _check_digest(value: object) -> str:
    text = _check_str(value, "digest")
    if len(text) != 64 or not set(text) <= _HEX:
        raise DigestIndexError("digest must be 64 lowercase hex characters")
    return text


def _check_size(value: object) -> int:
    size = _check_int(value, "size")
    if size < 0:
        raise DigestIndexError(f"size must be non-negative, got {size}")
    return size


def _check_patterns(ignore: Optional[Iterable[str]]) -> tuple[str, ...]:
    if ignore is None:
        return ()
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise TypeError("ignore must be an iterable of str, not a single string")
    patterns: list[str] = []
    for pattern in ignore:
        text = _check_str(pattern, "ignore pattern")
        if not text or any(ch in _FORBIDDEN_PATH_CHARS for ch in text):
            raise DigestIndexError(f"invalid ignore pattern: {text!r}")
        patterns.append(text)
    return tuple(patterns)


@dataclass(frozen=True)
class SourceFile:
    """One input file for :func:`build_index`."""

    path: str
    content: bytes
    mode: int = DEFAULT_MODE

    def __post_init__(self) -> None:
        normalize_path(self.path)
        if not isinstance(self.content, (bytes, bytearray)):
            raise TypeError(
                f"content must be bytes, not {type(self.content).__name__}"
            )
        _check_mode(self.mode)


@dataclass(frozen=True)
class FileRecord:
    """One indexed file: path, lowercase SHA-256 hex digest, size and mode bits."""

    path: str
    digest: str
    size: int
    mode: int = DEFAULT_MODE

    def __post_init__(self) -> None:
        normalize_path(self.path)
        _check_digest(self.digest)
        _check_size(self.size)
        _check_mode(self.mode)


@dataclass(frozen=True)
class DigestIndex:
    """Immutable index of :class:`FileRecord` items sorted by path, paths unique."""

    records: tuple[FileRecord, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.records, tuple):
            raise TypeError(
                f"records must be tuple, not {type(self.records).__name__}"
            )
        for record in self.records:
            if not isinstance(record, FileRecord):
                raise TypeError(
                    f"records must hold FileRecord, not {type(record).__name__}"
                )
        ordered = tuple(sorted(self.records, key=lambda r: r.path))
        seen: set[str] = set()
        for record in ordered:
            if record.path in seen:
                raise DigestIndexError(f"duplicate path: {record.path!r}")
            seen.add(record.path)
        object.__setattr__(self, "records", ordered)

    def __len__(self) -> int:
        return len(self.records)

    def get(self, path: str) -> Optional[FileRecord]:
        """Return the record for ``path`` or ``None`` when absent."""
        path = normalize_path(path)
        for record in self.records:
            if record.path == path:
                return record
        return None

    def paths(self) -> tuple[str, ...]:
        return tuple(record.path for record in self.records)


def build_index(
    files: Iterable[SourceFile],
    ignore: Optional[Iterable[str]] = None,
) -> DigestIndex:
    """Build a :class:`DigestIndex` from ``files``.

    Every input record is validated, including those excluded by ``ignore``.
    ``ignore`` holds :mod:`fnmatch` patterns matched against the full POSIX
    path (``*`` also matches ``/``).  ``None`` means no patterns.  Duplicate
    paths among the inputs are rejected.
    """
    if isinstance(files, (str, bytes)) or not isinstance(files, Iterable):
        raise TypeError("files must be an iterable of SourceFile")
    patterns = _check_patterns(ignore)
    records: list[FileRecord] = []
    seen: set[str] = set()
    for item in files:
        if not isinstance(item, SourceFile):
            raise TypeError(f"files must hold SourceFile, not {type(item).__name__}")
        if item.path in seen:
            raise DigestIndexError(f"duplicate path: {item.path!r}")
        seen.add(item.path)
        if any(fnmatch.fnmatchcase(item.path, pat) for pat in patterns):
            continue
        digest = hashlib.sha256(bytes(item.content)).hexdigest()
        records.append(
            FileRecord(
                path=item.path,
                digest=digest,
                size=len(item.content),
                mode=item.mode,
            )
        )
    return DigestIndex(tuple(records))


def _check_index(value: object, name: str = "index") -> DigestIndex:
    if not isinstance(value, DigestIndex):
        raise TypeError(f"{name} must be DigestIndex, not {type(value).__name__}")
    return value


def render_index(index: DigestIndex) -> str:
    """Render ``index`` as canonical text: ``digest  mode-octal  size  path`` per line."""
    _check_index(index)
    lines = [
        f"{r.digest}  {r.mode:o}  {r.size}  {r.path}\n" for r in index.records
    ]
    return "".join(lines)


def parse_index(text: object) -> DigestIndex:
    """Parse canonical text produced by :func:`render_index`.

    Each line must be ``digest  mode-octal  size  path`` with the path last
    (paths may contain spaces).  Non-empty text must end with a newline; empty
    text yields an empty index.
    """
    body = _check_str(text, "text")
    if body == "":
        return DigestIndex(())
    if not body.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    records: list[FileRecord] = []
    for number, line in enumerate(body[:-1].split("\n"), start=1):
        parts = line.split("  ", 3)
        if len(parts) != 4:
            raise DigestIndexError(f"malformed index line {number}: {line!r}")
        digest, mode_text, size_text, path = parts
        if not mode_text or set(mode_text) - set("01234567"):
            raise DigestIndexError(f"malformed mode on line {number}: {line!r}")
        if not size_text or set(size_text) - set("0123456789"):
            raise DigestIndexError(f"malformed size on line {number}: {line!r}")
        records.append(
            FileRecord(
                path=path,
                digest=digest,
                size=int(size_text, 10),
                mode=int(mode_text, 8),
            )
        )
    return DigestIndex(tuple(records))


def index_sha256(index: DigestIndex) -> str:
    """Return the SHA-256 hex digest of the canonical rendering of ``index``."""
    return hashlib.sha256(render_index(index).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ModeChange:
    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class RenamePair:
    old_path: str
    new_path: str
    digest: str
    mode: int


@dataclass(frozen=True)
class IndexDiff:
    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[ModeChange, ...] = ()
    renamed: tuple[RenamePair, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (
            self.added or self.removed or self.modified or self.mode_changed or self.renamed
        )


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes.

    A path present only in ``old`` and one present only in ``new`` form a
    rename when they share digest and mode.  Candidates are paired in path
    order per (digest, mode) key, so the result is deterministic.  Paths that
    stay in place are reported as ``modified`` (content changed) and/or
    ``mode_changed`` (permission bits changed).
    """
    _check_index(old, "old")
    _check_index(new, "new")
    old_map = {r.path: r for r in old.records}
    new_map = {r.path: r for r in new.records}

    modified: list[str] = []
    mode_changed: list[ModeChange] = []
    for path in sorted(old_map.keys() & new_map.keys()):
        before, after = old_map[path], new_map[path]
        if before.digest != after.digest:
            modified.append(path)
        if before.mode != after.mode:
            mode_changed.append(ModeChange(path, before.mode, after.mode))

    removed_only = sorted(old_map.keys() - new_map.keys())
    added_only = sorted(new_map.keys() - old_map.keys())
    removed_by_key: dict[tuple[str, int], list[str]] = {}
    for path in removed_only:
        rec = old_map[path]
        removed_by_key.setdefault((rec.digest, rec.mode), []).append(path)
    renamed: list[RenamePair] = []
    paired_new: set[str] = set()
    for path in added_only:
        rec = new_map[path]
        candidates = removed_by_key.get((rec.digest, rec.mode))
        if candidates:
            old_path = candidates.pop(0)
            renamed.append(RenamePair(old_path, path, rec.digest, rec.mode))
            paired_new.add(path)
    paired_old = {pair.old_path for pair in renamed}

    return IndexDiff(
        added=tuple(p for p in added_only if p not in paired_new),
        removed=tuple(p for p in removed_only if p not in paired_old),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(sorted(renamed, key=lambda pair: (pair.old_path, pair.new_path))),
    )


@dataclass(frozen=True)
class ModeViolation:
    path: str
    expected: int
    actual: Optional[int]  # None when the path is missing from the index


def check_modes(index: DigestIndex, expected: Mapping[str, int]) -> tuple[ModeViolation, ...]:
    """Return violations where an expected path is missing or has other mode bits.

    ``expected`` maps repository-relative paths to permission bits.  The result
    is sorted by path.  An empty mapping yields no violations.
    """
    _check_index(index)
    if not isinstance(expected, Mapping):
        raise TypeError(f"expected must be a mapping, not {type(expected).__name__}")
    by_path = {r.path: r for r in index.records}
    violations: list[ModeViolation] = []
    for path in sorted(expected):
        normalized = normalize_path(path)
        want = _check_mode(expected[path], "expected mode")
        record = by_path.get(normalized)
        if record is None:
            violations.append(ModeViolation(normalized, want, None))
        elif record.mode != want:
            violations.append(ModeViolation(normalized, want, record.mode))
    return tuple(violations)
