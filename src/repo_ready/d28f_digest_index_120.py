"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

Variant d28f-120 of the digest index utility.  Everything here is stdlib-only.

* :func:`build_index` walks a directory and records, for every regular file, its
  repository-relative POSIX path, SHA-256 digest, permission bits and size.
  Symlinks are rejected rather than followed or silently skipped.
* :func:`canonical_text` renders an index as one sorted line per file, and
  :func:`index_digest` hashes that text, giving a stable fingerprint.
* :func:`diff_indexes` compares two indexes and reports added, removed,
  content-modified and mode-changed paths.  A removed path and an added path
  with the same digest are paired as a rename.

Every public function validates its arguments and records before using them and
raises :class:`DigestIndexError` (a ``ValueError``) on bad input.  ``None`` is
the only value treated as "not given".
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path

__all__ = [
    "DigestIndexError",
    "FileDigest",
    "DigestIndex",
    "RenamePair",
    "IndexDiff",
    "build_index",
    "index_from_records",
    "canonical_text",
    "index_digest",
    "diff_indexes",
]

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_CHUNK_SIZE = 1 << 20
_MAX_MODE = 0o7777


class DigestIndexError(ValueError):
    """Raised for malformed paths, digests, modes, sizes, records or arguments."""


def _validate_path(value: object, what: str = "path") -> str:
    if type(value) is not str:
        raise DigestIndexError(f"{what} must be a str, got {type(value).__name__}")
    if not value:
        raise DigestIndexError(f"{what} must not be empty")
    if "\x00" in value:
        raise DigestIndexError(f"{what} must not contain NUL bytes")
    if "\\" in value:
        raise DigestIndexError(f"{what} must use '/' separators: {value!r}")
    if value.startswith("/") or re.match(r"^[A-Za-z]:", value):
        raise DigestIndexError(f"{what} must be relative: {value!r}")
    for part in value.split("/"):
        if part in ("", ".", ".."):
            raise DigestIndexError(f"{what} has an unsafe segment: {value!r}")
    return value


def _validate_sha256(value: object) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        raise DigestIndexError(f"sha256 must be 64 lowercase hex characters, got {value!r}")
    return value


def _validate_int(value: object, what: str, low: int, high: int) -> int:
    if type(value) is not int:
        raise DigestIndexError(f"{what} must be an int, got {type(value).__name__}")
    if not low <= value <= high:
        raise DigestIndexError(f"{what} must be between {low} and {high}, got {value}")
    return value


def _validate_patterns(ignore: object) -> tuple[str, ...]:
    if ignore is None:
        return ()
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Sequence):
        raise DigestIndexError("ignore must be a sequence of glob strings")
    patterns: list[str] = []
    for pattern in ignore:
        if type(pattern) is not str:
            raise DigestIndexError(f"ignore pattern must be a str, got {type(pattern).__name__}")
        if not pattern or "\x00" in pattern:
            raise DigestIndexError(f"invalid ignore pattern: {pattern!r}")
        patterns.append(pattern.rstrip("/"))
    return tuple(patterns)


@dataclass(frozen=True, order=True)
class FileDigest:
    """One indexed file.  ``mode`` holds the permission bits (``st_mode & 0o7777``)."""

    path: str
    sha256: str
    mode: int
    size: int

    def __post_init__(self) -> None:
        _validate_path(self.path)
        _validate_sha256(self.sha256)
        _validate_int(self.mode, "mode", 0, _MAX_MODE)
        _validate_int(self.size, "size", 0, 1 << 63)


@dataclass(frozen=True)
class DigestIndex:
    """A set of :class:`FileDigest` entries, sorted by path with unique paths."""

    entries: tuple[FileDigest, ...] = field(default=())

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise DigestIndexError("entries must be a tuple of FileDigest")
        seen: set[str] = set()
        for entry in self.entries:
            if type(entry) is not FileDigest:
                raise DigestIndexError(f"entry must be a FileDigest, got {type(entry).__name__}")
            if entry.path in seen:
                raise DigestIndexError(f"duplicate path in index: {entry.path!r}")
            seen.add(entry.path)
        ordered = tuple(sorted(self.entries, key=lambda e: e.path))
        if ordered != self.entries:
            object.__setattr__(self, "entries", ordered)

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, path: str) -> FileDigest | None:
        """Return the entry for ``path`` or ``None``."""
        _validate_path(path)
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path with identical content."""

    old_path: str
    new_path: str
    sha256: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class IndexDiff:
    """Differences from an old index to a new one.  All tuples are sorted."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[str, ...] = ()
    renamed: tuple[RenamePair, ...] = ()

    @property
    def is_clean(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def _is_ignored(rel: str, patterns: tuple[str, ...]) -> bool:
    """A path is ignored if it, or any directory containing it, matches a pattern."""
    parts = rel.split("/")
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    for pattern in patterns:
        for prefix in prefixes:
            if "/" in pattern:
                if fnmatchcase(prefix, pattern):
                    return True
            elif fnmatchcase(prefix.rsplit("/", 1)[-1], pattern):
                return True
    return False


def _hash_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def build_index(root: str | os.PathLike[str], ignore: Sequence[str] | None = None) -> DigestIndex:
    """Index every regular file under ``root`` that no ``ignore`` glob matches.

    A pattern containing ``/`` is matched against the whole relative path; a
    pattern without ``/`` is matched against each path component.  A matching
    directory excludes everything beneath it.  Symlinks and special files raise
    :class:`DigestIndexError`.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise DigestIndexError(f"root must be a path, got {type(root).__name__}")
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not a directory: {str(root)!r}")
    patterns = _validate_patterns(ignore)

    entries: list[FileDigest] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        current = Path(dirpath)
        rel_dir = current.relative_to(base).as_posix()
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not _is_ignored(d if rel_dir == "." else f"{rel_dir}/{d}", patterns)
        )
        for name in sorted(filenames):
            full = current / name
            rel = name if rel_dir == "." else f"{rel_dir}/{name}"
            if _is_ignored(rel, patterns):
                continue
            st = full.lstat()
            if stat.S_ISLNK(st.st_mode):
                raise DigestIndexError(f"symlinks are not indexed: {rel!r}")
            if not stat.S_ISREG(st.st_mode):
                raise DigestIndexError(f"not a regular file: {rel!r}")
            sha, size = _hash_file(full)
            entries.append(FileDigest(path=rel, sha256=sha, mode=stat.S_IMODE(st.st_mode), size=size))
    return DigestIndex(entries=tuple(entries))


_RECORD_KEYS = ("path", "sha256", "mode", "size")


def index_from_records(records: Iterable[Mapping[str, object]]) -> DigestIndex:
    """Build an index from mappings with exactly ``path``, ``sha256``, ``mode`` and ``size``."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise DigestIndexError("records must be an iterable of mappings")
    entries: list[FileDigest] = []
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DigestIndexError(f"record {position} must be a mapping, got {type(record).__name__}")
        keys = set(record.keys())
        if any(type(k) is not str for k in keys):
            raise DigestIndexError(f"record {position} has non-string keys")
        if keys != set(_RECORD_KEYS):
            missing = sorted(set(_RECORD_KEYS) - keys)
            extra = sorted(str(k) for k in keys - set(_RECORD_KEYS))
            raise DigestIndexError(f"record {position} has missing keys {missing} or unknown keys {extra}")
        entries.append(
            FileDigest(
                path=record["path"],  # type: ignore[arg-type]
                sha256=record["sha256"],  # type: ignore[arg-type]
                mode=record["mode"],  # type: ignore[arg-type]
                size=record["size"],  # type: ignore[arg-type]
            )
        )
    return DigestIndex(entries=tuple(entries))


def _require_index(value: object, what: str) -> DigestIndex:
    if type(value) is not DigestIndex:
        raise DigestIndexError(f"{what} must be a DigestIndex, got {type(value).__name__}")
    return value


def canonical_text(index: DigestIndex) -> str:
    """Render ``index`` as ``<sha256>  <mode:04o>  <size>  <path>`` lines, sorted by path."""
    _require_index(index, "index")
    lines = [f"{e.sha256}  {e.mode:04o}  {e.size}  {e.path}\n" for e in index.entries]
    return "".join(lines)


def index_digest(index: DigestIndex) -> str:
    """SHA-256 hex digest of :func:`canonical_text`; equal indexes give equal digests."""
    return hashlib.sha256(canonical_text(index).encode("utf-8")).hexdigest()


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare ``old`` with ``new``.

    Paths present in both are checked for content (``modified``) and permission
    bits (``mode_changed``).  Paths only in ``old`` are ``removed`` and only in
    ``new`` are ``added``; pairs of them with the same digest are reported as
    ``renamed`` and dropped from ``added``/``removed``.  Pairing is by sorted path
    within each digest, so the result is deterministic.
    """
    _require_index(old, "old")
    _require_index(new, "new")
    old_by_path = {e.path: e for e in old.entries}
    new_by_path = {e.path: e for e in new.entries}

    modified = sorted(
        p for p in old_by_path.keys() & new_by_path.keys() if old_by_path[p].sha256 != new_by_path[p].sha256
    )
    mode_changed = sorted(
        p for p in old_by_path.keys() & new_by_path.keys() if old_by_path[p].mode != new_by_path[p].mode
    )
    removed_entries = [old_by_path[p] for p in sorted(old_by_path.keys() - new_by_path.keys())]
    added_entries = [new_by_path[p] for p in sorted(new_by_path.keys() - old_by_path.keys())]

    removed_by_sha: dict[str, list[FileDigest]] = {}
    for entry in removed_entries:
        removed_by_sha.setdefault(entry.sha256, []).append(entry)
    added_by_sha: dict[str, list[FileDigest]] = {}
    for entry in added_entries:
        added_by_sha.setdefault(entry.sha256, []).append(entry)

    renamed: list[RenamePair] = []
    renamed_old: set[str] = set()
    renamed_new: set[str] = set()
    for sha in sorted(removed_by_sha.keys() & added_by_sha.keys()):
        for old_entry, new_entry in zip(removed_by_sha[sha], added_by_sha[sha]):
            renamed.append(
                RenamePair(
                    old_path=old_entry.path,
                    new_path=new_entry.path,
                    sha256=sha,
                    old_mode=old_entry.mode,
                    new_mode=new_entry.mode,
                )
            )
            renamed_old.add(old_entry.path)
            renamed_new.add(new_entry.path)
    renamed.sort(key=lambda r: (r.old_path, r.new_path))

    return IndexDiff(
        added=tuple(e.path for e in added_entries if e.path not in renamed_new),
        removed=tuple(e.path for e in removed_entries if e.path not in renamed_old),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
