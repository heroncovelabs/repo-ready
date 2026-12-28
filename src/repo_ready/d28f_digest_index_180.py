"""Canonical SHA-256 file indexes and deterministic index diffs (variant d28f-180).

An index is a tuple of :class:`FileEntry` values sorted by path, with at most
one entry per path.  Indexes can be built from plain records (for example the
output of :func:`canonical_json` loaded back with :func:`json.loads`) or by
scanning a directory tree.  Both builders accept ``fnmatch``-style ignore
globs, matched case-sensitively against the full POSIX path (``*`` also
matches ``/``), and an optional set of allowed permission modes.

:func:`diff_indexes` compares two indexes and reports added, removed,
modified, mode-only and renamed files.  A removed file and an added file with
the same digest and size are paired as a rename; when several candidates share
a digest they are paired in sorted path order so the result is deterministic.

Only the standard library is used.  Invalid input raises
:class:`DigestIndexError`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Literal

ChangeKind = Literal["added", "removed", "modified", "mode", "renamed"]

DEFAULT_MODE = 0o644
MAX_MODE = 0o777

_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_RECORD_KEYS = frozenset({"path", "sha256", "size", "mode"})
_REQUIRED_KEYS = frozenset({"path", "sha256", "size"})
_CHUNK_SIZE = 1 << 16


class DigestIndexError(ValueError):
    """Raised when an index, record, glob or mode is invalid."""


@dataclass(frozen=True)
class FileEntry:
    """One indexed file: relative POSIX path, SHA-256 hex digest, size and mode."""

    path: str
    sha256: str
    size: int
    mode: int = DEFAULT_MODE

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.sha256, str) or not _DIGEST_RE.match(self.sha256):
            raise DigestIndexError(f"{self.path}: sha256 must be 64 lowercase hex characters")
        if not _is_int(self.size) or self.size < 0:
            raise DigestIndexError(f"{self.path}: size must be a non-negative integer")
        if not _is_int(self.mode) or not 0 <= self.mode <= MAX_MODE:
            raise DigestIndexError(f"{self.path}: mode must be an integer between 0 and 0o777")

    def to_record(self) -> dict[str, object]:
        """Return the entry as a JSON-compatible record."""
        return {"path": self.path, "sha256": self.sha256, "size": self.size, "mode": self.mode}


@dataclass(frozen=True)
class Change:
    """A difference between two indexes.

    ``path`` is the path in the new index, or the old path for removals.
    ``before`` is ``None`` for added files and ``after`` is ``None`` for
    removed ones; for renames ``before.path`` is the original path.
    """

    kind: ChangeKind
    path: str
    before: FileEntry | None
    after: FileEntry | None


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase SHA-256 hex digest of ``data``."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise DigestIndexError("data must be bytes-like")
    return hashlib.sha256(data).hexdigest()


def build_index(
    records: Iterable[Mapping[str, object]],
    *,
    ignore: Iterable[str] = (),
    allowed_modes: Collection[int] | None = None,
) -> tuple[FileEntry, ...]:
    """Build a canonical index from records with ``path``, ``sha256``, ``size`` and optional ``mode``.

    Unknown keys, missing keys and duplicate paths are rejected.  Records whose
    path matches an ignore glob are dropped before duplicate and mode checks.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise DigestIndexError("records must be an iterable of mappings")
    patterns = _validate_globs(ignore)
    modes = _validate_allowed_modes(allowed_modes)
    entries = []
    for position, record in enumerate(records):
        entry = _entry_from_record(record, position)
        if not _is_ignored(entry.path, patterns):
            entries.append(entry)
    return _finalise(entries, modes)


def scan_directory(
    root: str | os.PathLike[str],
    *,
    ignore: Iterable[str] = (),
    allowed_modes: Collection[int] | None = None,
) -> tuple[FileEntry, ...]:
    """Index every regular file below ``root``.

    Symlinks and other non-regular files are skipped and directories are not
    followed through symlinks.  Modes are the permission bits (``& 0o777``).
    Ignore globs are matched against file paths relative to ``root``.
    """
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"{base}: not a directory")
    patterns = _validate_globs(ignore)
    modes = _validate_allowed_modes(allowed_modes)
    entries = []
    for directory, dirnames, filenames in os.walk(base):
        dirnames.sort()
        for name in sorted(filenames):
            path = Path(directory, name)
            relative = path.relative_to(base).as_posix()
            if _is_ignored(relative, patterns):
                continue
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            entries.append(
                FileEntry(relative, _hash_file(path), info.st_size, stat.S_IMODE(info.st_mode) & MAX_MODE)
            )
    return _finalise(entries, modes)


def canonical_json(index: Iterable[FileEntry]) -> str:
    """Serialise an index as compact JSON with sorted keys and paths."""
    entries = _validate_index(index, "index")
    return json.dumps([entry.to_record() for entry in entries], sort_keys=True, separators=(",", ":"))


def index_digest(index: Iterable[FileEntry]) -> str:
    """Return the SHA-256 digest of the index's canonical JSON form."""
    return hashlib.sha256(canonical_json(index).encode("utf-8")).hexdigest()


def diff_indexes(
    before: Iterable[FileEntry],
    after: Iterable[FileEntry],
    *,
    pair_renames: bool = True,
) -> tuple[Change, ...]:
    """Diff two indexes, returning changes sorted by path then kind.

    A path present in both indexes is ``modified`` when its digest or size
    differs, or ``mode`` when only its mode differs.  With ``pair_renames``,
    removed and added files sharing a digest and size become ``renamed``.
    """
    old = {entry.path: entry for entry in _validate_index(before, "before")}
    new = {entry.path: entry for entry in _validate_index(after, "after")}
    changes: list[Change] = []
    for path in sorted(old.keys() & new.keys()):
        prev, curr = old[path], new[path]
        if (prev.sha256, prev.size) != (curr.sha256, curr.size):
            changes.append(Change("modified", path, prev, curr))
        elif prev.mode != curr.mode:
            changes.append(Change("mode", path, prev, curr))

    removed = [old[path] for path in sorted(old.keys() - new.keys())]
    added = [new[path] for path in sorted(new.keys() - old.keys())]
    if pair_renames:
        removed, added, renames = _pair_renames(removed, added)
        changes.extend(renames)
    changes.extend(Change("removed", entry.path, entry, None) for entry in removed)
    changes.extend(Change("added", entry.path, None, entry) for entry in added)
    return tuple(sorted(changes, key=lambda change: (change.path, change.kind)))


def _pair_renames(
    removed: list[FileEntry], added: list[FileEntry]
) -> tuple[list[FileEntry], list[FileEntry], list[Change]]:
    candidates: defaultdict[tuple[str, int], list[FileEntry]] = defaultdict(list)
    for entry in removed:
        candidates[(entry.sha256, entry.size)].append(entry)
    renames = []
    unmatched_added = []
    paired: set[str] = set()
    for entry in added:
        sources = candidates.get((entry.sha256, entry.size))
        if sources:
            source = sources.pop(0)
            paired.add(source.path)
            renames.append(Change("renamed", entry.path, source, entry))
        else:
            unmatched_added.append(entry)
    unmatched_removed = [entry for entry in removed if entry.path not in paired]
    return unmatched_removed, unmatched_added, renames


def _entry_from_record(record: object, position: int) -> FileEntry:
    if not isinstance(record, Mapping):
        raise DigestIndexError(f"record {position}: must be a mapping")
    keys = set(record)
    missing = sorted(_REQUIRED_KEYS - keys)
    if missing:
        raise DigestIndexError(f"record {position}: missing keys {', '.join(missing)}")
    unknown = sorted(str(key) for key in keys - _RECORD_KEYS)
    if unknown:
        raise DigestIndexError(f"record {position}: unknown keys {', '.join(unknown)}")
    return FileEntry(
        path=record["path"],  # type: ignore[arg-type]
        sha256=record["sha256"],  # type: ignore[arg-type]
        size=record["size"],  # type: ignore[arg-type]
        mode=record.get("mode", DEFAULT_MODE),  # type: ignore[arg-type]
    )


def _finalise(entries: list[FileEntry], allowed_modes: frozenset[int] | None) -> tuple[FileEntry, ...]:
    result = _validate_index(entries, "index")
    if allowed_modes is not None:
        for entry in result:
            if entry.mode not in allowed_modes:
                raise DigestIndexError(f"{entry.path}: mode {entry.mode:#o} is not allowed")
    return result


def _validate_index(index: Iterable[FileEntry], name: str) -> tuple[FileEntry, ...]:
    if isinstance(index, (str, bytes, Mapping)):
        raise DigestIndexError(f"{name} must be an iterable of FileEntry")
    entries = list(index)
    for entry in entries:
        if not isinstance(entry, FileEntry):
            raise DigestIndexError(f"{name} must contain only FileEntry values")
    entries.sort(key=lambda entry: entry.path)
    for prev, curr in zip(entries, entries[1:]):
        if prev.path == curr.path:
            raise DigestIndexError(f"{name}: duplicate path {curr.path}")
    return tuple(entries)


def _validate_path(path: object) -> None:
    if not isinstance(path, str) or not path:
        raise DigestIndexError("path must be a non-empty string")
    if "\\" in path or "\x00" in path:
        raise DigestIndexError(f"{path!r}: path must use '/' separators and contain no NUL")
    if path.startswith("/"):
        raise DigestIndexError(f"{path!r}: path must be relative")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"{path!r}: path must be normalised")


def _validate_globs(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)):
        raise DigestIndexError("ignore must be an iterable of glob strings, not a string")
    patterns = tuple(ignore)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip():
            raise DigestIndexError("ignore globs must be non-empty strings")
    return patterns


def _validate_allowed_modes(allowed_modes: Collection[int] | None) -> frozenset[int] | None:
    if allowed_modes is None:
        return None
    if isinstance(allowed_modes, (str, bytes)):
        raise DigestIndexError("allowed_modes must be a collection of integers")
    modes = frozenset(allowed_modes)
    for mode in modes:
        if not _is_int(mode) or not 0 <= mode <= MAX_MODE:
            raise DigestIndexError("allowed_modes must contain integers between 0 and 0o777")
    return modes


def _is_ignored(path: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatchcase(path, pattern) for pattern in patterns)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()
