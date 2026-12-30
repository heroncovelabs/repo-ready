"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

A :class:`DigestIndex` maps every regular file under a root directory to a
:class:`FileRecord` holding its POSIX-style relative path, SHA-256 hex digest,
permission bits and size.  Entries are always sorted by path, so two trees with
the same content produce byte-identical canonical JSON and fingerprints.

:func:`diff_indexes` compares two indexes and reports added, removed, modified
and mode-changed paths.  A removed path whose digest matches an added path is
reported as a :class:`RenamePair` instead; pairing is deterministic (removed
paths in sorted order, each taking the first unused added path with the same
digest).

Symlinks are never followed or indexed.  Ignore patterns are :mod:`fnmatch`
globs matched case-sensitively against root-relative paths; a pattern that
matches any leading directory of an entry excludes the whole subtree.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_CHUNK_SIZE = 65536
_MAX_MODE = 0o7777
_FORMAT_VERSION = 1

DEFAULT_DISALLOWED_MODE_BITS = 0o022  # group/other write


def _check_int(name: str, value: object, minimum: int, maximum: int | None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} out of range: {value}")
    return value


def _check_relpath(path: object) -> str:
    if not isinstance(path, str):
        raise TypeError(f"path must be a str, got {type(path).__name__}")
    if not path or "\x00" in path:
        raise ValueError(f"invalid path: {path!r}")
    if path.startswith("/"):
        raise ValueError(f"path must be relative: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise ValueError(f"path must be normalised: {path!r}")
    return path


def hash_bytes(data: bytes) -> str:
    """Return the lower-case SHA-256 hex digest of ``data``."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"data must be bytes, got {type(data).__name__}")
    return hashlib.sha256(bytes(data)).hexdigest()


def hash_file(path: str | os.PathLike[str]) -> str:
    """Return the lower-case SHA-256 hex digest of the file at ``path``."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class FileRecord:
    """One indexed file: relative POSIX ``path``, ``digest``, ``mode`` and ``size``."""

    path: str
    digest: str
    mode: int
    size: int

    def __post_init__(self) -> None:
        _check_relpath(self.path)
        if not isinstance(self.digest, str) or not _HEX64_RE.fullmatch(self.digest):
            raise ValueError(f"digest must be 64 lower-case hex chars: {self.digest!r}")
        _check_int("mode", self.mode, 0, _MAX_MODE)
        _check_int("size", self.size, 0, None)


@dataclass(frozen=True)
class RenamePair:
    """A file that moved from ``old_path`` to ``new_path`` with identical content."""

    old_path: str
    new_path: str
    digest: str


@dataclass(frozen=True)
class IndexDiff:
    """Result of :func:`diff_indexes`; every tuple is sorted."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[str, ...] = ()
    renamed: tuple[RenamePair, ...] = ()

    @property
    def is_clean(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


@dataclass(frozen=True)
class DigestIndex:
    """Immutable, path-sorted collection of :class:`FileRecord` values with unique paths."""

    entries: tuple[FileRecord, ...] = ()

    def __post_init__(self) -> None:
        entries = tuple(self.entries)
        for entry in entries:
            if not isinstance(entry, FileRecord):
                raise TypeError(f"entries must be FileRecord, got {type(entry).__name__}")
        ordered = tuple(sorted(entries, key=lambda record: record.path))
        for first, second in zip(ordered, ordered[1:]):
            if first.path == second.path:
                raise ValueError(f"duplicate path: {first.path!r}")
        object.__setattr__(self, "entries", ordered)

    def __len__(self) -> int:
        return len(self.entries)

    def by_path(self) -> dict[str, FileRecord]:
        return {record.path: record for record in self.entries}


def _check_patterns(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, str):
        raise TypeError("ignore must be an iterable of patterns, not a single str")
    patterns = []
    for pattern in ignore:
        if not isinstance(pattern, str):
            raise TypeError(f"ignore pattern must be a str, got {type(pattern).__name__}")
        if not pattern or "\x00" in pattern:
            raise ValueError(f"invalid ignore pattern: {pattern!r}")
        patterns.append(pattern)
    return tuple(patterns)


def _is_ignored(relpath: str, patterns: tuple[str, ...]) -> bool:
    if not patterns:
        return False
    parts = relpath.split("/")
    for depth in range(1, len(parts) + 1):
        prefix = "/".join(parts[:depth])
        if any(fnmatch.fnmatchcase(prefix, pattern) for pattern in patterns):
            return True
    return False


def build_index(root: str | os.PathLike[str], *, ignore: Iterable[str] = ()) -> DigestIndex:
    """Index every regular file below ``root``, skipping symlinks and ignored paths."""
    base = Path(root)
    if not base.is_dir():
        raise NotADirectoryError(f"not a directory: {str(root)!r}")
    patterns = _check_patterns(ignore)
    records: list[FileRecord] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        rel_dir = Path(dirpath).relative_to(base)
        kept_dirs = []
        for name in sorted(dirnames):
            full = os.path.join(dirpath, name)
            rel = (rel_dir / name).as_posix()
            if not os.path.islink(full) and not _is_ignored(rel, patterns):
                kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            rel = (rel_dir / name).as_posix()
            if os.path.islink(full) or _is_ignored(rel, patterns):
                continue
            st = os.lstat(full)
            if not stat.S_ISREG(st.st_mode):
                continue
            records.append(FileRecord(rel, hash_file(full), stat.S_IMODE(st.st_mode), st.st_size))
    return DigestIndex(tuple(records))


def diff_indexes(before: DigestIndex, after: DigestIndex) -> IndexDiff:
    """Compare two indexes, pairing removed and added files with equal digests as renames."""
    if not isinstance(before, DigestIndex):
        raise TypeError("before must be a DigestIndex")
    if not isinstance(after, DigestIndex):
        raise TypeError("after must be a DigestIndex")
    old = before.by_path()
    new = after.by_path()
    common = sorted(old.keys() & new.keys())
    modified = tuple(p for p in common if old[p].digest != new[p].digest)
    mode_changed = tuple(p for p in common if old[p].mode != new[p].mode)

    removed_paths = sorted(p for p in old if p not in new)
    added_paths = sorted(p for p in new if p not in old)
    candidates: dict[str, list[str]] = {}
    for path in added_paths:
        candidates.setdefault(new[path].digest, []).append(path)

    renamed: list[RenamePair] = []
    removed: list[str] = []
    for path in removed_paths:
        digest = old[path].digest
        matches = candidates.get(digest)
        if matches:
            renamed.append(RenamePair(path, matches.pop(0), digest))
        else:
            removed.append(path)
    paired_new = {pair.new_path for pair in renamed}
    added = tuple(p for p in added_paths if p not in paired_new)
    return IndexDiff(
        added=added,
        removed=tuple(removed),
        modified=modified,
        mode_changed=mode_changed,
        renamed=tuple(renamed),
    )


def mode_violations(
    index: DigestIndex, *, disallowed_bits: int = DEFAULT_DISALLOWED_MODE_BITS
) -> tuple[str, ...]:
    """Return sorted paths whose permission bits intersect ``disallowed_bits``."""
    if not isinstance(index, DigestIndex):
        raise TypeError("index must be a DigestIndex")
    bits = _check_int("disallowed_bits", disallowed_bits, 0, _MAX_MODE)
    return tuple(sorted(r.path for r in index.entries if r.mode & bits))


def canonical_json(index: DigestIndex) -> str:
    """Serialise ``index`` to deterministic, compact JSON."""
    if not isinstance(index, DigestIndex):
        raise TypeError("index must be a DigestIndex")
    payload = {
        "version": _FORMAT_VERSION,
        "entries": [
            {"path": r.path, "sha256": r.digest, "mode": r.mode, "size": r.size}
            for r in index.entries
        ],
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def index_fingerprint(index: DigestIndex) -> str:
    """SHA-256 hex digest of the canonical JSON form of ``index``."""
    return hash_bytes(canonical_json(index).encode("ascii"))


def _record_from_mapping(data: object) -> FileRecord:
    if not isinstance(data, Mapping):
        raise TypeError(f"record must be a mapping, got {type(data).__name__}")
    missing = {"path", "sha256", "mode", "size"} - set(data)
    if missing:
        raise ValueError(f"record missing keys: {sorted(missing)}")
    return FileRecord(data["path"], data["sha256"], data["mode"], data["size"])


def parse_index(text: str) -> DigestIndex:
    """Parse the output of :func:`canonical_json`, validating every record."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    payload = json.loads(text)
    if not isinstance(payload, Mapping):
        raise TypeError("index payload must be a JSON object")
    if payload.get("version") != _FORMAT_VERSION:
        raise ValueError(f"unsupported index version: {payload.get('version')!r}")
    entries = payload.get("entries")
    if not isinstance(entries, list):
        raise TypeError("index entries must be a list")
    return DigestIndex(tuple(_record_from_mapping(item) for item in entries))
