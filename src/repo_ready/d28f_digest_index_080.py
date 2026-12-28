"""Build and diff canonical SHA-256 file indexes (variant d28f-080).

An index is an immutable, path-sorted collection of ``IndexEntry`` records,
each holding a POSIX relative path, the SHA-256 digest of the file contents,
the size in bytes, and the permission bits (``0`` to ``0o7777``).

- ``build_index`` walks a directory without following symlinks and hashes
  every regular file that is not matched by an ignore glob.
- ``index_from_records`` validates plain mapping records (for example parsed
  JSON) and raises ``DigestIndexError`` on the first malformed one.
- ``diff_indexes`` reports added, removed, modified, mode-changed and renamed
  files.  A removed file and an added file with identical digest and size are
  paired as a rename; when several candidates share content they are paired
  in sorted path order so the result is always deterministic.

Ignore globs use ``fnmatch`` case-sensitive syntax against the relative path
and against every parent directory, so ``build`` ignores ``build/a/b.txt``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

INDEX_VERSION = 1
MAX_MODE = 0o7777

_RECORD_KEYS = frozenset({"path", "sha256", "size", "mode"})
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_CHUNK_SIZE = 1 << 16


class DigestIndexError(ValueError):
    """Raised for invalid paths, records, ignore globs or index roots."""


@dataclass(frozen=True)
class IndexEntry:
    """One indexed file."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(f"{self.path}: sha256 must be 64 lowercase hex characters")
        if not _is_int(self.size) or self.size < 0:
            raise DigestIndexError(f"{self.path}: size must be a non-negative integer")
        if not _is_int(self.mode) or not 0 <= self.mode <= MAX_MODE:
            raise DigestIndexError(f"{self.path}: mode must be an integer between 0 and 0o7777")

    def to_record(self) -> dict[str, str | int]:
        return {"path": self.path, "sha256": self.sha256, "size": self.size, "mode": self.mode}


@dataclass(frozen=True)
class DigestIndex:
    """A canonical file index; ``entries`` are unique and sorted by path."""

    entries: tuple[IndexEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple) or not all(isinstance(e, IndexEntry) for e in self.entries):
            raise DigestIndexError("entries must be a tuple of IndexEntry")
        paths = [entry.path for entry in self.entries]
        if paths != sorted(set(paths)):
            raise DigestIndexError("entries must have unique paths sorted in ascending order")

    def to_json(self) -> str:
        """Return the canonical JSON form: sorted keys, compact, ASCII only."""
        document = {"version": INDEX_VERSION, "entries": [entry.to_record() for entry in self.entries]}
        return json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=True)

    def digest(self) -> str:
        """Return the SHA-256 hex digest of ``to_json()``."""
        return hashlib.sha256(self.to_json().encode("ascii")).hexdigest()


@dataclass(frozen=True)
class ContentChange:
    """A path present in both indexes whose contents differ."""

    path: str
    old_sha256: str
    new_sha256: str


@dataclass(frozen=True)
class ModeChange:
    """A path present in both indexes whose permission bits differ."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class RenamePair:
    """A removed file paired with an added file holding identical contents."""

    old_path: str
    new_path: str
    sha256: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted by path."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[ContentChange, ...]
    mode_changed: tuple[ModeChange, ...]
    renamed: tuple[RenamePair, ...]

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def build_index(root: str | os.PathLike[str], *, ignore: Iterable[str] = ()) -> DigestIndex:
    """Hash every regular file below ``root`` that no ignore glob matches."""
    patterns = _validate_patterns(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError("root must be an existing directory")
    entries: list[IndexEntry] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        rel_dir = Path(dirpath).relative_to(base).as_posix()
        prefix = "" if rel_dir == "." else rel_dir + "/"
        dirnames[:] = sorted(name for name in dirnames if not _is_ignored(prefix + name, patterns))
        for name in filenames:
            rel_path = prefix + name
            if _is_ignored(rel_path, patterns):
                continue
            full_path = Path(dirpath, name)
            info = full_path.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            entries.append(IndexEntry(rel_path, _hash_file(full_path), info.st_size, stat.S_IMODE(info.st_mode)))
    return DigestIndex(tuple(sorted(entries, key=lambda entry: entry.path)))


def index_from_records(records: Iterable[Mapping[str, object]], *, ignore: Iterable[str] = ()) -> DigestIndex:
    """Validate mapping records and return a canonical index without ignored paths."""
    patterns = _validate_patterns(ignore)
    if isinstance(records, (str, bytes, Mapping)):
        raise DigestIndexError("records must be an iterable of mappings")
    entries: dict[str, IndexEntry] = {}
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DigestIndexError(f"record {position}: must be a mapping")
        keys = set(record)
        if keys != _RECORD_KEYS:
            missing = sorted(_RECORD_KEYS - keys)
            extra = sorted(str(key) for key in keys - _RECORD_KEYS)
            raise DigestIndexError(f"record {position}: missing keys {missing}, unexpected keys {extra}")
        entry = IndexEntry(record["path"], record["sha256"], record["size"], record["mode"])  # type: ignore[arg-type]
        if entry.path in entries:
            raise DigestIndexError(f"record {position}: duplicate path {entry.path}")
        entries[entry.path] = entry
    kept = (entries[path] for path in sorted(entries) if not _is_ignored(path, patterns))
    return DigestIndex(tuple(kept))


def diff_indexes(old: DigestIndex, new: DigestIndex, *, check_mode: bool = True) -> IndexDiff:
    """Compare two indexes, pairing same-content removals and additions as renames."""
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("old and new must be DigestIndex instances")
    if not isinstance(check_mode, bool):
        raise DigestIndexError("check_mode must be a bool")
    old_map = {entry.path: entry for entry in old.entries}
    new_map = {entry.path: entry for entry in new.entries}

    modified: list[ContentChange] = []
    mode_changed: list[ModeChange] = []
    for path in sorted(old_map.keys() & new_map.keys()):
        before, after = old_map[path], new_map[path]
        if (before.sha256, before.size) != (after.sha256, after.size):
            modified.append(ContentChange(path, before.sha256, after.sha256))
        if check_mode and before.mode != after.mode:
            mode_changed.append(ModeChange(path, before.mode, after.mode))

    removed_by_content: dict[tuple[str, int], list[str]] = {}
    for path in sorted(old_map.keys() - new_map.keys()):
        removed_by_content.setdefault((old_map[path].sha256, old_map[path].size), []).append(path)

    added: list[str] = []
    renamed: list[RenamePair] = []
    for path in sorted(new_map.keys() - old_map.keys()):
        entry = new_map[path]
        candidates = removed_by_content.get((entry.sha256, entry.size))
        if candidates:
            source = old_map[candidates.pop(0)]
            renamed.append(RenamePair(source.path, path, entry.sha256, source.mode, entry.mode))
        else:
            added.append(path)
    removed = sorted(path for paths in removed_by_content.values() for path in paths)

    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(sorted(renamed, key=lambda pair: (pair.old_path, pair.new_path))),
    )


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_path(path: object) -> None:
    if not isinstance(path, str) or not path:
        raise DigestIndexError("path must be a non-empty string")
    if "\\" in path or "\x00" in path or path.startswith("/"):
        raise DigestIndexError(f"{path!r}: path must be a relative POSIX path")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"{path!r}: path must not contain empty, '.' or '..' segments")


def _validate_patterns(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)):
        raise DigestIndexError("ignore must be an iterable of glob strings, not a single string")
    patterns = tuple(ignore)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip() or "\x00" in pattern:
            raise DigestIndexError(f"invalid ignore glob: {pattern!r}")
    return patterns


def _is_ignored(path: str, patterns: tuple[str, ...]) -> bool:
    parts = path.split("/")
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    return any(fnmatchcase(prefix, pattern) for pattern in patterns for prefix in prefixes)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()
