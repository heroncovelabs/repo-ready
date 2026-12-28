"""Build and diff canonical SHA-256 file indexes (variant d28f-070).

An index is a tuple of ``IndexEntry`` records sorted by path.  Indexes come
from walking a directory (``build_index``) or from parsed records such as a
JSON manifest (``index_from_records``); both are validated strictly and raise
``DigestIndexError`` on bad input.

- ``build_index`` hashes every regular file below a root, skipping symlinks
  and paths matched by ignore globs.  A glob containing ``/`` is matched
  against the whole relative POSIX path; otherwise it is matched against each
  path component, so ``"__pycache__"`` or ``"*.pyc"`` work at any depth.
- ``canonical_json``/``index_digest`` give a byte-stable serialization and its
  SHA-256, so equal indexes always produce equal digests.
- ``diff_indexes`` reports added, removed and modified paths, permission mode
  changes, and renames: a removed path and an added path with the same digest
  are paired, lexicographically within each digest, and leave added/removed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

MAX_MODE = 0o7777

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_RECORD_KEYS = frozenset({"path", "sha256", "size", "mode"})


class DigestIndexError(ValueError):
    """Raised for invalid entries, records, ignore globs or index roots."""


def _validate_path(path: object) -> str:
    if not isinstance(path, str) or not path:
        raise DigestIndexError("path must be a non-empty string")
    if "\\" in path or "\x00" in path:
        raise DigestIndexError(f"path contains a forbidden character: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"path is not canonical: {path!r}")
    return path


def _validate_int(name: str, value: object, maximum: int | None = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise DigestIndexError(f"{name} must be an integer")
    if value < 0 or (maximum is not None and value > maximum):
        raise DigestIndexError(f"{name} out of range: {value}")
    return value


@dataclass(frozen=True, order=True)
class IndexEntry:
    """One file: canonical relative path, content digest, size and mode bits."""

    path: str
    sha256: str
    size: int
    mode: int = 0o644

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(
                f"sha256 must be 64 lowercase hex characters for {self.path!r}"
            )
        _validate_int("size", self.size)
        _validate_int("mode", self.mode, MAX_MODE)

    def to_record(self) -> dict[str, int | str]:
        """Plain mapping accepted back by ``index_from_records``."""
        return {
            "path": self.path,
            "sha256": self.sha256,
            "size": self.size,
            "mode": self.mode,
        }


@dataclass(frozen=True)
class ModeChange:
    """A path whose permission bits differ between the two indexes."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class Rename:
    """A removed path paired with an added path holding the same content."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every field is sorted."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[ModeChange, ...]
    renamed: tuple[Rename, ...]

    @property
    def identical(self) -> bool:
        """True when the two indexes describe the same tree."""
        return not (
            self.added
            or self.removed
            or self.modified
            or self.mode_changed
            or self.renamed
        )


def _validate_ignore(ignore: Sequence[str]) -> tuple[str, ...]:
    if isinstance(ignore, str):
        raise DigestIndexError("ignore must be a sequence of globs, not a string")
    patterns = tuple(ignore)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern:
            raise DigestIndexError("ignore globs must be non-empty strings")
    return patterns


def is_ignored(path: str, ignore: Sequence[str]) -> bool:
    """Whether a relative POSIX path matches any of the ignore globs."""
    _validate_path(path)
    parts = path.split("/")
    for pattern in _validate_ignore(ignore):
        if "/" in pattern:
            if fnmatchcase(path, pattern.strip("/")):
                return True
        elif any(fnmatchcase(part, pattern) for part in parts):
            return True
    return False


def _sort_entries(entries: Iterable[IndexEntry]) -> tuple[IndexEntry, ...]:
    ordered = sorted(entries, key=lambda entry: entry.path)
    for previous, current in zip(ordered, ordered[1:]):
        if previous.path == current.path:
            raise DigestIndexError(f"duplicate path: {current.path!r}")
    return tuple(ordered)


def _hash_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def build_index(
    root: str | os.PathLike[str], *, ignore: Sequence[str] = ()
) -> tuple[IndexEntry, ...]:
    """Hash every regular file below ``root`` that no ignore glob matches."""
    patterns = _validate_ignore(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"index root is not a directory: {base}")
    entries = []
    for current, dirnames, filenames in os.walk(base):
        dirnames.sort()
        for name in sorted(filenames):
            file_path = Path(current, name)
            relative = file_path.relative_to(base).as_posix()
            if is_ignored(relative, patterns):
                continue
            info = file_path.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            sha256, size = _hash_file(file_path)
            entries.append(
                IndexEntry(relative, sha256, size, stat.S_IMODE(info.st_mode))
            )
    return _sort_entries(entries)


def index_from_records(
    records: Iterable[Mapping[str, object]],
) -> tuple[IndexEntry, ...]:
    """Validate records with exactly ``path``/``sha256``/``size``/``mode`` keys."""
    entries = []
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DigestIndexError(f"record {position} is not a mapping")
        keys = set(record)
        if keys != _RECORD_KEYS:
            missing = sorted(_RECORD_KEYS - keys, key=str)
            extra = sorted(keys - _RECORD_KEYS, key=str)
            raise DigestIndexError(
                f"record {position} has missing keys {missing} "
                f"and unexpected keys {extra}"
            )
        entries.append(
            IndexEntry(
                path=record["path"],  # type: ignore[arg-type]
                sha256=record["sha256"],  # type: ignore[arg-type]
                size=record["size"],  # type: ignore[arg-type]
                mode=record["mode"],  # type: ignore[arg-type]
            )
        )
    return _sort_entries(entries)


def canonical_json(entries: Iterable[IndexEntry]) -> str:
    """Byte-stable JSON form of an index, sorted by path."""
    records = [entry.to_record() for entry in _sort_entries(entries)]
    return json.dumps(records, sort_keys=True, separators=(",", ":"))


def index_digest(entries: Iterable[IndexEntry]) -> str:
    """SHA-256 of ``canonical_json`` for the given entries."""
    return hashlib.sha256(canonical_json(entries).encode("utf-8")).hexdigest()


def diff_indexes(
    old: Iterable[IndexEntry],
    new: Iterable[IndexEntry],
    *,
    check_mode: bool = True,
    detect_renames: bool = True,
) -> IndexDiff:
    """Compare two indexes; renames pair identical content across paths."""
    before = {entry.path: entry for entry in _sort_entries(old)}
    after = {entry.path: entry for entry in _sort_entries(new)}

    removed = sorted(before.keys() - after.keys())
    added = sorted(after.keys() - before.keys())
    common = sorted(before.keys() & after.keys())
    modified = [
        path
        for path in common
        if (before[path].sha256, before[path].size)
        != (after[path].sha256, after[path].size)
    ]
    mode_changed = (
        [
            ModeChange(path, before[path].mode, after[path].mode)
            for path in common
            if before[path].mode != after[path].mode
        ]
        if check_mode
        else []
    )

    renamed: list[Rename] = []
    if detect_renames:
        added_by_digest: dict[str, list[str]] = {}
        for path in added:
            added_by_digest.setdefault(after[path].sha256, []).append(path)
        for old_path in removed:
            candidates = added_by_digest.get(before[old_path].sha256)
            if candidates:
                renamed.append(
                    Rename(old_path, candidates.pop(0), before[old_path].sha256)
                )
        paired_old = {rename.old_path for rename in renamed}
        paired_new = {rename.new_path for rename in renamed}
        removed = [path for path in removed if path not in paired_old]
        added = [path for path in added if path not in paired_new]

    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(sorted(renamed, key=lambda r: (r.old_path, r.new_path))),
    )
