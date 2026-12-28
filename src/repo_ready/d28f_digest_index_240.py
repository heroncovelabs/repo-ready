"""Build and diff canonical SHA-256 file indexes (variant d28f-240).

An index is a tuple of ``IndexEntry`` records sorted by path.  Each entry holds
a POSIX-style relative path, the SHA-256 hex digest of the file contents, the
size in bytes, and the permission bits (``stat.S_IMODE``).

- ``build_index`` walks a directory without following symlinks and indexes
  regular files only, skipping paths matched by ignore globs.
- ``parse_records`` validates externally supplied records (for example decoded
  JSON) and turns them into an index.
- ``canonical_text``/``index_digest`` give one stable serialization and its
  SHA-256, so equal indexes always hash identically.
- ``diff_indexes`` reports added, removed, modified, mode-changed and renamed
  files.  A removed and an added file with the same digest are paired as a
  rename; when several share a digest they are paired in sorted path order.

Ignore globs use ``fnmatch.fnmatchcase``.  A pattern without ``/`` is matched
against every path component (``*.pyc``, ``__pycache__``); a pattern with
``/`` is matched against the full path and each of its directory prefixes
(``build/*``, ``docs/_build``).  Invalid input raises ``DigestIndexError``.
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

RECORD_KEYS = frozenset({"path", "sha256", "size", "mode"})
MAX_MODE = 0o7777

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_CHUNK_SIZE = 1 << 16


class DigestIndexError(ValueError):
    """Raised when an index, record, path, or ignore pattern is invalid."""


@dataclass(frozen=True)
class IndexEntry:
    """One indexed regular file."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(f"sha256 for {self.path!r} must be 64 lowercase hex characters")
        if not _is_int(self.size) or self.size < 0:
            raise DigestIndexError(f"size for {self.path!r} must be a non-negative integer")
        if not _is_int(self.mode) or not 0 <= self.mode <= MAX_MODE:
            raise DigestIndexError(f"mode for {self.path!r} must be an integer in 0..0o7777")


@dataclass(frozen=True)
class Modification:
    """A path present in both indexes whose contents differ."""

    path: str
    old_sha256: str
    new_sha256: str


@dataclass(frozen=True)
class ModeChange:
    """A file whose permission bits differ; ``path`` is the new path for renames."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class Rename:
    """A removed path and an added path with identical contents."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes, each field sorted by path."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[Modification, ...]
    mode_changed: tuple[ModeChange, ...]
    renamed: tuple[Rename, ...]

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def build_index(root: str | Path, *, ignore: Sequence[str] = ()) -> tuple[IndexEntry, ...]:
    """Index every regular file under ``root`` that no ignore glob matches."""
    patterns = _validate_patterns(ignore)
    if not isinstance(root, (str, Path)):
        raise DigestIndexError("root must be a str or Path")
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError("root must be an existing directory")

    entries = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        rel_dir = Path(dirpath).relative_to(base).as_posix()
        prefix = "" if rel_dir == "." else rel_dir + "/"
        dirnames[:] = sorted(d for d in dirnames if not _is_ignored(prefix + d, patterns))
        for name in sorted(filenames):
            rel_path = prefix + name
            if _is_ignored(rel_path, patterns):
                continue
            full = Path(dirpath, name)
            info = full.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            entries.append(IndexEntry(rel_path, _hash_file(full), info.st_size, stat.S_IMODE(info.st_mode)))
    return _sorted_unique(entries)


def parse_records(records: Iterable[Mapping[str, object]]) -> tuple[IndexEntry, ...]:
    """Validate mappings with exactly the keys in ``RECORD_KEYS`` into an index."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise DigestIndexError("records must be an iterable of mappings")
    entries = []
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DigestIndexError(f"record {position} must be a mapping")
        keys = set(record)
        if keys != RECORD_KEYS:
            missing = sorted(RECORD_KEYS - keys)
            extra = sorted(map(str, keys - RECORD_KEYS))
            raise DigestIndexError(f"record {position} has missing keys {missing} and unexpected keys {extra}")
        try:
            entries.append(IndexEntry(record["path"], record["sha256"], record["size"], record["mode"]))
        except DigestIndexError as exc:
            raise DigestIndexError(f"record {position}: {exc}") from None
    return _sorted_unique(entries)


def canonical_text(entries: Iterable[IndexEntry]) -> str:
    """Serialize as ``<sha256> <mode as 4 octal digits> <size> <path>`` lines sorted by path."""
    return "".join(f"{e.sha256} {e.mode:04o} {e.size} {e.path}\n" for e in _sorted_unique(entries))


def index_digest(entries: Iterable[IndexEntry]) -> str:
    """Return the SHA-256 hex digest of ``canonical_text(entries)``."""
    return hashlib.sha256(canonical_text(entries).encode("utf-8")).hexdigest()


def diff_indexes(
    old: Iterable[IndexEntry],
    new: Iterable[IndexEntry],
    *,
    ignore: Sequence[str] = (),
    check_mode: bool = True,
) -> IndexDiff:
    """Compare two indexes, skipping ignored paths; ``check_mode=False`` ignores mode changes."""
    patterns = _validate_patterns(ignore)
    if not isinstance(check_mode, bool):
        raise DigestIndexError("check_mode must be a bool")
    old_by_path = {e.path: e for e in _sorted_unique(old) if not _is_ignored(e.path, patterns)}
    new_by_path = {e.path: e for e in _sorted_unique(new) if not _is_ignored(e.path, patterns)}

    modified = []
    mode_changed = []
    for path in sorted(old_by_path.keys() & new_by_path.keys()):
        before, after = old_by_path[path], new_by_path[path]
        if before.sha256 != after.sha256:
            modified.append(Modification(path, before.sha256, after.sha256))
        if check_mode and before.mode != after.mode:
            mode_changed.append(ModeChange(path, before.mode, after.mode))

    removed = sorted(old_by_path.keys() - new_by_path.keys())
    added = sorted(new_by_path.keys() - old_by_path.keys())
    renamed = []
    added_by_digest: dict[str, list[str]] = {}
    for path in added:
        added_by_digest.setdefault(new_by_path[path].sha256, []).append(path)
    for path in removed:
        candidates = added_by_digest.get(old_by_path[path].sha256)
        if candidates:
            new_path = candidates.pop(0)
            renamed.append(Rename(path, new_path, old_by_path[path].sha256))
            old_mode, new_mode = old_by_path[path].mode, new_by_path[new_path].mode
            if check_mode and old_mode != new_mode:
                mode_changed.append(ModeChange(new_path, old_mode, new_mode))

    paired_old = {r.old_path for r in renamed}
    paired_new = {r.new_path for r in renamed}
    return IndexDiff(
        added=tuple(p for p in added if p not in paired_new),
        removed=tuple(p for p in removed if p not in paired_old),
        modified=tuple(modified),
        mode_changed=tuple(sorted(mode_changed, key=lambda c: c.path)),
        renamed=tuple(renamed),
    )


def _is_ignored(path: str, patterns: Sequence[str]) -> bool:
    parts = path.split("/")
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    for pattern in patterns:
        candidates = prefixes if "/" in pattern else parts
        if any(fnmatchcase(candidate, pattern) for candidate in candidates):
            return True
    return False


def _validate_path(path: object) -> None:
    if not isinstance(path, str) or not path:
        raise DigestIndexError("path must be a non-empty string")
    if path.startswith("/") or "\\" in path or any(ord(ch) < 32 or ord(ch) == 127 for ch in path):
        raise DigestIndexError(f"path {path!r} must be relative POSIX without control characters")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"path {path!r} must not contain empty, '.' or '..' segments")


def _validate_patterns(patterns: Sequence[str]) -> tuple[str, ...]:
    if isinstance(patterns, str) or not isinstance(patterns, Sequence):
        raise DigestIndexError("ignore must be a sequence of glob strings")
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip():
            raise DigestIndexError("ignore patterns must be non-empty strings")
        if pattern.startswith("/") or "\x00" in pattern:
            raise DigestIndexError(f"ignore pattern {pattern!r} must be relative")
    return tuple(patterns)


def _sorted_unique(entries: Iterable[IndexEntry]) -> tuple[IndexEntry, ...]:
    if isinstance(entries, (str, bytes)) or not isinstance(entries, Iterable):
        raise DigestIndexError("index must be an iterable of IndexEntry")
    result = sorted(entries, key=_entry_path)
    for previous, current in zip(result, result[1:]):
        if previous.path == current.path:
            raise DigestIndexError(f"duplicate path {current.path!r}")
    return tuple(result)


def _entry_path(entry: object) -> str:
    if not isinstance(entry, IndexEntry):
        raise DigestIndexError("index items must be IndexEntry instances")
    return entry.path


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
