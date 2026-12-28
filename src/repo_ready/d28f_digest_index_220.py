"""Build and diff canonical SHA-256 file indexes (digest_index, variant d28f-220).

An index maps relative POSIX paths to the SHA-256 digest, size, and permission
bits of each regular file.  Indexes are built from a directory tree with
``build_index`` or from plain records with ``index_from_records``, and always
hold their entries sorted by path, so equal trees produce equal indexes and an
identical ``canonical_text``.

``diff_indexes`` compares two indexes and reports added, removed, and modified
files, permission (mode) changes, and renames.  A removed and an added file
with the same digest and size are paired as a rename; when several candidates
share a digest they are paired in sorted path order so results are stable.

Ignore globs use ``fnmatch`` case-sensitive matching against the full relative
path and every ancestor directory, so ``.git`` ignores ``.git/HEAD`` and
``*.pyc`` ignores ``pkg/mod.pyc``.  Invalid input raises ``DigestIndexError``.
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

MAX_MODE = 0o7777
RECORD_KEYS = frozenset({"path", "sha256", "size", "mode"})

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class DigestIndexError(ValueError):
    """Raised for malformed records, paths, patterns, or unreadable trees."""


def _check_path(path: object) -> str:
    if not isinstance(path, str) or not path:
        raise DigestIndexError("path must be a non-empty string")
    if "\\" in path or "\x00" in path:
        raise DigestIndexError(f"path contains a forbidden character: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"path must be normalized: {path!r}")
    return path


def _check_int(value: object, name: str, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DigestIndexError(f"{name} must be an integer")
    if value < 0 or (maximum is not None and value > maximum):
        raise DigestIndexError(f"{name} out of range: {value}")
    return value


@dataclass(frozen=True)
class IndexEntry:
    """One regular file: its path, content digest, byte size, and mode bits."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _check_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(f"sha256 must be 64 lowercase hex digits for {self.path!r}")
        _check_int(self.size, "size")
        _check_int(self.mode, "mode", MAX_MODE)


@dataclass(frozen=True)
class DigestIndex:
    """Entries sorted by path with no duplicates."""

    entries: tuple[IndexEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple) or not all(isinstance(e, IndexEntry) for e in self.entries):
            raise DigestIndexError("entries must be a tuple of IndexEntry")
        paths = [entry.path for entry in self.entries]
        if any(a >= b for a, b in zip(paths, paths[1:])):
            raise DigestIndexError("entries must be sorted by path without duplicates")

    def by_path(self) -> dict[str, IndexEntry]:
        return {entry.path: entry for entry in self.entries}


@dataclass(frozen=True)
class ContentChange:
    """A path present in both indexes whose content changed."""

    path: str
    old_sha256: str
    new_sha256: str


@dataclass(frozen=True)
class ModeChange:
    """A path present in both indexes whose permission bits changed."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class Rename:
    """A removed file paired with an added file of identical content."""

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
    mode_changes: tuple[ModeChange, ...]
    renamed: tuple[Rename, ...]

    @property
    def is_clean(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changes or self.renamed)


def _check_patterns(ignore: Sequence[str]) -> tuple[str, ...]:
    if isinstance(ignore, str) or not isinstance(ignore, Sequence):
        raise DigestIndexError("ignore must be a sequence of glob strings")
    for pattern in ignore:
        if not isinstance(pattern, str) or not pattern.strip() or "\x00" in pattern:
            raise DigestIndexError(f"invalid ignore pattern: {pattern!r}")
    return tuple(ignore)


def is_ignored(path: str, ignore: Sequence[str]) -> bool:
    """Return whether ``path`` or any of its ancestor directories matches a glob."""
    _check_path(path)
    patterns = _check_patterns(ignore)
    parts = path.split("/")
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    return any(fnmatchcase(prefix, pattern) for prefix in prefixes for pattern in patterns)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: str | os.PathLike[str], ignore: Sequence[str] = ()) -> DigestIndex:
    """Index every regular file under ``root``; symlinks are never followed or indexed."""
    patterns = _check_patterns(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError("root must be an existing directory")
    entries = []
    try:
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            rel_dir = Path(dirpath).relative_to(base).as_posix()
            prefix = "" if rel_dir == "." else rel_dir + "/"
            dirnames[:] = sorted(d for d in dirnames if not is_ignored(prefix + d, patterns))
            for name in sorted(filenames):
                rel = prefix + name
                full = Path(dirpath, name)
                info = full.lstat()
                if not stat.S_ISREG(info.st_mode) or is_ignored(rel, patterns):
                    continue
                entries.append(IndexEntry(rel, _file_sha256(full), info.st_size, stat.S_IMODE(info.st_mode)))
    except OSError as exc:
        raise DigestIndexError(f"cannot read tree: {exc.strerror or exc}") from exc
    return DigestIndex(tuple(sorted(entries, key=lambda e: e.path)))


def index_from_records(records: Iterable[Mapping[str, object]]) -> DigestIndex:
    """Build an index from mappings with exactly the keys ``path``, ``sha256``, ``size``, ``mode``."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise DigestIndexError("records must be an iterable of mappings")
    entries: dict[str, IndexEntry] = {}
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DigestIndexError(f"record {position} is not a mapping")
        if set(record) != RECORD_KEYS:
            raise DigestIndexError(f"record {position} must have exactly the keys {sorted(RECORD_KEYS)}")
        entry = IndexEntry(record["path"], record["sha256"], record["size"], record["mode"])  # type: ignore[arg-type]
        if entry.path in entries:
            raise DigestIndexError(f"duplicate path: {entry.path!r}")
        entries[entry.path] = entry
    return DigestIndex(tuple(entries[path] for path in sorted(entries)))


def to_records(index: DigestIndex) -> list[dict[str, object]]:
    """Return the index as JSON-ready records in path order."""
    return [{"path": e.path, "sha256": e.sha256, "size": e.size, "mode": e.mode} for e in index.entries]


def canonical_text(index: DigestIndex) -> str:
    """Render one ``<sha256> <mode octal> <size> <path>`` line per entry."""
    return "".join(f"{e.sha256} {e.mode:04o} {e.size} {e.path}\n" for e in index.entries)


def index_digest(index: DigestIndex) -> str:
    """Return the SHA-256 of ``canonical_text(index)``, identifying the whole tree."""
    return hashlib.sha256(canonical_text(index).encode("utf-8")).hexdigest()


def diff_indexes(
    old: DigestIndex,
    new: DigestIndex,
    *,
    ignore: Sequence[str] = (),
    check_modes: bool = True,
    detect_renames: bool = True,
) -> IndexDiff:
    """Compare ``old`` to ``new``, skipping ignored paths in both."""
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("old and new must be DigestIndex instances")
    patterns = _check_patterns(ignore)
    before = {p: e for p, e in old.by_path().items() if not is_ignored(p, patterns)}
    after = {p: e for p, e in new.by_path().items() if not is_ignored(p, patterns)}

    modified = []
    mode_changes = []
    for path in sorted(before.keys() & after.keys()):
        a, b = before[path], after[path]
        if (a.sha256, a.size) != (b.sha256, b.size):
            modified.append(ContentChange(path, a.sha256, b.sha256))
        if check_modes and a.mode != b.mode:
            mode_changes.append(ModeChange(path, a.mode, b.mode))

    removed = sorted(before.keys() - after.keys())
    added = sorted(after.keys() - before.keys())
    renamed = []
    if detect_renames:
        candidates: dict[tuple[str, int], list[str]] = {}
        for path in added:
            candidates.setdefault((after[path].sha256, after[path].size), []).append(path)
        for old_path in list(removed):
            pool = candidates.get((before[old_path].sha256, before[old_path].size))
            if not pool:
                continue
            new_path = pool.pop(0)
            removed.remove(old_path)
            added.remove(new_path)
            renamed.append(
                Rename(old_path, new_path, before[old_path].sha256, before[old_path].mode, after[new_path].mode)
            )

    return IndexDiff(tuple(added), tuple(removed), tuple(modified), tuple(mode_changes), tuple(renamed))
