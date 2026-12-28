"""Build and diff canonical SHA-256 file indexes (variant d28f-230).

An index maps canonical POSIX relative paths to the SHA-256 digest, size and
permission bits of a regular file. Indexes are always sorted by path, so their
rendering and any diff between two of them is deterministic.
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

__all__ = [
    "ContentChange",
    "DigestIndex",
    "DigestIndexError",
    "IndexDiff",
    "IndexEntry",
    "ModeChange",
    "Rename",
    "build_index",
    "diff_indexes",
    "index_from_records",
    "render_index",
]

MAX_MODE = 0o7777
_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_RECORD_KEYS = frozenset({"path", "sha256", "size", "mode"})


class DigestIndexError(ValueError):
    """Raised for invalid paths, records, patterns or index inputs."""


@dataclass(frozen=True)
class IndexEntry:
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
            raise DigestIndexError(f"{self.path}: mode must be an integer in 0..0o7777")


@dataclass(frozen=True)
class DigestIndex:
    entries: tuple[IndexEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple) or not all(
            isinstance(entry, IndexEntry) for entry in self.entries
        ):
            raise DigestIndexError("entries must be a tuple of IndexEntry")
        paths = [entry.path for entry in self.entries]
        if paths != sorted(paths):
            raise DigestIndexError("entries must be sorted by path")
        for previous, current in zip(paths, paths[1:]):
            if previous == current:
                raise DigestIndexError(f"duplicate path: {current}")

    def paths(self) -> tuple[str, ...]:
        return tuple(entry.path for entry in self.entries)

    def get(self, path: str) -> IndexEntry | None:
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None


@dataclass(frozen=True)
class ContentChange:
    path: str
    old_sha256: str
    new_sha256: str


@dataclass(frozen=True)
class ModeChange:
    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class Rename:
    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[ContentChange, ...]
    mode_changes: tuple[ModeChange, ...]
    renamed: tuple[Rename, ...]

    @property
    def identical(self) -> bool:
        return not (
            self.added or self.removed or self.changed or self.mode_changes or self.renamed
        )


def index_from_records(records: Iterable[Mapping[str, object]]) -> DigestIndex:
    """Build an index from mappings with exactly ``path``, ``sha256``, ``size`` and ``mode``."""
    if isinstance(records, (str, bytes, Mapping)):
        raise DigestIndexError("records must be an iterable of mappings")
    entries: dict[str, IndexEntry] = {}
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DigestIndexError(f"record {position} is not a mapping")
        keys = set(record)
        if keys != _RECORD_KEYS:
            missing = sorted(_RECORD_KEYS - keys, key=str)
            extra = sorted(keys - _RECORD_KEYS, key=str)
            raise DigestIndexError(
                f"record {position} has missing keys {missing} and unexpected keys {extra}"
            )
        entry = IndexEntry(
            path=record["path"],  # type: ignore[arg-type]
            sha256=record["sha256"],  # type: ignore[arg-type]
            size=record["size"],  # type: ignore[arg-type]
            mode=record["mode"],  # type: ignore[arg-type]
        )
        if entry.path in entries:
            raise DigestIndexError(f"duplicate path: {entry.path}")
        entries[entry.path] = entry
    return DigestIndex(tuple(entries[path] for path in sorted(entries)))


def build_index(root: str | Path, ignore: Sequence[str] = ()) -> DigestIndex:
    """Hash every regular file under ``root``, skipping paths matched by ``ignore``.

    Patterns are matched case-sensitively with :func:`fnmatch.fnmatchcase`
    against the relative POSIX path of each file and of each of its parent
    directories, so ``build`` excludes everything below ``build/``. Symlinks and
    other non-regular files are not indexed.
    """
    patterns = _validate_patterns(ignore)
    if not isinstance(root, (str, Path)):
        raise DigestIndexError("root must be a path")
    root = Path(root)
    if not root.is_dir():
        raise DigestIndexError("root is not a directory")
    entries: list[IndexEntry] = []
    for directory, dirnames, filenames in os.walk(root):
        base = Path(directory).relative_to(root).as_posix()
        prefix = "" if base == "." else base + "/"
        dirnames[:] = [d for d in dirnames if not _ignored(prefix + d, patterns)]
        for name in filenames:
            relative = prefix + name
            if _ignored(relative, patterns):
                continue
            full = Path(directory, name)
            info = full.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            entries.append(
                IndexEntry(relative, _hash_file(full), info.st_size, stat.S_IMODE(info.st_mode))
            )
    entries.sort(key=lambda entry: entry.path)
    return DigestIndex(tuple(entries))


def render_index(index: DigestIndex) -> str:
    """Render the canonical text form: ``<sha256> <mode> <size> <path>`` per line."""
    if not isinstance(index, DigestIndex):
        raise DigestIndexError("index must be a DigestIndex")
    return "".join(
        f"{entry.sha256} {entry.mode:04o} {entry.size} {entry.path}\n" for entry in index.entries
    )


def diff_indexes(
    old: DigestIndex,
    new: DigestIndex,
    *,
    check_modes: bool = True,
    detect_renames: bool = True,
) -> IndexDiff:
    """Compare two indexes.

    A removed path and an added path with the same digest and size (and the
    same mode when ``check_modes``) are paired as a rename. When several
    candidates share a digest they are paired in sorted path order.
    """
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("old and new must be DigestIndex instances")
    if not isinstance(check_modes, bool) or not isinstance(detect_renames, bool):
        raise DigestIndexError("check_modes and detect_renames must be booleans")
    old_by_path = {entry.path: entry for entry in old.entries}
    new_by_path = {entry.path: entry for entry in new.entries}

    changed: list[ContentChange] = []
    mode_changes: list[ModeChange] = []
    for path in sorted(old_by_path.keys() & new_by_path.keys()):
        before, after = old_by_path[path], new_by_path[path]
        if before.sha256 != after.sha256 or before.size != after.size:
            changed.append(ContentChange(path, before.sha256, after.sha256))
        if check_modes and before.mode != after.mode:
            mode_changes.append(ModeChange(path, before.mode, after.mode))

    removed = sorted(old_by_path.keys() - new_by_path.keys())
    added = sorted(new_by_path.keys() - old_by_path.keys())
    renamed: list[Rename] = []
    if detect_renames:
        renamed = _pair_renames(
            [old_by_path[path] for path in removed],
            [new_by_path[path] for path in added],
            check_modes,
        )
        paired_old = {rename.old_path for rename in renamed}
        paired_new = {rename.new_path for rename in renamed}
        removed = [path for path in removed if path not in paired_old]
        added = [path for path in added if path not in paired_new]

    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        changed=tuple(changed),
        mode_changes=tuple(mode_changes),
        renamed=tuple(sorted(renamed, key=lambda r: (r.old_path, r.new_path))),
    )


def _pair_renames(
    removed: list[IndexEntry], added: list[IndexEntry], check_modes: bool
) -> list[Rename]:
    def key(entry: IndexEntry) -> tuple[str, int, int]:
        return (entry.sha256, entry.size, entry.mode if check_modes else 0)

    candidates: dict[tuple[str, int, int], list[IndexEntry]] = {}
    for entry in added:
        candidates.setdefault(key(entry), []).append(entry)
    renames: list[Rename] = []
    for entry in removed:
        pool = candidates.get(key(entry))
        if pool:
            target = pool.pop(0)
            renames.append(Rename(entry.path, target.path, entry.sha256))
    return renames


def _validate_path(path: object) -> None:
    if not isinstance(path, str) or not path:
        raise DigestIndexError("path must be a non-empty string")
    if path.startswith("/") or "\\" in path or "\x00" in path:
        raise DigestIndexError(f"path is not a canonical relative POSIX path: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"path is not a canonical relative POSIX path: {path!r}")


def _validate_patterns(ignore: Sequence[str]) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Sequence):
        raise DigestIndexError("ignore must be a sequence of glob strings")
    for pattern in ignore:
        if not isinstance(pattern, str) or not pattern:
            raise DigestIndexError("ignore patterns must be non-empty strings")
    return tuple(ignore)


def _ignored(relative: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatchcase(relative, pattern) for pattern in patterns)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
