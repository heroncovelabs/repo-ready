"""Build and diff canonical SHA-256 file indexes (variant d28f-100).

An index records, for every regular file under a root, its POSIX relative
path, the SHA-256 digest of its contents, its size in bytes, and its
permission bits.  Indexes are built from a directory with ``build_index`` or
from plain mapping records with ``index_from_records``; both honour ignore
globs.  Entries are always sorted by path, so ``DigestIndex.canonical`` and
``DigestIndex.digest`` are identical for identical inputs.

``diff_indexes`` compares two indexes and reports added, removed, and
modified files, permission changes (unless ``check_mode=False``), and renames:
a removed file and an added file with the same digest and size are paired as a
rename.  When several files share a digest, removed and added paths are paired
in sorted order.  Invalid input raises ``DigestIndexError``.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

RECORD_KEYS = frozenset({"path", "sha256", "size", "mode"})
MAX_MODE = 0o7777

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_CHUNK_SIZE = 1 << 16


class DigestIndexError(ValueError):
    """Raised when an index, record, path, or ignore pattern is invalid."""


def _check_int(value: object, name: str, maximum: int | None = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise DigestIndexError(f"{name} must be an int")
    if value < 0 or (maximum is not None and value > maximum):
        raise DigestIndexError(f"{name} is out of range: {value}")
    return value


def validate_path(path: object) -> str:
    """Return ``path`` if it is a normalised POSIX relative file path."""
    if not isinstance(path, str):
        raise DigestIndexError("path must be a string")
    if not path:
        raise DigestIndexError("path must not be empty")
    if any(ord(ch) < 0x20 or ch in "\x7f\\" for ch in path):
        raise DigestIndexError(f"path contains a control character or backslash: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"path is not normalised: {path!r}")
    return path


def validate_patterns(patterns: Iterable[str]) -> tuple[str, ...]:
    """Return ignore globs as a tuple, rejecting empty or absolute patterns."""
    if isinstance(patterns, str):
        raise DigestIndexError("ignore must be an iterable of patterns, not a string")
    result = tuple(patterns)
    for pattern in result:
        if not isinstance(pattern, str) or not pattern.strip():
            raise DigestIndexError("ignore patterns must be non-empty strings")
        if pattern.startswith("/"):
            raise DigestIndexError(f"ignore pattern must be relative: {pattern!r}")
    return result


def is_ignored(path: str, patterns: Iterable[str]) -> bool:
    """True when ``path`` or one of its parent directories matches a glob.

    Patterns without ``/`` also match any single path component, so ``build``
    ignores ``build/out.o`` and ``src/build/out.o``.
    """
    parts = validate_path(path).split("/")
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    for pattern in validate_patterns(patterns):
        candidates = parts if "/" not in pattern else prefixes
        if any(fnmatchcase(candidate, pattern) for candidate in candidates):
            return True
    return False


@dataclass(frozen=True)
class IndexEntry:
    """One file in an index."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        validate_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(f"sha256 must be 64 lowercase hex digits for {self.path!r}")
        _check_int(self.size, f"size of {self.path!r}")
        _check_int(self.mode, f"mode of {self.path!r}", MAX_MODE)

    @property
    def canonical(self) -> str:
        """The entry's canonical line, without a trailing newline."""
        return f"{self.sha256} {self.mode:04o} {self.size} {self.path}"


@dataclass(frozen=True)
class DigestIndex:
    """A path-sorted collection of entries with unique paths."""

    entries: tuple[IndexEntry, ...]

    def __post_init__(self) -> None:
        entries = tuple(self.entries)
        for entry in entries:
            if not isinstance(entry, IndexEntry):
                raise DigestIndexError("entries must be IndexEntry instances")
        entries = tuple(sorted(entries, key=lambda entry: entry.path))
        for first, second in zip(entries, entries[1:]):
            if first.path == second.path:
                raise DigestIndexError(f"duplicate path: {first.path!r}")
        object.__setattr__(self, "entries", entries)

    @property
    def paths(self) -> tuple[str, ...]:
        return tuple(entry.path for entry in self.entries)

    @property
    def canonical(self) -> str:
        """One line per entry, each newline-terminated; empty for no entries."""
        return "".join(entry.canonical + "\n" for entry in self.entries)

    @property
    def digest(self) -> str:
        """SHA-256 of the canonical text, identifying the whole index."""
        return hashlib.sha256(self.canonical.encode("utf-8")).hexdigest()

    def get(self, path: str) -> IndexEntry | None:
        return next((entry for entry in self.entries if entry.path == path), None)


def index_from_records(
    records: Iterable[Mapping[str, object]], *, ignore: Iterable[str] = ()
) -> DigestIndex:
    """Build an index from mappings with exactly the keys in ``RECORD_KEYS``."""
    if isinstance(records, (str, bytes, Mapping)):
        raise DigestIndexError("records must be an iterable of mappings")
    patterns = validate_patterns(ignore)
    entries = []
    for number, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DigestIndexError(f"record {number} is not a mapping")
        keys = set(record)
        if keys != RECORD_KEYS:
            missing = sorted(RECORD_KEYS - keys, key=str)
            extra = sorted(keys - RECORD_KEYS, key=str)
            raise DigestIndexError(f"record {number} has missing keys {missing} or extra keys {extra}")
        try:
            entry = IndexEntry(record["path"], record["sha256"], record["size"], record["mode"])
        except DigestIndexError as exc:
            raise DigestIndexError(f"record {number}: {exc}") from None
        if not is_ignored(entry.path, patterns):
            entries.append(entry)
    return DigestIndex(tuple(entries))


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: str | os.PathLike[str], *, ignore: Iterable[str] = ()) -> DigestIndex:
    """Index every regular file under ``root``; symlinks are not followed."""
    patterns = validate_patterns(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError("root is not a directory")
    entries = []
    for dirpath, dirnames, filenames in os.walk(base):
        current = Path(dirpath)
        rel_dir = current.relative_to(base).as_posix()
        prefix = "" if rel_dir == "." else rel_dir + "/"
        dirnames[:] = sorted(name for name in dirnames if not is_ignored(prefix + name, patterns))
        for name in sorted(filenames):
            rel = prefix + name
            if is_ignored(rel, patterns):
                continue
            full = current / name
            info = full.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            entries.append(IndexEntry(rel, _hash_file(full), info.st_size, stat.S_IMODE(info.st_mode)))
    return DigestIndex(tuple(entries))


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
    """Differences between two indexes; every tuple is sorted by path."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changes: tuple[ModeChange, ...]
    renames: tuple[Rename, ...]

    @property
    def identical(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changes or self.renames)


def diff_indexes(old: DigestIndex, new: DigestIndex, *, check_mode: bool = True) -> IndexDiff:
    """Compare ``old`` to ``new``, pairing same-content add/remove as renames."""
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("old and new must be DigestIndex instances")
    if not isinstance(check_mode, bool):
        raise DigestIndexError("check_mode must be a bool")
    old_map = {entry.path: entry for entry in old.entries}
    new_map = {entry.path: entry for entry in new.entries}

    modified = []
    mode_changes = []
    for path in sorted(old_map.keys() & new_map.keys()):
        before, after = old_map[path], new_map[path]
        if (before.sha256, before.size) != (after.sha256, after.size):
            modified.append(path)
        if check_mode and before.mode != after.mode:
            mode_changes.append(ModeChange(path, before.mode, after.mode))

    removed = sorted(old_map.keys() - new_map.keys())
    added = sorted(new_map.keys() - old_map.keys())
    candidates: dict[tuple[str, int], list[str]] = {}
    for path in added:
        entry = new_map[path]
        candidates.setdefault((entry.sha256, entry.size), []).append(path)

    renames = []
    for path in removed:
        entry = old_map[path]
        pool = candidates.get((entry.sha256, entry.size))
        if pool:
            renames.append(Rename(path, pool.pop(0), entry.sha256))
    renamed_old = {rename.old_path for rename in renames}
    renamed_new = {rename.new_path for rename in renames}

    return IndexDiff(
        added=tuple(path for path in added if path not in renamed_new),
        removed=tuple(path for path in removed if path not in renamed_old),
        modified=tuple(modified),
        mode_changes=tuple(mode_changes),
        renames=tuple(renames),
    )
