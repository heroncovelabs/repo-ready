"""Build and diff canonical SHA-256 file indexes (variant d28f-150).

A ``DigestIndex`` maps relative POSIX paths to the SHA-256 digest, size and
permission bits of a regular file.  Indexes come either from walking a
directory with ``build_index`` (honouring ignore globs) or from plain records
via ``index_from_records``.  ``diff_indexes`` compares two indexes and pairs a
removed path with an added path holding identical content as a rename.

Ignore globs use ``fnmatch`` case-sensitive matching.  A pattern without ``/``
is matched against every path component (so ``"*.pyc"`` or ``"build"`` work at
any depth); a pattern containing ``/`` is matched against the full relative
path and each of its ancestor directories.

Everything is sorted so identical inputs always yield identical results, and
every malformed input raises ``DigestIndexError``.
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

MAX_MODE = 0o7777
RECORD_KEYS = frozenset({"path", "sha256", "size", "mode"})

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class DigestIndexError(ValueError):
    """Raised for malformed paths, records, globs or unreadable roots."""


def _require_int(name: str, value: object, upper: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DigestIndexError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0 or (upper is not None and value > upper):
        raise DigestIndexError(f"{name} out of range: {value}")
    return value


def validate_path(path: object) -> str:
    """Return ``path`` if it is a normalised relative POSIX path, else raise."""
    if not isinstance(path, str):
        raise DigestIndexError(f"path must be a str, got {type(path).__name__}")
    if not path:
        raise DigestIndexError("path must not be empty")
    if any(ch in path for ch in ("\\", "\x00", "\n", "\r")):
        raise DigestIndexError(f"path contains a forbidden character: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"path is not normalised: {path!r}")
    return path


def _validate_globs(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, str):
        raise DigestIndexError("ignore must be an iterable of globs, not a str")
    globs = tuple(ignore)
    for glob in globs:
        if not isinstance(glob, str) or not glob:
            raise DigestIndexError(f"ignore glob must be a non-empty str: {glob!r}")
    return globs


def is_ignored(path: str, ignore: Iterable[str]) -> bool:
    """Return True when ``path`` or one of its ancestors matches a glob."""
    validate_path(path)
    globs = _validate_globs(ignore)
    parts = path.split("/")
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    for glob in globs:
        candidates = prefixes if "/" in glob else parts
        if any(fnmatchcase(candidate, glob) for candidate in candidates):
            return True
    return False


@dataclass(frozen=True, order=True)
class IndexEntry:
    """One regular file: relative path, content digest, size and mode bits."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        validate_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(
                f"sha256 must be 64 lowercase hex chars for {self.path!r}"
            )
        _require_int("size", self.size)
        _require_int("mode", self.mode, MAX_MODE)


@dataclass(frozen=True)
class DigestIndex:
    """Entries sorted by path with no duplicate paths."""

    entries: tuple[IndexEntry, ...]

    def __post_init__(self) -> None:
        entries = tuple(self.entries)
        for entry in entries:
            if not isinstance(entry, IndexEntry):
                raise DigestIndexError(
                    f"entries must be IndexEntry, got {type(entry).__name__}"
                )
        entries = tuple(sorted(entries))
        for previous, current in zip(entries, entries[1:]):
            if previous.path == current.path:
                raise DigestIndexError(f"duplicate path: {current.path!r}")
        object.__setattr__(self, "entries", entries)

    def paths(self) -> tuple[str, ...]:
        return tuple(entry.path for entry in self.entries)

    def get(self, path: str) -> IndexEntry | None:
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None

    def canonical(self) -> str:
        """One ``<sha256> <mode> <size> <path>`` line per entry, sorted by path."""
        return "".join(
            f"{e.sha256} {e.mode:04o} {e.size} {e.path}\n" for e in self.entries
        )

    def digest(self) -> str:
        """SHA-256 of ``canonical()``; equal indexes share the same digest."""
        return hashlib.sha256(self.canonical().encode("utf-8")).hexdigest()


def index_from_records(records: Iterable[Mapping[str, object]]) -> DigestIndex:
    """Build an index from mappings with exactly the keys in ``RECORD_KEYS``."""
    entries = []
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DigestIndexError(f"record {position} must be a mapping")
        keys = set(record)
        if keys != RECORD_KEYS:
            missing = sorted(RECORD_KEYS - keys)
            extra = sorted(map(str, keys - RECORD_KEYS))
            raise DigestIndexError(
                f"record {position} has missing keys {missing} and extra keys {extra}"
            )
        entries.append(
            IndexEntry(
                path=record["path"],  # type: ignore[arg-type]
                sha256=record["sha256"],  # type: ignore[arg-type]
                size=record["size"],  # type: ignore[arg-type]
                mode=record["mode"],  # type: ignore[arg-type]
            )
        )
    return DigestIndex(tuple(entries))


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> DigestIndex:
    """Index every regular file under ``root`` not matched by ``ignore``.

    Symlinks and special files are skipped; ignored directories are pruned.
    """
    globs = _validate_globs(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError("root is not a directory")
    entries = []
    try:
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            rel_dir = Path(dirpath).relative_to(base).as_posix()
            prefix = "" if rel_dir == "." else rel_dir + "/"
            dirnames[:] = sorted(
                name for name in dirnames if not is_ignored(prefix + name, globs)
            )
            for name in sorted(filenames):
                rel_path = prefix + name
                if is_ignored(rel_path, globs):
                    continue
                full = Path(dirpath, name)
                info = full.lstat()
                if not stat.S_ISREG(info.st_mode):
                    continue
                entries.append(
                    IndexEntry(
                        path=rel_path,
                        sha256=_hash_file(full),
                        size=info.st_size,
                        mode=stat.S_IMODE(info.st_mode),
                    )
                )
    except OSError as exc:
        raise DigestIndexError(f"cannot read file under root: {exc.strerror}") from exc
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
    mode_changed: bool


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted.

    ``modified`` lists paths whose content changed; ``mode_changes`` lists
    paths whose content is unchanged but whose mode bits differ.
    """

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changes: tuple[ModeChange, ...]
    renames: tuple[Rename, ...]

    @property
    def is_empty(self) -> bool:
        return not (
            self.added or self.removed or self.modified or self.mode_changes or self.renames
        )


def diff_indexes(
    old: DigestIndex,
    new: DigestIndex,
    *,
    check_mode: bool = True,
    detect_renames: bool = True,
) -> IndexDiff:
    """Compare ``old`` to ``new``.

    With ``detect_renames``, removed and added paths sharing a digest and size
    are paired in sorted path order; leftovers stay added/removed.  With
    ``check_mode`` false, mode bits are ignored entirely.
    """
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("old and new must be DigestIndex instances")
    old_map = {entry.path: entry for entry in old.entries}
    new_map = {entry.path: entry for entry in new.entries}

    modified = []
    mode_changes = []
    for path in sorted(old_map.keys() & new_map.keys()):
        before, after = old_map[path], new_map[path]
        if (before.sha256, before.size) != (after.sha256, after.size):
            modified.append(path)
        elif check_mode and before.mode != after.mode:
            mode_changes.append(ModeChange(path, before.mode, after.mode))

    removed = sorted(old_map.keys() - new_map.keys())
    added = sorted(new_map.keys() - old_map.keys())
    renames = []
    if detect_renames:
        candidates: dict[tuple[str, int], list[str]] = {}
        for path in added:
            entry = new_map[path]
            candidates.setdefault((entry.sha256, entry.size), []).append(path)
        unmatched_removed = []
        for path in removed:
            before = old_map[path]
            pool = candidates.get((before.sha256, before.size))
            if not pool:
                unmatched_removed.append(path)
                continue
            after = new_map[pool.pop(0)]
            renames.append(
                Rename(
                    old_path=path,
                    new_path=after.path,
                    sha256=before.sha256,
                    mode_changed=check_mode and before.mode != after.mode,
                )
            )
        paired = {rename.new_path for rename in renames}
        added = [path for path in added if path not in paired]
        removed = unmatched_removed

    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changes=tuple(mode_changes),
        renames=tuple(renames),
    )
