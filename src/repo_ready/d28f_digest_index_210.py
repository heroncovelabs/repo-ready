"""Build and diff canonical SHA-256 file indexes (variant d28f-210).

``build_index`` walks a directory tree and records, for every regular file, its
POSIX relative path, SHA-256 digest, size and permission bits.  Paths matching
an ignore glob (or living under a directory that matches one) are skipped, and
symbolic links are never followed or recorded.

``index_from_records`` validates externally supplied records (for example a
previously saved index) and ``to_records`` turns an index back into plain
dictionaries, so an index survives a JSON round trip unchanged.

``diff_indexes`` compares two indexes and reports added, removed and modified
paths, permission changes, and renames: a removed path and an added path with
the same digest and size are paired as a rename.  When several candidates share
a digest they are paired in sorted path order, so results are deterministic.
A permission change across a rename is reported under the new path.

Invalid input raises ``DigestIndexError``.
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

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_RECORD_KEYS = frozenset({"path", "sha256", "size", "mode"})


class DigestIndexError(ValueError):
    """Raised for invalid paths, records, patterns or unreadable trees."""


def _require_int(name: str, value: object, low: int, high: int | None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DigestIndexError(f"{name} must be an int, got {type(value).__name__}")
    if value < low or (high is not None and value > high):
        raise DigestIndexError(f"{name} out of range: {value}")
    return value


def validate_path(path: object) -> str:
    """Return ``path`` if it is a normalized, relative POSIX path."""
    if not isinstance(path, str):
        raise DigestIndexError(f"path must be a str, got {type(path).__name__}")
    if not path:
        raise DigestIndexError("path must not be empty")
    if "\\" in path or "\x00" in path:
        raise DigestIndexError(f"path contains a forbidden character: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"path is not normalized: {path!r}")
    return path


@dataclass(frozen=True, order=True)
class IndexEntry:
    """Digest, size and permission bits of one regular file."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        validate_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(
                f"sha256 must be 64 lowercase hex digits for {self.path!r}"
            )
        _require_int("size", self.size, 0, None)
        _require_int("mode", self.mode, 0, MAX_MODE)


@dataclass(frozen=True)
class DigestIndex:
    """Entries with unique paths, kept sorted by path."""

    entries: tuple[IndexEntry, ...] = ()

    def __post_init__(self) -> None:
        entries = tuple(self.entries)
        for entry in entries:
            if not isinstance(entry, IndexEntry):
                raise DigestIndexError(
                    f"entries must be IndexEntry, got {type(entry).__name__}"
                )
        ordered = tuple(sorted(entries, key=lambda entry: entry.path))
        for previous, current in zip(ordered, ordered[1:]):
            if previous.path == current.path:
                raise DigestIndexError(f"duplicate path: {current.path!r}")
        object.__setattr__(self, "entries", ordered)

    @property
    def paths(self) -> tuple[str, ...]:
        """Indexed paths in sorted order."""
        return tuple(entry.path for entry in self.entries)

    def get(self, path: str) -> IndexEntry | None:
        """Return the entry for ``path``, or ``None`` if it is not indexed."""
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None


@dataclass(frozen=True)
class ModeChange:
    """Permission bits of one path that differ between two indexes."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class Rename:
    """A removed path whose exact content reappears under a new path."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Every difference between two indexes, each tuple sorted by path."""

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


def _validate_patterns(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, str):
        raise DigestIndexError("ignore must be an iterable of patterns, not a str")
    patterns = tuple(ignore)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern:
            raise DigestIndexError(f"ignore pattern must be a non-empty str: {pattern!r}")
    return patterns


def is_ignored(path: str, ignore: Iterable[str]) -> bool:
    """True if ``path`` or any of its parent directories matches a pattern."""
    validate_path(path)
    patterns = _validate_patterns(ignore)
    parts = path.split("/")
    candidates = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    candidates.append(parts[-1])
    return any(
        fnmatchcase(candidate, pattern)
        for pattern in patterns
        for candidate in candidates
    )


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> DigestIndex:
    """Index every regular file under ``root`` that no ignore glob matches.

    A pattern matches the full relative path, any parent directory path, or
    the file's base name, so ``"*.pyc"`` and ``"build"`` both work as expected.
    Matching follows ``fnmatch`` rules, so ``*`` also matches ``/``.
    """
    patterns = _validate_patterns(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not a directory: {str(base)!r}")
    entries: list[IndexEntry] = []

    def _raise(error: OSError) -> None:
        raise error

    try:
        for dirpath, dirnames, filenames in os.walk(base, onerror=_raise):
            current = Path(dirpath)
            prefix = current.relative_to(base).as_posix()
            prefix = "" if prefix == "." else prefix + "/"
            dirnames[:] = sorted(
                name for name in dirnames if not is_ignored(prefix + name, patterns)
            )
            for name in sorted(filenames):
                relative = prefix + name
                if is_ignored(relative, patterns):
                    continue
                full = current / name
                info = full.lstat()
                if not stat.S_ISREG(info.st_mode):
                    continue
                entries.append(
                    IndexEntry(
                        path=relative,
                        sha256=_hash_file(full),
                        size=info.st_size,
                        mode=stat.S_IMODE(info.st_mode),
                    )
                )
    except OSError as exc:
        raise DigestIndexError(f"cannot read tree under {str(base)!r}") from exc
    return DigestIndex(tuple(entries))


def index_from_records(records: Iterable[Mapping[str, object]]) -> DigestIndex:
    """Build an index from mappings with exactly ``path/sha256/size/mode`` keys."""
    if isinstance(records, (str, bytes, Mapping)):
        raise DigestIndexError("records must be an iterable of mappings")
    entries: list[IndexEntry] = []
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DigestIndexError(f"record {position} is not a mapping")
        keys = set(record)
        if keys != _RECORD_KEYS:
            missing = sorted(_RECORD_KEYS - keys)
            extra = sorted(str(key) for key in keys - _RECORD_KEYS)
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


def to_records(index: DigestIndex) -> list[dict[str, object]]:
    """Return the index as plain dictionaries, sorted by path."""
    return [
        {"path": e.path, "sha256": e.sha256, "size": e.size, "mode": e.mode}
        for e in index.entries
    ]


def diff_indexes(
    old: DigestIndex,
    new: DigestIndex,
    *,
    check_modes: bool = True,
    pair_renames: bool = True,
) -> IndexDiff:
    """Compare two indexes; see the module docstring for the pairing rules."""
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("old and new must both be DigestIndex instances")
    old_by_path = {entry.path: entry for entry in old.entries}
    new_by_path = {entry.path: entry for entry in new.entries}

    removed = sorted(old_by_path.keys() - new_by_path.keys())
    added = sorted(new_by_path.keys() - old_by_path.keys())
    modified: list[str] = []
    mode_changed: list[ModeChange] = []
    for path in sorted(old_by_path.keys() & new_by_path.keys()):
        before, after = old_by_path[path], new_by_path[path]
        if (before.sha256, before.size) != (after.sha256, after.size):
            modified.append(path)
        if check_modes and before.mode != after.mode:
            mode_changed.append(ModeChange(path, before.mode, after.mode))

    renamed: list[Rename] = []
    if pair_renames:
        candidates: dict[tuple[str, int], list[str]] = {}
        for path in added:
            entry = new_by_path[path]
            candidates.setdefault((entry.sha256, entry.size), []).append(path)
        unpaired_removed: list[str] = []
        for path in removed:
            entry = old_by_path[path]
            targets = candidates.get((entry.sha256, entry.size))
            if targets:
                target = new_by_path[targets.pop(0)]
                renamed.append(Rename(path, target.path, entry.sha256))
                if check_modes and entry.mode != target.mode:
                    mode_changed.append(ModeChange(target.path, entry.mode, target.mode))
            else:
                unpaired_removed.append(path)
        paired_targets = {rename.new_path for rename in renamed}
        added = [path for path in added if path not in paired_targets]
        removed = unpaired_removed

    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(sorted(mode_changed, key=lambda change: change.path)),
        renamed=tuple(renamed),
    )
