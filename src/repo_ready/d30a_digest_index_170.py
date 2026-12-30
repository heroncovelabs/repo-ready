"""Build and diff canonical SHA-256 file indexes (variant d30a-170).

An index is a tuple of ``IndexEntry`` records sorted by path, one per regular
file under a directory.  ``build_index`` walks a directory tree, skipping
paths that match any ignore glob, and records each file's SHA-256 digest,
size, and permission bits.  ``render_index`` and ``parse_index`` convert an
index to and from its canonical text form, one line per entry::

    <sha256> <mode as 4 octal digits> <size> <path>\\n

``diff_indexes`` compares two indexes and reports added, removed, modified,
mode-changed, and renamed paths.  A rename pairs a removed path with an added
path holding the same digest (and, when modes are checked, the same mode);
candidates are paired in sorted path order so results are deterministic.

Invalid input of any kind raises ``DigestIndexError``.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

MAX_MODE = 0o7777

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_LINE_RE = re.compile(r"([0-9a-f]{64}) ([0-7]{4}) (0|[1-9][0-9]*) (.+)")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class DigestIndexError(ValueError):
    """Raised when an index, entry, ignore glob, or root directory is invalid."""


def _validate_path(path: object) -> None:
    if not isinstance(path, str) or not path:
        raise DigestIndexError("path must be a non-empty string")
    if _CONTROL_RE.search(path):
        raise DigestIndexError(f"path contains control characters: {path!r}")
    if "\\" in path:
        raise DigestIndexError(f"path must use '/' separators: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    for part in path.split("/"):
        if part in ("", ".", ".."):
            raise DigestIndexError(f"path has an empty, '.' or '..' segment: {path!r}")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class IndexEntry:
    """One regular file: relative POSIX path, SHA-256 hex digest, size, mode bits."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(f"sha256 must be 64 lowercase hex digits for {self.path!r}")
        if not _is_int(self.size) or self.size < 0:
            raise DigestIndexError(f"size must be a non-negative int for {self.path!r}")
        if not _is_int(self.mode) or not 0 <= self.mode <= MAX_MODE:
            raise DigestIndexError(f"mode must be an int in 0..0o7777 for {self.path!r}")


@dataclass(frozen=True)
class ModeChange:
    """A path present in both indexes whose permission bits differ."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class Rename:
    """A removed path paired with an added path holding identical content."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every field is sorted by path."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changes: tuple[ModeChange, ...]
    renamed: tuple[Rename, ...]

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changes or self.renamed)


def _validate_ignore(ignore: object) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise DigestIndexError("ignore must be a sequence of glob strings")
    patterns = tuple(ignore)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern:
            raise DigestIndexError("ignore globs must be non-empty strings")
        if _CONTROL_RE.search(pattern):
            raise DigestIndexError(f"ignore glob contains control characters: {pattern!r}")
    return patterns


def _is_ignored(rel_path: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(rel_path, pattern) for pattern in patterns)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: str | os.PathLike[str], ignore: Sequence[str] = ()) -> tuple[IndexEntry, ...]:
    """Index every regular file under ``root`` that no ignore glob matches.

    Globs are matched case-sensitively against the ``/``-separated path
    relative to ``root`` (``*`` also matches ``/``).  A directory whose path
    matches a glob is skipped entirely.  Symlinks and other non-regular files
    are never followed or indexed.
    """
    patterns = _validate_ignore(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not a directory: {str(base)!r}")

    entries: list[IndexEntry] = []
    for dirpath, dirnames, filenames in os.walk(base):
        current = Path(dirpath)
        rel_dir = current.relative_to(base).as_posix()
        prefix = "" if rel_dir == "." else rel_dir + "/"
        dirnames[:] = [name for name in dirnames if not _is_ignored(prefix + name, patterns)]
        for name in filenames:
            rel_path = prefix + name
            if _is_ignored(rel_path, patterns):
                continue
            full = current / name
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
    entries.sort(key=lambda entry: entry.path)
    return tuple(entries)


def _index_by_path(entries: Iterable[IndexEntry], label: str) -> dict[str, IndexEntry]:
    by_path: dict[str, IndexEntry] = {}
    for entry in entries:
        if not isinstance(entry, IndexEntry):
            raise DigestIndexError(f"{label} must contain only IndexEntry records")
        if entry.path in by_path:
            raise DigestIndexError(f"{label} has duplicate path: {entry.path!r}")
        by_path[entry.path] = entry
    return by_path


def render_index(entries: Iterable[IndexEntry]) -> str:
    """Return the canonical text form of ``entries``, sorted by path."""
    by_path = _index_by_path(entries, "entries")
    return "".join(
        f"{entry.sha256} {entry.mode:04o} {entry.size} {entry.path}\n"
        for entry in sorted(by_path.values(), key=lambda entry: entry.path)
    )


def parse_index(text: str) -> tuple[IndexEntry, ...]:
    """Parse canonical index text; lines must be well formed and strictly sorted."""
    if not isinstance(text, str):
        raise DigestIndexError("index text must be a string")
    if not text:
        return ()
    if not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")

    entries: list[IndexEntry] = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"malformed index line {number}")
        sha256, mode, size, path = match.groups()
        entry = IndexEntry(path=path, sha256=sha256, size=int(size), mode=int(mode, 8))
        if entries and entry.path <= entries[-1].path:
            raise DigestIndexError(f"index line {number} is duplicate or out of order: {path!r}")
        entries.append(entry)
    return tuple(entries)


def diff_indexes(
    old: Iterable[IndexEntry],
    new: Iterable[IndexEntry],
    *,
    check_mode: bool = True,
) -> IndexDiff:
    """Compare two indexes, pairing removed and added paths as renames.

    With ``check_mode`` false, permission bits are ignored both for
    ``mode_changes`` and for rename pairing.
    """
    if not isinstance(check_mode, bool):
        raise DigestIndexError("check_mode must be a bool")
    old_by_path = _index_by_path(old, "old index")
    new_by_path = _index_by_path(new, "new index")

    modified: list[str] = []
    mode_changes: list[ModeChange] = []
    for path in sorted(old_by_path.keys() & new_by_path.keys()):
        before, after = old_by_path[path], new_by_path[path]
        if before.sha256 != after.sha256 or before.size != after.size:
            modified.append(path)
        if check_mode and before.mode != after.mode:
            mode_changes.append(ModeChange(path, before.mode, after.mode))

    def rename_key(entry: IndexEntry) -> tuple[str, int, int | None]:
        return (entry.sha256, entry.size, entry.mode if check_mode else None)

    removed = sorted(old_by_path.keys() - new_by_path.keys())
    added = sorted(new_by_path.keys() - old_by_path.keys())
    candidates: dict[tuple[str, int, int | None], list[str]] = {}
    for path in added:
        candidates.setdefault(rename_key(new_by_path[path]), []).append(path)

    renamed: list[Rename] = []
    unpaired_removed: list[str] = []
    for path in removed:
        pool = candidates.get(rename_key(old_by_path[path]))
        if pool:
            renamed.append(Rename(path, pool.pop(0), old_by_path[path].sha256))
        else:
            unpaired_removed.append(path)
    paired_added = {rename.new_path for rename in renamed}

    return IndexDiff(
        added=tuple(path for path in added if path not in paired_added),
        removed=tuple(unpaired_removed),
        modified=tuple(modified),
        mode_changes=tuple(mode_changes),
        renamed=tuple(renamed),
    )
