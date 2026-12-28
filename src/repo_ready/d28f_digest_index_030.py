"""Build and diff canonical SHA-256 file indexes (variant d28f-030).

An index is a tuple of ``IndexEntry`` records sorted by POSIX-style relative
path.  ``build_index`` walks a directory tree (regular files only; symlinks
are never followed or recorded) and skips anything matched by an ignore
glob.  A glob is tested against the full relative path and against every
single path component, so ``"*.pyc"`` and ``"__pycache__"`` match at any
depth while ``"docs/*.md"`` matches only under ``docs``.

``render_index``/``parse_index`` convert an index to and from a canonical text
form with one ``<sha256> <mode> <size> <path>`` line per file, the mode written
as four octal digits.  ``diff_indexes`` reports added, removed and modified
paths, permission changes, and renames: a removed and an added file with the
same digest and size are paired, matching paths in sorted order when several
share a digest.  Every result is sorted so equal inputs give equal output.
Invalid input raises ``DigestIndexError``.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

MAX_MODE = 0o7777

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_MODE_RE = re.compile(r"[0-7]{4}")
_SIZE_RE = re.compile(r"0|[1-9][0-9]*")


class DigestIndexError(ValueError):
    """Raised for malformed entries, index text, ignore globs or roots."""


@dataclass(frozen=True)
class IndexEntry:
    """Digest, permission bits and size of one regular file."""

    path: str
    sha256: str
    mode: int
    size: int

    def __post_init__(self) -> None:
        _check_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(
                f"sha256 for {self.path!r} must be 64 lowercase hex characters"
            )
        if not _is_int(self.mode) or not 0 <= self.mode <= MAX_MODE:
            raise DigestIndexError(
                f"mode for {self.path!r} must be an integer in 0..0o7777"
            )
        if not _is_int(self.size) or self.size < 0:
            raise DigestIndexError(
                f"size for {self.path!r} must be a non-negative integer"
            )


@dataclass(frozen=True)
class ModeChange:
    """A path whose content is unchanged but whose permission bits differ."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class Rename:
    """A removed path paired with an added path holding identical content."""

    old_path: str
    new_path: str


@dataclass(frozen=True)
class IndexDiff:
    """Every difference between two indexes, each field sorted by path."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changes: tuple[ModeChange, ...]
    renames: tuple[Rename, ...]

    @property
    def identical(self) -> bool:
        """True when both indexes describe the same files."""
        return not (
            self.added
            or self.removed
            or self.modified
            or self.mode_changes
            or self.renames
        )


def build_index(root: Path, ignore: Sequence[str] = ()) -> tuple[IndexEntry, ...]:
    """Hash every regular file under ``root`` not matched by ``ignore``."""
    patterns = _check_globs(ignore)
    root = Path(root)
    if not root.is_dir():
        raise DigestIndexError("root is not a directory")

    entries: list[IndexEntry] = []
    for dirpath, dirnames, filenames in os.walk(root):
        base = Path(dirpath).relative_to(root).as_posix()
        prefix = "" if base == "." else f"{base}/"
        dirnames[:] = sorted(
            name for name in dirnames if not _ignored(prefix + name, patterns)
        )
        for name in sorted(filenames):
            rel = prefix + name
            full = Path(dirpath, name)
            info = full.lstat()
            if not stat.S_ISREG(info.st_mode) or _ignored(rel, patterns):
                continue
            entries.append(
                IndexEntry(rel, _digest(full), stat.S_IMODE(info.st_mode), info.st_size)
            )
    return tuple(sorted(entries, key=lambda entry: entry.path))


def render_index(entries: Iterable[IndexEntry]) -> str:
    """Return the canonical text form of ``entries``, sorted by path."""
    by_path = _by_path(entries)
    return "".join(
        f"{e.sha256} {e.mode:04o} {e.size} {e.path}\n"
        for e in (by_path[path] for path in sorted(by_path))
    )


def parse_index(text: str) -> tuple[IndexEntry, ...]:
    """Parse canonical index text; lines may appear in any order."""
    if not isinstance(text, str):
        raise DigestIndexError("index text must be a string")
    entries: list[IndexEntry] = []
    for number, line in enumerate(text.splitlines(), start=1):
        fields = line.split(" ", 3)
        if len(fields) != 4:
            raise DigestIndexError(f"line {number}: expected 4 fields")
        sha256, mode, size, path = fields
        if not _MODE_RE.fullmatch(mode):
            raise DigestIndexError(f"line {number}: mode must be 4 octal digits")
        if not _SIZE_RE.fullmatch(size):
            raise DigestIndexError(f"line {number}: size must be a decimal integer")
        try:
            entries.append(IndexEntry(path, sha256, int(mode, 8), int(size)))
        except DigestIndexError as exc:
            raise DigestIndexError(f"line {number}: {exc}") from None
    by_path = _by_path(entries)
    return tuple(by_path[path] for path in sorted(by_path))


def diff_indexes(
    old: Iterable[IndexEntry],
    new: Iterable[IndexEntry],
    *,
    check_modes: bool = True,
) -> IndexDiff:
    """Compare two indexes; ``check_modes=False`` ignores permission changes."""
    old_map = _by_path(old)
    new_map = _by_path(new)

    modified: list[str] = []
    mode_changes: list[ModeChange] = []
    for path in sorted(old_map.keys() & new_map.keys()):
        before, after = old_map[path], new_map[path]
        if (before.sha256, before.size) != (after.sha256, after.size):
            modified.append(path)
        elif check_modes and before.mode != after.mode:
            mode_changes.append(ModeChange(path, before.mode, after.mode))

    removed = sorted(old_map.keys() - new_map.keys())
    added = sorted(new_map.keys() - old_map.keys())
    unpaired_added: dict[tuple[str, int], list[str]] = {}
    for path in added:
        unpaired_added.setdefault(_content_key(new_map[path]), []).append(path)

    renames: list[Rename] = []
    still_removed: list[str] = []
    for path in removed:
        candidates = unpaired_added.get(_content_key(old_map[path]))
        if candidates:
            renames.append(Rename(path, candidates.pop(0)))
        else:
            still_removed.append(path)
    paired = {rename.new_path for rename in renames}

    return IndexDiff(
        added=tuple(path for path in added if path not in paired),
        removed=tuple(still_removed),
        modified=tuple(modified),
        mode_changes=tuple(mode_changes),
        renames=tuple(renames),
    )


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_path(path: object) -> None:
    """Require a non-empty, normalised, relative POSIX path on one line."""
    if not isinstance(path, str) or not path:
        raise DigestIndexError("path must be a non-empty string")
    if "\\" in path or "\n" in path or "\r" in path or "\0" in path:
        raise DigestIndexError(f"path {path!r} contains a forbidden character")
    if path.startswith("/") or any(
        part in ("", ".", "..") for part in path.split("/")
    ):
        raise DigestIndexError(f"path {path!r} must be a normalised relative path")


def _check_globs(ignore: Sequence[str]) -> tuple[str, ...]:
    if isinstance(ignore, str):
        raise DigestIndexError("ignore must be a sequence of globs, not a string")
    patterns = tuple(ignore)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern:
            raise DigestIndexError("ignore globs must be non-empty strings")
    return patterns


def _ignored(rel: str, patterns: tuple[str, ...]) -> bool:
    candidates = (rel, *rel.split("/"))
    return any(
        fnmatchcase(candidate, pattern)
        for pattern in patterns
        for candidate in candidates
    )


def _by_path(entries: Iterable[IndexEntry]) -> dict[str, IndexEntry]:
    by_path: dict[str, IndexEntry] = {}
    for entry in entries:
        if not isinstance(entry, IndexEntry):
            raise DigestIndexError("index entries must be IndexEntry instances")
        if entry.path in by_path:
            raise DigestIndexError(f"duplicate path {entry.path!r}")
        by_path[entry.path] = entry
    return by_path


def _content_key(entry: IndexEntry) -> tuple[str, int]:
    return entry.sha256, entry.size


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()
