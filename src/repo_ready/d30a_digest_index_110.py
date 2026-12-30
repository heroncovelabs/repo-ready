"""Build and diff canonical SHA-256 file indexes (variant d30a-110).

An index is a tuple of ``IndexEntry`` records sorted by path, one per regular
file below a root directory.  ``build_index`` walks a directory tree, skipping
paths matched by ignore globs; ``render_index``/``parse_index`` convert an index
to and from its canonical text form, one line per file::

    <sha256> <mode as 4 octal digits> <size> <relative posix path>\\n

``diff_indexes`` compares two indexes and reports added, removed and modified
paths, permission mode changes, and renames (a removed and an added path with
identical contents).  ``mode_violations`` checks an index against a set of
allowed modes.  Every function validates its inputs strictly and raises
``DigestIndexError`` on malformed values; results are always deterministic.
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
_LINE_RE = re.compile(r"([0-9a-f]{64}) ([0-7]{4}) (0|[1-9][0-9]*) (.+)")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class DigestIndexError(ValueError):
    """Raised when an index, entry, path, glob or mode is malformed."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_mode(mode: object, what: str) -> int:
    if not _is_int(mode) or not 0 <= mode <= MAX_MODE:
        raise DigestIndexError(f"{what} must be an int in 0..0o7777, got {mode!r}")
    return mode


def _check_relative(value: object, what: str) -> str:
    """Validate a non-empty relative POSIX path made of clean segments."""
    if not isinstance(value, str) or not value:
        raise DigestIndexError(f"{what} must be a non-empty string")
    if _CONTROL_RE.search(value):
        raise DigestIndexError(f"{what} must not contain control characters")
    if "\\" in value:
        raise DigestIndexError(f"{what} must use '/' separators: {value!r}")
    if value.startswith("/"):
        raise DigestIndexError(f"{what} must be relative: {value!r}")
    for segment in value.split("/"):
        if segment in ("", ".", ".."):
            raise DigestIndexError(f"{what} has an empty, '.' or '..' segment: {value!r}")
    return value


@dataclass(frozen=True)
class IndexEntry:
    """Digest, permission mode and size of one file, keyed by relative path."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _check_relative(self.path, "path")
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(
                f"sha256 must be 64 lowercase hex digits for {self.path!r}"
            )
        if not _is_int(self.size) or self.size < 0:
            raise DigestIndexError(
                f"size must be a non-negative int for {self.path!r}, got {self.size!r}"
            )
        _check_mode(self.mode, f"mode of {self.path!r}")


@dataclass(frozen=True)
class ModeChange:
    """A path whose contents match but whose permission mode differs."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class Rename:
    """A removed path paired with an added path holding identical contents."""

    old_path: str
    new_path: str
    sha256: str
    old_mode: int
    new_mode: int

    @property
    def mode_changed(self) -> bool:
        return self.old_mode != self.new_mode


@dataclass(frozen=True)
class IndexDiff:
    """Every difference between two indexes; all fields are sorted by path.

    ``modified`` lists paths present in both indexes whose contents differ;
    ``mode_changed`` lists paths present in both whose mode differs (a path can
    appear in both lists).  Renamed paths appear only in ``renamed``.
    """

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[ModeChange, ...]
    renamed: tuple[Rename, ...]

    @property
    def identical(self) -> bool:
        return not (
            self.added or self.removed or self.modified or self.mode_changed or self.renamed
        )


def normalize_ignore(patterns: Iterable[str]) -> tuple[str, ...]:
    """Validate ignore globs and return them deduplicated and sorted.

    A glob is a relative POSIX pattern such as ``*.pyc``, ``build`` or
    ``docs/*.tmp``.  Globs without ``/`` match any path component's basename;
    globs with ``/`` match the whole relative path.
    """
    if isinstance(patterns, (str, bytes)):
        raise DigestIndexError("ignore must be an iterable of globs, not a single string")
    checked: set[str] = set()
    for pattern in patterns:
        _check_relative(pattern, "ignore glob")
        if pattern != pattern.strip():
            raise DigestIndexError(f"ignore glob has surrounding whitespace: {pattern!r}")
        checked.add(pattern)
    return tuple(sorted(checked))


def is_ignored(path: str, patterns: Iterable[str]) -> bool:
    """Return True when ``path`` or one of its parent directories is ignored."""
    _check_relative(path, "path")
    globs = normalize_ignore(patterns)
    parts = path.split("/")
    for depth in range(1, len(parts) + 1):
        prefix = "/".join(parts[:depth])
        for glob in globs:
            target = prefix if "/" in glob else parts[depth - 1]
            if fnmatchcase(target, glob):
                return True
    return False


def make_index(entries: Iterable[IndexEntry]) -> tuple[IndexEntry, ...]:
    """Validate entries (type, unique paths) and return them sorted by path."""
    if isinstance(entries, (str, bytes)):
        raise DigestIndexError("entries must be an iterable of IndexEntry")
    seen: dict[str, IndexEntry] = {}
    for entry in entries:
        if not isinstance(entry, IndexEntry):
            raise DigestIndexError(f"expected IndexEntry, got {type(entry).__name__}")
        if entry.path in seen:
            raise DigestIndexError(f"duplicate path in index: {entry.path!r}")
        seen[entry.path] = entry
    return tuple(seen[path] for path in sorted(seen))


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: str | Path, ignore: Iterable[str] = ()) -> tuple[IndexEntry, ...]:
    """Index every regular file below ``root`` that no ignore glob matches.

    Symbolic links and special files are skipped and never followed.  Ignored
    directories are not descended into.
    """
    globs = normalize_ignore(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not a directory: {str(root)!r}")
    entries: list[IndexEntry] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        rel_dir = Path(dirpath).relative_to(base).as_posix()
        prefix = "" if rel_dir == "." else rel_dir + "/"
        dirnames[:] = sorted(d for d in dirnames if not is_ignored(prefix + d, globs))
        for name in sorted(filenames):
            rel = prefix + name
            if is_ignored(rel, globs):
                continue
            full = Path(dirpath, name)
            info = full.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            entries.append(
                IndexEntry(
                    path=rel,
                    sha256=_file_digest(full),
                    size=info.st_size,
                    mode=stat.S_IMODE(info.st_mode),
                )
            )
    return make_index(entries)


def render_index(entries: Iterable[IndexEntry]) -> str:
    """Return the canonical text form; an empty index renders as ``""``."""
    return "".join(
        f"{e.sha256} {e.mode:04o} {e.size} {e.path}\n" for e in make_index(entries)
    )


def parse_index(text: str) -> tuple[IndexEntry, ...]:
    """Parse canonical index text, rejecting anything ``render_index`` would not emit."""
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
            raise DigestIndexError(f"line {number}: malformed index record")
        sha256, mode, size, path = match.groups()
        try:
            entry = IndexEntry(path=path, sha256=sha256, size=int(size), mode=int(mode, 8))
        except DigestIndexError as exc:
            raise DigestIndexError(f"line {number}: {exc}") from None
        if entries and entry.path <= entries[-1].path:
            raise DigestIndexError(
                f"line {number}: paths must be unique and sorted: {entry.path!r}"
            )
        entries.append(entry)
    return tuple(entries)


def diff_indexes(old: Iterable[IndexEntry], new: Iterable[IndexEntry]) -> IndexDiff:
    """Compare two indexes, pairing removed and added files with equal digests.

    Within each digest, removed and added paths are paired in sorted order;
    any left over stay in ``removed``/``added``.
    """
    old_by_path = {e.path: e for e in make_index(old)}
    new_by_path = {e.path: e for e in make_index(new)}

    modified: list[str] = []
    mode_changed: list[ModeChange] = []
    for path in sorted(old_by_path.keys() & new_by_path.keys()):
        a, b = old_by_path[path], new_by_path[path]
        if (a.sha256, a.size) != (b.sha256, b.size):
            modified.append(path)
        if a.mode != b.mode:
            mode_changed.append(ModeChange(path, a.mode, b.mode))

    removed_by_digest: dict[str, list[IndexEntry]] = {}
    for path in sorted(old_by_path.keys() - new_by_path.keys()):
        entry = old_by_path[path]
        removed_by_digest.setdefault(entry.sha256, []).append(entry)

    added: list[str] = []
    renamed: list[Rename] = []
    for path in sorted(new_by_path.keys() - old_by_path.keys()):
        entry = new_by_path[path]
        candidates = removed_by_digest.get(entry.sha256)
        if candidates:
            source = candidates.pop(0)
            renamed.append(
                Rename(source.path, entry.path, entry.sha256, source.mode, entry.mode)
            )
        else:
            added.append(path)

    removed = sorted(e.path for group in removed_by_digest.values() for e in group)
    renamed.sort(key=lambda r: (r.old_path, r.new_path))
    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )


def mode_violations(
    entries: Iterable[IndexEntry], allowed: Iterable[int]
) -> tuple[IndexEntry, ...]:
    """Return the entries whose mode is not in ``allowed``, sorted by path."""
    allowed_modes = {_check_mode(mode, "allowed mode") for mode in allowed}
    if not allowed_modes:
        raise DigestIndexError("allowed modes must not be empty")
    return tuple(e for e in make_index(entries) if e.mode not in allowed_modes)
