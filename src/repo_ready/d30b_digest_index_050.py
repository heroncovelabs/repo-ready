"""Build and diff canonical SHA-256 file indexes (variant d30b-050).

An index is a tuple of :class:`IndexEntry` records sorted by path, with at most
one entry per path.  Its canonical text form is one line per entry::

    <mode as 4 octal digits> <64 lowercase hex sha256> <posix relative path>\\n

Ignore globs are matched case-sensitively with :func:`fnmatch.fnmatchcase`
against the full relative path and against each of its parent directories, so
``build`` ignores ``build/out.o`` as well.  Note that ``*`` also matches ``/``.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

MAX_MODE = 0o7777
_CHUNK_SIZE = 64 * 1024
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_LINE_RE = re.compile(r"([0-7]{4}) ([0-9a-f]{64}) (.+)")
_FORBIDDEN_PATH_CHARS = re.compile(r"[\x00-\x1f\x7f\\]")


class DigestIndexError(ValueError):
    """Raised when an index, entry, path, glob, or mode is invalid."""


@dataclass(frozen=True)
class IndexEntry:
    path: str
    sha256: str
    mode: int

    def __post_init__(self) -> None:
        validate_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(f"invalid sha256 for {self.path!r}")
        _validate_mode(self.mode)


@dataclass(frozen=True)
class ModeChange:
    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class Rename:
    old_path: str
    new_path: str


@dataclass(frozen=True)
class IndexDiff:
    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[ModeChange, ...]
    renamed: tuple[Rename, ...]

    @property
    def identical(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def validate_path(path: object) -> str:
    """Return *path* if it is a normalized, relative POSIX path; raise otherwise."""
    if not isinstance(path, str):
        raise DigestIndexError("path must be a string")
    if not path:
        raise DigestIndexError("path must not be empty")
    if _FORBIDDEN_PATH_CHARS.search(path):
        raise DigestIndexError(f"path contains a forbidden character: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    for part in path.split("/"):
        if part in ("", ".", ".."):
            raise DigestIndexError(f"path is not normalized: {path!r}")
    return path


def _validate_mode(mode: object) -> int:
    if not isinstance(mode, int) or isinstance(mode, bool):
        raise DigestIndexError("mode must be an integer")
    if not 0 <= mode <= MAX_MODE:
        raise DigestIndexError(f"mode out of range 0..0o7777: {mode!r}")
    return mode


def _validate_globs(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, str):
        raise DigestIndexError("ignore must be a collection of globs, not a string")
    globs = tuple(ignore)
    for glob in globs:
        if not isinstance(glob, str) or not glob:
            raise DigestIndexError("ignore globs must be non-empty strings")
        if _FORBIDDEN_PATH_CHARS.search(glob):
            raise DigestIndexError(f"ignore glob contains a forbidden character: {glob!r}")
    return globs


def is_ignored(path: str, ignore: Iterable[str]) -> bool:
    """Return True if *path* or any of its parent directories matches a glob."""
    validate_path(path)
    globs = _validate_globs(ignore)
    parts = path.split("/")
    candidates = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    return any(fnmatch.fnmatchcase(c, g) for c in candidates for g in globs)


def make_index(entries: Iterable[IndexEntry], ignore: Iterable[str] = ()) -> tuple[IndexEntry, ...]:
    """Return *entries* minus ignored paths, sorted by path; reject duplicates."""
    globs = _validate_globs(ignore)
    by_path: dict[str, IndexEntry] = {}
    for entry in entries:
        if not isinstance(entry, IndexEntry):
            raise DigestIndexError("index entries must be IndexEntry instances")
        if entry.path in by_path:
            raise DigestIndexError(f"duplicate path in index: {entry.path!r}")
        by_path[entry.path] = entry
    return tuple(
        by_path[path] for path in sorted(by_path) if not (globs and is_ignored(path, globs))
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> tuple[IndexEntry, ...]:
    """Hash every regular file under *root*; symlinks and special files are skipped."""
    globs = _validate_globs(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError("root is not a directory")
    entries: list[IndexEntry] = []
    for dirpath, dirnames, filenames in os.walk(base):
        current = Path(dirpath)
        rel_dir = current.relative_to(base).as_posix()
        prefix = "" if rel_dir == "." else rel_dir + "/"
        dirnames[:] = sorted(d for d in dirnames if not is_ignored(prefix + d, globs))
        for name in sorted(filenames):
            rel = prefix + name
            if is_ignored(rel, globs):
                continue
            full = current / name
            info = full.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            entries.append(IndexEntry(rel, _file_sha256(full), stat.S_IMODE(info.st_mode)))
    return make_index(entries)


def format_index(entries: Iterable[IndexEntry]) -> str:
    """Render entries in canonical text form (sorted, newline-terminated lines)."""
    return "".join(f"{e.mode:04o} {e.sha256} {e.path}\n" for e in make_index(entries))


def parse_index(text: str) -> tuple[IndexEntry, ...]:
    """Parse canonical index text; any non-canonical line or ordering is rejected."""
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
        mode, sha256, path = match.groups()
        try:
            entry = IndexEntry(path, sha256, int(mode, 8))
        except DigestIndexError as exc:
            raise DigestIndexError(f"line {number}: {exc}") from None
        if entries and entry.path <= entries[-1].path:
            raise DigestIndexError(f"line {number}: paths must be unique and sorted")
        entries.append(entry)
    return tuple(entries)


def mode_violations(entries: Iterable[IndexEntry], allowed: Iterable[int]) -> tuple[IndexEntry, ...]:
    """Return the entries, sorted by path, whose mode is not in *allowed*."""
    allowed_modes = frozenset(_validate_mode(mode) for mode in allowed)
    if not allowed_modes:
        raise DigestIndexError("allowed modes must not be empty")
    return tuple(e for e in make_index(entries) if e.mode not in allowed_modes)


def diff_indexes(
    old: Iterable[IndexEntry],
    new: Iterable[IndexEntry],
    *,
    check_modes: bool = True,
    detect_renames: bool = True,
) -> IndexDiff:
    """Compare two indexes.

    Removed and added files with the same digest are paired as renames: within
    each digest, sorted old paths are zipped with sorted new paths.  A renamed
    file whose mode changed is reported in ``mode_changed`` under its new path.
    """
    old_map = {e.path: e for e in make_index(old)}
    new_map = {e.path: e for e in make_index(new)}
    removed = sorted(old_map.keys() - new_map.keys())
    added = sorted(new_map.keys() - old_map.keys())
    common = sorted(old_map.keys() & new_map.keys())

    modified = [p for p in common if old_map[p].sha256 != new_map[p].sha256]
    mode_pairs = [(p, p) for p in common]

    renamed: list[Rename] = []
    if detect_renames:
        added_by_digest: dict[str, list[str]] = {}
        for path in added:
            added_by_digest.setdefault(new_map[path].sha256, []).append(path)
        for old_path in removed:
            candidates = added_by_digest.get(old_map[old_path].sha256)
            if candidates:
                renamed.append(Rename(old_path, candidates.pop(0)))
        paired_old = {r.old_path for r in renamed}
        paired_new = {r.new_path for r in renamed}
        removed = [p for p in removed if p not in paired_old]
        added = [p for p in added if p not in paired_new]
        mode_pairs.extend((r.old_path, r.new_path) for r in renamed)

    mode_changed: list[ModeChange] = []
    if check_modes:
        for old_path, new_path in mode_pairs:
            old_mode, new_mode = old_map[old_path].mode, new_map[new_path].mode
            if old_mode != new_mode:
                mode_changed.append(ModeChange(new_path, old_mode, new_mode))
        mode_changed.sort(key=lambda change: change.path)

    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
