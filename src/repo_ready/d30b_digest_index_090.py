"""Build and diff canonical SHA-256 file indexes (variant d30b-090).

``build_index`` walks a directory and records every regular file as an
``IndexEntry`` holding its POSIX relative path, SHA-256 digest, size and
permission bits.  Symlinks and other non-regular files are skipped, and paths
matching any ignore glob are left out (a match on a directory prunes it).

An index serialises to a canonical text form, one record per line::

    <sha256: 64 lowercase hex> <mode: 4 octal digits> <size: decimal> <path>

Lines are sorted by path and joined by ``"\\n"`` with no trailing newline; the
empty index is the empty string.  ``parse_index`` accepts only that exact form.

``diff_indexes`` reports added, removed and modified paths, permission changes,
and renames: files that vanished from one path and appeared at another with
identical content.  Every result is sorted, so equal inputs always produce an
equal ``IndexDiff``.  Invalid input raises ``DigestIndexError``.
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
_LINE_RE = re.compile(r"([0-9a-f]{64}) ([0-7]{4}) (0|[1-9][0-9]*) (\S(?:.*\S)?)")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class DigestIndexError(ValueError):
    """Raised for malformed entries, index text, ignore globs or arguments."""


def _validate_path(path: object) -> str:
    if not isinstance(path, str) or not path:
        raise DigestIndexError("path must be a non-empty string")
    if _CONTROL_RE.search(path) or "\\" in path:
        raise DigestIndexError(f"path contains forbidden characters: {path!r}")
    if path != path.strip():
        raise DigestIndexError(f"path has leading or trailing whitespace: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    for part in path.split("/"):
        if part in ("", ".", ".."):
            raise DigestIndexError(f"path has an empty, '.' or '..' segment: {path!r}")
    return path


def _validate_int(name: str, value: object, upper: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DigestIndexError(f"{name} must be an int")
    if value < 0 or (upper is not None and value > upper):
        raise DigestIndexError(f"{name} out of range: {value}")
    return value


@dataclass(frozen=True)
class IndexEntry:
    """One regular file: relative POSIX path, content digest, size and mode."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError("sha256 must be 64 lowercase hex characters")
        _validate_int("size", self.size)
        _validate_int("mode", self.mode, MAX_MODE)

    def to_line(self) -> str:
        """Render this entry as one canonical index line."""
        return f"{self.sha256} {self.mode:04o} {self.size} {self.path}"


@dataclass(frozen=True)
class DigestIndex:
    """Entries sorted strictly by path; use ``make_index`` to sort for you."""

    entries: tuple[IndexEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise DigestIndexError("entries must be a tuple")
        for entry in self.entries:
            if not isinstance(entry, IndexEntry):
                raise DigestIndexError("entries must be IndexEntry instances")
        paths = [entry.path for entry in self.entries]
        for previous, current in zip(paths, paths[1:]):
            if previous == current:
                raise DigestIndexError(f"duplicate path: {current!r}")
            if previous > current:
                raise DigestIndexError(f"entries not sorted by path at {current!r}")

    def __len__(self) -> int:
        return len(self.entries)

    def by_path(self) -> dict[str, IndexEntry]:
        """Map each path to its entry."""
        return {entry.path: entry for entry in self.entries}

    def to_text(self) -> str:
        """Render the canonical text form (no trailing newline)."""
        return "\n".join(entry.to_line() for entry in self.entries)


@dataclass(frozen=True)
class Rename:
    """A file whose content moved from ``old_path`` to ``new_path``."""

    old_path: str
    new_path: str
    sha256: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class ModeChange:
    """A path present in both indexes whose permission bits differ."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted by path."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[ModeChange, ...]
    renamed: tuple[Rename, ...]

    @property
    def identical(self) -> bool:
        """True when no difference was found."""
        return not (
            self.added or self.removed or self.modified or self.mode_changed or self.renamed
        )


def make_index(entries: Iterable[IndexEntry]) -> DigestIndex:
    """Sort ``entries`` by path into a ``DigestIndex``; duplicates are rejected."""
    items = list(entries)
    for entry in items:
        if not isinstance(entry, IndexEntry):
            raise DigestIndexError("entries must be IndexEntry instances")
    return DigestIndex(tuple(sorted(items, key=lambda entry: entry.path)))


def parse_index(text: str) -> DigestIndex:
    """Parse canonical index text, rejecting anything ``to_text`` would not emit."""
    if not isinstance(text, str):
        raise DigestIndexError("index text must be a string")
    if text == "":
        return DigestIndex()
    entries = []
    for number, line in enumerate(text.split("\n"), start=1):
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"line {number}: malformed record")
        digest, mode, size, path = match.groups()
        try:
            entries.append(IndexEntry(path, digest, int(size), int(mode, 8)))
        except DigestIndexError as exc:
            raise DigestIndexError(f"line {number}: {exc}") from None
    return DigestIndex(tuple(entries))


def validate_ignore(patterns: Sequence[str]) -> tuple[str, ...]:
    """Check ignore globs and return them as a tuple."""
    if isinstance(patterns, str) or not isinstance(patterns, Sequence):
        raise DigestIndexError("ignore must be a sequence of glob strings")
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip():
            raise DigestIndexError("ignore globs must be non-empty strings")
        if _CONTROL_RE.search(pattern) or pattern != pattern.strip():
            raise DigestIndexError(f"ignore glob has forbidden characters: {pattern!r}")
    return tuple(patterns)


def is_ignored(path: str, patterns: Sequence[str]) -> bool:
    """True when ``path`` or any parent directory matches an ignore glob.

    A glob containing ``/`` is matched against the full relative path (and each
    parent directory prefix); a glob without ``/`` is matched against each path
    segment, so ``"*.pyc"`` or ``"__pycache__"`` apply at any depth.
    """
    _validate_path(path)
    globs = validate_ignore(patterns)
    parts = path.split("/")
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    for glob in globs:
        candidates = prefixes if "/" in glob else parts
        if any(fnmatchcase(candidate, glob) for candidate in candidates):
            return True
    return False


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: str | os.PathLike[str], *, ignore: Sequence[str] = ()) -> DigestIndex:
    """Index every regular file under ``root`` not matched by ``ignore``."""
    globs = validate_ignore(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError("root must be an existing directory")
    entries = []
    for current, dirnames, filenames in os.walk(base):
        rel_dir = Path(current).relative_to(base).as_posix()
        prefix = "" if rel_dir == "." else rel_dir + "/"
        dirnames[:] = sorted(
            name for name in dirnames if not is_ignored(prefix + name, globs)
        )
        for name in sorted(filenames):
            rel = prefix + name
            if is_ignored(rel, globs):
                continue
            full = Path(current) / name
            info = full.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            entries.append(
                IndexEntry(rel, _sha256_file(full), info.st_size, stat.S_IMODE(info.st_mode))
            )
    return make_index(entries)


def _require_bool(name: str, value: object) -> None:
    if not isinstance(value, bool):
        raise DigestIndexError(f"{name} must be a bool")


def diff_indexes(
    old: DigestIndex,
    new: DigestIndex,
    *,
    check_modes: bool = True,
    detect_renames: bool = True,
) -> IndexDiff:
    """Compare two indexes.

    Paths present in both with different content are ``modified``.  When
    ``detect_renames`` is set, removed and added paths with the same digest and
    size are paired as renames: within each content group both sides are sorted
    by path and paired in order, and unpaired paths stay added or removed.
    When ``check_modes`` is set, permission changes on shared paths are listed.
    """
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("old and new must be DigestIndex instances")
    _require_bool("check_modes", check_modes)
    _require_bool("detect_renames", detect_renames)
    old_map = old.by_path()
    new_map = new.by_path()

    removed = sorted(old_map.keys() - new_map.keys())
    added = sorted(new_map.keys() - old_map.keys())
    modified = []
    mode_changed = []
    for path in sorted(old_map.keys() & new_map.keys()):
        before, after = old_map[path], new_map[path]
        if (before.sha256, before.size) != (after.sha256, after.size):
            modified.append(path)
        if check_modes and before.mode != after.mode:
            mode_changed.append(ModeChange(path, before.mode, after.mode))

    renamed = []
    if detect_renames:
        added_by_content: dict[tuple[str, int], list[str]] = {}
        for path in added:
            entry = new_map[path]
            added_by_content.setdefault((entry.sha256, entry.size), []).append(path)
        unpaired_removed = []
        for path in removed:
            source = old_map[path]
            candidates = added_by_content.get((source.sha256, source.size))
            if not candidates:
                unpaired_removed.append(path)
                continue
            target = new_map[candidates.pop(0)]
            renamed.append(
                Rename(path, target.path, source.sha256, source.mode, target.mode)
            )
        paired_targets = {rename.new_path for rename in renamed}
        removed = unpaired_removed
        added = [path for path in added if path not in paired_targets]

    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
