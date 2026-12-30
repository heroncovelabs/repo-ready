"""Canonical SHA-256 file indexes: build, serialise, parse, check and diff.

An index maps repository-relative POSIX paths to the SHA-256 digest, permission
mode and size of each regular file.  Its canonical text form has one line per
file, sorted by path and terminated by ``\\n``::

    <64 lowercase hex digest> <4 octal mode digits> <size> <path>

``build_index`` walks a directory (skipping paths that match ignore globs),
``parse_index`` strictly validates the canonical text, ``check_modes`` reports
files whose mode is not allowed, and ``diff_indexes`` compares two indexes,
pairing removed and added files that share a digest as renames.

Stdlib only; every function is deterministic for a given input.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "DEFAULT_ALLOWED_MODES",
    "DigestIndex",
    "DigestIndexError",
    "IndexDiff",
    "IndexEntry",
    "ModeChange",
    "Modification",
    "Rename",
    "build_index",
    "check_modes",
    "diff_indexes",
    "is_ignored",
    "parse_index",
]

DEFAULT_ALLOWED_MODES = frozenset({0o644, 0o755})
MAX_MODE = 0o7777

_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_LINE_RE = re.compile(
    r"(?P<digest>[0-9a-f]{64}) (?P<mode>[0-7]{4}) "
    r"(?P<size>0|[1-9][0-9]*) (?P<path>.+)"
)
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_CHUNK_SIZE = 1 << 16


class DigestIndexError(ValueError):
    """Raised for malformed paths, records, globs, modes or index text."""


def _check_int(name: str, value: object, low: int, high: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DigestIndexError(f"{name} must be an int, got {type(value).__name__}")
    if value < low or (high is not None and value > high):
        bound = f">= {low}" if high is None else f"between {low} and {high}"
        raise DigestIndexError(f"{name} must be {bound}, got {value}")
    return value


def _check_path(path: object) -> str:
    if not isinstance(path, str):
        raise DigestIndexError(f"path must be a str, got {type(path).__name__}")
    if not path:
        raise DigestIndexError("path must not be empty")
    if _CONTROL_RE.search(path):
        raise DigestIndexError(f"path contains control characters: {path!r}")
    if "\\" in path:
        raise DigestIndexError(f"path must use '/' separators: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"path has empty, '.' or '..' segments: {path!r}")
    return path


def _check_glob(pattern: object) -> str:
    if not isinstance(pattern, str):
        raise DigestIndexError(
            f"ignore glob must be a str, got {type(pattern).__name__}"
        )
    if not pattern:
        raise DigestIndexError("ignore glob must not be empty")
    if _CONTROL_RE.search(pattern):
        raise DigestIndexError(f"ignore glob contains control characters: {pattern!r}")
    return pattern


def _check_globs(ignore: Sequence[str]) -> tuple[str, ...]:
    if isinstance(ignore, str):
        raise DigestIndexError("ignore must be a sequence of globs, not a str")
    return tuple(_check_glob(pattern) for pattern in ignore)


@dataclass(frozen=True, order=True)
class IndexEntry:
    """One regular file: its path, SHA-256 digest, permission mode and size."""

    path: str
    digest: str
    mode: int
    size: int

    def __post_init__(self) -> None:
        _check_path(self.path)
        if not isinstance(self.digest, str) or not _DIGEST_RE.fullmatch(self.digest):
            raise DigestIndexError(
                f"digest must be 64 lowercase hex characters: {self.digest!r}"
            )
        _check_int("mode", self.mode, 0, MAX_MODE)
        _check_int("size", self.size, 0)

    def to_line(self) -> str:
        """Return the canonical text line for this entry, without newline."""
        return f"{self.digest} {self.mode:04o} {self.size} {self.path}"


@dataclass(frozen=True)
class DigestIndex:
    """An immutable set of entries with unique paths, kept sorted by path."""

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
        return tuple(entry.path for entry in self.entries)

    def get(self, path: str) -> IndexEntry | None:
        """Return the entry for ``path`` or ``None`` when absent."""
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None

    def to_text(self) -> str:
        """Return the canonical text form (empty string for an empty index)."""
        return "".join(entry.to_line() + "\n" for entry in self.entries)

    def fingerprint(self) -> str:
        """Return the SHA-256 hex digest of the canonical text form."""
        return hashlib.sha256(self.to_text().encode("utf-8")).hexdigest()


def parse_index(text: str) -> DigestIndex:
    """Parse canonical index text, rejecting any malformed or unsorted line."""
    if not isinstance(text, str):
        raise DigestIndexError(f"index text must be a str, got {type(text).__name__}")
    if not text:
        return DigestIndex()
    if not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    entries: list[IndexEntry] = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"line {number}: malformed record {line!r}")
        try:
            entry = IndexEntry(
                path=match["path"],
                digest=match["digest"],
                mode=int(match["mode"], 8),
                size=int(match["size"]),
            )
        except DigestIndexError as exc:
            raise DigestIndexError(f"line {number}: {exc}") from None
        if entries and entry.path <= entries[-1].path:
            raise DigestIndexError(
                f"line {number}: paths must be unique and sorted: {entry.path!r}"
            )
        entries.append(entry)
    return DigestIndex(tuple(entries))


def is_ignored(path: str, ignore: Sequence[str]) -> bool:
    """Return whether ``path`` or any of its parent directories matches a glob.

    Globs use :func:`fnmatch.fnmatchcase` semantics, so ``*`` also matches
    ``/``; ``build`` ignores the whole ``build`` directory.
    """
    _check_path(path)
    patterns = _check_globs(ignore)
    parts = path.split("/")
    prefixes = ["/".join(parts[: count + 1]) for count in range(len(parts))]
    return any(
        fnmatch.fnmatchcase(prefix, pattern)
        for prefix in prefixes
        for pattern in patterns
    )


def _hash_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def build_index(root: str | os.PathLike[str], ignore: Sequence[str] = ()) -> DigestIndex:
    """Index every regular file under ``root`` that no ignore glob matches.

    Symbolic links and special files that are not ignored raise
    :class:`DigestIndexError` rather than being silently skipped.
    """
    patterns = _check_globs(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not a directory: {str(base)!r}")
    entries: list[IndexEntry] = []
    for dirpath, dirnames, filenames in os.walk(base):
        current = Path(dirpath)
        kept_dirs: list[str] = []
        for name in sorted(dirnames + filenames):
            full = current / name
            rel = full.relative_to(base).as_posix()
            if is_ignored(rel, patterns):
                continue
            info = full.lstat()
            if stat.S_ISDIR(info.st_mode):
                kept_dirs.append(name)
            elif stat.S_ISREG(info.st_mode):
                digest, size = _hash_file(full)
                entries.append(IndexEntry(rel, digest, stat.S_IMODE(info.st_mode), size))
            else:
                raise DigestIndexError(f"not a regular file or directory: {rel!r}")
        dirnames[:] = kept_dirs
    return DigestIndex(tuple(entries))


def check_modes(
    index: DigestIndex, allowed: Iterable[int] = DEFAULT_ALLOWED_MODES
) -> tuple[IndexEntry, ...]:
    """Return the entries (sorted by path) whose mode is not in ``allowed``."""
    if not isinstance(index, DigestIndex):
        raise DigestIndexError(f"index must be a DigestIndex, got {type(index).__name__}")
    allowed_modes = frozenset(
        _check_int("allowed mode", mode, 0, MAX_MODE) for mode in allowed
    )
    if not allowed_modes:
        raise DigestIndexError("allowed modes must not be empty")
    return tuple(entry for entry in index.entries if entry.mode not in allowed_modes)


@dataclass(frozen=True)
class Modification:
    """A path present in both indexes whose content digest changed."""

    old: IndexEntry
    new: IndexEntry

    @property
    def path(self) -> str:
        return self.new.path


@dataclass(frozen=True)
class ModeChange:
    """A path with identical content whose permission mode changed."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class Rename:
    """A removed and an added path paired because their digests match."""

    old: IndexEntry
    new: IndexEntry

    @property
    def mode_changed(self) -> bool:
        return self.old.mode != self.new.mode


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted by path."""

    added: tuple[IndexEntry, ...] = ()
    removed: tuple[IndexEntry, ...] = ()
    modified: tuple[Modification, ...] = ()
    mode_changed: tuple[ModeChange, ...] = ()
    renamed: tuple[Rename, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (
            self.added or self.removed or self.modified or self.mode_changed or self.renamed
        )


def _pair_renames(
    removed: list[IndexEntry], added: list[IndexEntry]
) -> tuple[list[IndexEntry], list[IndexEntry], list[Rename]]:
    """Pair removed/added entries by digest, zipping each group in path order."""
    removed_by_digest: dict[str, list[IndexEntry]] = defaultdict(list)
    for entry in removed:
        removed_by_digest[entry.digest].append(entry)
    paired: set[str] = set()
    renames: list[Rename] = []
    unmatched_added: list[IndexEntry] = []
    for entry in added:
        candidates = removed_by_digest.get(entry.digest)
        if candidates:
            source = candidates.pop(0)
            paired.add(source.path)
            renames.append(Rename(old=source, new=entry))
        else:
            unmatched_added.append(entry)
    unmatched_removed = [entry for entry in removed if entry.path not in paired]
    renames.sort(key=lambda rename: (rename.old.path, rename.new.path))
    return unmatched_removed, unmatched_added, renames


def diff_indexes(
    old: DigestIndex, new: DigestIndex, *, pair_renames: bool = True
) -> IndexDiff:
    """Compare ``old`` with ``new``.

    A path in both with a different digest is *modified* (whatever its mode);
    one with the same digest but a different mode is *mode_changed*.  With
    ``pair_renames``, removed and added files sharing a digest are paired as
    renames: within a digest, removed and added paths are matched in sorted
    order and any surplus stays removed or added.
    """
    for name, value in (("old", old), ("new", new)):
        if not isinstance(value, DigestIndex):
            raise DigestIndexError(
                f"{name} must be a DigestIndex, got {type(value).__name__}"
            )
    if not isinstance(pair_renames, bool):
        raise DigestIndexError(
            f"pair_renames must be a bool, got {type(pair_renames).__name__}"
        )
    old_by_path = {entry.path: entry for entry in old.entries}
    new_by_path = {entry.path: entry for entry in new.entries}
    removed = [entry for entry in old.entries if entry.path not in new_by_path]
    added = [entry for entry in new.entries if entry.path not in old_by_path]
    modified: list[Modification] = []
    mode_changed: list[ModeChange] = []
    for entry in new.entries:
        before = old_by_path.get(entry.path)
        if before is None:
            continue
        if before.digest != entry.digest:
            modified.append(Modification(old=before, new=entry))
        elif before.mode != entry.mode:
            mode_changed.append(ModeChange(entry.path, before.mode, entry.mode))
    renamed: list[Rename] = []
    if pair_renames:
        removed, added, renamed = _pair_renames(removed, added)
    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
