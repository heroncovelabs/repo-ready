"""Build and diff canonical SHA-256 file indexes (variant d30b-180).

An index records, for every regular file under a root directory, its relative
POSIX path, SHA-256 digest, size in bytes and permission bits.  Its canonical
text form is one line per file, sorted by path::

    <sha256> <mode as 4 octal digits> <size> <path>\\n

``build_index`` walks a directory (skipping symlinks and anything matched by
the ignore globs), ``parse_index``/``DigestIndex.to_text`` round-trip the
canonical text, ``check_modes`` reports entries with unexpected permission
bits, and ``diff_indexes`` compares two indexes, pairing removed and added
files with identical content as renames.  Every result is sorted so the same
inputs always produce identical output.  Malformed input raises
``DigestIndexError``.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

DEFAULT_ALLOWED_MODES = frozenset({0o644, 0o755})

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_LINE_RE = re.compile(r"([0-9a-f]{64}) (0[0-7]{3}) (0|[1-9][0-9]*) (.+)")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class DigestIndexError(ValueError):
    """Raised for malformed paths, globs, entries, index text or roots."""


def _check_path(path: object) -> str:
    """Return ``path`` if it is a canonical relative POSIX path."""
    if not isinstance(path, str):
        raise DigestIndexError(f"path must be a string, got {type(path).__name__}")
    if not path or path != path.strip():
        raise DigestIndexError(f"path must be non-empty without surrounding whitespace: {path!r}")
    if _CONTROL_RE.search(path) or "\\" in path:
        raise DigestIndexError(f"path contains a control character or backslash: {path!r}")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError:
        raise DigestIndexError(f"path is not valid UTF-8: {path!r}") from None
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"path must be relative with no empty, '.' or '..' parts: {path!r}")
    return path


def _check_glob(pattern: object) -> str:
    """Return ``pattern`` if it is a usable relative ignore glob."""
    if not isinstance(pattern, str):
        raise DigestIndexError(f"ignore glob must be a string, got {type(pattern).__name__}")
    if not pattern or pattern != pattern.strip():
        raise DigestIndexError(f"ignore glob must be non-empty without surrounding whitespace: {pattern!r}")
    if _CONTROL_RE.search(pattern) or "\\" in pattern:
        raise DigestIndexError(f"ignore glob contains a control character or backslash: {pattern!r}")
    if any(part == "" for part in pattern.split("/")):
        raise DigestIndexError(f"ignore glob must be relative with no empty parts: {pattern!r}")
    return pattern


def _check_globs(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, str) or not isinstance(ignore, Iterable):
        raise DigestIndexError("ignore must be an iterable of globs, not a single string or other value")
    return tuple(_check_glob(pattern) for pattern in ignore)


def _matches(path: str, patterns: tuple[str, ...]) -> bool:
    parts = path.split("/")
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    return any(fnmatchcase(prefix, pattern) for prefix in prefixes for pattern in patterns)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class IndexEntry:
    """One file in an index; ``mode`` holds permission bits only (0..0o777)."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _check_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(f"sha256 must be 64 lowercase hex digits for {self.path!r}")
        if not _is_int(self.size) or self.size < 0:
            raise DigestIndexError(f"size must be a non-negative integer for {self.path!r}")
        if not _is_int(self.mode) or not 0 <= self.mode <= 0o777:
            raise DigestIndexError(f"mode must be an integer in 0..0o777 for {self.path!r}")

    def to_line(self) -> str:
        """Return the canonical index line for this entry, without newline."""
        return f"{self.sha256} {self.mode:04o} {self.size} {self.path}"


@dataclass(frozen=True)
class DigestIndex:
    """An immutable set of entries with unique paths, sorted by path."""

    entries: tuple[IndexEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple) or not all(isinstance(e, IndexEntry) for e in self.entries):
            raise DigestIndexError("entries must be a tuple of IndexEntry")
        paths = [entry.path for entry in self.entries]
        if any(a >= b for a, b in zip(paths, paths[1:])):
            raise DigestIndexError("entries must be sorted by path with no duplicates")

    @classmethod
    def from_entries(cls, entries: Iterable[IndexEntry]) -> DigestIndex:
        """Build an index from entries in any order; duplicate paths are an error."""
        if not isinstance(entries, Iterable):
            raise DigestIndexError("entries must be an iterable of IndexEntry")
        items = tuple(entries)
        if not all(isinstance(item, IndexEntry) for item in items):
            raise DigestIndexError("entries must be an iterable of IndexEntry")
        return cls(tuple(sorted(items, key=lambda entry: entry.path)))

    def to_text(self) -> str:
        """Return the canonical text form (empty string for an empty index)."""
        return "".join(entry.to_line() + "\n" for entry in self.entries)

    def digest(self) -> str:
        """Return the SHA-256 hex digest of the canonical text form."""
        return hashlib.sha256(self.to_text().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EntryChange:
    """A path present in both indexes whose content or mode differs."""

    old: IndexEntry
    new: IndexEntry


@dataclass(frozen=True)
class Rename:
    """A removed file paired with an added file of identical content."""

    old: IndexEntry
    new: IndexEntry


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes.

    ``added``/``removed`` exclude files paired as renames.  ``modified`` holds
    same-path content changes and ``mode_changed`` same-path mode changes; a
    path whose content and mode both changed appears in both.  All tuples are
    sorted by path (renames by old path).
    """

    added: tuple[IndexEntry, ...]
    removed: tuple[IndexEntry, ...]
    modified: tuple[EntryChange, ...]
    mode_changed: tuple[EntryChange, ...]
    renamed: tuple[Rename, ...]

    @property
    def identical(self) -> bool:
        """True when the two indexes describe the same files."""
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def is_ignored(path: str, ignore: Iterable[str]) -> bool:
    """Return True if ``path`` or any of its parent directories matches a glob.

    Globs use ``fnmatch`` semantics on the whole relative path, so ``*`` also
    matches ``/``; ``build`` ignores ``build/`` and everything under it.
    """
    return _matches(_check_path(path), _check_globs(ignore))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> DigestIndex:
    """Index every regular file under ``root`` not matched by ``ignore``.

    Symlinks and other non-regular files are skipped and ignored directories
    are not descended into.
    """
    patterns = _check_globs(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError("root must be an existing directory")
    entries: list[IndexEntry] = []
    for dirpath, dirnames, filenames in os.walk(base):
        current = Path(dirpath)
        rel_dir = current.relative_to(base).as_posix()
        prefix = "" if rel_dir == "." else rel_dir + "/"
        kept = []
        for name in sorted(dirnames):
            full = current / name
            if not full.is_symlink() and not _matches(_check_path(prefix + name), patterns):
                kept.append(name)
        dirnames[:] = kept
        for name in sorted(filenames):
            rel = _check_path(prefix + name)
            full = current / name
            info = full.lstat()
            if not stat.S_ISREG(info.st_mode) or _matches(rel, patterns):
                continue
            try:
                sha256 = _sha256_file(full)
            except OSError as exc:
                raise DigestIndexError(f"cannot read {rel!r}") from exc
            entries.append(IndexEntry(rel, sha256, info.st_size, stat.S_IMODE(info.st_mode) & 0o777))
    return DigestIndex.from_entries(entries)


def parse_index(text: str) -> DigestIndex:
    """Parse canonical index text; lines must be sorted and newline-terminated."""
    if not isinstance(text, str):
        raise DigestIndexError(f"index text must be a string, got {type(text).__name__}")
    if not text:
        return DigestIndex()
    if not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    entries = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"line {number}: malformed index record")
        sha256, mode, size, path = match.groups()
        entries.append(IndexEntry(path, sha256, int(size), int(mode, 8)))
    return DigestIndex(tuple(entries))


def check_modes(index: DigestIndex, allowed: Iterable[int] = DEFAULT_ALLOWED_MODES) -> tuple[IndexEntry, ...]:
    """Return entries whose mode is not in ``allowed``, sorted by path."""
    if not isinstance(index, DigestIndex):
        raise DigestIndexError("index must be a DigestIndex")
    if isinstance(allowed, (str, bytes)) or not isinstance(allowed, Iterable):
        raise DigestIndexError("allowed must be an iterable of integer modes")
    modes = tuple(allowed)
    if not modes or not all(_is_int(mode) and 0 <= mode <= 0o777 for mode in modes):
        raise DigestIndexError("allowed must be a non-empty set of modes in 0..0o777")
    return tuple(entry for entry in index.entries if entry.mode not in modes)


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes, pairing removed/added files with equal content as renames.

    Within a group of removed and added files sharing a digest and size, paths
    are paired in sorted order; leftovers stay in ``removed``/``added``.
    """
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("old and new must be DigestIndex instances")
    old_by_path = {entry.path: entry for entry in old.entries}
    new_by_path = {entry.path: entry for entry in new.entries}

    modified: list[EntryChange] = []
    mode_changed: list[EntryChange] = []
    for path in sorted(old_by_path.keys() & new_by_path.keys()):
        before, after = old_by_path[path], new_by_path[path]
        if (before.sha256, before.size) != (after.sha256, after.size):
            modified.append(EntryChange(before, after))
        if before.mode != after.mode:
            mode_changed.append(EntryChange(before, after))

    removed = [entry for entry in old.entries if entry.path not in new_by_path]
    added = [entry for entry in new.entries if entry.path not in old_by_path]
    added_by_content: dict[tuple[str, int], list[IndexEntry]] = {}
    for entry in added:
        added_by_content.setdefault((entry.sha256, entry.size), []).append(entry)

    renamed: list[Rename] = []
    unmatched_removed: list[IndexEntry] = []
    for entry in removed:
        candidates = added_by_content.get((entry.sha256, entry.size))
        if candidates:
            renamed.append(Rename(entry, candidates.pop(0)))
        else:
            unmatched_removed.append(entry)
    paired = {rename.new.path for rename in renamed}

    return IndexDiff(
        added=tuple(entry for entry in added if entry.path not in paired),
        removed=tuple(unmatched_removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
