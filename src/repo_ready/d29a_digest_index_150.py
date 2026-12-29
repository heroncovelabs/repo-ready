"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

``build_index`` walks a directory (never following symlinks) and records, for
each regular file, its normalized relative POSIX path, SHA-256 digest, permission
bits (``st_mode & 0o777``) and size.  Files whose relative path or basename
matches an ignore glob (``fnmatch`` syntax) are skipped.

``diff_indexes`` compares two indexes and reports:

- ``added`` / ``removed``: paths present in only one index, after rename pairing;
- ``modified``: paths present in both whose content digest differs;
- ``mode_changed``: paths present in both whose permission bits differ;
- ``renamed``: ``(old_path, new_path)`` pairs whose content digests match, paired
  one-to-one in sorted order.

Every collection is sorted, so identical inputs always give identical results.
Malformed records and invalid arguments raise ``DigestIndexError``.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

MODE_MASK = 0o777

_CHUNK_SIZE = 1 << 16
_HEX = frozenset("0123456789abcdef")


class DigestIndexError(ValueError):
    """Raised for malformed records, invalid arguments, or unusable roots."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_path(path: object) -> str:
    if not isinstance(path, str):
        raise DigestIndexError("path must be a str")
    if (
        not path
        or "\\" in path
        or path.startswith("/")
        or any(ord(char) < 0x20 or ord(char) == 0x7F for char in path)
    ):
        raise DigestIndexError(f"invalid path: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"path must be a normalized relative POSIX path: {path!r}")
    return path


def _validate_patterns(ignore: object) -> tuple[str, ...]:
    if isinstance(ignore, str) or not isinstance(ignore, Iterable):
        raise DigestIndexError("ignore must be an iterable of glob strings")
    patterns = tuple(ignore)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern or "\0" in pattern:
            raise DigestIndexError(f"invalid ignore glob: {pattern!r}")
    return patterns


@dataclass(frozen=True)
class FileDigest:
    """One regular file: normalized relative path, SHA-256 hex, mode bits and size."""

    path: str
    sha256: str
    mode: int
    size: int

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.sha256, str) or len(self.sha256) != 64 or not set(self.sha256) <= _HEX:
            raise DigestIndexError(f"sha256 must be 64 lowercase hex digits: {self.path!r}")
        if not _is_int(self.mode) or not 0 <= self.mode <= MODE_MASK:
            raise DigestIndexError(f"mode must be an int in 0..0o777: {self.path!r}")
        if not _is_int(self.size) or self.size < 0:
            raise DigestIndexError(f"size must be a non-negative int: {self.path!r}")


@dataclass(frozen=True)
class DigestIndex:
    """Immutable index of files, stored sorted by path with unique paths."""

    entries: tuple[FileDigest, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, (list, tuple)):
            raise DigestIndexError("entries must be a list or tuple of FileDigest")
        items = tuple(self.entries)
        for item in items:
            if not isinstance(item, FileDigest):
                raise DigestIndexError(f"entry is not a FileDigest: {item!r}")
        if len({item.path for item in items}) != len(items):
            raise DigestIndexError("duplicate paths in index")
        object.__setattr__(self, "entries", tuple(sorted(items, key=lambda e: e.path)))

    def to_lines(self) -> tuple[str, ...]:
        """Canonical text lines: ``sha256  mode(octal)  size  path``, sorted by path."""
        return tuple(
            f"{entry.sha256}  {entry.mode:04o}  {entry.size}  {entry.path}"
            for entry in self.entries
        )

    def digest(self) -> str:
        """SHA-256 hex of the canonical text; the empty index hashes to SHA-256 of b''."""
        lines = self.to_lines()
        text = "".join(line + "\n" for line in lines)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every field is sorted and deterministic."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[str, ...] = ()
    renamed: tuple[tuple[str, str], ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ignored(rel: str, patterns: tuple[str, ...]) -> bool:
    basename = rel.rsplit("/", 1)[-1]
    return any(
        fnmatch.fnmatchcase(rel, pattern) or fnmatch.fnmatchcase(basename, pattern)
        for pattern in patterns
    )


def build_index(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> DigestIndex:
    """Index every regular file under ``root`` that no ignore glob matches.

    Symlinks are skipped.  Raises ``DigestIndexError`` when ``root`` is not an
    existing directory or when an ignore glob is not a non-empty string.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise DigestIndexError("root must be a path")
    patterns = _validate_patterns(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not a directory: {str(root)!r}")
    entries: list[FileDigest] = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames.sort()
        for name in sorted(filenames):
            full = Path(dirpath) / name
            if full.is_symlink() or not full.is_file():
                continue
            rel = full.relative_to(base).as_posix()
            if _ignored(rel, patterns):
                continue
            st = full.stat()
            entries.append(FileDigest(rel, _sha256_file(full), st.st_mode & MODE_MASK, st.st_size))
    return DigestIndex(tuple(entries))


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes, pairing removed and added files with equal digests as renames."""
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("both arguments must be DigestIndex instances")
    old_map = {entry.path: entry for entry in old.entries}
    new_map = {entry.path: entry for entry in new.entries}

    common = sorted(old_map.keys() & new_map.keys())
    modified = tuple(p for p in common if old_map[p].sha256 != new_map[p].sha256)
    mode_changed = tuple(p for p in common if old_map[p].mode != new_map[p].mode)

    only_old = sorted(old_map.keys() - new_map.keys())
    only_new = sorted(new_map.keys() - old_map.keys())

    candidates: dict[str, deque[str]] = defaultdict(deque)
    for path in only_new:
        candidates[new_map[path].sha256].append(path)

    renamed: list[tuple[str, str]] = []
    paired_old: set[str] = set()
    paired_new: set[str] = set()
    for path in only_old:
        queue = candidates.get(old_map[path].sha256)
        if queue:
            target = queue.popleft()
            renamed.append((path, target))
            paired_old.add(path)
            paired_new.add(target)

    return IndexDiff(
        added=tuple(p for p in only_new if p not in paired_new),
        removed=tuple(p for p in only_old if p not in paired_old),
        modified=modified,
        mode_changed=mode_changed,
        renamed=tuple(renamed),
    )
