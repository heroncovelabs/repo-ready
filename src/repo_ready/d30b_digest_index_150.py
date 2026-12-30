"""Canonical SHA-256 file indexes, ignore globs, mode checks and rename pairing.

``build_digest_index`` walks a directory tree (without following symbolic
links) and records, for every regular file, its POSIX relative path, SHA-256
digest, permission bits and size.  Paths matching any ignore glob are left
out.  ``DigestIndex`` always holds its entries sorted by path, so the same
tree always yields the same index, the same canonical text and the same
``index_digest``.

``diff_indexes`` compares two indexes and reports added, removed, modified
(content changed), mode-changed and renamed files.  A rename is an removed
path and an added path with the same digest and mode, paired one-to-one in
sorted order.  ``find_mode_violations`` lists files whose permission bits are
outside an allowed set.

``parse_canonical_text`` reads the text form written by
``to_canonical_text``; malformed lines raise ``DigestIndexError``.

Invalid arguments raise ``TypeError`` when the type is wrong and
``DigestIndexError`` (a ``ValueError``) when the value is malformed.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

__all__ = [
    "DEFAULT_ALLOWED_MODES",
    "DigestIndex",
    "DigestIndexError",
    "FileDigest",
    "IndexDiff",
    "RenamePair",
    "build_digest_index",
    "diff_indexes",
    "find_mode_violations",
    "index_digest",
    "parse_canonical_text",
    "to_canonical_text",
]

DEFAULT_ALLOWED_MODES: Final[frozenset[int]] = frozenset({0o644, 0o755})

_HEX64 = re.compile(r"[0-9a-f]{64}")
_LINE = re.compile(r"([0-9a-f]{64})  ([0-7]{4})  (0|[1-9][0-9]*)  (.+)")
_MAX_MODE: Final[int] = 0o7777
_CHUNK_SIZE: Final[int] = 1 << 16


class DigestIndexError(ValueError):
    """Raised for malformed records, paths, globs or unreadable trees."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_path(path: object) -> str:
    if not isinstance(path, str):
        raise TypeError(f"path must be str, not {type(path).__name__}")
    if not path or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in path):
        raise DigestIndexError("path must be non-empty and free of control characters")
    if path.startswith("/") or path.endswith("/"):
        raise DigestIndexError("path must be relative and must not end with '/'")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError("path must not contain empty, '.' or '..' segments")
    return path


def _check_mode(mode: object) -> int:
    if not _is_int(mode):
        raise TypeError(f"mode must be int, not {type(mode).__name__}")
    if not 0 <= mode <= _MAX_MODE:
        raise DigestIndexError("mode must be between 0 and 0o7777")
    return mode


def _check_globs(ignore: Iterable[str] | None) -> tuple[str, ...]:
    if ignore is None:
        return ()
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise TypeError("ignore must be an iterable of str patterns")
    patterns: list[str] = []
    for pattern in ignore:
        if not isinstance(pattern, str):
            raise TypeError(f"ignore pattern must be str, not {type(pattern).__name__}")
        if not pattern or "\x00" in pattern:
            raise DigestIndexError("ignore pattern must be non-empty and contain no NUL")
        patterns.append(pattern)
    return tuple(patterns)


@dataclass(frozen=True)
class FileDigest:
    """One regular file: relative POSIX ``path``, lowercase hex ``sha256``, ``mode`` and ``size``."""

    path: str
    sha256: str
    mode: int
    size: int

    def __post_init__(self) -> None:
        _check_path(self.path)
        if not isinstance(self.sha256, str):
            raise TypeError(f"sha256 must be str, not {type(self.sha256).__name__}")
        if not _HEX64.fullmatch(self.sha256):
            raise DigestIndexError("sha256 must be 64 lowercase hex characters")
        _check_mode(self.mode)
        if not _is_int(self.size):
            raise TypeError(f"size must be int, not {type(self.size).__name__}")
        if self.size < 0:
            raise DigestIndexError("size must be non-negative")


@dataclass(frozen=True)
class DigestIndex:
    """Entries sorted by path with unique paths."""

    entries: tuple[FileDigest, ...]

    def __post_init__(self) -> None:
        if isinstance(self.entries, (str, bytes)) or not isinstance(self.entries, Iterable):
            raise TypeError("entries must be an iterable of FileDigest")
        items = tuple(self.entries)
        for item in items:
            if not isinstance(item, FileDigest):
                raise TypeError(f"entry must be FileDigest, not {type(item).__name__}")
        ordered = tuple(sorted(items, key=lambda e: e.path))
        for left, right in zip(ordered, ordered[1:]):
            if left.path == right.path:
                raise DigestIndexError(f"duplicate path in index: {left.path}")
        object.__setattr__(self, "entries", ordered)

    def paths(self) -> tuple[str, ...]:
        """Sorted relative paths of every entry."""
        return tuple(entry.path for entry in self.entries)

    def get(self, path: str) -> FileDigest | None:
        """Return the entry for ``path`` or ``None`` when absent."""
        _check_path(path)
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None


@dataclass(frozen=True)
class RenamePair:
    """A file that moved from ``old_path`` to ``new_path`` with identical digest and mode."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences from an old index to a new one; every tuple is sorted."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[str, ...]
    renamed: tuple[RenamePair, ...]

    @property
    def identical(self) -> bool:
        """True when nothing was added, removed, modified, re-moded or renamed."""
        return not (
            self.added or self.removed or self.modified or self.mode_changed or self.renamed
        )


def build_digest_index(
    root: str | os.PathLike[str], *, ignore: Iterable[str] | None = None
) -> DigestIndex:
    """Hash every regular file under ``root`` whose relative path matches no glob in ``ignore``.

    Globs are matched with ``fnmatch.fnmatchcase`` against the full relative
    POSIX path, so ``*`` also crosses ``/``.  Symbolic links are skipped.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError(f"root must be str or PathLike, not {type(root).__name__}")
    base = os.fspath(root)
    if not isinstance(base, str):
        raise TypeError("root must be a str path")
    if "\x00" in base:
        raise DigestIndexError("root must not contain NUL")
    if not os.path.isdir(base):
        raise DigestIndexError("root must be an existing directory")
    patterns = _check_globs(ignore)

    def _on_error(exc: OSError) -> None:
        raise DigestIndexError(f"cannot read directory under root: {exc.strerror}") from exc

    entries: list[FileDigest] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False, onerror=_on_error):
        dirnames.sort()
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            info = os.lstat(full)
            if not stat.S_ISREG(info.st_mode):
                continue
            rel = os.path.relpath(full, base).replace(os.sep, "/")
            if any(fnmatch.fnmatchcase(rel, pattern) for pattern in patterns):
                continue
            digest, size = _hash_file(full)
            entries.append(FileDigest(rel, digest, info.st_mode & _MAX_MODE, size))
    return DigestIndex(tuple(entries))


def _hash_file(path: str) -> tuple[str, int]:
    sha = hashlib.sha256()
    size = 0
    try:
        with open(path, "rb") as handle:
            while chunk := handle.read(_CHUNK_SIZE):
                sha.update(chunk)
                size += len(chunk)
    except OSError as exc:
        raise DigestIndexError(f"cannot read file: {exc.strerror}") from exc
    return sha.hexdigest(), size


def to_canonical_text(index: DigestIndex) -> str:
    """Render one ``<sha256>  <mode:04o>  <size>  <path>`` line per entry, newline-terminated."""
    if not isinstance(index, DigestIndex):
        raise TypeError(f"index must be DigestIndex, not {type(index).__name__}")
    return "".join(
        f"{e.sha256}  {e.mode:04o}  {e.size}  {e.path}\n" for e in index.entries
    )


def parse_canonical_text(text: str) -> DigestIndex:
    """Parse the output of ``to_canonical_text``; any malformed line raises ``DigestIndexError``."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    if text and not text.endswith("\n"):
        raise DigestIndexError("canonical text must end with a newline")
    entries: list[FileDigest] = []
    for number, line in enumerate(text.splitlines(), start=1):
        match = _LINE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"malformed canonical record on line {number}")
        digest, mode, size, path = match.groups()
        entries.append(FileDigest(path, digest, int(mode, 8), int(size)))
    return DigestIndex(tuple(entries))


def index_digest(index: DigestIndex) -> str:
    """SHA-256 hex digest of the canonical text of ``index``."""
    return hashlib.sha256(to_canonical_text(index).encode("utf-8")).hexdigest()


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes; pair removed and added files with equal digest and mode as renames."""
    if not isinstance(old, DigestIndex):
        raise TypeError(f"old must be DigestIndex, not {type(old).__name__}")
    if not isinstance(new, DigestIndex):
        raise TypeError(f"new must be DigestIndex, not {type(new).__name__}")
    old_map = {e.path: e for e in old.entries}
    new_map = {e.path: e for e in new.entries}

    added = sorted(p for p in new_map if p not in old_map)
    removed = sorted(p for p in old_map if p not in new_map)
    modified: list[str] = []
    mode_changed: list[str] = []
    for path in sorted(old_map.keys() & new_map.keys()):
        before, after = old_map[path], new_map[path]
        if before.sha256 != after.sha256:
            modified.append(path)
        if before.mode != after.mode:
            mode_changed.append(path)

    available: dict[tuple[str, int], list[str]] = {}
    for path in removed:
        entry = old_map[path]
        available.setdefault((entry.sha256, entry.mode), []).append(path)
    renamed: list[RenamePair] = []
    paired_added: set[str] = set()
    paired_removed: set[str] = set()
    for path in added:
        entry = new_map[path]
        candidates = available.get((entry.sha256, entry.mode))
        if candidates:
            source = candidates.pop(0)
            renamed.append(RenamePair(source, path, entry.sha256))
            paired_added.add(path)
            paired_removed.add(source)

    return IndexDiff(
        added=tuple(p for p in added if p not in paired_added),
        removed=tuple(p for p in removed if p not in paired_removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(sorted(renamed, key=lambda r: (r.old_path, r.new_path))),
    )


def find_mode_violations(
    index: DigestIndex, allowed_modes: Iterable[int] | None = None
) -> tuple[str, ...]:
    """Sorted paths whose permission bits are not in ``allowed_modes`` (default ``DEFAULT_ALLOWED_MODES``)."""
    if not isinstance(index, DigestIndex):
        raise TypeError(f"index must be DigestIndex, not {type(index).__name__}")
    if allowed_modes is None:
        allowed = DEFAULT_ALLOWED_MODES
    else:
        if isinstance(allowed_modes, (str, bytes)) or not isinstance(allowed_modes, Iterable):
            raise TypeError("allowed_modes must be an iterable of int")
        allowed = frozenset(_check_mode(m) for m in allowed_modes)
    return tuple(sorted(e.path for e in index.entries if e.mode not in allowed))
