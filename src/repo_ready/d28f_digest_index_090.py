"""Canonical SHA-256 file indexes: build, render, parse and diff (variant d28f-090).

``build_index`` walks a directory and records, for every regular file, its
POSIX-style relative path, SHA-256 content digest and permission bits.  Files
matching any ``ignore`` glob (matched against the relative path or the base
name, via ``fnmatchcase``) are left out.  Symbolic links and other non-regular
files are not followed and not recorded.

``diff_indexes`` compares two indexes and reports added, removed, modified
(content changed), mode-changed and renamed files.  A rename pairs a removed
path with an added path that have the same digest and mode; pairing is done in
sorted path order so the result is deterministic.

Canonical text form (``render_index`` / ``parse_index``): one line per entry,
sorted by path, ``<sha256>  <mode as 4 octal digits>  <path>\\n``.

Wrong argument types raise ``TypeError``; well-typed but invalid values raise
``DigestIndexError`` (a ``ValueError`` subclass).  Standard library only.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
from dataclasses import dataclass
from os import PathLike
from pathlib import Path, PurePosixPath
from typing import Iterable, Sequence

__all__ = [
    "DigestEntry",
    "DigestIndex",
    "DigestIndexError",
    "IndexDiff",
    "RenamePair",
    "build_index",
    "diff_indexes",
    "parse_index",
    "render_index",
]

_HEX64 = re.compile(r"[0-9a-f]{64}")
_MAX_MODE = 0o7777
_CHUNK_SIZE = 1 << 16


class DigestIndexError(ValueError):
    """Raised for well-typed but invalid index data, globs, or directories."""


def _check_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def _check_relpath(value: object, name: str) -> str:
    text = _check_str(value, name)
    if not text:
        raise DigestIndexError(f"{name} must not be empty")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text):
        raise DigestIndexError(f"{name} must not contain control characters")
    if "\\" in text:
        raise DigestIndexError(f"{name} must use '/' separators")
    if text.startswith("/"):
        raise DigestIndexError(f"{name} must be relative")
    parts = text.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise DigestIndexError(f"{name} has an empty, '.' or '..' segment")
    return text


def _check_mode(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, not {type(value).__name__}")
    if not 0 <= value <= _MAX_MODE:
        raise DigestIndexError(f"{name} must be between 0 and 0o7777")
    return value


def _check_digest(value: object, name: str) -> str:
    text = _check_str(value, name)
    if not _HEX64.fullmatch(text):
        raise DigestIndexError(f"{name} must be 64 lowercase hex characters")
    return text


def _check_globs(ignore: object) -> tuple[str, ...]:
    if ignore is None:
        return ()
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, (list, tuple)):
        raise TypeError("ignore must be a list or tuple of str")
    patterns: list[str] = []
    for pattern in ignore:
        text = _check_str(pattern, "ignore pattern")
        if not text:
            raise DigestIndexError("ignore pattern must not be empty")
        if "\0" in text:
            raise DigestIndexError("ignore pattern must not contain NUL")
        patterns.append(text)
    return tuple(patterns)


@dataclass(frozen=True)
class DigestEntry:
    """One regular file: relative POSIX path, SHA-256 hex digest, permission bits."""

    path: str
    sha256: str
    mode: int

    def __post_init__(self) -> None:
        _check_relpath(self.path, "path")
        _check_digest(self.sha256, "sha256")
        _check_mode(self.mode, "mode")


@dataclass(frozen=True)
class DigestIndex:
    """Entries sorted by path with unique paths."""

    entries: tuple[DigestEntry, ...]

    def __post_init__(self) -> None:
        if isinstance(self.entries, (str, bytes)) or not isinstance(
            self.entries, (list, tuple)
        ):
            raise TypeError("entries must be a list or tuple of DigestEntry")
        for entry in self.entries:
            if not isinstance(entry, DigestEntry):
                raise TypeError(
                    f"entries must hold DigestEntry, not {type(entry).__name__}"
                )
        ordered = tuple(sorted(self.entries, key=lambda e: e.path))
        seen: set[str] = set()
        for entry in ordered:
            if entry.path in seen:
                raise DigestIndexError(f"duplicate path: {entry.path}")
            seen.add(entry.path)
        object.__setattr__(self, "entries", ordered)

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, path: str) -> DigestEntry | None:
        """Return the entry for ``path`` or ``None`` when it is not indexed."""
        _check_relpath(path, "path")
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None


@dataclass(frozen=True)
class RenamePair:
    """A file that moved from ``old_path`` to ``new_path`` with identical content and mode."""

    old_path: str
    new_path: str
    sha256: str
    mode: int


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted by path."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[str, ...]
    renamed: tuple[RenamePair, ...]

    @property
    def identical(self) -> bool:
        """True when the two indexes contain the same files, digests and modes."""
        return not (
            self.added
            or self.removed
            or self.modified
            or self.mode_changed
            or self.renamed
        )


def _walk_files(root: Path, patterns: Sequence[str]) -> Iterable[tuple[str, Path]]:
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for name in sorted(filenames):
            full = Path(dirpath) / name
            rel = full.relative_to(root).as_posix()
            if any(
                fnmatch.fnmatchcase(rel, pat) or fnmatch.fnmatchcase(name, pat)
                for pat in patterns
            ):
                continue
            if full.is_symlink() or not full.is_file():
                continue
            yield rel, full


def _digest_file(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            sha.update(chunk)
    return sha.hexdigest()


def build_index(
    root: str | PathLike[str], *, ignore: Sequence[str] | None = None
) -> DigestIndex:
    """Index every regular file under ``root``, skipping files matched by ``ignore``."""
    if not isinstance(root, (str, PathLike)):
        raise TypeError(
            f"root must be str or PathLike, not {type(root).__name__}"
        )
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not a directory: {base.name or '.'}")
    patterns = _check_globs(ignore)
    entries = []
    for rel, full in _walk_files(base, patterns):
        mode = full.stat().st_mode & _MAX_MODE
        entries.append(DigestEntry(rel, _digest_file(full), mode))
    return DigestIndex(tuple(entries))


def render_index(index: DigestIndex) -> str:
    """Return the canonical text form of ``index``."""
    if not isinstance(index, DigestIndex):
        raise TypeError(f"index must be DigestIndex, not {type(index).__name__}")
    return "".join(
        f"{e.sha256}  {e.mode:04o}  {e.path}\n" for e in index.entries
    )


def parse_index(text: str) -> DigestIndex:
    """Parse the canonical text form produced by ``render_index``."""
    _check_str(text, "text")
    entries = []
    for number, line in enumerate(text.splitlines(), start=1):
        fields = line.split("  ", 2)
        if len(fields) != 3:
            raise DigestIndexError(f"line {number}: expected 3 fields")
        digest, mode_text, path = fields
        if not re.fullmatch(r"[0-7]{4}", mode_text):
            raise DigestIndexError(f"line {number}: mode must be 4 octal digits")
        entries.append(
            DigestEntry(path, digest, int(mode_text, 8))
        )
    return DigestIndex(tuple(entries))


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes and report additions, removals, changes and renames."""
    if not isinstance(old, DigestIndex):
        raise TypeError(f"old must be DigestIndex, not {type(old).__name__}")
    if not isinstance(new, DigestIndex):
        raise TypeError(f"new must be DigestIndex, not {type(new).__name__}")

    old_map = {e.path: e for e in old.entries}
    new_map = {e.path: e for e in new.entries}
    removed_paths = sorted(p for p in old_map if p not in new_map)
    added_paths = sorted(p for p in new_map if p not in old_map)

    modified: list[str] = []
    mode_changed: list[str] = []
    for path in sorted(set(old_map) & set(new_map)):
        before, after = old_map[path], new_map[path]
        if before.sha256 != after.sha256:
            modified.append(path)
        if before.mode != after.mode:
            mode_changed.append(path)

    # Pair removed and added paths that share (sha256, mode), in sorted order.
    pool: dict[tuple[str, int], list[str]] = {}
    for path in added_paths:
        entry = new_map[path]
        pool.setdefault((entry.sha256, entry.mode), []).append(path)
    renamed: list[RenamePair] = []
    paired_removed: set[str] = set()
    paired_added: set[str] = set()
    for path in removed_paths:
        entry = old_map[path]
        candidates = pool.get((entry.sha256, entry.mode))
        if candidates:
            target = candidates.pop(0)
            renamed.append(RenamePair(path, target, entry.sha256, entry.mode))
            paired_removed.add(path)
            paired_added.add(target)
    renamed.sort(key=lambda r: (r.old_path, r.new_path))

    return IndexDiff(
        added=tuple(p for p in added_paths if p not in paired_added),
        removed=tuple(p for p in removed_paths if p not in paired_removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
