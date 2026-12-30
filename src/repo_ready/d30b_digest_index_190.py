"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

``build_index`` walks a directory and records, for every regular file, its
POSIX relative path, SHA-256 digest and permission bits.  Symbolic links are
skipped, ignore globs are matched with ``fnmatch`` against the relative path
and the base name, and the result is sorted by path so identical trees always
produce identical indexes.

``diff_indexes`` compares two indexes and reports added, removed, modified
(content changed), and mode-changed files.  Removed and added files with the
same digest are paired as renames.  Invalid records raise ``DigestIndexError``.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

_HEX_DIGEST = re.compile(r"[0-9a-f]{64}")
_MAX_MODE = 0o7777
_CHUNK_SIZE = 1 << 16


class DigestIndexError(ValueError):
    """Raised for invalid paths, records, ignore globs or directories."""


@dataclass(frozen=True)
class FileEntry:
    """One regular file: POSIX relative ``path``, ``sha256`` hex digest and ``mode``."""

    path: str
    sha256: str
    mode: int

    def __post_init__(self) -> None:
        _check_path(self.path)
        if not isinstance(self.sha256, str) or not _HEX_DIGEST.fullmatch(self.sha256):
            raise DigestIndexError(f"invalid sha256 for {self.path!r}")
        if (
            not isinstance(self.mode, int)
            or isinstance(self.mode, bool)
            or not 0 <= self.mode <= _MAX_MODE
        ):
            raise DigestIndexError(f"invalid mode for {self.path!r}")


@dataclass(frozen=True)
class RenamePair:
    """A file removed at ``old_path`` and added at ``new_path`` with equal content."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted by path."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[str, ...] = ()
    renamed: tuple[RenamePair, ...] = field(default=())

    @property
    def identical(self) -> bool:
        """True when the two indexes contain the same files, content and modes."""
        return not (
            self.added or self.removed or self.modified or self.mode_changed
        )


def _check_path(path: object) -> None:
    if not isinstance(path, str) or not path:
        raise DigestIndexError("path must be a non-empty string")
    if path.startswith("/") or "\\" in path or "\x00" in path:
        raise DigestIndexError(f"path must be a relative POSIX path: {path!r}")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise DigestIndexError(f"path must be normalised: {path!r}")


def _matches(rel: str, patterns: Sequence[str]) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return any(
        fnmatch.fnmatchcase(rel, pat) or fnmatch.fnmatchcase(name, pat)
        for pat in patterns
    )


def _validate_patterns(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, str):
        raise DigestIndexError("ignore must be a sequence of glob strings, not a str")
    patterns = tuple(ignore)
    for pat in patterns:
        if not isinstance(pat, str) or not pat:
            raise DigestIndexError(f"ignore glob must be a non-empty string: {pat!r}")
    return patterns


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(
    root: str | os.PathLike[str], ignore: Iterable[str] = ()
) -> tuple[FileEntry, ...]:
    """Return a path-sorted index of regular files under ``root``.

    Symbolic links are skipped.  A file is excluded when its relative path or
    base name matches any ``ignore`` glob.  Raises ``DigestIndexError`` when
    ``root`` is not an existing directory or a glob is malformed.
    """
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not a directory: {str(root)!r}")
    patterns = _validate_patterns(ignore)
    entries: list[FileEntry] = []
    for current, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(
            d for d in dirnames if not os.path.islink(os.path.join(current, d))
        )
        for filename in sorted(filenames):
            full = Path(current, filename)
            if full.is_symlink() or not full.is_file():
                continue
            rel = full.relative_to(base).as_posix()
            if _matches(rel, patterns):
                continue
            mode = full.stat().st_mode & _MAX_MODE
            entries.append(FileEntry(rel, _sha256_file(full), mode))
    return tuple(sorted(entries, key=lambda entry: entry.path))


def _as_index(index: Iterable[FileEntry], label: str) -> dict[str, FileEntry]:
    result: dict[str, FileEntry] = {}
    for entry in index:
        if not isinstance(entry, FileEntry):
            raise DigestIndexError(f"{label} contains a non-FileEntry record")
        if entry.path in result:
            raise DigestIndexError(f"{label} has duplicate path {entry.path!r}")
        result[entry.path] = entry
    return result


def diff_indexes(
    old: Iterable[FileEntry], new: Iterable[FileEntry]
) -> IndexDiff:
    """Compare two indexes and report changes, pairing renames by digest.

    Paths present in both with different digests are ``modified``; with equal
    digests but different modes they are ``mode_changed``.  Removed and added
    paths sharing a digest are paired, in sorted order, as ``renamed``.
    """
    before = _as_index(old, "old")
    after = _as_index(new, "new")

    removed = sorted(path for path in before if path not in after)
    added = sorted(path for path in after if path not in before)
    common = sorted(path for path in before if path in after)

    modified = tuple(p for p in common if before[p].sha256 != after[p].sha256)
    mode_changed = tuple(
        p
        for p in common
        if before[p].sha256 == after[p].sha256 and before[p].mode != after[p].mode
    )

    free_added: list[str] = []
    renamed: list[RenamePair] = []
    by_digest: dict[str, list[str]] = {}
    for path in removed:
        by_digest.setdefault(before[path].sha256, []).append(path)
    paired_removed: set[str] = set()
    for path in added:
        candidates = by_digest.get(after[path].sha256)
        if candidates:
            old_path = candidates.pop(0)
            paired_removed.add(old_path)
            renamed.append(RenamePair(old_path, path, after[path].sha256))
        else:
            free_added.append(path)

    renamed.sort(key=lambda pair: pair.old_path)
    return IndexDiff(
        added=tuple(free_added),
        removed=tuple(p for p in removed if p not in paired_removed),
        modified=modified,
        mode_changed=mode_changed,
        renamed=tuple(renamed),
    )


def index_to_mapping(index: Iterable[FileEntry]) -> Mapping[str, FileEntry]:
    """Return the index keyed by path, validating records and uniqueness."""
    return _as_index(index, "index")
