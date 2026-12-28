"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

Pure standard library.  :func:`build_digest_index` walks a directory (without
following symlinks), hashes every regular file with SHA-256 and returns a
:class:`DigestIndex` mapping POSIX repository-relative paths to
:class:`FileEntry` records holding the digest, size and executable flag.

- ``ignore`` is a sequence of glob patterns matched against each relative
  POSIX path (``fnmatch`` semantics, ``*`` also matches ``/``); a directory
  whose own relative path matches a pattern is pruned entirely.
- Hidden ``.git`` directories are always skipped.

:func:`diff_digest_indexes` compares two indexes and returns a
:class:`DigestDiff` with the sorted ``added``, ``removed``, ``modified``
(content changed), ``mode_changed`` (executable flag changed, content equal)
and ``renamed`` pairs.  A rename is a removed path and an added path sharing
the same digest; pairing is greedy in sorted path order, so the result is
deterministic.

Malformed inputs (wrong types, empty or absolute paths, invalid digests,
negative sizes, unknown glob types) raise :class:`DigestIndexError`.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "DigestDiff",
    "DigestIndex",
    "DigestIndexError",
    "FileEntry",
    "build_digest_index",
    "diff_digest_indexes",
]

SKIPPED_DIRS = frozenset({".git"})
_HEX64 = re.compile(r"[0-9a-f]{64}")
_CHUNK = 1 << 16


class DigestIndexError(ValueError):
    """Raised when a digest index input is malformed."""


@dataclass(frozen=True, order=True)
class FileEntry:
    """One indexed file: lowercase SHA-256 hex digest, byte size and exec flag."""

    digest: str
    size: int
    executable: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.digest, str) or not _HEX64.fullmatch(self.digest):
            raise DigestIndexError(f"digest must be 64 lowercase hex characters, got {self.digest!r}")
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0:
            raise DigestIndexError(f"size must be a non-negative integer, got {self.size!r}")
        if not isinstance(self.executable, bool):
            raise DigestIndexError(f"executable must be a bool, got {self.executable!r}")


@dataclass(frozen=True)
class DigestIndex:
    """Mapping of POSIX relative path to :class:`FileEntry`, sorted by path."""

    files: dict[str, FileEntry] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validated: dict[str, FileEntry] = {}
        for path, entry in self.files.items():
            _check_relpath(path)
            if not isinstance(entry, FileEntry):
                raise DigestIndexError(f"entry for {path!r} must be a FileEntry, got {entry!r}")
            validated[path] = entry
        object.__setattr__(self, "files", dict(sorted(validated.items())))

    def __len__(self) -> int:
        return len(self.files)

    def paths(self) -> list[str]:
        """Return the indexed paths in sorted order."""
        return list(self.files)

    def to_dict(self) -> dict[str, dict[str, object]]:
        """Return a JSON-serialisable, deterministically ordered representation."""
        return {
            path: {"sha256": e.digest, "size": e.size, "executable": e.executable}
            for path, e in self.files.items()
        }


@dataclass(frozen=True)
class DigestDiff:
    """Differences between an old and a new :class:`DigestIndex`.

    ``renamed`` holds ``(old_path, new_path)`` pairs; those paths are not also
    listed in ``removed`` or ``added``.
    """

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[str, ...] = ()
    renamed: tuple[tuple[str, str], ...] = ()

    @property
    def unchanged(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def _check_relpath(path: object) -> str:
    if not isinstance(path, str) or not path.strip():
        raise DigestIndexError(f"path must be a non-empty string, got {path!r}")
    if "\\" in path or path.startswith("/"):
        raise DigestIndexError(f"path must be a relative POSIX path, got {path!r}")
    parts = path.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise DigestIndexError(f"path must not contain empty, '.' or '..' segments: {path!r}")
    return path


def _check_ignore(ignore: Iterable[str] | None) -> tuple[str, ...]:
    if ignore is None:
        return ()
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise DigestIndexError("ignore must be a sequence of glob strings, not a single string")
    patterns: list[str] = []
    for pattern in ignore:
        if not isinstance(pattern, str) or not pattern.strip():
            raise DigestIndexError(f"ignore globs must be non-empty strings, got {pattern!r}")
        patterns.append(pattern)
    return tuple(patterns)


def _ignored(relpath: str, patterns: tuple[str, ...]) -> bool:
    name = relpath.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatchcase(relpath, p) or fnmatch.fnmatchcase(name, p) for p in patterns)


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def build_digest_index(root: str | os.PathLike[str], *, ignore: Iterable[str] | None = None) -> DigestIndex:
    """Hash every regular file under ``root`` and return a :class:`DigestIndex`.

    Symlinks are neither followed nor indexed; ``.git`` is always skipped.
    ``ignore`` glob patterns exclude matching files and whole directories.
    Raises :class:`DigestIndexError` when ``root`` is not an existing directory
    or an ignore pattern is malformed.
    """
    patterns = _check_ignore(ignore)
    if not isinstance(root, (str, os.PathLike)):
        raise DigestIndexError(f"root must be a path, got {root!r}")
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not an existing directory: {str(root)!r}")

    files: dict[str, FileEntry] = {}
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        current = Path(dirpath)
        kept_dirs = []
        for d in sorted(dirnames):
            rel = (current / d).relative_to(base).as_posix()
            if d in SKIPPED_DIRS or _ignored(rel, patterns):
                continue
            if (current / d).is_symlink():
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            full = current / name
            rel = full.relative_to(base).as_posix()
            if _ignored(rel, patterns) or full.is_symlink():
                continue
            st = full.stat()
            if not stat.S_ISREG(st.st_mode):
                continue
            files[rel] = FileEntry(
                digest=_hash_file(full),
                size=st.st_size,
                executable=bool(st.st_mode & stat.S_IXUSR),
            )
    return DigestIndex(files)


def _coerce_index(index: object, label: str) -> DigestIndex:
    if isinstance(index, DigestIndex):
        return index
    if isinstance(index, Mapping):
        return DigestIndex(dict(index))
    raise DigestIndexError(f"{label} must be a DigestIndex or mapping, got {type(index).__name__}")


def diff_digest_indexes(old: DigestIndex | Mapping[str, FileEntry], new: DigestIndex | Mapping[str, FileEntry]) -> DigestDiff:
    """Compare two indexes and return a :class:`DigestDiff`.

    A path present in both with a different digest is ``modified``; with the
    same digest but a different executable flag it is ``mode_changed``.  A
    removed path and an added path with the same digest form a rename pair,
    matched greedily in sorted order.
    """
    old_idx = _coerce_index(old, "old")
    new_idx = _coerce_index(new, "new")

    added_paths = [p for p in new_idx.files if p not in old_idx.files]
    removed_paths = [p for p in old_idx.files if p not in new_idx.files]
    modified: list[str] = []
    mode_changed: list[str] = []
    for path in (p for p in old_idx.files if p in new_idx.files):
        a, b = old_idx.files[path], new_idx.files[path]
        if a.digest != b.digest:
            modified.append(path)
        elif a.executable != b.executable:
            mode_changed.append(path)

    by_digest: dict[str, list[str]] = {}
    for path in sorted(added_paths):
        by_digest.setdefault(new_idx.files[path].digest, []).append(path)
    renamed: list[tuple[str, str]] = []
    paired_added: set[str] = set()
    paired_removed: set[str] = set()
    for old_path in sorted(removed_paths):
        candidates = by_digest.get(old_idx.files[old_path].digest, [])
        for new_path in candidates:
            if new_path not in paired_added:
                paired_added.add(new_path)
                paired_removed.add(old_path)
                renamed.append((old_path, new_path))
                break

    return DigestDiff(
        added=tuple(sorted(p for p in added_paths if p not in paired_added)),
        removed=tuple(sorted(p for p in removed_paths if p not in paired_removed)),
        modified=tuple(sorted(modified)),
        mode_changed=tuple(sorted(mode_changed)),
        renamed=tuple(renamed),
    )
