"""Canonical SHA-256 file indexes, their diffs, and rename pairing (variant d29a-110).

``build_digest_index`` walks a directory tree and records, for every regular
file (and symlink, which is not followed), its POSIX-style relative path, the
SHA-256 of its contents and whether it is executable.  Paths matching any
``ignore`` glob are left out; a glob without ``/`` matches the basename at any
depth, and a directory matching a glob is pruned with its whole subtree.

``diff_indexes`` compares two indexes and reports added, removed, content
modified and mode-only changed paths.  A removed path and an added path with
the same content digest and executable flag are paired as a rename.  Pairing
is deterministic: sorted removed paths are matched to sorted added paths in
order.

Everything is standard library only.  Wrong argument types raise ``TypeError``;
wrong values (malformed paths or digests, duplicate paths, missing roots) raise
``DigestIndexError``, a ``ValueError`` subclass.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "DigestIndex",
    "DigestIndexError",
    "FileRecord",
    "IndexDiff",
    "RenamePair",
    "build_digest_index",
    "diff_indexes",
]

_CHUNK_SIZE = 1 << 16
_HEX64 = re.compile(r"[0-9a-f]{64}")


class DigestIndexError(ValueError):
    """Raised when a path, digest, record or index value is malformed."""


def _check_path(value: object, label: str) -> str:
    """Return ``value`` if it is a canonical relative POSIX path, else raise."""
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a str, not {type(value).__name__}")
    if not value:
        raise DigestIndexError(f"{label} must not be empty")
    if "\x00" in value or "\\" in value:
        raise DigestIndexError(f"{label} must not contain NUL or backslash")
    if value.startswith("/"):
        raise DigestIndexError(f"{label} must be relative")
    for part in value.split("/"):
        if part in ("", ".", ".."):
            raise DigestIndexError(f"{label} has an empty, '.' or '..' segment")
    return value


def _check_bool(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{label} must be a bool, not {type(value).__name__}")
    return value


def _check_digest(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a str, not {type(value).__name__}")
    if _HEX64.fullmatch(value) is None:
        raise DigestIndexError(f"{label} must be 64 lowercase hex characters")
    return value


@dataclass(frozen=True)
class FileRecord:
    """One indexed file: canonical relative ``path``, content ``sha256``, ``executable`` bit."""

    path: str
    sha256: str
    executable: bool

    def __post_init__(self) -> None:
        _check_path(self.path, "path")
        _check_digest(self.sha256, "sha256")
        _check_bool(self.executable, "executable")


@dataclass(frozen=True)
class DigestIndex:
    """A canonical, path-sorted collection of ``FileRecord`` with unique paths.

    Records passed in any order are sorted by path.  Duplicate paths raise
    ``DigestIndexError``.
    """

    records: tuple[FileRecord, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.records, (list, tuple)):
            raise TypeError(
                f"records must be a list or tuple, not {type(self.records).__name__}"
            )
        for record in self.records:
            if not isinstance(record, FileRecord):
                raise TypeError(
                    f"every record must be a FileRecord, not {type(record).__name__}"
                )
        ordered = tuple(sorted(self.records, key=lambda r: r.path))
        seen: set[str] = set()
        for record in ordered:
            if record.path in seen:
                raise DigestIndexError(f"duplicate path in index: {record.path!r}")
            seen.add(record.path)
        object.__setattr__(self, "records", ordered)

    @property
    def paths(self) -> tuple[str, ...]:
        """Sorted relative paths of every record."""
        return tuple(record.path for record in self.records)

    def get(self, path: str) -> FileRecord | None:
        """Return the record for ``path`` or ``None`` when it is not indexed."""
        _check_path(path, "path")
        for record in self.records:
            if record.path == path:
                return record
        return None


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path that carry the same content and mode."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences between an old and a new ``DigestIndex``, all sorted tuples.

    ``added``/``removed`` exclude paths reported in ``renamed``.  ``modified``
    lists paths whose content digest changed; ``mode_changed`` lists paths with
    the same content but a different executable bit.
    """

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[str, ...] = ()
    renamed: tuple[RenamePair, ...] = ()

    @property
    def identical(self) -> bool:
        """True when the two indexes hold the same paths, contents and modes."""
        return not (
            self.added or self.removed or self.modified or self.mode_changed or self.renamed
        )


def _is_ignored(relpath: str, name: str, patterns: tuple[str, ...]) -> bool:
    for pattern in patterns:
        if fnmatch.fnmatchcase(relpath, pattern):
            return True
        if "/" not in pattern and fnmatch.fnmatchcase(name, pattern):
            return True
    return False


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_digest_index(
    root: str | os.PathLike[str], ignore: Sequence[str] = ()
) -> DigestIndex:
    """Index every non-ignored file under ``root``.

    ``root`` must be an existing directory.  ``ignore`` is a list or tuple of
    non-empty glob strings; ``None`` is rejected rather than treated as empty.
    Symlinks are recorded by the digest of their target text and are never
    followed.  Other special files (sockets, devices, FIFOs) are skipped.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError(f"root must be a str or PathLike, not {type(root).__name__}")
    if not isinstance(ignore, (list, tuple)):
        raise TypeError(f"ignore must be a list or tuple, not {type(ignore).__name__}")
    patterns: list[str] = []
    for index, pattern in enumerate(ignore):
        if not isinstance(pattern, str):
            raise TypeError(
                f"ignore[{index}] must be a str, not {type(pattern).__name__}"
            )
        if not pattern or "\x00" in pattern:
            raise DigestIndexError(f"ignore[{index}] must be a non-empty glob")
        patterns.append(pattern)
    root_path = Path(root)
    if not root_path.is_dir():
        raise DigestIndexError(f"root is not an existing directory: {str(root_path)!r}")

    globs = tuple(patterns)
    records: list[FileRecord] = []
    for dirpath, dirnames, filenames in os.walk(root_path, followlinks=False):
        base = Path(dirpath)
        kept_dirs = []
        for name in sorted(dirnames):
            rel = (base / name).relative_to(root_path).as_posix()
            if _is_ignored(rel, name, globs):
                continue
            if (base / name).is_symlink():
                # Symlinks to directories appear in dirnames; record them as links.
                _append_entry(records, root_path, base / name, globs)
                continue
            kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            _append_entry(records, root_path, base / name, globs)
    return DigestIndex(tuple(records))


def _append_entry(
    records: list[FileRecord], root: Path, full: Path, globs: tuple[str, ...]
) -> None:
    rel = full.relative_to(root).as_posix()
    if _is_ignored(rel, full.name, globs):
        return
    st = os.lstat(full)
    if stat.S_ISLNK(st.st_mode):
        target = os.readlink(full)
        digest = hashlib.sha256(os.fsencode(target)).hexdigest()
        records.append(FileRecord(rel, digest, False))
    elif stat.S_ISREG(st.st_mode):
        records.append(
            FileRecord(rel, _hash_file(full), bool(st.st_mode & stat.S_IXUSR))
        )


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes and return a deterministic ``IndexDiff``."""
    if not isinstance(old, DigestIndex):
        raise TypeError(f"old must be a DigestIndex, not {type(old).__name__}")
    if not isinstance(new, DigestIndex):
        raise TypeError(f"new must be a DigestIndex, not {type(new).__name__}")

    old_by_path = {r.path: r for r in old.records}
    new_by_path = {r.path: r for r in new.records}

    modified: list[str] = []
    mode_changed: list[str] = []
    for path in sorted(old_by_path.keys() & new_by_path.keys()):
        before, after = old_by_path[path], new_by_path[path]
        if before.sha256 != after.sha256:
            modified.append(path)
        elif before.executable != after.executable:
            mode_changed.append(path)

    removed_paths = sorted(old_by_path.keys() - new_by_path.keys())
    added_paths = sorted(new_by_path.keys() - old_by_path.keys())

    # Pair removals with additions sharing content digest and executable bit.
    waiting: dict[tuple[str, bool], list[str]] = {}
    for path in removed_paths:
        record = old_by_path[path]
        waiting.setdefault((record.sha256, record.executable), []).append(path)
    renamed: list[RenamePair] = []
    paired_new: set[str] = set()
    for path in added_paths:
        record = new_by_path[path]
        queue = waiting.get((record.sha256, record.executable))
        if queue:
            old_path = queue.pop(0)
            renamed.append(RenamePair(old_path, path, record.sha256))
            paired_new.add(path)
    paired_old = {pair.old_path for pair in renamed}

    return IndexDiff(
        added=tuple(p for p in added_paths if p not in paired_new),
        removed=tuple(p for p in removed_paths if p not in paired_old),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(sorted(renamed, key=lambda pair: (pair.old_path, pair.new_path))),
    )
