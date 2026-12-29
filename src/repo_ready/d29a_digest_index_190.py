"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

``build_digest_index`` walks a directory tree and records, for every regular
file, its POSIX-style relative path, SHA-256 digest and permission bits.
Symbolic links and other non-regular files are skipped, and symlinked
directories are never followed.  Entries are always sorted by path, so the same
tree always yields an equal ``DigestIndex``.

``diff_digest_indexes`` compares two indexes and reports added, removed,
content-modified and mode-changed paths.  Removed and added files with the same
digest are paired as renames (deterministically, in sorted order).

Ignore patterns are ``fnmatch``-style globs matched case-sensitively against
the relative path and, for patterns without ``/``, also against the final path
component.  A matching directory is pruned with everything beneath it.

Invalid arguments raise ``DigestIndexError`` (a ``ValueError``) naming the
offending argument; error messages never include file contents.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

__all__ = [
    "DigestIndex",
    "DigestIndexError",
    "FileRecord",
    "IndexDiff",
    "ModeChange",
    "ContentChange",
    "RenamePair",
    "build_digest_index",
    "diff_digest_indexes",
]

_CHUNK_SIZE = 1 << 16
_HEX = frozenset("0123456789abcdef")
_MAX_MODE = 0o7777


class DigestIndexError(ValueError):
    """Raised when an argument or record is malformed or unusable."""


def _validate_path(value: object, label: str) -> str:
    if type(value) is not str:  # noqa: E721 - reject str subclasses and non-strings
        raise DigestIndexError(f"{label} must be a str")
    if not value or "\x00" in value or "\\" in value:
        raise DigestIndexError(f"{label} must be a non-empty relative POSIX path")
    pure = PurePosixPath(value)
    if pure.is_absolute() or any(part in ("", ".", "..") for part in pure.parts):
        raise DigestIndexError(f"{label} must be a normalized relative path")
    if pure.as_posix() != value:
        raise DigestIndexError(f"{label} must be a normalized relative path")
    return value


def _validate_sha256(value: object, label: str) -> str:
    if type(value) is not str or len(value) != 64 or not set(value) <= _HEX:
        raise DigestIndexError(f"{label} must be 64 lowercase hex characters")
    return value


def _validate_mode(value: object, label: str) -> int:
    if type(value) is not int or not 0 <= value <= _MAX_MODE:
        raise DigestIndexError(f"{label} must be an int in 0..0o7777")
    return value


@dataclass(frozen=True)
class FileRecord:
    """One regular file: relative POSIX ``path``, ``sha256`` hex digest and ``mode`` bits."""

    path: str
    sha256: str
    mode: int

    def __post_init__(self) -> None:
        _validate_path(self.path, "path")
        _validate_sha256(self.sha256, "sha256")
        _validate_mode(self.mode, "mode")


@dataclass(frozen=True)
class DigestIndex:
    """Immutable, path-sorted collection of ``FileRecord`` with unique paths."""

    records: tuple[FileRecord, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.records, (tuple, list)):
            raise DigestIndexError("records must be a tuple or list of FileRecord")
        for record in self.records:
            if type(record) is not FileRecord:
                raise DigestIndexError("records must contain only FileRecord values")
        ordered = tuple(sorted(self.records, key=lambda r: r.path))
        seen: set[str] = set()
        for record in ordered:
            if record.path in seen:
                raise DigestIndexError(f"duplicate path in index: {record.path}")
            seen.add(record.path)
        object.__setattr__(self, "records", ordered)

    def __len__(self) -> int:
        return len(self.records)

    @property
    def paths(self) -> tuple[str, ...]:
        """Sorted relative paths of every record."""
        return tuple(record.path for record in self.records)

    def by_path(self) -> dict[str, FileRecord]:
        """Mapping from relative path to its record."""
        return {record.path: record for record in self.records}


@dataclass(frozen=True)
class ModeChange:
    """A path present in both indexes whose permission bits differ."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class ContentChange:
    """A path present in both indexes whose SHA-256 digest differs."""

    path: str
    old_sha256: str
    new_sha256: str


@dataclass(frozen=True)
class RenamePair:
    """A file removed from ``old_path`` and added at ``new_path`` with identical content."""

    old_path: str
    new_path: str
    sha256: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class IndexDiff:
    """Differences between an old and a new ``DigestIndex``.

    ``added`` and ``removed`` list paths not paired as renames; every tuple is
    sorted.  ``renamed`` is sorted by ``old_path``.
    """

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[ContentChange, ...] = ()
    mode_changed: tuple[ModeChange, ...] = ()
    renamed: tuple[RenamePair, ...] = ()

    @property
    def identical(self) -> bool:
        """True when the two indexes hold the same files with the same content and modes."""
        return not (
            self.added
            or self.removed
            or self.modified
            or self.mode_changed
            or self.renamed
        )


def _validate_ignore(ignore: object) -> tuple[str, ...]:
    if ignore is None:
        return ()
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise DigestIndexError("ignore must be an iterable of glob strings")
    patterns: list[str] = []
    for pattern in ignore:
        if type(pattern) is not str or not pattern or "\x00" in pattern:
            raise DigestIndexError("ignore patterns must be non-empty str values")
        patterns.append(pattern)
    return tuple(patterns)


def _is_ignored(relative: str, name: str, patterns: tuple[str, ...]) -> bool:
    for pattern in patterns:
        if fnmatch.fnmatchcase(relative, pattern):
            return True
        if "/" not in pattern and fnmatch.fnmatchcase(name, pattern):
            return True
    return False


def _hash_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def build_digest_index(
    root: Path | str, ignore: Iterable[str] | None = None
) -> DigestIndex:
    """Index every regular file under ``root`` that no ``ignore`` glob matches.

    ``root`` must be an existing directory.  Symlinks are not followed and are
    not indexed.  Raises ``DigestIndexError`` for a bad ``root`` or ``ignore``.
    """
    if not isinstance(root, (str, Path)) or isinstance(root, bytes):
        raise DigestIndexError("root must be a str or Path")
    if isinstance(root, str) and (not root or "\x00" in root):
        raise DigestIndexError("root must be a non-empty path")
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError("root must be an existing directory")
    patterns = _validate_ignore(ignore)

    records: list[FileRecord] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        current = Path(dirpath)
        kept_dirs = []
        for name in sorted(dirnames):
            relative = (current / name).relative_to(base).as_posix()
            if _is_ignored(relative, name, patterns):
                continue
            kept_dirs.append(name)
        dirnames[:] = kept_dirs

        for name in sorted(filenames):
            full = current / name
            relative = full.relative_to(base).as_posix()
            if _is_ignored(relative, name, patterns):
                continue
            info = os.lstat(full)
            if not stat.S_ISREG(info.st_mode):
                continue
            records.append(
                FileRecord(
                    path=relative,
                    sha256=_hash_file(str(full)),
                    mode=stat.S_IMODE(info.st_mode),
                )
            )
    return DigestIndex(tuple(records))


def _check_index(value: object, label: str) -> DigestIndex:
    if type(value) is not DigestIndex:
        raise DigestIndexError(f"{label} must be a DigestIndex")
    return value


def diff_digest_indexes(
    old: DigestIndex,
    new: DigestIndex,
    *,
    check_mode: bool = True,
    detect_renames: bool = True,
) -> IndexDiff:
    """Compare two indexes and report what changed from ``old`` to ``new``.

    With ``detect_renames``, a removed and an added path with the same digest
    are paired in sorted order (one-to-one per digest) and reported as renames.
    With ``check_mode``, permission-bit changes are reported, including for
    renamed files.  Both flags must be ``bool``.
    """
    _check_index(old, "old")
    _check_index(new, "new")
    if type(check_mode) is not bool:
        raise DigestIndexError("check_mode must be a bool")
    if type(detect_renames) is not bool:
        raise DigestIndexError("detect_renames must be a bool")

    old_map: Mapping[str, FileRecord] = old.by_path()
    new_map: Mapping[str, FileRecord] = new.by_path()

    removed_paths = sorted(old_map.keys() - new_map.keys())
    added_paths = sorted(new_map.keys() - old_map.keys())

    modified: list[ContentChange] = []
    mode_changed: list[ModeChange] = []
    for path in sorted(old_map.keys() & new_map.keys()):
        before, after = old_map[path], new_map[path]
        if before.sha256 != after.sha256:
            modified.append(ContentChange(path, before.sha256, after.sha256))
        if check_mode and before.mode != after.mode:
            mode_changed.append(ModeChange(path, before.mode, after.mode))

    renamed: list[RenamePair] = []
    if detect_renames:
        added_by_digest: dict[str, list[str]] = {}
        for path in added_paths:
            added_by_digest.setdefault(new_map[path].sha256, []).append(path)
        paired_removed: set[str] = set()
        paired_added: set[str] = set()
        for old_path in removed_paths:
            digest = old_map[old_path].sha256
            candidates = added_by_digest.get(digest)
            if not candidates:
                continue
            new_path = candidates.pop(0)
            paired_removed.add(old_path)
            paired_added.add(new_path)
            renamed.append(
                RenamePair(
                    old_path=old_path,
                    new_path=new_path,
                    sha256=digest,
                    old_mode=old_map[old_path].mode,
                    new_mode=new_map[new_path].mode,
                )
            )
        removed_paths = [p for p in removed_paths if p not in paired_removed]
        added_paths = [p for p in added_paths if p not in paired_added]

    return IndexDiff(
        added=tuple(added_paths),
        removed=tuple(removed_paths),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
