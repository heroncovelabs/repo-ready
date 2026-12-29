"""Canonical SHA-256 file indexes, index diffs, and rename pairing (d29a-210).

``build_index`` walks a directory tree and records, for every regular file,
its POSIX-style relative path, permission bits (``mode``), byte size and
SHA-256 digest.  Symbolic links are not followed and not recorded.  Paths
matching any ignore glob are skipped; a glob is matched with ``fnmatchcase``
against the relative path and against each of its ancestor directories, so a
pattern naming a directory prunes everything beneath it.

``diff_indexes`` compares two indexes and reports added, removed, modified
(content or size changed), mode-changed paths, and renames.  A rename is a
removed path and an added path with the same SHA-256 digest; pairs are formed
in sorted order so the result is deterministic.

``index_digest`` gives a single SHA-256 over the canonical text form of an
index, so two indexes can be compared by one string.

Only the standard library is used.  Wrong argument types raise ``TypeError``;
wrong values (malformed paths, digests, sizes, modes, duplicate paths, missing
directories) raise ``DigestIndexError``, a ``ValueError`` subclass.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Union

__all__ = [
    "DigestIndexError",
    "FileRecord",
    "DigestIndex",
    "RenamePair",
    "DigestDiff",
    "build_index",
    "index_from_records",
    "diff_indexes",
    "index_digest",
]

VARIANT = "d29a-210"

_HEX = frozenset("0123456789abcdef")
_MAX_MODE = 0o7777
_CHUNK_SIZE = 1 << 16

PathArg = Union[str, "os.PathLike[str]"]


class DigestIndexError(ValueError):
    """Raised when an index, record, glob or directory has an invalid value."""


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def _require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, not {type(value).__name__}")
    return value


def _check_relpath(value: object, name: str = "path") -> str:
    path = _require_str(value, name)
    if not path:
        raise DigestIndexError(f"{name} must not be empty")
    if "\x00" in path or "\\" in path:
        raise DigestIndexError(f"{name} contains a NUL or backslash")
    if path.startswith("/"):
        raise DigestIndexError(f"{name} must be relative")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise DigestIndexError(f"{name} has an empty, '.' or '..' component")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DigestIndexError(f"{name} is not valid UTF-8") from exc
    return path


def _check_sha256(value: object) -> str:
    digest = _require_str(value, "sha256")
    if len(digest) != 64 or not set(digest) <= _HEX:
        raise DigestIndexError("sha256 must be 64 lowercase hex characters")
    return digest


def _check_globs(globs: object) -> tuple[str, ...]:
    if isinstance(globs, (str, bytes)) or not isinstance(globs, Iterable):
        raise TypeError("ignore must be a sequence of str, not a single string")
    result: list[str] = []
    for item in globs:
        pattern = _require_str(item, "ignore pattern")
        if not pattern or "\x00" in pattern:
            raise DigestIndexError("ignore pattern must be non-empty and NUL-free")
        result.append(pattern)
    return tuple(result)


def _ignored(relpath: str, globs: tuple[str, ...]) -> bool:
    if not globs:
        return False
    prefixes = relpath.split("/")
    for depth in range(1, len(prefixes) + 1):
        candidate = "/".join(prefixes[:depth])
        for pattern in globs:
            if fnmatch.fnmatchcase(candidate, pattern):
                return True
    return False


@dataclass(frozen=True)
class FileRecord:
    """One regular file: relative POSIX path, permission bits, size, digest."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _check_relpath(self.path)
        _check_sha256(self.sha256)
        size = _require_int(self.size, "size")
        if size < 0:
            raise DigestIndexError("size must be >= 0")
        mode = _require_int(self.mode, "mode")
        if not 0 <= mode <= _MAX_MODE:
            raise DigestIndexError("mode must be within 0o0000..0o7777")


@dataclass(frozen=True)
class DigestIndex:
    """Immutable, path-sorted collection of unique ``FileRecord`` entries."""

    entries: tuple[FileRecord, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.entries, (str, bytes)) or not isinstance(self.entries, Iterable):
            raise TypeError("entries must be a sequence of FileRecord")
        records = tuple(self.entries)
        for record in records:
            if not isinstance(record, FileRecord):
                raise TypeError(
                    f"entries must hold FileRecord, not {type(record).__name__}"
                )
        ordered = tuple(sorted(records, key=lambda r: r.path))
        for left, right in zip(ordered, ordered[1:]):
            if left.path == right.path:
                raise DigestIndexError(f"duplicate path: {left.path}")
        object.__setattr__(self, "entries", ordered)

    def __len__(self) -> int:
        return len(self.entries)

    def paths(self) -> tuple[str, ...]:
        return tuple(record.path for record in self.entries)

    def get(self, path: str) -> FileRecord | None:
        """Return the record for ``path`` or ``None`` when absent."""
        _check_relpath(path)
        for record in self.entries:
            if record.path == path:
                return record
        return None


@dataclass(frozen=True)
class RenamePair:
    """A file removed at ``old_path`` whose content reappeared at ``new_path``."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class DigestDiff:
    """Differences between an old and a new ``DigestIndex``, all sorted.

    ``added``/``removed`` exclude paths reported in ``renames``.  ``modified``
    lists common paths whose digest or size changed; ``mode_changed`` lists
    common paths whose permission bits changed (a path may appear in both).
    """

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[str, ...] = ()
    renames: tuple[RenamePair, ...] = ()

    @property
    def identical(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renames)


def build_index(root: PathArg, ignore: Iterable[str] = ()) -> DigestIndex:
    """Hash every regular file under ``root`` that is not ignored.

    ``root`` must be an existing directory.  Symbolic links are skipped.
    Files that cannot be read raise ``DigestIndexError``.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError(f"root must be str or PathLike, not {type(root).__name__}")
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError("root must be an existing directory")
    globs = _check_globs(ignore)

    records: list[FileRecord] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames.sort()
        rel_dir = PurePosixPath(Path(dirpath).relative_to(base).as_posix())
        for name in sorted(filenames):
            rel = name if str(rel_dir) == "." else f"{rel_dir}/{name}"
            if _ignored(rel, globs):
                continue
            full = os.path.join(dirpath, name)
            info = os.lstat(full)
            if not stat.S_ISREG(info.st_mode):
                continue
            records.append(_hash_file(full, rel, stat.S_IMODE(info.st_mode)))
        dirnames[:] = [
            d for d in dirnames
            if not os.path.islink(os.path.join(dirpath, d))
            and not _ignored(
                d if str(rel_dir) == "." else f"{rel_dir}/{d}", globs
            )
        ]
    return DigestIndex(tuple(records))


def _hash_file(full: str, rel: str, mode: int) -> FileRecord:
    digest = hashlib.sha256()
    size = 0
    try:
        with open(full, "rb") as handle:
            while chunk := handle.read(_CHUNK_SIZE):
                digest.update(chunk)
                size += len(chunk)
    except OSError as exc:
        raise DigestIndexError(f"cannot read file {rel!r}: {exc.strerror}") from exc
    return FileRecord(path=rel, sha256=digest.hexdigest(), size=size, mode=mode)


def index_from_records(records: Iterable[FileRecord]) -> DigestIndex:
    """Build a ``DigestIndex`` from already-computed records (validated)."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of FileRecord")
    return DigestIndex(tuple(records))


def _require_index(value: object, name: str) -> DigestIndex:
    if not isinstance(value, DigestIndex):
        raise TypeError(f"{name} must be DigestIndex, not {type(value).__name__}")
    return value


def diff_indexes(
    old: DigestIndex, new: DigestIndex, *, detect_renames: bool = True
) -> DigestDiff:
    """Compare two indexes; the result is fully deterministic."""
    old = _require_index(old, "old")
    new = _require_index(new, "new")
    if not isinstance(detect_renames, bool):
        raise TypeError("detect_renames must be bool")

    old_map = {r.path: r for r in old.entries}
    new_map = {r.path: r for r in new.entries}
    common = sorted(old_map.keys() & new_map.keys())
    removed = sorted(old_map.keys() - new_map.keys())
    added = sorted(new_map.keys() - old_map.keys())

    modified = [
        p for p in common
        if old_map[p].sha256 != new_map[p].sha256 or old_map[p].size != new_map[p].size
    ]
    mode_changed = [p for p in common if old_map[p].mode != new_map[p].mode]

    renames: list[RenamePair] = []
    if detect_renames and removed and added:
        removed_by_digest: dict[str, list[str]] = {}
        for path in removed:
            removed_by_digest.setdefault(old_map[path].sha256, []).append(path)
        added_by_digest: dict[str, list[str]] = {}
        for path in added:
            added_by_digest.setdefault(new_map[path].sha256, []).append(path)
        paired_old: set[str] = set()
        paired_new: set[str] = set()
        for digest in sorted(removed_by_digest.keys() & added_by_digest.keys()):
            for old_path, new_path in zip(removed_by_digest[digest], added_by_digest[digest]):
                renames.append(RenamePair(old_path, new_path, digest))
                paired_old.add(old_path)
                paired_new.add(new_path)
        removed = [p for p in removed if p not in paired_old]
        added = [p for p in added if p not in paired_new]
        renames.sort(key=lambda pair: (pair.old_path, pair.new_path))

    return DigestDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renames=tuple(renames),
    )


def index_digest(index: DigestIndex) -> str:
    """SHA-256 over the canonical text form: one ``path\\tmode\\tsize\\tsha256`` line per entry."""
    index = _require_index(index, "index")
    lines = [
        f"{r.path}\t{r.mode:04o}\t{r.size}\t{r.sha256}\n" for r in index.entries
    ]
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()
