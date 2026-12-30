"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

Standard library only.  An index is a tuple of :class:`FileDigest` records
sorted by repository-relative POSIX path.  :func:`build_index` walks a directory
tree, :func:`diff_indexes` compares two indexes, and :func:`canonical_bytes` /
:func:`fingerprint` give a stable serialization of an index.

Ignore globs are :func:`fnmatch.fnmatchcase` patterns matched against a file's
relative path and against each of its parent directory paths, so ``build``
ignores ``build/out.o`` as well as ``build``.  Symbolic links are skipped.

Errors: wrong argument types raise :class:`TypeError`; malformed values raise
:class:`DigestIndexError`, which subclasses :class:`ValueError`.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

__all__ = [
    "DigestIndexError",
    "FileDigest",
    "DigestIndex",
    "RenamePair",
    "IndexDiff",
    "build_index",
    "diff_indexes",
    "canonical_bytes",
    "fingerprint",
]

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_MAX_MODE = 0o7777
_CHUNK = 1 << 16


class DigestIndexError(ValueError):
    """Raised for malformed records, paths, globs, or modes."""


@dataclass(frozen=True)
class FileDigest:
    """One indexed file: relative POSIX ``path``, lowercase hex ``sha256`` and permission ``mode``."""

    path: str
    sha256: str
    mode: int

    def __post_init__(self) -> None:
        _check_type(self.path, str, "path")
        _check_type(self.sha256, str, "sha256")
        _check_type(self.mode, int, "mode")
        _check_path(self.path)
        if not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(f"sha256 must be 64 lowercase hex digits: {self.sha256!r}")
        if not 0 <= self.mode <= _MAX_MODE:
            raise DigestIndexError(f"mode must be between 0 and 0o7777: {self.mode!r}")


DigestIndex = tuple[FileDigest, ...]


@dataclass(frozen=True)
class RenamePair:
    """A file removed at ``old_path`` and added at ``new_path`` with identical content."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences between an old and a new index, every field sorted by path."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[str, ...]
    renamed: tuple[RenamePair, ...]

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def _check_type(value: object, expected: type, name: str) -> None:
    # bool is an int subclass; never accept it as a mode or other integer field.
    if not isinstance(value, expected) or (expected is int and isinstance(value, bool)):
        raise TypeError(f"{name} must be {expected.__name__}, not {type(value).__name__}")


def _check_path(path: str) -> None:
    if not path or "\x00" in path or "\\" in path:
        raise DigestIndexError(f"invalid relative path: {path!r}")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DigestIndexError(f"path is not valid UTF-8: {path!r}") from exc
    posix = PurePosixPath(path)
    if posix.is_absolute() or posix.as_posix() != path or any(part in ("", ".", "..") for part in posix.parts):
        raise DigestIndexError(f"path must be a normalized relative POSIX path: {path!r}")


def _check_globs(ignore_globs: object) -> tuple[str, ...]:
    if ignore_globs is None:
        return ()
    if isinstance(ignore_globs, (str, bytes)) or not isinstance(ignore_globs, Iterable):
        raise TypeError(f"ignore_globs must be an iterable of str, not {type(ignore_globs).__name__}")
    globs: list[str] = []
    for glob in ignore_globs:
        _check_type(glob, str, "ignore glob")
        if not glob or "\x00" in glob or glob.startswith("/"):
            raise DigestIndexError(f"invalid ignore glob: {glob!r}")
        globs.append(glob)
    return tuple(globs)


def _is_ignored(path: str, globs: tuple[str, ...]) -> bool:
    parts = path.split("/")
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    return any(fnmatchcase(prefix, glob) for glob in globs for prefix in prefixes)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: object, *, ignore_globs: object = None) -> DigestIndex:
    """Return the canonical index of regular files under ``root``.

    Directories named by an ignore glob are pruned without being read.  Symbolic
    links and non-regular files are skipped.  Raises ``FileNotFoundError`` when
    ``root`` is missing and :class:`DigestIndexError` when it is not a directory.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError(f"root must be str or PathLike, not {type(root).__name__}")
    if isinstance(root, str) and not root:
        raise DigestIndexError("root must not be an empty string")
    base = Path(os.fspath(root))
    if not base.exists():
        raise FileNotFoundError(str(base))
    if not base.is_dir():
        raise DigestIndexError(f"root is not a directory: {str(base)!r}")
    globs = _check_globs(ignore_globs)

    records: list[FileDigest] = []
    for current, dirnames, filenames in os.walk(base, followlinks=False):
        current_path = Path(current)
        rel_dir = current_path.relative_to(base)
        kept_dirs = []
        for name in sorted(dirnames):
            rel = (rel_dir / name).as_posix()
            if not _is_ignored(rel, globs):
                kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            full = current_path / name
            rel = (rel_dir / name).as_posix()
            if _is_ignored(rel, globs):
                continue
            st = os.lstat(full)
            if not stat.S_ISREG(st.st_mode):
                continue
            records.append(FileDigest(rel, _sha256_file(full), stat.S_IMODE(st.st_mode)))
    return tuple(sorted(records, key=lambda record: record.path))


def _as_index(index: object, name: str) -> dict[str, FileDigest]:
    if isinstance(index, (str, bytes, Mapping)) or not isinstance(index, Iterable):
        raise TypeError(f"{name} must be an iterable of FileDigest, not {type(index).__name__}")
    by_path: dict[str, FileDigest] = {}
    for record in index:
        if not isinstance(record, FileDigest):
            raise TypeError(f"{name} must contain FileDigest records, not {type(record).__name__}")
        if record.path in by_path:
            raise DigestIndexError(f"{name} has duplicate path: {record.path!r}")
        by_path[record.path] = record
    return by_path


def diff_indexes(
    old: object,
    new: object,
    *,
    check_mode: bool = True,
    detect_renames: bool = True,
) -> IndexDiff:
    """Compare ``old`` and ``new`` indexes.

    ``modified`` lists paths present in both with different content.  With
    ``check_mode`` a path with equal content but different mode goes to
    ``mode_changed``.  With ``detect_renames`` a removed and an added path with
    equal content are paired into ``renamed``: pairs are formed in path order,
    so repeated content pairs the first remaining old path with the first new one.
    """
    _check_type(check_mode, bool, "check_mode")
    _check_type(detect_renames, bool, "detect_renames")
    old_by_path = _as_index(old, "old")
    new_by_path = _as_index(new, "new")

    added = sorted(p for p in new_by_path if p not in old_by_path)
    removed = sorted(p for p in old_by_path if p not in new_by_path)
    modified: list[str] = []
    mode_changed: list[str] = []
    for path in sorted(old_by_path.keys() & new_by_path.keys()):
        before, after = old_by_path[path], new_by_path[path]
        if before.sha256 != after.sha256:
            modified.append(path)
        elif check_mode and before.mode != after.mode:
            mode_changed.append(path)

    renamed: list[RenamePair] = []
    if detect_renames:
        added_by_digest: dict[str, list[str]] = {}
        for path in added:
            added_by_digest.setdefault(new_by_path[path].sha256, []).append(path)
        paired_old: set[str] = set()
        paired_new: set[str] = set()
        for old_path in removed:
            digest = old_by_path[old_path].sha256
            candidates = added_by_digest.get(digest)
            if candidates:
                new_path = candidates.pop(0)
                paired_old.add(old_path)
                paired_new.add(new_path)
                renamed.append(RenamePair(old_path, new_path, digest))
        added = [p for p in added if p not in paired_new]
        removed = [p for p in removed if p not in paired_old]

    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )


def canonical_bytes(index: object) -> bytes:
    """Serialize an index as ``"<mode:04o> <sha256> <path>\\n"`` lines sorted by path."""
    by_path = _as_index(index, "index")
    lines = [f"{by_path[p].mode:04o} {by_path[p].sha256} {p}\n" for p in sorted(by_path)]
    return "".join(lines).encode("utf-8")


def fingerprint(index: object) -> str:
    """Return the SHA-256 hex digest of :func:`canonical_bytes` for ``index``."""
    return hashlib.sha256(canonical_bytes(index)).hexdigest()
