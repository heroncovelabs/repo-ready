"""Canonical SHA-256 file indexes, with ignore globs, mode checks and rename pairing.

``build_digest_index`` walks a directory and records, for every regular file
that is not ignored, its repository-relative POSIX path, SHA-256 digest of the
content, size in bytes and permission bits.  Entries are always sorted by path
so the same tree always yields an identical :class:`DigestIndex`.

``diff_digest_indexes`` compares two indexes and reports:

- paths present only in the old index (``removed``) or only in the new one
  (``added``), after rename pairing;
- paths whose content digest changed (``changed``);
- paths whose permission bits changed (``mode_changed``), only when
  ``check_mode`` is true;
- renames: a removed path and an added path with the same digest are paired
  one-to-one in path order and reported as ``renamed`` instead.

Symbolic links and non-regular files are not indexed.  Every invalid argument
raises :class:`DigestIndexError`; messages name the offending argument but never
echo file contents.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

__all__ = [
    "DigestDiff",
    "DigestEntry",
    "DigestIndex",
    "DigestIndexError",
    "RenamePair",
    "build_digest_index",
    "diff_digest_indexes",
]

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_MAX_MODE = 0o7777


class DigestIndexError(ValueError):
    """Raised for invalid arguments, malformed records, or unreadable paths."""


@dataclass(frozen=True)
class DigestEntry:
    """One indexed regular file.

    ``path`` is a normalised relative POSIX path, ``sha256`` is 64 lowercase hex
    digits, ``size`` is in bytes and ``mode`` holds the permission bits
    (``0o0``..``0o7777``).
    """

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _check_path(self.path, "path")
        if not isinstance(self.sha256, str) or _SHA256_RE.fullmatch(self.sha256) is None:
            raise DigestIndexError("sha256 must be 64 lowercase hexadecimal characters")
        _check_int(self.size, "size", 0, None)
        _check_int(self.mode, "mode", 0, _MAX_MODE)


@dataclass(frozen=True)
class DigestIndex:
    """An immutable set of :class:`DigestEntry` sorted by path, with unique paths."""

    entries: tuple[DigestEntry, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.entries, (tuple, list)):
            raise DigestIndexError("entries must be a tuple or list of DigestEntry")
        for entry in self.entries:
            if not isinstance(entry, DigestEntry):
                raise DigestIndexError("every entry must be a DigestEntry")
        ordered = tuple(sorted(self.entries, key=lambda e: e.path))
        paths = [entry.path for entry in ordered]
        if len(set(paths)) != len(paths):
            raise DigestIndexError("entries contain duplicate paths")
        object.__setattr__(self, "entries", ordered)

    def __len__(self) -> int:
        return len(self.entries)

    def by_path(self) -> dict[str, DigestEntry]:
        """Return a fresh mapping from path to entry."""
        return {entry.path: entry for entry in self.entries}


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path that carry identical content."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class DigestDiff:
    """Differences between two indexes; every tuple is sorted.

    ``removed`` and ``added`` exclude paths reported in ``renamed``.
    ``mode_changed`` is empty unless the diff was requested with ``check_mode``.
    """

    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]
    mode_changed: tuple[str, ...]
    renamed: tuple[RenamePair, ...]

    @property
    def identical(self) -> bool:
        return not (self.added or self.removed or self.changed or self.mode_changed or self.renamed)


def _check_path(value: object, field: str) -> None:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise DigestIndexError(f"{field} must be a non-empty string without NUL bytes")
    if "\\" in value:
        raise DigestIndexError(f"{field} must use '/' separators")
    pure = PurePosixPath(value)
    if pure.is_absolute() or value != pure.as_posix() or any(p in ("", ".", "..") for p in value.split("/")):
        raise DigestIndexError(f"{field} must be a normalised relative path")


def _check_int(value: object, field: str, low: int, high: int | None) -> None:
    if type(value) is not int:
        raise DigestIndexError(f"{field} must be an int")
    if value < low or (high is not None and value > high):
        bound = f"{low}..{high}" if high is not None else f">= {low}"
        raise DigestIndexError(f"{field} must be in range {bound}")


def _check_globs(ignore: object) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise DigestIndexError("ignore must be an iterable of glob strings")
    globs: list[str] = []
    for pattern in ignore:
        if not isinstance(pattern, str) or not pattern or "\x00" in pattern:
            raise DigestIndexError("each ignore glob must be a non-empty string without NUL bytes")
        globs.append(pattern)
    return tuple(globs)


def _is_ignored(relpath: str, globs: tuple[str, ...]) -> bool:
    return any(fnmatchcase(relpath, pattern) for pattern in globs)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_digest_index(root: object, *, ignore: object = ()) -> DigestIndex:
    """Index every regular file under ``root`` that no ignore glob matches.

    ``root`` must be an existing directory given as ``str`` or ``os.PathLike``.
    Each glob in ``ignore`` is matched with :func:`fnmatch.fnmatchcase` against
    the POSIX path relative to ``root``; ``*`` also matches ``/``.  A directory
    matching a glob is pruned together with everything beneath it.  Symbolic
    links are never followed or indexed.
    """
    if isinstance(root, (bytes, bytearray)) or not isinstance(root, (str, os.PathLike)):
        raise DigestIndexError("root must be a str or os.PathLike path")
    base = Path(os.fspath(root))
    if not base.is_dir():
        raise DigestIndexError("root must be an existing directory")
    globs = _check_globs(ignore)

    entries: list[DigestEntry] = []
    stack: list[Path] = [base]
    while stack:
        current = stack.pop()
        try:
            children = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError as exc:
            raise DigestIndexError(f"cannot list directory under root: {exc.strerror}") from None
        for child in children:
            relpath = child.relative_to(base).as_posix()
            if _is_ignored(relpath, globs) or child.is_symlink():
                continue
            if child.is_dir():
                stack.append(child)
                continue
            st = child.lstat()
            if not stat.S_ISREG(st.st_mode):
                continue
            try:
                digest = _hash_file(child)
            except OSError as exc:
                raise DigestIndexError(f"cannot read {relpath}: {exc.strerror}") from None
            entries.append(
                DigestEntry(
                    path=relpath,
                    sha256=digest,
                    size=st.st_size,
                    mode=stat.S_IMODE(st.st_mode),
                )
            )
    return DigestIndex(tuple(entries))


def diff_digest_indexes(old: object, new: object, *, check_mode: object = False) -> DigestDiff:
    """Compare two :class:`DigestIndex` values and pair renames by digest.

    Renames are paired in path order: the i-th removed path with a given digest
    is matched with the i-th added path with the same digest.  Unpaired paths
    stay in ``removed``/``added``.  Set ``check_mode`` to report permission
    changes on paths present in both indexes.
    """
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("old and new must be DigestIndex instances")
    if type(check_mode) is not bool:
        raise DigestIndexError("check_mode must be a bool")

    old_map = old.by_path()
    new_map = new.by_path()
    common = sorted(old_map.keys() & new_map.keys())
    removed_paths = sorted(old_map.keys() - new_map.keys())
    added_paths = sorted(new_map.keys() - old_map.keys())

    changed = tuple(p for p in common if old_map[p].sha256 != new_map[p].sha256)
    mode_changed: tuple[str, ...] = ()
    if check_mode:
        mode_changed = tuple(
            p for p in common if old_map[p].sha256 == new_map[p].sha256 and old_map[p].mode != new_map[p].mode
        )

    added_by_digest: dict[str, list[str]] = {}
    for path in added_paths:
        added_by_digest.setdefault(new_map[path].sha256, []).append(path)

    renamed: list[RenamePair] = []
    paired_old: set[str] = set()
    paired_new: set[str] = set()
    for old_path in removed_paths:
        digest = old_map[old_path].sha256
        candidates = added_by_digest.get(digest)
        if candidates:
            new_path = candidates.pop(0)
            renamed.append(RenamePair(old_path=old_path, new_path=new_path, sha256=digest))
            paired_old.add(old_path)
            paired_new.add(new_path)

    return DigestDiff(
        added=tuple(p for p in added_paths if p not in paired_new),
        removed=tuple(p for p in removed_paths if p not in paired_old),
        changed=changed,
        mode_changed=mode_changed,
        renamed=tuple(renamed),
    )
