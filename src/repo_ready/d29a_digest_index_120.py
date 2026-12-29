"""Build and diff canonical SHA-256 file indexes (variant d29a-120).

A :class:`DigestIndex` is an immutable, path-sorted collection of
:class:`FileEntry` records.  Each record holds the POSIX relative path, the
SHA-256 digest of the file content, the byte size and the permission bits.

Indexes can be built from a directory tree with :func:`build_index` (regular
files only; symlinks are skipped, directories are walked in sorted order) or
constructed directly from records.  :func:`diff_indexes` compares two indexes
and reports added, removed, modified and renamed files, plus permission
changes when requested.  A rename is a removed path and an added path with
the same digest and size; pairs are matched in sorted path order so the
result is deterministic.

The canonical text form is one line per entry::

    <sha256>  <mode as 4-digit octal>  <size>  <path>

Lines are sorted by path and terminated by ``\\n``.  :func:`parse_index_text`
reads that form back with the same validation as the constructors.

Only the Python standard library is used.  Invalid input raises
:class:`DigestIndexError`, a subclass of :class:`ValueError`.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "CHUNK_SIZE",
    "DigestDiff",
    "DigestIndex",
    "DigestIndexError",
    "FileEntry",
    "RenamePair",
    "build_index",
    "diff_indexes",
    "hash_file",
    "parse_index_text",
]

CHUNK_SIZE = 1 << 20
MAX_MODE = 0o7777

_HEX64 = re.compile(r"[0-9a-f]{64}")
_MODE_TEXT = re.compile(r"[0-7]{4}")
_SIZE_TEXT = re.compile(r"0|[1-9][0-9]*")

PathLike = Union[str, "os.PathLike[str]"]


class DigestIndexError(ValueError):
    """Raised for malformed records, invalid arguments or unreadable input."""


def _check_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise DigestIndexError(f"{name} must be a bool, not {type(value).__name__}")
    return value


def _check_int(name: str, value: object, low: int, high: int | None = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise DigestIndexError(f"{name} must be an int, not {type(value).__name__}")
    if value < low or (high is not None and value > high):
        bound = f"{low}..{high}" if high is not None else f">= {low}"
        raise DigestIndexError(f"{name} must be in {bound}, got {value}")
    return value


def _check_rel_path(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise DigestIndexError(f"{name} must be a str, not {type(value).__name__}")
    if not value:
        raise DigestIndexError(f"{name} must not be empty")
    if any(ch in value for ch in ("\n", "\r", "\x00", "\\")):
        raise DigestIndexError(f"{name} contains a forbidden character: {value!r}")
    if value.startswith("/"):
        raise DigestIndexError(f"{name} must be relative: {value!r}")
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise DigestIndexError(f"{name} has an empty, '.' or '..' segment: {value!r}")
    return value


def _check_digest(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise DigestIndexError(f"{name} must be a str, not {type(value).__name__}")
    if _HEX64.fullmatch(value) is None:
        raise DigestIndexError(f"{name} must be 64 lowercase hex characters: {value!r}")
    return value


def _check_globs(value: object) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise DigestIndexError("ignore must be an iterable of glob strings")
    globs: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise DigestIndexError(f"ignore entries must be str, not {type(item).__name__}")
        if not item or "\x00" in item:
            raise DigestIndexError(f"invalid ignore glob: {item!r}")
        globs.append(item)
    return tuple(globs)


@dataclass(frozen=True)
class FileEntry:
    """One indexed file: relative POSIX path, SHA-256 hex digest, size and mode bits."""

    path: str
    sha256: str
    size: int
    mode: int = 0o644

    def __post_init__(self) -> None:
        _check_rel_path("path", self.path)
        _check_digest("sha256", self.sha256)
        _check_int("size", self.size, 0)
        _check_int("mode", self.mode, 0, MAX_MODE)


@dataclass(frozen=True)
class RenamePair:
    """A file that moved from ``old_path`` to ``new_path`` with identical content."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class DigestDiff:
    """Result of comparing two indexes.

    ``modified`` lists paths present in both indexes whose digest differs.
    ``mode_changed`` lists paths present in both whose digest matches but whose
    permission bits differ; it is empty unless ``check_modes`` was requested.
    """

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    renamed: tuple[RenamePair, ...] = ()
    mode_changed: tuple[str, ...] = ()

    @property
    def is_clean(self) -> bool:
        return not (self.added or self.removed or self.modified or self.renamed or self.mode_changed)


@dataclass(frozen=True)
class DigestIndex:
    """Immutable, path-sorted set of :class:`FileEntry` records with unique paths."""

    entries: tuple[FileEntry, ...] = field(default=())

    def __post_init__(self) -> None:
        if isinstance(self.entries, (str, bytes)) or not isinstance(self.entries, Iterable):
            raise DigestIndexError("entries must be an iterable of FileEntry")
        items = tuple(self.entries)
        for item in items:
            if not isinstance(item, FileEntry):
                raise DigestIndexError(f"entries must hold FileEntry, not {type(item).__name__}")
        ordered = tuple(sorted(items, key=lambda e: e.path))
        seen: set[str] = set()
        for entry in ordered:
            if entry.path in seen:
                raise DigestIndexError(f"duplicate path in index: {entry.path!r}")
            seen.add(entry.path)
        object.__setattr__(self, "entries", ordered)

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, object]]) -> DigestIndex:
        """Build an index from mappings with keys ``path``, ``sha256``, ``size`` and optional ``mode``."""
        if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
            raise DigestIndexError("records must be an iterable of mappings")
        entries: list[FileEntry] = []
        for record in records:
            if not isinstance(record, Mapping):
                raise DigestIndexError(f"record must be a mapping, not {type(record).__name__}")
            unknown = set(record) - {"path", "sha256", "size", "mode"}
            if unknown:
                raise DigestIndexError(f"record has unknown keys: {sorted(map(str, unknown))}")
            missing = {"path", "sha256", "size"} - set(record)
            if missing:
                raise DigestIndexError(f"record is missing keys: {sorted(missing)}")
            kwargs = {k: record[k] for k in ("path", "sha256", "size", "mode") if k in record}
            entries.append(FileEntry(**kwargs))  # type: ignore[arg-type]
        return cls(tuple(entries))

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, path: str) -> FileEntry | None:
        """Return the entry for ``path`` or ``None``."""
        _check_rel_path("path", path)
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None

    def paths(self) -> tuple[str, ...]:
        return tuple(e.path for e in self.entries)

    def to_text(self) -> str:
        """Return the canonical text form (empty string for an empty index)."""
        return "".join(
            f"{e.sha256}  {e.mode:04o}  {e.size}  {e.path}\n" for e in self.entries
        )

    def digest(self) -> str:
        """SHA-256 of the canonical text form."""
        return hashlib.sha256(self.to_text().encode("utf-8")).hexdigest()


def hash_file(path: PathLike) -> str:
    """Return the SHA-256 hex digest of the file at ``path``, read in chunks."""
    if not isinstance(path, (str, os.PathLike)):
        raise DigestIndexError(f"path must be str or PathLike, not {type(path).__name__}")
    hasher = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
                hasher.update(chunk)
    except OSError as exc:
        raise DigestIndexError(f"cannot read {os.fspath(path)!r}: {exc.strerror or exc}") from exc
    return hasher.hexdigest()


def _is_ignored(rel: str, name: str, globs: Sequence[str]) -> bool:
    return any(fnmatch.fnmatchcase(rel, g) or fnmatch.fnmatchcase(name, g) for g in globs)


def build_index(root: PathLike, ignore: Iterable[str] = ()) -> DigestIndex:
    """Index the regular files under ``root``.

    ``ignore`` holds glob patterns (``fnmatch`` syntax, case-sensitive).  A file
    is ignored when its relative POSIX path or its base name matches; a
    directory is pruned when its relative path or name matches.  Symlinks are
    not followed and never indexed.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise DigestIndexError(f"root must be str or PathLike, not {type(root).__name__}")
    globs = _check_globs(ignore)
    base = os.fspath(root)
    if not os.path.isdir(base):
        raise DigestIndexError(f"root is not a directory: {base!r}")

    entries: list[FileEntry] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        rel_dir = os.path.relpath(dirpath, base)
        rel_dir = "" if rel_dir == os.curdir else rel_dir.replace(os.sep, "/")
        kept_dirs = []
        for name in sorted(dirnames):
            rel = f"{rel_dir}/{name}" if rel_dir else name
            if not _is_ignored(rel, name, globs):
                kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            rel = f"{rel_dir}/{name}" if rel_dir else name
            if _is_ignored(rel, name, globs):
                continue
            full = os.path.join(dirpath, name)
            st = os.lstat(full)
            if not stat.S_ISREG(st.st_mode):
                continue
            entries.append(
                FileEntry(
                    path=rel,
                    sha256=hash_file(full),
                    size=st.st_size,
                    mode=stat.S_IMODE(st.st_mode),
                )
            )
    return DigestIndex(tuple(entries))


def diff_indexes(old: DigestIndex, new: DigestIndex, *, check_modes: bool = False) -> DigestDiff:
    """Compare ``old`` with ``new``.

    Paths only in ``new`` are added and only in ``old`` are removed.  Paths in
    both with different digests are modified.  When ``check_modes`` is true,
    paths in both with equal digests but different permission bits are
    reported in ``mode_changed``.  Removed and added paths with equal digest
    and size are paired as renames, in sorted path order; unpaired ones stay
    removed or added.
    """
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("old and new must be DigestIndex instances")
    check_modes = _check_bool("check_modes", check_modes)

    old_map = {e.path: e for e in old.entries}
    new_map = {e.path: e for e in new.entries}
    only_old = sorted(p for p in old_map if p not in new_map)
    only_new = sorted(p for p in new_map if p not in old_map)

    modified: list[str] = []
    mode_changed: list[str] = []
    for path in sorted(old_map.keys() & new_map.keys()):
        before, after = old_map[path], new_map[path]
        if before.sha256 != after.sha256:
            modified.append(path)
        elif check_modes and before.mode != after.mode:
            mode_changed.append(path)

    available: dict[tuple[str, int], list[str]] = {}
    for path in only_new:
        entry = new_map[path]
        available.setdefault((entry.sha256, entry.size), []).append(path)

    renamed: list[RenamePair] = []
    removed: list[str] = []
    matched_new: set[str] = set()
    for path in only_old:
        entry = old_map[path]
        candidates = available.get((entry.sha256, entry.size))
        if candidates:
            target = candidates.pop(0)
            matched_new.add(target)
            renamed.append(RenamePair(old_path=path, new_path=target, sha256=entry.sha256))
        else:
            removed.append(path)

    added = [p for p in only_new if p not in matched_new]
    renamed.sort(key=lambda r: (r.old_path, r.new_path))
    return DigestDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        renamed=tuple(renamed),
        mode_changed=tuple(mode_changed),
    )


def parse_index_text(text: str) -> DigestIndex:
    """Parse the canonical text form produced by :meth:`DigestIndex.to_text`."""
    if not isinstance(text, str):
        raise DigestIndexError(f"text must be a str, not {type(text).__name__}")
    if text and not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    entries: list[FileEntry] = []
    lines = text.split("\n")[:-1] if text else []
    for lineno, line in enumerate(lines, start=1):
        fields = line.split("  ", 3)
        if len(fields) != 4:
            raise DigestIndexError(f"line {lineno}: expected 4 fields")
        digest, mode_text, size_text, path = fields
        if _MODE_TEXT.fullmatch(mode_text) is None:
            raise DigestIndexError(f"line {lineno}: bad mode {mode_text!r}")
        if _SIZE_TEXT.fullmatch(size_text) is None:
            raise DigestIndexError(f"line {lineno}: bad size {size_text!r}")
        entries.append(
            FileEntry(
                path=path,
                sha256=digest,
                size=int(size_text),
                mode=int(mode_text, 8),
            )
        )
    return DigestIndex(tuple(entries))
