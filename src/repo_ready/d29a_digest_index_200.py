"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

An index is an immutable, path-sorted tuple of :class:`FileEntry` records.  Each
record holds a POSIX-style relative path, the SHA-256 hex digest of the file
content and the permission bits (``0o000``-``0o7777``).  Indexes can be built
from a directory tree with :func:`index_directory` or from an in-memory mapping
with :func:`index_from_mapping`.

:func:`diff_indexes` compares two indexes and reports added, removed, modified
and mode-changed paths.  Removed and added files with identical content (and,
when ``check_mode`` is true, identical mode) are paired as renames, pairing
candidates in path order so the result is deterministic.

Invalid input raises ``TypeError`` for wrong types and ``ValueError`` for wrong
values; nothing is silently dropped except paths matched by ignore globs.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODE = 0o644
_HASH_CHUNK_SIZE = 1 << 20
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _validate_path(path: object) -> str:
    if not isinstance(path, str):
        raise TypeError(f"path must be str, got {type(path).__name__}")
    if not path or path.startswith("/") or "\\" in path or "\x00" in path:
        raise ValueError(f"invalid path: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise ValueError(f"invalid path: {path!r}")
    return path


def _validate_mode(mode: object) -> int:
    if isinstance(mode, bool) or not isinstance(mode, int):
        raise TypeError(f"mode must be int, got {type(mode).__name__}")
    if not 0 <= mode <= 0o7777:
        raise ValueError(f"mode out of range: {mode!r}")
    return mode


def _validate_patterns(patterns: Iterable[str]) -> tuple[str, ...]:
    if isinstance(patterns, str):
        raise TypeError("ignore must be a sequence of str, not str")
    result = []
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise TypeError(f"ignore pattern must be str, got {type(pattern).__name__}")
        if not pattern:
            raise ValueError("ignore pattern must not be empty")
        result.append(pattern)
    return tuple(result)


def is_ignored(path: str, patterns: Sequence[str]) -> bool:
    """Return True when ``path`` matches any ignore glob.

    A pattern without ``/`` is matched against the file name as well as the full
    relative path, so ``*.pyc`` ignores ``pkg/mod.pyc``.  ``*`` also crosses
    directory separators, so ``build/*`` ignores everything under ``build/``.
    """
    _validate_path(path)
    patterns = _validate_patterns(patterns)
    name = path.rsplit("/", 1)[-1]
    for pattern in patterns:
        if fnmatch.fnmatchcase(path, pattern):
            return True
        if "/" not in pattern and fnmatch.fnmatchcase(name, pattern):
            return True
    return False


@dataclass(frozen=True)
class FileEntry:
    """One file in an index: relative POSIX path, SHA-256 hex digest and mode."""

    path: str
    sha256: str
    mode: int = DEFAULT_MODE

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.match(self.sha256):
            raise ValueError(f"sha256 must be 64 lowercase hex chars: {self.sha256!r}")
        _validate_mode(self.mode)


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path that carry identical content."""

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
    renamed: tuple[RenamePair, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (
            self.added or self.removed or self.modified or self.mode_changed or self.renamed
        )


@dataclass(frozen=True)
class DigestIndex:
    """Immutable index of :class:`FileEntry` records, strictly sorted by path."""

    entries: tuple[FileEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise TypeError("entries must be a tuple")
        for entry in self.entries:
            if not isinstance(entry, FileEntry):
                raise TypeError(f"entry must be FileEntry, got {type(entry).__name__}")
        paths = [entry.path for entry in self.entries]
        if len(set(paths)) != len(paths):
            raise ValueError("duplicate paths in index")
        if paths != sorted(paths):
            raise ValueError("entries must be sorted by path")

    def get(self, path: str) -> FileEntry | None:
        _validate_path(path)
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None


def _make_index(entries: Iterable[FileEntry]) -> DigestIndex:
    ordered = sorted(entries, key=lambda entry: entry.path)
    return DigestIndex(tuple(ordered))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def index_from_mapping(
    files: Mapping[str, bytes],
    *,
    modes: Mapping[str, int] | None = None,
    ignore: Sequence[str] = (),
) -> DigestIndex:
    """Build an index from ``{path: content}``.

    ``modes`` may give permission bits per path; paths not listed use
    ``DEFAULT_MODE``.  Modes for paths absent from ``files`` are rejected.
    """
    if not isinstance(files, Mapping):
        raise TypeError("files must be a mapping")
    patterns = _validate_patterns(ignore)
    mode_map: Mapping[str, int] = {} if modes is None else modes
    if not isinstance(mode_map, Mapping):
        raise TypeError("modes must be a mapping")
    for path in mode_map:
        if path not in files:
            raise ValueError(f"mode given for unknown path: {path!r}")
    entries = []
    for path, content in files.items():
        _validate_path(path)
        if not isinstance(content, bytes):
            raise TypeError(f"content for {path!r} must be bytes")
        if is_ignored(path, patterns):
            continue
        mode = _validate_mode(mode_map[path]) if path in mode_map else DEFAULT_MODE
        entries.append(
            FileEntry(path, hashlib.sha256(content).hexdigest(), mode)
        )
    return _make_index(entries)


def index_directory(root: str | os.PathLike[str], *, ignore: Sequence[str] = ()) -> DigestIndex:
    """Build an index of the regular files under ``root``.

    Symbolic links and non-regular files are skipped.  Paths are relative to
    ``root`` and use ``/`` separators.
    """
    patterns = _validate_patterns(ignore)
    base = Path(root)
    if not base.is_dir():
        raise NotADirectoryError(f"not a directory: {str(root)!r}")
    entries = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames.sort()
        for filename in sorted(filenames):
            full = Path(dirpath) / filename
            rel = full.relative_to(base).as_posix()
            if is_ignored(rel, patterns):
                continue
            st = os.lstat(full)
            if not stat.S_ISREG(st.st_mode):
                continue
            entries.append(
                FileEntry(rel, _sha256_file(full), stat.S_IMODE(st.st_mode))
            )
    return _make_index(entries)


def canonical_text(index: DigestIndex) -> str:
    """Return the canonical one-line-per-file rendering: ``mode sha256 path``."""
    if not isinstance(index, DigestIndex):
        raise TypeError("index must be a DigestIndex")
    return "".join(f"{e.mode:04o} {e.sha256} {e.path}\n" for e in index.entries)


def index_digest(index: DigestIndex) -> str:
    """Return the SHA-256 hex digest of the canonical rendering of ``index``."""
    return hashlib.sha256(canonical_text(index).encode("utf-8")).hexdigest()


def diff_indexes(old: DigestIndex, new: DigestIndex, *, check_mode: bool = True) -> IndexDiff:
    """Compare two indexes.

    With ``check_mode`` false, permission bits are ignored everywhere: they never
    produce ``mode_changed`` and never prevent a rename pairing.
    """
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise TypeError("old and new must be DigestIndex instances")
    old_map = {entry.path: entry for entry in old.entries}
    new_map = {entry.path: entry for entry in new.entries}

    removed_paths = sorted(set(old_map) - set(new_map))
    added_paths = sorted(set(new_map) - set(old_map))

    modified: list[str] = []
    mode_changed: list[str] = []
    for path in sorted(set(old_map) & set(new_map)):
        before, after = old_map[path], new_map[path]
        if before.sha256 != after.sha256:
            modified.append(path)
        elif check_mode and before.mode != after.mode:
            mode_changed.append(path)

    def key(entry: FileEntry) -> tuple[str, int | None]:
        return (entry.sha256, entry.mode if check_mode else None)

    candidates: dict[tuple[str, int | None], list[str]] = {}
    for path in added_paths:
        candidates.setdefault(key(new_map[path]), []).append(path)

    renamed: list[RenamePair] = []
    removed: list[str] = []
    for path in removed_paths:
        entry = old_map[path]
        bucket = candidates.get(key(entry))
        if bucket:
            renamed.append(RenamePair(path, bucket.pop(0), entry.sha256))
        else:
            removed.append(path)
    added = sorted(path for bucket in candidates.values() for path in bucket)

    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
