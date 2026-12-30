"""Digest index (variant d30b-210): canonical SHA-256 file indexes and diffs.

``build_index`` walks a directory tree and records every regular file's
repository-relative POSIX path, SHA-256 digest, size and permission bits.
Paths matching an ignore glob are skipped.  ``index_from_records`` rebuilds an
index from plain mappings (for example a decoded JSON baseline) with strict
validation, and ``canonical_json``/``index_digest`` give a byte-stable
serialization so two indexes of the same tree always compare equal.

``diff_indexes`` reports added, removed, modified and mode-changed files and
pairs removals with additions of identical content as renames.  When several
files share a digest, pairing is deterministic: old and new paths are each
sorted and matched in order.  ``check_modes`` flags files whose permission
bits fall outside an allowed set.

Ignore globs use :func:`fnmatch.fnmatchcase` against the whole relative path;
a pattern without ``/`` also matches any single path component, so ``*.pyc``
or ``__pycache__`` apply at every depth.  Record validation errors name the
offending field and record position but never echo the record's values.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

INDEX_VERSION = 1
MAX_MODE = 0o7777
DEFAULT_ALLOWED_MODES = frozenset({0o644, 0o755})

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_RECORD_KEYS = frozenset({"path", "sha256", "size", "mode"})
_CHUNK_SIZE = 1 << 16


class DigestIndexError(ValueError):
    """Raised when an index, record, path or option is malformed."""


@dataclass(frozen=True, order=True)
class FileEntry:
    """One indexed file: relative POSIX path, digest, size and mode bits."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError("sha256 must be 64 lowercase hex characters")
        _validate_int("size", self.size, 0, None)
        _validate_int("mode", self.mode, 0, MAX_MODE)


@dataclass(frozen=True)
class DigestIndex:
    """An immutable set of entries, sorted by path with unique paths."""

    entries: tuple[FileEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise DigestIndexError("entries must be a tuple")
        for entry in self.entries:
            if not isinstance(entry, FileEntry):
                raise DigestIndexError("entries must contain FileEntry items")
        paths = [entry.path for entry in self.entries]
        if len(set(paths)) != len(paths):
            raise DigestIndexError("duplicate path in index")
        object.__setattr__(self, "entries", tuple(sorted(self.entries)))

    def by_path(self) -> dict[str, FileEntry]:
        """Return a mapping from path to entry."""
        return {entry.path: entry for entry in self.entries}


@dataclass(frozen=True)
class RenamePair:
    """A removed file paired with an added file of identical content."""

    old: FileEntry
    new: FileEntry

    @property
    def mode_changed(self) -> bool:
        return self.old.mode != self.new.mode


@dataclass(frozen=True)
class EntryChange:
    """A file present in both indexes whose content or mode changed."""

    old: FileEntry
    new: FileEntry


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted by path."""

    added: tuple[FileEntry, ...] = ()
    removed: tuple[FileEntry, ...] = ()
    modified: tuple[EntryChange, ...] = ()
    mode_changed: tuple[EntryChange, ...] = ()
    renamed: tuple[RenamePair, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (
            self.added or self.removed or self.modified or self.mode_changed or self.renamed
        )


@dataclass(frozen=True)
class ModeViolation:
    """A file whose permission bits are not in the allowed set."""

    path: str
    mode: int


def build_index(root: Path | str, ignore: Sequence[str] = ()) -> DigestIndex:
    """Hash every regular file under ``root`` that no ``ignore`` glob matches.

    Ignored directories are not descended into.  Symbolic links and other
    non-regular files that are not ignored raise :class:`DigestIndexError`
    so the index never silently depends on what a link points to.
    """
    patterns = _validate_patterns(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError("root must be an existing directory")

    entries: list[FileEntry] = []
    for dirpath, dirnames, filenames in os.walk(base):
        current = Path(dirpath)
        kept_dirs = []
        for name in sorted(dirnames):
            full = current / name
            rel = full.relative_to(base).as_posix()
            if is_ignored(rel, patterns):
                continue
            if full.is_symlink():
                raise DigestIndexError(f"unsupported symbolic link in tree: {rel}")
            kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            full = current / name
            rel = full.relative_to(base).as_posix()
            if is_ignored(rel, patterns):
                continue
            info = full.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise DigestIndexError(f"unsupported file type in tree: {rel}")
            entries.append(
                FileEntry(
                    path=rel,
                    sha256=_hash_file(full),
                    size=info.st_size,
                    mode=stat.S_IMODE(info.st_mode),
                )
            )
    return DigestIndex(tuple(entries))


def is_ignored(path: str, patterns: Sequence[str]) -> bool:
    """Return whether relative ``path`` matches any of ``patterns``."""
    _validate_path(path)
    parts = path.split("/")
    for pattern in _validate_patterns(patterns):
        if fnmatchcase(path, pattern):
            return True
        if "/" not in pattern and any(fnmatchcase(part, pattern) for part in parts):
            return True
    return False


def index_from_records(records: Iterable[Mapping[str, object]]) -> DigestIndex:
    """Build an index from mappings with exactly ``path``, ``sha256``, ``size``, ``mode``."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise DigestIndexError("records must be an iterable of mappings")
    entries: list[FileEntry] = []
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DigestIndexError(f"record {position} must be a mapping")
        keys = set(record)
        if keys != _RECORD_KEYS:
            missing = sorted(_RECORD_KEYS - keys)
            extra = len(keys - _RECORD_KEYS)
            raise DigestIndexError(
                f"record {position} has missing keys {missing} and {extra} unknown keys"
            )
        try:
            entries.append(
                FileEntry(
                    path=record["path"],  # type: ignore[arg-type]
                    sha256=record["sha256"],  # type: ignore[arg-type]
                    size=record["size"],  # type: ignore[arg-type]
                    mode=record["mode"],  # type: ignore[arg-type]
                )
            )
        except DigestIndexError as exc:
            raise DigestIndexError(f"record {position}: {exc}") from None
    return DigestIndex(tuple(entries))


def index_to_records(index: DigestIndex) -> list[dict[str, object]]:
    """Return the index as a list of plain mappings sorted by path."""
    return [
        {"path": e.path, "sha256": e.sha256, "size": e.size, "mode": e.mode}
        for e in index.entries
    ]


def canonical_json(index: DigestIndex) -> str:
    """Return a byte-stable JSON document describing ``index``."""
    document = {"version": INDEX_VERSION, "entries": index_to_records(index)}
    return json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def index_digest(index: DigestIndex) -> str:
    """Return the SHA-256 hex digest of :func:`canonical_json` for ``index``."""
    return hashlib.sha256(canonical_json(index).encode("ascii")).hexdigest()


def diff_indexes(old: DigestIndex, new: DigestIndex, *, pair_renames: bool = True) -> IndexDiff:
    """Compare two indexes, pairing same-content removals and additions as renames."""
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("old and new must be DigestIndex instances")
    old_map = old.by_path()
    new_map = new.by_path()

    modified: list[EntryChange] = []
    mode_changed: list[EntryChange] = []
    for path in sorted(old_map.keys() & new_map.keys()):
        before, after = old_map[path], new_map[path]
        if before.sha256 != after.sha256 or before.size != after.size:
            modified.append(EntryChange(before, after))
        elif before.mode != after.mode:
            mode_changed.append(EntryChange(before, after))

    removed = [old_map[p] for p in sorted(old_map.keys() - new_map.keys())]
    added = [new_map[p] for p in sorted(new_map.keys() - old_map.keys())]
    renamed: list[RenamePair] = []
    if pair_renames:
        renamed, removed, added = _pair_renames(removed, added)

    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )


def check_modes(
    index: DigestIndex, allowed: Iterable[int] = DEFAULT_ALLOWED_MODES
) -> tuple[ModeViolation, ...]:
    """Return entries whose mode is not in ``allowed``, sorted by path."""
    if not isinstance(index, DigestIndex):
        raise DigestIndexError("index must be a DigestIndex")
    if isinstance(allowed, (str, bytes)) or not isinstance(allowed, Iterable):
        raise DigestIndexError("allowed must be an iterable of modes")
    modes = list(allowed)
    if not modes:
        raise DigestIndexError("allowed must not be empty")
    # Validate before building the set: True or 0.0 would otherwise hide behind 1 or 0.
    for mode in modes:
        _validate_int("allowed mode", mode, 0, MAX_MODE)
    allowed_set = frozenset(modes)
    return tuple(
        ModeViolation(entry.path, entry.mode)
        for entry in index.entries
        if entry.mode not in allowed_set
    )


def _pair_renames(
    removed: list[FileEntry], added: list[FileEntry]
) -> tuple[list[RenamePair], list[FileEntry], list[FileEntry]]:
    added_by_content: dict[tuple[str, int], list[FileEntry]] = defaultdict(list)
    for entry in added:
        added_by_content[(entry.sha256, entry.size)].append(entry)

    pairs: list[RenamePair] = []
    paired_new: set[str] = set()
    unpaired_old: list[FileEntry] = []
    for entry in removed:
        candidates = added_by_content.get((entry.sha256, entry.size))
        if candidates:
            match = candidates.pop(0)
            pairs.append(RenamePair(entry, match))
            paired_new.add(match.path)
        else:
            unpaired_old.append(entry)
    remaining_new = [entry for entry in added if entry.path not in paired_new]
    return pairs, unpaired_old, remaining_new


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_path(path: object) -> None:
    if not isinstance(path, str):
        raise DigestIndexError("path must be a string")
    if not path:
        raise DigestIndexError("path must not be empty")
    if _CONTROL_RE.search(path):
        raise DigestIndexError("path must not contain control characters")
    if "\\" in path:
        raise DigestIndexError("path must use forward slashes")
    if path.startswith("/"):
        raise DigestIndexError("path must be relative")
    for part in path.split("/"):
        if part in ("", ".", ".."):
            raise DigestIndexError("path must not contain empty, '.' or '..' segments")


def _validate_int(name: str, value: object, minimum: int, maximum: int | None) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DigestIndexError(f"{name} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        raise DigestIndexError(f"{name} is out of range")


def _validate_patterns(patterns: object) -> tuple[str, ...]:
    if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence):
        raise DigestIndexError("ignore patterns must be a sequence of strings")
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern:
            raise DigestIndexError("ignore pattern must be a non-empty string")
        if _CONTROL_RE.search(pattern):
            raise DigestIndexError("ignore pattern must not contain control characters")
    return tuple(patterns)
