"""Canonical SHA-256 file indexes and deterministic index diffs (variant d28f-160).

An index maps relative POSIX paths to the SHA-256 digest, byte size and
permission bits of each file.  Indexes are built either from plain records
(:func:`build_index`) or by scanning a directory (:func:`scan_directory`), both
of which honour ignore globs.  Entries are always kept sorted by path, so the
canonical text form (:meth:`DigestIndex.canonical_text`) and its digest are
stable for identical content.

:func:`diff_indexes` compares two indexes, pairing removed and added files with
identical content as renames, and :func:`check_modes` reports entries whose
permission bits fall outside an allowed set.  Malformed input raises
:class:`DigestIndexError` instead of being silently skipped.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Literal

ChangeKind = Literal["added", "removed", "modified", "mode", "renamed"]

DEFAULT_ALLOWED_MODES: frozenset[int] = frozenset({0o644, 0o755})

_RECORD_KEYS = frozenset({"path", "sha256", "size", "mode"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_MAX_MODE = 0o7777
_CHUNK_SIZE = 1 << 16


class DigestIndexError(ValueError):
    """Raised when an index record, path, glob or mode is malformed."""


@dataclass(frozen=True)
class FileEntry:
    """One indexed file: relative POSIX path, content digest, size and mode bits."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.match(self.sha256):
            raise DigestIndexError(f"{self.path}: sha256 must be 64 lowercase hex characters")
        if not _is_int(self.size) or self.size < 0:
            raise DigestIndexError(f"{self.path}: size must be a non-negative integer")
        _validate_mode(self.mode, f"{self.path}: mode")

    def canonical_line(self) -> str:
        """Return the entry as ``<sha256> <mode> <size> <path>``."""
        return f"{self.sha256} {self.mode:04o} {self.size} {self.path}"


@dataclass(frozen=True)
class DigestIndex:
    """An immutable set of :class:`FileEntry` objects sorted by path."""

    entries: tuple[FileEntry, ...] = ()

    def __post_init__(self) -> None:
        entries = tuple(self.entries)
        for entry in entries:
            if not isinstance(entry, FileEntry):
                raise DigestIndexError("index entries must be FileEntry instances")
        ordered = tuple(sorted(entries, key=lambda entry: entry.path))
        for previous, current in zip(ordered, ordered[1:]):
            if previous.path == current.path:
                raise DigestIndexError(f"duplicate path: {current.path}")
        object.__setattr__(self, "entries", ordered)

    def paths(self) -> tuple[str, ...]:
        """Return the indexed paths in sorted order."""
        return tuple(entry.path for entry in self.entries)

    def canonical_text(self) -> str:
        """Return one :meth:`FileEntry.canonical_line` per entry, newline-terminated."""
        return "".join(entry.canonical_line() + "\n" for entry in self.entries)

    def digest(self) -> str:
        """Return the SHA-256 hex digest of :meth:`canonical_text`."""
        return hashlib.sha256(self.canonical_text().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Change:
    """A difference between two indexes.

    ``before`` is ``None`` for added files and ``after`` is ``None`` for removed
    ones.  ``modified`` means the content changed (the mode may also differ),
    ``mode`` means only the permission bits changed, and ``renamed`` pairs a
    removed and an added path with identical content.
    """

    kind: ChangeKind
    path: str
    before: FileEntry | None
    after: FileEntry | None


def build_index(records: Iterable[Mapping[str, object]], *, ignore: Iterable[str] = ()) -> DigestIndex:
    """Build an index from records with exactly ``path``, ``sha256``, ``size`` and ``mode``.

    Records whose path matches an ignore glob (see :func:`is_ignored`) are
    dropped after validation.  Duplicate paths raise :class:`DigestIndexError`.
    """
    patterns = _validate_globs(ignore)
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise DigestIndexError("records must be an iterable of mappings")
    entries = []
    for position, record in enumerate(records):
        entry = _entry_from_record(record, position)
        if not _matches(entry.path, patterns):
            entries.append(entry)
    return DigestIndex(tuple(entries))


def scan_directory(root: str | os.PathLike[str], *, ignore: Iterable[str] = ()) -> DigestIndex:
    """Index every regular file below ``root``.

    Ignored directories are not descended into, and symbolic links and other
    non-regular files are skipped.
    """
    patterns = _validate_globs(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"not a directory: {base}")
    entries = []
    for current, dirnames, filenames in os.walk(base):
        relative_dir = Path(current).relative_to(base).as_posix()
        prefix = "" if relative_dir == "." else relative_dir + "/"
        dirnames[:] = sorted(name for name in dirnames if not _matches(prefix + name, patterns))
        for name in sorted(filenames):
            relative = prefix + name
            if _matches(relative, patterns):
                continue
            path = Path(current, name)
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            entries.append(FileEntry(relative, _hash_file(path), info.st_size, stat.S_IMODE(info.st_mode)))
    return DigestIndex(tuple(entries))


def is_ignored(path: str, ignore: Iterable[str]) -> bool:
    """Return whether ``path`` or any of its parent directories matches a glob.

    Globs use :func:`fnmatch.fnmatchcase` semantics, so ``*`` also matches
    ``/`` and matching is case-sensitive.
    """
    _validate_path(path)
    return _matches(path, _validate_globs(ignore))


def diff_indexes(before: DigestIndex, after: DigestIndex) -> list[Change]:
    """Diff two indexes, sorted by ``(path, kind)``.

    Removed and added files with the same digest are paired as renames; when
    several share a digest they are paired in sorted path order and any
    leftovers stay as plain additions or removals.  Renamed changes are keyed
    by their new path.
    """
    if not isinstance(before, DigestIndex) or not isinstance(after, DigestIndex):
        raise DigestIndexError("diff_indexes expects two DigestIndex instances")
    old = {entry.path: entry for entry in before.entries}
    new = {entry.path: entry for entry in after.entries}
    changes: list[Change] = []
    for path in old.keys() & new.keys():
        if old[path].sha256 != new[path].sha256:
            changes.append(Change("modified", path, old[path], new[path]))
        elif old[path].mode != new[path].mode:
            changes.append(Change("mode", path, old[path], new[path]))

    removed_by_digest: dict[str, list[FileEntry]] = {}
    for path in sorted(old.keys() - new.keys()):
        removed_by_digest.setdefault(old[path].sha256, []).append(old[path])
    for path in sorted(new.keys() - old.keys()):
        candidates = removed_by_digest.get(new[path].sha256)
        if candidates:
            changes.append(Change("renamed", path, candidates.pop(0), new[path]))
        else:
            changes.append(Change("added", path, None, new[path]))
    for leftovers in removed_by_digest.values():
        changes.extend(Change("removed", entry.path, entry, None) for entry in leftovers)
    return sorted(changes, key=lambda change: (change.path, change.kind))


def check_modes(index: DigestIndex, allowed: Iterable[int] = DEFAULT_ALLOWED_MODES) -> list[FileEntry]:
    """Return the entries whose mode is not in ``allowed``, sorted by path."""
    if not isinstance(index, DigestIndex):
        raise DigestIndexError("check_modes expects a DigestIndex")
    allowed_modes = frozenset(allowed)
    if not allowed_modes:
        raise DigestIndexError("allowed modes must not be empty")
    for mode in allowed_modes:
        _validate_mode(mode, "allowed mode")
    return [entry for entry in index.entries if entry.mode not in allowed_modes]


def _entry_from_record(record: object, position: int) -> FileEntry:
    if not isinstance(record, Mapping):
        raise DigestIndexError(f"record {position}: expected a mapping")
    keys = set(record.keys())
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        unknown = sorted(map(str, keys - _RECORD_KEYS))
        raise DigestIndexError(f"record {position}: missing keys {missing}, unknown keys {unknown}")
    try:
        return FileEntry(record["path"], record["sha256"], record["size"], record["mode"])
    except DigestIndexError as error:
        raise DigestIndexError(f"record {position}: {error}") from None


def _validate_path(path: object) -> None:
    if not isinstance(path, str) or not path:
        raise DigestIndexError("path must be a non-empty string")
    if _CONTROL_RE.search(path) or "\\" in path:
        raise DigestIndexError(f"path contains control characters or backslashes: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"path must be normalised: {path!r}")


def _validate_mode(mode: object, label: str) -> None:
    if not _is_int(mode) or not 0 <= mode <= _MAX_MODE:
        raise DigestIndexError(f"{label} must be an integer between 0 and 0o7777")


def _validate_globs(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, str) or not isinstance(ignore, Iterable):
        raise DigestIndexError("ignore must be an iterable of glob strings")
    patterns = tuple(ignore)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip():
            raise DigestIndexError("ignore globs must be non-empty strings")
    return patterns


def _matches(path: str, patterns: tuple[str, ...]) -> bool:
    parts = path.split("/")
    prefixes = ["/".join(parts[: count + 1]) for count in range(len(parts))]
    return any(fnmatchcase(prefix, pattern) for prefix in prefixes for pattern in patterns)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()
