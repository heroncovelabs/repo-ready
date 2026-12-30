"""Canonical SHA-256 file indexes, with ignore globs, mode checks and rename pairing.

Variant d30a-050 of the digest index utility.  Standard library only.

- ``build_index(root, ignore=...)`` walks a directory tree (without following
  symlinks) and returns a ``DigestIndex`` of ``FileRecord`` values, sorted by
  POSIX relative path.  Ignore globs are matched with ``fnmatch`` against the
  relative path and against the final name; a matching directory is pruned.
- ``make_index(records)`` builds a ``DigestIndex`` from records you already have.
- ``canonical_text(index)`` and ``index_digest(index)`` give a stable text form
  and its SHA-256, so identical trees always yield identical digests.
- ``diff_indexes(old, new)`` reports added, removed, modified and mode-changed
  paths, and pairs removed/added paths with identical content as renames.

Every public function validates its arguments and raises
``DigestIndexError`` (a ``ValueError``) on wrong types or values.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

__all__ = [
    "DigestIndexError",
    "FileRecord",
    "DigestIndex",
    "ModeChange",
    "RenamePair",
    "IndexDiff",
    "build_index",
    "make_index",
    "canonical_text",
    "index_digest",
    "diff_indexes",
]

_HEX64 = re.compile(r"[0-9a-f]{64}")
_CHUNK_SIZE = 1 << 16
_MODE_MASK = 0o7777


class DigestIndexError(ValueError):
    """Raised for invalid arguments, malformed records or unreadable trees."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_path(path: object, what: str = "path") -> str:
    if not isinstance(path, str):
        raise DigestIndexError(f"{what} must be a str, not {type(path).__name__}")
    if not path:
        raise DigestIndexError(f"{what} must not be empty")
    if path.startswith("/") or "\\" in path or path.endswith("/"):
        raise DigestIndexError(f"{what} must be a relative POSIX path: {path!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in path):
        raise DigestIndexError(f"{what} must not contain control characters")
    for part in path.split("/"):
        if part in ("", ".", ".."):
            raise DigestIndexError(f"{what} has an empty or dot component: {path!r}")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DigestIndexError(f"{what} is not valid UTF-8: {path!r}") from exc
    return path


@dataclass(frozen=True)
class FileRecord:
    """One regular file: relative POSIX ``path``, lowercase hex ``sha256``, byte ``size``, permission ``mode``."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _check_path(self.path)
        if not isinstance(self.sha256, str) or _HEX64.fullmatch(self.sha256) is None:
            raise DigestIndexError(f"sha256 must be 64 lowercase hex digits: {self.path!r}")
        if not _is_int(self.size) or self.size < 0:
            raise DigestIndexError(f"size must be a non-negative int: {self.path!r}")
        if not _is_int(self.mode) or not 0 <= self.mode <= _MODE_MASK:
            raise DigestIndexError(f"mode must be an int in 0..0o7777: {self.path!r}")


@dataclass(frozen=True)
class DigestIndex:
    """Immutable index of ``FileRecord`` values with unique paths, sorted by path."""

    records: tuple[FileRecord, ...] = field(default=())

    def __post_init__(self) -> None:
        if not isinstance(self.records, tuple):
            raise DigestIndexError(
                f"records must be a tuple, not {type(self.records).__name__}"
            )
        for record in self.records:
            if not isinstance(record, FileRecord):
                raise DigestIndexError(
                    f"every record must be a FileRecord, not {type(record).__name__}"
                )
        ordered = tuple(sorted(self.records, key=lambda r: r.path))
        seen: set[str] = set()
        for record in ordered:
            if record.path in seen:
                raise DigestIndexError(f"duplicate path in index: {record.path!r}")
            seen.add(record.path)
        object.__setattr__(self, "records", ordered)


@dataclass(frozen=True)
class ModeChange:
    """A path present on both sides (or a rename target) whose permission bits differ."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path that have identical content."""

    old_path: str
    new_path: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted.

    ``added``/``removed`` exclude paths that were paired as renames.
    ``modified`` lists shared paths whose content (sha256 or size) changed.
    ``mode_changed`` lists shared paths whose mode changed, plus rename targets
    whose mode differs from the source (only when ``check_mode`` is true).
    """

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[ModeChange, ...] = ()
    renamed: tuple[RenamePair, ...] = ()

    @property
    def identical(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def _matches_ignore(relpath: str, name: str, patterns: Sequence[str]) -> bool:
    return any(
        fnmatch.fnmatchcase(relpath, pat) or fnmatch.fnmatchcase(name, pat) for pat in patterns
    )


def _check_ignore(ignore: object) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise DigestIndexError("ignore must be an iterable of glob strings")
    patterns: list[str] = []
    for pat in ignore:
        if not isinstance(pat, str):
            raise DigestIndexError(f"ignore glob must be a str, not {type(pat).__name__}")
        if not pat or "\x00" in pat:
            raise DigestIndexError(f"ignore glob must be non-empty and contain no NUL: {pat!r}")
        patterns.append(pat)
    return tuple(patterns)


def _hash_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _walk(base: str, rel: str, patterns: tuple[str, ...], out: list[FileRecord]) -> None:
    current = os.path.join(base, *rel.split("/")) if rel else base
    try:
        with os.scandir(current) as it:
            entries = sorted(it, key=lambda e: e.name)
    except OSError as exc:
        raise DigestIndexError(f"cannot read directory {rel or '.'!r}: {exc.strerror}") from exc
    for entry in entries:
        relpath = f"{rel}/{entry.name}" if rel else entry.name
        if _matches_ignore(relpath, entry.name, patterns):
            continue
        if entry.is_symlink():
            raise DigestIndexError(f"symbolic links are not supported: {relpath!r}")
        if entry.is_dir(follow_symlinks=False):
            _walk(base, relpath, patterns, out)
        elif entry.is_file(follow_symlinks=False):
            try:
                st = entry.stat(follow_symlinks=False)
                sha = _hash_file(entry.path)
            except OSError as exc:
                raise DigestIndexError(f"cannot read file {relpath!r}: {exc.strerror}") from exc
            out.append(FileRecord(relpath, sha, st.st_size, st.st_mode & _MODE_MASK))
        else:
            raise DigestIndexError(f"special files are not supported: {relpath!r}")


def build_index(root: object, *, ignore: Iterable[str] = ()) -> DigestIndex:
    """Index every regular file under ``root``.

    ``ignore`` is an iterable of ``fnmatch`` globs; a file or directory is
    skipped when its relative path or its final name matches any glob.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise DigestIndexError(f"root must be a str or path, not {type(root).__name__}")
    base = os.fspath(root)
    if not isinstance(base, str) or not base:
        raise DigestIndexError("root must be a non-empty text path")
    if not os.path.isdir(base):
        raise DigestIndexError(f"root is not an existing directory: {base!r}")
    patterns = _check_ignore(ignore)
    records: list[FileRecord] = []
    _walk(base, "", patterns, records)
    return DigestIndex(tuple(records))


def make_index(records: Iterable[FileRecord]) -> DigestIndex:
    """Build a ``DigestIndex`` from already-constructed ``FileRecord`` values."""
    if isinstance(records, (str, bytes)) or not isinstance(records, Iterable):
        raise DigestIndexError("records must be an iterable of FileRecord")
    return DigestIndex(tuple(records))


def _check_index(index: object, what: str) -> DigestIndex:
    if not isinstance(index, DigestIndex):
        raise DigestIndexError(f"{what} must be a DigestIndex, not {type(index).__name__}")
    return index


def canonical_text(index: DigestIndex) -> str:
    """One line per record: ``<sha256> <mode as 4 octal digits> <size> <path>``, newline-terminated."""
    _check_index(index, "index")
    return "".join(
        f"{r.sha256} {r.mode:04o} {r.size} {r.path}\n" for r in index.records
    )


def index_digest(index: DigestIndex) -> str:
    """SHA-256 hex digest of ``canonical_text(index)`` encoded as UTF-8."""
    return hashlib.sha256(canonical_text(index).encode("utf-8")).hexdigest()


def diff_indexes(old: DigestIndex, new: DigestIndex, *, check_mode: bool = True) -> IndexDiff:
    """Compare two indexes; ``old`` is the baseline and ``new`` the candidate."""
    _check_index(old, "old")
    _check_index(new, "new")
    if not isinstance(check_mode, bool):
        raise DigestIndexError(f"check_mode must be a bool, not {type(check_mode).__name__}")

    old_map = {r.path: r for r in old.records}
    new_map = {r.path: r for r in new.records}
    only_old = sorted(p for p in old_map if p not in new_map)
    only_new = sorted(p for p in new_map if p not in old_map)

    # Pair removed and added paths with identical content, deterministically:
    # each removed path (sorted) takes the first unpaired added path with the same digest.
    added_by_content: dict[tuple[str, int], list[str]] = {}
    for path in only_new:
        rec = new_map[path]
        added_by_content.setdefault((rec.sha256, rec.size), []).append(path)
    renamed: list[RenamePair] = []
    paired_removed: set[str] = set()
    paired_added: set[str] = set()
    for path in only_old:
        rec = old_map[path]
        candidates = added_by_content.get((rec.sha256, rec.size))
        if candidates:
            target = candidates.pop(0)
            renamed.append(RenamePair(path, target))
            paired_removed.add(path)
            paired_added.add(target)

    shared = sorted(p for p in old_map if p in new_map)
    modified = tuple(
        p
        for p in shared
        if (old_map[p].sha256, old_map[p].size) != (new_map[p].sha256, new_map[p].size)
    )
    mode_changed: list[ModeChange] = []
    if check_mode:
        for p in shared:
            if old_map[p].mode != new_map[p].mode:
                mode_changed.append(ModeChange(p, old_map[p].mode, new_map[p].mode))
        for pair in renamed:
            old_mode = old_map[pair.old_path].mode
            new_mode = new_map[pair.new_path].mode
            if old_mode != new_mode:
                mode_changed.append(ModeChange(pair.new_path, old_mode, new_mode))
        mode_changed.sort(key=lambda m: m.path)

    renamed.sort(key=lambda pair: (pair.old_path, pair.new_path))
    return IndexDiff(
        added=tuple(p for p in only_new if p not in paired_added),
        removed=tuple(p for p in only_old if p not in paired_removed),
        modified=modified,
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
