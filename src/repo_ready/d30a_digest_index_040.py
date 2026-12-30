"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

Public API
----------
``build_index``           build a :class:`DigestIndex` from in-memory file contents.
``index_directory``       build a :class:`DigestIndex` from a directory tree.
``canonical_text``        render an index as deterministic, line-based text.
``canonical_digest``      SHA-256 of :func:`canonical_text`.
``find_mode_violations``  list files whose mode is not in an allowed set.
``diff_indexes``          compare two indexes; reports added/removed/modified
                          files, mode changes and rename pairs.

Validation
----------
Wrong argument *types* raise :class:`TypeError`.  Wrong *values* (bad paths,
malformed digests, out-of-range modes or sizes, empty glob patterns, ...)
raise :class:`DigestIndexError`, which subclasses :class:`ValueError`.  Every
record is validated, including records that could not change the result.

Paths are repository-relative POSIX strings: non-empty, no leading ``/``, no
empty, ``.`` or ``..`` segments, no backslashes and no control characters.

Ignore globs use :func:`fnmatch.fnmatchcase`.  A pattern matches a file when it
matches the file's full relative path, any ancestor directory path, or (for
patterns without ``/``) the basename of the file or of an ancestor directory.

Standard library only.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "DEFAULT_MODE",
    "DigestIndexError",
    "DigestIndex",
    "FileRecord",
    "IndexDiff",
    "ModeViolation",
    "RenamePair",
    "build_index",
    "canonical_digest",
    "canonical_text",
    "diff_indexes",
    "find_mode_violations",
    "index_directory",
]

DEFAULT_MODE = 0o644
_MAX_MODE = 0o7777
_MAX_SIZE = 2**63 - 1
_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_CHUNK = 1 << 16


class DigestIndexError(ValueError):
    """Raised when an argument or record has a wrong value."""


def _check_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    return value


def _check_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    return value


def _validate_path(value: object, name: str = "path") -> str:
    path = _check_str(value, name)
    if not path:
        raise DigestIndexError(f"{name} must not be empty")
    if _CONTROL_RE.search(path):
        raise DigestIndexError(f"{name} contains control characters: {path!r}")
    if "\\" in path:
        raise DigestIndexError(f"{name} must use '/' separators: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"{name} must be relative: {path!r}")
    if path.endswith("/"):
        raise DigestIndexError(f"{name} must not end with '/': {path!r}")
    for segment in path.split("/"):
        if segment in ("", ".", ".."):
            raise DigestIndexError(f"{name} has an invalid segment: {path!r}")
    return path


def _validate_digest(value: object, name: str = "digest") -> str:
    digest = _check_str(value, name)
    if _HEX64_RE.fullmatch(digest) is None:
        raise DigestIndexError(f"{name} must be 64 lowercase hex characters: {digest!r}")
    return digest


def _validate_mode(value: object, name: str = "mode") -> int:
    mode = _check_int(value, name)
    if not 0 <= mode <= _MAX_MODE:
        raise DigestIndexError(f"{name} must be within 0..0o7777: {mode!r}")
    return mode


def _validate_size(value: object, name: str = "size") -> int:
    size = _check_int(value, name)
    if not 0 <= size <= _MAX_SIZE:
        raise DigestIndexError(f"{name} must be within 0..{_MAX_SIZE}: {size!r}")
    return size


def _validate_ignore(ignore: object) -> tuple[str, ...]:
    if ignore is None:
        return ()
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise TypeError("ignore must be an iterable of glob strings")
    patterns: list[str] = []
    for item in ignore:
        pattern = _check_str(item, "ignore pattern")
        if not pattern:
            raise DigestIndexError("ignore pattern must not be empty")
        if _CONTROL_RE.search(pattern):
            raise DigestIndexError(f"ignore pattern contains control characters: {pattern!r}")
        patterns.append(pattern)
    return tuple(patterns)


def _is_ignored(path: str, patterns: tuple[str, ...]) -> bool:
    if not patterns:
        return False
    parts = path.split("/")
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    for pattern in patterns:
        for prefix in prefixes:
            if fnmatch.fnmatchcase(prefix, pattern):
                return True
            if "/" not in pattern and fnmatch.fnmatchcase(prefix.rsplit("/", 1)[-1], pattern):
                return True
    return False


@dataclass(frozen=True, slots=True)
class FileRecord:
    """One indexed file: relative POSIX path, SHA-256 hex digest, mode and size."""

    path: str
    digest: str
    mode: int = DEFAULT_MODE
    size: int = 0

    def __post_init__(self) -> None:
        _validate_path(self.path)
        _validate_digest(self.digest)
        _validate_mode(self.mode)
        _validate_size(self.size)


@dataclass(frozen=True, slots=True)
class DigestIndex:
    """Immutable index of :class:`FileRecord` sorted by path, with unique paths."""

    records: tuple[FileRecord, ...] = field(default=())

    def __post_init__(self) -> None:
        if not isinstance(self.records, tuple):
            raise TypeError("records must be a tuple of FileRecord")
        seen: set[str] = set()
        for record in self.records:
            if not isinstance(record, FileRecord):
                raise TypeError("records must contain only FileRecord instances")
            if record.path in seen:
                raise DigestIndexError(f"duplicate path in index: {record.path!r}")
            seen.add(record.path)
        ordered = tuple(sorted(self.records, key=lambda r: r.path))
        if ordered != self.records:
            object.__setattr__(self, "records", ordered)

    def __len__(self) -> int:
        return len(self.records)

    def get(self, path: str) -> FileRecord | None:
        """Return the record for ``path`` or ``None`` when it is not indexed."""
        _validate_path(path)
        for record in self.records:
            if record.path == path:
                return record
        return None

    def paths(self) -> tuple[str, ...]:
        return tuple(record.path for record in self.records)


@dataclass(frozen=True, slots=True)
class RenamePair:
    """A file removed at ``old_path`` and added at ``new_path`` with identical content."""

    old_path: str
    new_path: str
    digest: str


@dataclass(frozen=True, slots=True)
class ModeViolation:
    path: str
    mode: int


@dataclass(frozen=True, slots=True)
class IndexDiff:
    """Result of :func:`diff_indexes`; all tuples are sorted by path."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[str, ...] = ()
    renamed: tuple[RenamePair, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def _require_index(value: object, name: str) -> DigestIndex:
    if not isinstance(value, DigestIndex):
        raise TypeError(f"{name} must be a DigestIndex, not {type(value).__name__}")
    return value


def build_index(
    files: Mapping[str, bytes | bytearray],
    *,
    modes: Mapping[str, int] | None = None,
    ignore: Iterable[str] | None = None,
) -> DigestIndex:
    """Build an index from ``{path: content}``.

    ``modes`` maps paths to POSIX permission bits (default ``0o644``); every
    key must name a file in ``files``.  Ignored paths are validated but
    excluded from the result.
    """
    if not isinstance(files, Mapping):
        raise TypeError("files must be a mapping of path to bytes")
    patterns = _validate_ignore(ignore)
    mode_map: dict[str, int] = {}
    if modes is not None:
        if not isinstance(modes, Mapping):
            raise TypeError("modes must be a mapping of path to int")
        for key, value in modes.items():
            path = _validate_path(key)
            if path not in files:
                raise DigestIndexError(f"mode given for unknown file: {path!r}")
            mode_map[path] = _validate_mode(value)
    records: list[FileRecord] = []
    for key, content in files.items():
        path = _validate_path(key)
        if not isinstance(content, (bytes, bytearray)):
            raise TypeError(f"content for {path!r} must be bytes, not {type(content).__name__}")
        if _is_ignored(path, patterns):
            continue
        records.append(
            FileRecord(
                path=path,
                digest=hashlib.sha256(bytes(content)).hexdigest(),
                mode=mode_map.get(path, DEFAULT_MODE),
                size=len(content),
            )
        )
    return DigestIndex(tuple(records))


def index_directory(root: str | os.PathLike[str], *, ignore: Iterable[str] | None = None) -> DigestIndex:
    """Index regular files under ``root`` (not following symlinks).

    Raises :class:`DigestIndexError` if ``root`` is not a directory or if a
    symlink or special file is found inside it.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError("root must be a path")
    root_str = os.fspath(root)
    if not os.path.isdir(root_str):
        raise DigestIndexError(f"root is not a directory: {root_str!r}")
    patterns = _validate_ignore(ignore)
    records: list[FileRecord] = []
    for dirpath, dirnames, filenames in os.walk(root_str, followlinks=False):
        dirnames.sort()
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root_str).replace(os.sep, "/")
            path = _validate_path(rel)
            if _is_ignored(path, patterns):
                continue
            st = os.lstat(full)
            if not stat.S_ISREG(st.st_mode):
                raise DigestIndexError(f"not a regular file: {path!r}")
            sha = hashlib.sha256()
            with open(full, "rb") as handle:
                for chunk in iter(lambda: handle.read(_CHUNK), b""):
                    sha.update(chunk)
            records.append(
                FileRecord(
                    path=path,
                    digest=sha.hexdigest(),
                    mode=stat.S_IMODE(st.st_mode),
                    size=st.st_size,
                )
            )
    return DigestIndex(tuple(records))


def canonical_text(index: DigestIndex) -> str:
    """Render ``index`` as one line per file: ``digest  mode  size  path``."""
    _require_index(index, "index")
    return "".join(
        f"{r.digest}  {r.mode:04o}  {r.size}  {r.path}\n" for r in index.records
    )


def canonical_digest(index: DigestIndex) -> str:
    """SHA-256 hex digest of :func:`canonical_text` (empty index is valid)."""
    return hashlib.sha256(canonical_text(index).encode("utf-8")).hexdigest()


def find_mode_violations(index: DigestIndex, allowed: Iterable[int]) -> tuple[ModeViolation, ...]:
    """Return files whose mode is not in ``allowed``, sorted by path."""
    _require_index(index, "index")
    if isinstance(allowed, (str, bytes)) or not isinstance(allowed, Iterable):
        raise TypeError("allowed must be an iterable of int modes")
    allowed_set = {_validate_mode(m, "allowed mode") for m in allowed}
    return tuple(
        ModeViolation(path=r.path, mode=r.mode)
        for r in index.records
        if r.mode not in allowed_set
    )


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes.

    * ``added`` / ``removed``: paths present on one side only, minus rename pairs.
    * ``modified``: paths on both sides whose digest differs.
    * ``mode_changed``: paths on both sides whose mode differs.
    * ``renamed``: a removed and an added path with the same digest.  Pairing is
      deterministic: removed and added paths are each sorted by path and paired
      in order, one-to-one.
    """
    _require_index(old, "old")
    _require_index(new, "new")
    old_map = {r.path: r for r in old.records}
    new_map = {r.path: r for r in new.records}
    common = sorted(old_map.keys() & new_map.keys())
    modified = tuple(p for p in common if old_map[p].digest != new_map[p].digest)
    mode_changed = tuple(p for p in common if old_map[p].mode != new_map[p].mode)
    removed_all = sorted(old_map.keys() - new_map.keys())
    added_all = sorted(new_map.keys() - old_map.keys())

    added_by_digest: dict[str, list[str]] = {}
    for path in added_all:
        added_by_digest.setdefault(new_map[path].digest, []).append(path)
    renamed: list[RenamePair] = []
    paired_old: set[str] = set()
    paired_new: set[str] = set()
    for path in removed_all:
        digest = old_map[path].digest
        candidates = added_by_digest.get(digest)
        if candidates:
            new_path = candidates.pop(0)
            renamed.append(RenamePair(old_path=path, new_path=new_path, digest=digest))
            paired_old.add(path)
            paired_new.add(new_path)
    return IndexDiff(
        added=tuple(p for p in added_all if p not in paired_new),
        removed=tuple(p for p in removed_all if p not in paired_old),
        modified=modified,
        mode_changed=mode_changed,
        renamed=tuple(sorted(renamed, key=lambda pair: (pair.old_path, pair.new_path))),
    )
