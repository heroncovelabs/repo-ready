"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

Variant ``d29a-100`` of the digest index utility.

``build_index`` turns a mapping of ``relative POSIX path -> bytes`` into an
immutable :class:`DigestIndex`: one :class:`FileRecord` per kept file holding
its SHA-256 hex digest, permission bits, and size.  Files matching any ignore
glob are dropped, but they are still validated first so malformed input never
depends on what is ignored.

``diff_indexes`` compares two indexes and reports added, removed, modified,
mode-changed and renamed paths.  A rename is a removed path and an added path
that share both digest and mode; pairing is deterministic (sorted paths, first
match wins).

``canonical_text`` renders an index as one line per record, sorted by path,
and ``index_digest`` hashes that text, so equal content always gives an equal
digest.

Errors: wrong Python types raise :class:`TypeError`; wrong values (bad paths,
digests, modes, sizes, globs) raise :class:`DigestIndexError`, a ``ValueError``.
Only the standard library is used.
"""

from __future__ import annotations

import fnmatch
import hashlib
import re
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Final

__all__ = [
    "DEFAULT_MODE",
    "DEFAULT_ALLOWED_MODES",
    "MAX_MODE",
    "DigestIndexError",
    "FileRecord",
    "DigestIndex",
    "ModeChange",
    "RenamePair",
    "IndexDiff",
    "build_index",
    "canonical_text",
    "diff_indexes",
    "find_mode_violations",
    "index_digest",
    "is_ignored",
    "sha256_hex",
]

DEFAULT_MODE: Final[int] = 0o644
MAX_MODE: Final[int] = 0o7777
DEFAULT_ALLOWED_MODES: Final[frozenset[int]] = frozenset({0o644, 0o755})

_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


class DigestIndexError(ValueError):
    """Raised when an argument or record has a wrong value."""


def _check_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def _check_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, not {type(value).__name__}")
    return value


def _check_mode(value: object, name: str) -> int:
    mode = _check_int(value, name)
    if not 0 <= mode <= MAX_MODE:
        raise DigestIndexError(f"{name} must be between 0 and {MAX_MODE:o}, got {mode:o}")
    return mode


def _validate_path(value: object, name: str = "path") -> str:
    path = _check_str(value, name)
    if not path:
        raise DigestIndexError(f"{name} must not be empty")
    if _CONTROL.search(path):
        raise DigestIndexError(f"{name} must not contain control characters: {path!r}")
    if "\\" in path:
        raise DigestIndexError(f"{name} must use '/' separators: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"{name} must be relative: {path!r}")
    if path.endswith("/"):
        raise DigestIndexError(f"{name} must not end with '/': {path!r}")
    for segment in path.split("/"):
        if segment in ("", ".", ".."):
            raise DigestIndexError(f"{name} has an invalid segment: {path!r}")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DigestIndexError(f"{name} is not valid Unicode: {path!r}") from exc
    return path


def _validate_glob(value: object) -> str:
    pattern = _check_str(value, "ignore pattern")
    if not pattern:
        raise DigestIndexError("ignore pattern must not be empty")
    if _CONTROL.search(pattern):
        raise DigestIndexError(f"ignore pattern must not contain control characters: {pattern!r}")
    if pattern.startswith("/"):
        raise DigestIndexError(f"ignore pattern must be relative: {pattern!r}")
    return pattern


def sha256_hex(content: bytes | bytearray) -> str:
    """Return the lowercase SHA-256 hex digest of ``content``."""
    if not isinstance(content, (bytes, bytearray)):
        raise TypeError(f"content must be bytes or bytearray, not {type(content).__name__}")
    return hashlib.sha256(content).hexdigest()


def is_ignored(path: str, ignore: Iterable[str] = ()) -> bool:
    """Return True when ``path`` matches any glob in ``ignore``.

    A glob matches the whole relative path with :func:`fnmatch.fnmatchcase`
    (so ``*`` may also cross ``/``).  A glob without ``/`` also matches the
    final path segment, so ``*.pyc`` ignores ``a/b/c.pyc``.
    """
    checked_path = _validate_path(path)
    basename = checked_path.rsplit("/", 1)[-1]
    for pattern in _validate_globs(ignore):
        if fnmatch.fnmatchcase(checked_path, pattern):
            return True
        if "/" not in pattern and fnmatch.fnmatchcase(basename, pattern):
            return True
    return False


def _validate_globs(ignore: object) -> tuple[str, ...]:
    if ignore is None:
        return ()
    if isinstance(ignore, (str, bytes, bytearray)) or not isinstance(ignore, (list, tuple, frozenset, set)):
        raise TypeError(f"ignore must be a list or tuple of str, not {type(ignore).__name__}")
    return tuple(_validate_glob(item) for item in ignore)


@dataclass(frozen=True, slots=True)
class FileRecord:
    """One indexed file: relative POSIX path, SHA-256 hex digest, mode bits and size."""

    path: str
    digest: str
    mode: int = DEFAULT_MODE
    size: int = 0

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.digest, str):
            raise TypeError(f"digest must be str, not {type(self.digest).__name__}")
        if not _HEX64.fullmatch(self.digest):
            raise DigestIndexError(f"digest must be 64 lowercase hex characters: {self.digest!r}")
        _check_mode(self.mode, "mode")
        size = _check_int(self.size, "size")
        if size < 0:
            raise DigestIndexError(f"size must be >= 0, got {size}")


@dataclass(frozen=True, slots=True)
class DigestIndex:
    """Immutable index of files, always sorted by path with unique paths."""

    entries: tuple[FileRecord, ...] = field(default=())

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise TypeError(f"entries must be a tuple, not {type(self.entries).__name__}")
        for item in self.entries:
            if not isinstance(item, FileRecord):
                raise TypeError(f"entries must hold FileRecord, not {type(item).__name__}")
        ordered = tuple(sorted(self.entries, key=lambda rec: rec.path))
        paths = [rec.path for rec in ordered]
        for previous, current in zip(paths, paths[1:]):
            if previous == current:
                raise DigestIndexError(f"duplicate path in index: {current!r}")
        object.__setattr__(self, "entries", ordered)

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, path: str) -> FileRecord | None:
        """Return the record for ``path``, or None when it is not indexed."""
        checked = _validate_path(path)
        for rec in self.entries:
            if rec.path == checked:
                return rec
        return None


def build_index(
    files: Mapping[str, bytes | bytearray],
    *,
    modes: Mapping[str, int] | None = None,
    ignore: Iterable[str] | None = None,
) -> DigestIndex:
    """Hash ``files`` into a :class:`DigestIndex`.

    ``files`` maps relative POSIX paths to content.  ``modes`` optionally maps
    paths to permission bits (default :data:`DEFAULT_MODE`); a mode for an
    unknown path is an error.  Paths matching an ``ignore`` glob are left out
    after every record has been validated.
    """
    if not isinstance(files, Mapping):
        raise TypeError(f"files must be a mapping, not {type(files).__name__}")
    if modes is not None and not isinstance(modes, Mapping):
        raise TypeError(f"modes must be a mapping or None, not {type(modes).__name__}")
    globs = _validate_globs(ignore)

    checked: dict[str, tuple[bytes | bytearray, int]] = {}
    for raw_path, content in files.items():
        path = _validate_path(raw_path)
        if not isinstance(content, (bytes, bytearray)):
            raise TypeError(f"content for {path!r} must be bytes or bytearray, not {type(content).__name__}")
        checked[path] = (content, DEFAULT_MODE)

    if modes is not None:
        for raw_path, mode in modes.items():
            path = _validate_path(raw_path)
            if path not in checked:
                raise DigestIndexError(f"mode given for unknown path: {path!r}")
            checked[path] = (checked[path][0], _check_mode(mode, f"mode for {path!r}"))

    records = []
    for path, (content, mode) in checked.items():
        if is_ignored(path, globs):
            continue
        records.append(FileRecord(path=path, digest=sha256_hex(content), mode=mode, size=len(content)))
    return DigestIndex(entries=tuple(records))


def find_mode_violations(index: DigestIndex, allowed: Iterable[int] = DEFAULT_ALLOWED_MODES) -> tuple[FileRecord, ...]:
    """Return records (sorted by path) whose mode is not in ``allowed``."""
    if not isinstance(index, DigestIndex):
        raise TypeError(f"index must be DigestIndex, not {type(index).__name__}")
    if isinstance(allowed, (str, bytes, bytearray)) or not isinstance(allowed, Iterable):
        raise TypeError(f"allowed must be an iterable of ints, not {type(allowed).__name__}")
    allowed_set = frozenset(_check_mode(m, "allowed mode") for m in allowed)
    return tuple(rec for rec in index.entries if rec.mode not in allowed_set)


def canonical_text(index: DigestIndex) -> str:
    """Render ``index`` as ``digest  mode  size  path`` lines, sorted by path."""
    if not isinstance(index, DigestIndex):
        raise TypeError(f"index must be DigestIndex, not {type(index).__name__}")
    return "".join(f"{rec.digest}  {rec.mode:04o}  {rec.size}  {rec.path}\n" for rec in index.entries)


def index_digest(index: DigestIndex) -> str:
    """Return the SHA-256 hex digest of :func:`canonical_text` for ``index``."""
    return hashlib.sha256(canonical_text(index).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ModeChange:
    """A path present in both indexes whose permission bits differ."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True, slots=True)
class RenamePair:
    """A removed path and an added path with identical digest and mode."""

    old_path: str
    new_path: str
    digest: str
    mode: int


@dataclass(frozen=True, slots=True)
class IndexDiff:
    """Differences from an old index to a new index; all tuples are sorted."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[ModeChange, ...] = ()
    renamed: tuple[RenamePair, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes and report what changed from ``old`` to ``new``.

    Paths in both indexes with different digests are ``modified``; paths with
    different modes are ``mode_changed`` (both can apply to one path).  Paths
    present in only one index are ``added`` or ``removed``, except that a
    removed/added pair with the same digest and mode is reported as a rename.
    Renames pair paths in sorted order, so the result is deterministic.
    """
    if not isinstance(old, DigestIndex):
        raise TypeError(f"old must be DigestIndex, not {type(old).__name__}")
    if not isinstance(new, DigestIndex):
        raise TypeError(f"new must be DigestIndex, not {type(new).__name__}")

    old_map = {rec.path: rec for rec in old.entries}
    new_map = {rec.path: rec for rec in new.entries}

    modified: list[str] = []
    mode_changed: list[ModeChange] = []
    for path in sorted(old_map.keys() & new_map.keys()):
        before, after = old_map[path], new_map[path]
        if before.digest != after.digest:
            modified.append(path)
        if before.mode != after.mode:
            mode_changed.append(ModeChange(path=path, old_mode=before.mode, new_mode=after.mode))

    removed_paths = sorted(old_map.keys() - new_map.keys())
    added_paths = sorted(new_map.keys() - old_map.keys())

    removed_by_key: dict[tuple[str, int], deque[str]] = defaultdict(deque)
    for path in removed_paths:
        removed_by_key[(old_map[path].digest, old_map[path].mode)].append(path)

    renamed: list[RenamePair] = []
    unmatched_added: list[str] = []
    for path in added_paths:
        key = (new_map[path].digest, new_map[path].mode)
        queue = removed_by_key.get(key)
        if queue:
            old_path = queue.popleft()
            renamed.append(RenamePair(old_path=old_path, new_path=path, digest=key[0], mode=key[1]))
        else:
            unmatched_added.append(path)

    renamed_old = {pair.old_path for pair in renamed}
    unmatched_removed = [path for path in removed_paths if path not in renamed_old]

    return IndexDiff(
        added=tuple(unmatched_added),
        removed=tuple(unmatched_removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(sorted(renamed, key=lambda pair: pair.new_path)),
    )
