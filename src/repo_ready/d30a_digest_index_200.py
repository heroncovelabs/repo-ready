"""Build and diff canonical SHA-256 file indexes (variant d30a-200).

An index is a sorted, duplicate-free set of ``IndexEntry`` records, each
holding a repository-relative POSIX path, the lowercase SHA-256 hex digest of
the file contents, its size in bytes, and a git-style file mode
(``0o100644``, ``0o100755`` or ``0o120000``).

- ``build_index`` validates records, drops paths matching ignore globs, and
  rejects duplicate paths.
- ``render_index``/``parse_index`` convert to and from the canonical text
  form, one ``<digest>  <mode>  <size>  <path>`` line per entry, each line
  terminated by ``\\n``.
- ``diff_indexes`` reports added, removed, modified, mode-changed and renamed
  paths.  Removed and added paths with the same digest and size are paired as
  renames in sorted path order, so identical inputs always give identical
  results.

Every malformed input raises ``DigestIndexError``.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase

MODE_FILE = 0o100644
MODE_EXECUTABLE = 0o100755
MODE_SYMLINK = 0o120000
ALLOWED_MODES = (MODE_FILE, MODE_EXECUTABLE, MODE_SYMLINK)

MAX_PATH_LENGTH = 4096
MAX_SIZE = 2**63 - 1

RECORD_KEYS = frozenset({"path", "digest", "size", "mode"})

_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}]")
_LINE_RE = re.compile(
    r"(?P<digest>[0-9a-f]{64})  (?P<mode>100644|100755|120000)  "
    r"(?P<size>0|[1-9][0-9]*)  (?P<path>.+)"
)


class DigestIndexError(ValueError):
    """Raised when a record, path, glob, or serialized index is malformed."""


def _validate_path(path: object) -> str:
    if not isinstance(path, str):
        raise DigestIndexError(f"path must be a string, got {type(path).__name__}")
    if not path:
        raise DigestIndexError("path must not be empty")
    if len(path) > MAX_PATH_LENGTH:
        raise DigestIndexError(f"path exceeds {MAX_PATH_LENGTH} characters")
    if _CONTROL_RE.search(path):
        raise DigestIndexError(f"path contains control characters: {path!r}")
    if "\\" in path:
        raise DigestIndexError(f"path must use '/' separators: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"path has an empty, '.' or '..' segment: {path!r}")
    return path


def _validate_digest(digest: object) -> str:
    if not isinstance(digest, str) or not _DIGEST_RE.fullmatch(digest):
        raise DigestIndexError(f"digest must be 64 lowercase hex characters: {digest!r}")
    return digest


def _validate_size(size: object) -> int:
    if isinstance(size, bool) or not isinstance(size, int):
        raise DigestIndexError(f"size must be an integer, got {type(size).__name__}")
    if not 0 <= size <= MAX_SIZE:
        raise DigestIndexError(f"size must be between 0 and {MAX_SIZE}: {size}")
    return size


def _validate_mode(mode: object) -> int:
    if isinstance(mode, bool) or not isinstance(mode, int):
        raise DigestIndexError(f"mode must be an integer, got {type(mode).__name__}")
    if mode not in ALLOWED_MODES:
        raise DigestIndexError(f"unsupported mode: {mode:#o}")
    return mode


def _validate_glob(pattern: object) -> str:
    if not isinstance(pattern, str):
        raise DigestIndexError(f"ignore glob must be a string, got {type(pattern).__name__}")
    if not pattern or pattern.strip() != pattern:
        raise DigestIndexError(f"ignore glob must be non-empty without outer whitespace: {pattern!r}")
    if _CONTROL_RE.search(pattern) or "\\" in pattern:
        raise DigestIndexError(f"ignore glob contains forbidden characters: {pattern!r}")
    if pattern.startswith("/") or pattern.endswith("/") or "//" in pattern:
        raise DigestIndexError(f"ignore glob has an empty segment: {pattern!r}")
    return pattern


@dataclass(frozen=True)
class IndexEntry:
    """One file in an index; fields are validated on construction."""

    path: str
    digest: str
    size: int
    mode: int = MODE_FILE

    def __post_init__(self) -> None:
        _validate_path(self.path)
        _validate_digest(self.digest)
        _validate_size(self.size)
        _validate_mode(self.mode)

    def to_line(self) -> str:
        """Return the canonical text line for this entry, without a newline."""
        return f"{self.digest}  {self.mode:06o}  {self.size}  {self.path}"


@dataclass(frozen=True)
class DigestIndex:
    """Entries sorted by path with no duplicate paths."""

    entries: tuple[IndexEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple) or not all(
            isinstance(entry, IndexEntry) for entry in self.entries
        ):
            raise DigestIndexError("entries must be a tuple of IndexEntry")
        paths = [entry.path for entry in self.entries]
        if any(a >= b for a, b in zip(paths, paths[1:])):
            raise DigestIndexError("entries must be sorted by path without duplicates")

    @property
    def paths(self) -> tuple[str, ...]:
        return tuple(entry.path for entry in self.entries)

    def get(self, path: str) -> IndexEntry | None:
        """Return the entry for ``path``, or ``None`` when it is not indexed."""
        return next((entry for entry in self.entries if entry.path == path), None)


@dataclass(frozen=True)
class Change:
    """A path present in both indexes whose content or mode differs."""

    path: str
    old: IndexEntry
    new: IndexEntry


@dataclass(frozen=True)
class Rename:
    """A removed path paired with an added path holding identical content."""

    old: IndexEntry
    new: IndexEntry

    @property
    def mode_changed(self) -> bool:
        return self.old.mode != self.new.mode


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted by path."""

    added: tuple[IndexEntry, ...]
    removed: tuple[IndexEntry, ...]
    modified: tuple[Change, ...]
    mode_changed: tuple[Change, ...]
    renamed: tuple[Rename, ...]

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def is_ignored(path: str, globs: Iterable[str]) -> bool:
    """Return whether ``path`` or one of its parent directories matches a glob.

    A glob containing ``/`` is matched against the path and each parent
    directory path; a glob without ``/`` is also matched against each single
    path segment, so ``*.pyc`` or ``build`` apply at any depth.
    """
    parts = _validate_path(path).split("/")
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    for pattern in _validate_globs(globs):
        candidates = prefixes if "/" in pattern else prefixes + parts
        if any(fnmatchcase(candidate, pattern) for candidate in candidates):
            return True
    return False


def _validate_globs(globs: Iterable[str]) -> tuple[str, ...]:
    if isinstance(globs, str):
        raise DigestIndexError("ignore globs must be an iterable of strings, not a string")
    return tuple(_validate_glob(pattern) for pattern in globs)


def entry_from_bytes(path: str, data: bytes, mode: int = MODE_FILE) -> IndexEntry:
    """Hash ``data`` and return the matching entry."""
    if not isinstance(data, (bytes, bytearray)):
        raise DigestIndexError(f"data must be bytes, got {type(data).__name__}")
    return IndexEntry(path, hashlib.sha256(data).hexdigest(), len(data), mode)


def _entry_from_record(record: object) -> IndexEntry:
    if isinstance(record, IndexEntry):
        return record
    if not isinstance(record, Mapping):
        raise DigestIndexError(f"record must be an IndexEntry or mapping, got {type(record).__name__}")
    keys = set(record)
    if keys != RECORD_KEYS:
        missing = sorted(RECORD_KEYS - keys)
        extra = sorted(map(repr, keys - RECORD_KEYS))
        raise DigestIndexError(f"record keys mismatch: missing={missing} unexpected={extra}")
    return IndexEntry(record["path"], record["digest"], record["size"], record["mode"])


def build_index(records: Iterable[IndexEntry | Mapping[str, object]], ignore: Iterable[str] = ()) -> DigestIndex:
    """Validate ``records``, drop ignored paths, and return a sorted index.

    Each record is an ``IndexEntry`` or a mapping with exactly the keys
    ``path``, ``digest``, ``size`` and ``mode``.  Duplicate paths are rejected
    even when one of them would be ignored.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise DigestIndexError("records must be an iterable of records")
    globs = _validate_globs(ignore)
    entries: dict[str, IndexEntry] = {}
    for record in records:
        entry = _entry_from_record(record)
        if entry.path in entries:
            raise DigestIndexError(f"duplicate path: {entry.path!r}")
        entries[entry.path] = entry
    kept = (entries[path] for path in sorted(entries) if not is_ignored(path, globs))
    return DigestIndex(tuple(kept))


def render_index(index: DigestIndex) -> str:
    """Return the canonical text form; an empty index renders as ``""``."""
    if not isinstance(index, DigestIndex):
        raise DigestIndexError(f"expected a DigestIndex, got {type(index).__name__}")
    return "".join(entry.to_line() + "\n" for entry in index.entries)


def parse_index(text: str) -> DigestIndex:
    """Parse canonical text produced by ``render_index``.

    Lines must be ``\\n``-terminated, sorted by path, and unique; blank lines,
    ``\\r``, and any other deviation from the canonical form are rejected.
    """
    if not isinstance(text, str):
        raise DigestIndexError(f"index text must be a string, got {type(text).__name__}")
    if not text:
        return DigestIndex()
    if not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    entries = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"line {number} is malformed")
        entries.append(IndexEntry(match["path"], match["digest"], int(match["size"]), int(match["mode"], 8)))
    paths = [entry.path for entry in entries]
    if paths != sorted(set(paths)):
        raise DigestIndexError("index lines must be sorted by path without duplicates")
    return DigestIndex(tuple(entries))


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes and pair content-identical removals with additions."""
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("diff_indexes expects two DigestIndex values")
    old_by_path = {entry.path: entry for entry in old.entries}
    new_by_path = {entry.path: entry for entry in new.entries}

    modified: list[Change] = []
    mode_changed: list[Change] = []
    for path in sorted(old_by_path.keys() & new_by_path.keys()):
        before, after = old_by_path[path], new_by_path[path]
        if (before.digest, before.size) != (after.digest, after.size):
            modified.append(Change(path, before, after))
        elif before.mode != after.mode:
            mode_changed.append(Change(path, before, after))

    removed = [old_by_path[p] for p in sorted(old_by_path.keys() - new_by_path.keys())]
    added = [new_by_path[p] for p in sorted(new_by_path.keys() - old_by_path.keys())]

    candidates: dict[tuple[str, int], list[IndexEntry]] = {}
    for entry in added:
        candidates.setdefault((entry.digest, entry.size), []).append(entry)
    renamed: list[Rename] = []
    for entry in removed:
        pool = candidates.get((entry.digest, entry.size))
        if pool:
            renamed.append(Rename(entry, pool.pop(0)))
    paired_old = {rename.old.path for rename in renamed}
    paired_new = {rename.new.path for rename in renamed}

    return IndexDiff(
        added=tuple(entry for entry in added if entry.path not in paired_new),
        removed=tuple(entry for entry in removed if entry.path not in paired_old),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
