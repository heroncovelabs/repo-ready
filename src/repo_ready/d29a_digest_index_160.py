"""Canonical SHA-256 file indexes, mode checks, and index diffs (variant d29a-160).

``build_index`` walks a directory and records, for every regular file, its
repository-relative POSIX path, SHA-256 digest, size in bytes, and permission
bits (``mode``, masked to ``0o777``).  Paths matching any ignore glob are left
out; a glob matches a file or a directory (directories are pruned, so nothing
below an ignored directory is read).  Symlinks are never followed and are not
indexed.

``index_from_records`` builds the same kind of index from explicit records
(``FileEntry`` objects or mappings with exactly the keys ``path``, ``sha256``,
``size`` and ``mode``).

``render_index`` / ``parse_index`` convert an index to and from its canonical
text form: one line per entry, sorted by path, of the shape
``<sha256> <mode as 4 octal digits> <size> <path>``.  ``index_sha256`` digests
that text.

``check_modes`` reports entries whose mode is outside an allowed set, and
``diff_indexes`` compares two indexes: added, removed, content-modified and
mode-changed paths, plus renames.  A rename pairs a removed path with an added
path that has the same SHA-256 and mode; pairing is deterministic (sorted by
path, first with first).

Glob syntax: ``*`` matches within one path segment, ``?`` one character other
than ``/``, ``**`` any number of segments (``**/`` may match none).  A pattern
without ``/`` matches the basename at any depth; a pattern with ``/`` matches
the full relative path.  A leading or trailing ``/`` is stripped.  Brackets are
literal characters.

Errors: wrong argument types raise ``TypeError``; wrong values raise
``DigestIndexError``, which is a ``ValueError``.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "DEFAULT_ALLOWED_MODES",
    "DigestIndex",
    "DigestIndexError",
    "FileEntry",
    "IndexDiff",
    "ModeChange",
    "ModeViolation",
    "RenamePair",
    "build_index",
    "check_modes",
    "diff_indexes",
    "index_from_records",
    "index_sha256",
    "parse_index",
    "render_index",
]

DEFAULT_ALLOWED_MODES: frozenset[int] = frozenset({0o644, 0o755})

_MAX_MODE = 0o777
_MAX_SIZE = 2**63 - 1
_HEX_DIGITS = frozenset("0123456789abcdef")
_RECORD_KEYS = frozenset({"path", "sha256", "size", "mode"})
_CHUNK_SIZE = 1 << 20
_MODE_TEXT_RE = re.compile(r"^[0-7]{4}$")
_SIZE_TEXT_RE = re.compile(r"^(?:0|[1-9][0-9]*)$")


class DigestIndexError(ValueError):
    """Raised when an index, record, glob, or mode value is malformed."""


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _check_str(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def _check_int(value: Any, name: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, not {type(value).__name__}")
    if not low <= value <= high:
        raise DigestIndexError(f"{name} must be between {low} and {high}, got {value}")
    return value


def _check_iterable(value: Any, name: str) -> None:
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"{name} must be an iterable of items, not {type(value).__name__}")
    if not isinstance(value, Iterable):
        raise TypeError(f"{name} must be an iterable, not {type(value).__name__}")


def _validate_path(value: Any) -> str:
    path = _check_str(value, "path")
    if path == "":
        raise DigestIndexError("path must not be empty")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in path):
        raise DigestIndexError(f"path contains control characters: {path!r}")
    if "\\" in path:
        raise DigestIndexError(f"path must use '/' separators: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"path has empty, '.', or '..' segments: {path!r}")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DigestIndexError(f"path is not valid UTF-8: {path!r}") from exc
    return path


def _validate_sha256(value: Any) -> str:
    digest = _check_str(value, "sha256")
    if len(digest) != 64 or not set(digest) <= _HEX_DIGITS:
        raise DigestIndexError("sha256 must be 64 lowercase hexadecimal characters")
    return digest


def _validate_mode(value: Any) -> int:
    return _check_int(value, "mode", 0, _MAX_MODE)


def _validate_size(value: Any) -> int:
    return _check_int(value, "size", 0, _MAX_SIZE)


def _compile_glob(pattern: Any) -> re.Pattern[str]:
    text = _check_str(pattern, "ignore pattern")
    if text == "":
        raise DigestIndexError("ignore pattern must not be empty")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text) or "\\" in text:
        raise DigestIndexError(f"ignore pattern has control characters or backslashes: {text!r}")
    body = text.strip("/")
    if body == "":
        raise DigestIndexError(f"ignore pattern must name something: {text!r}")
    anchored = "/" in body
    out: list[str] = []
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i):
            out.append(".*")
            i += 2
        elif body[i] == "*":
            out.append("[^/]*")
            i += 1
        elif body[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(body[i]))
            i += 1
    regex = "".join(out)
    if not anchored:
        regex = "(?:.*/)?" + regex
    return re.compile(regex)


def _is_ignored(rel_path: str, patterns: tuple[re.Pattern[str], ...]) -> bool:
    """True if the path or any ancestor directory matches a pattern."""
    parts = rel_path.split("/")
    for depth in range(1, len(parts) + 1):
        candidate = "/".join(parts[:depth])
        if any(p.fullmatch(candidate) for p in patterns):
            return True
    return False


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Public data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FileEntry:
    """One indexed regular file. Validated on construction."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _validate_path(self.path)
        _validate_sha256(self.sha256)
        _validate_size(self.size)
        _validate_mode(self.mode)


@dataclass(frozen=True)
class DigestIndex:
    """Immutable index: entries strictly sorted by path with unique paths."""

    entries: tuple[FileEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise TypeError(f"entries must be tuple, not {type(self.entries).__name__}")
        for entry in self.entries:
            if not isinstance(entry, FileEntry):
                raise TypeError(f"entries must hold FileEntry, not {type(entry).__name__}")
        for before, after in zip(self.entries, self.entries[1:]):
            if before.path == after.path:
                raise DigestIndexError(f"duplicate path in index: {after.path!r}")
            if before.path > after.path:
                raise DigestIndexError("entries must be sorted by path")

    @classmethod
    def from_entries(cls, entries: Iterable[FileEntry]) -> DigestIndex:
        _check_iterable(entries, "entries")
        items: list[FileEntry] = []
        for entry in entries:
            if not isinstance(entry, FileEntry):
                raise TypeError(f"entries must hold FileEntry, not {type(entry).__name__}")
            items.append(entry)
        items.sort(key=lambda e: e.path)
        return cls(tuple(items))

    def __len__(self) -> int:
        return len(self.entries)

    def paths(self) -> tuple[str, ...]:
        return tuple(entry.path for entry in self.entries)

    def get(self, path: str) -> FileEntry | None:
        _validate_path(path)
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None


@dataclass(frozen=True)
class RenamePair:
    old_path: str
    new_path: str
    sha256: str
    mode: int


@dataclass(frozen=True)
class ModeChange:
    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class ModeViolation:
    path: str
    mode: int


@dataclass(frozen=True)
class IndexDiff:
    """Differences from an old index to a new index; all tuples are sorted."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[ModeChange, ...] = ()
    renamed: tuple[RenamePair, ...] = ()

    @property
    def is_clean(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


# ---------------------------------------------------------------------------
# Building indexes
# ---------------------------------------------------------------------------


def build_index(root: str | os.PathLike[str], *, ignore: Iterable[str] | None = None) -> DigestIndex:
    """Index every regular file under ``root`` that no ignore glob excludes."""
    fspath = os.fspath(root)
    if not isinstance(fspath, str):
        raise TypeError(f"root must be a str or path, not {type(root).__name__}")
    root_path = Path(fspath)
    if not root_path.is_dir():
        raise DigestIndexError(f"root is not a directory: {fspath!r}")
    patterns: tuple[re.Pattern[str], ...] = ()
    if ignore is not None:
        _check_iterable(ignore, "ignore")
        patterns = tuple(_compile_glob(p) for p in ignore)

    entries: list[FileEntry] = []
    for dirpath, dirnames, filenames in os.walk(root_path, followlinks=False):
        rel_dir = os.path.relpath(dirpath, root_path)
        prefix = "" if rel_dir == "." else rel_dir.replace(os.sep, "/")
        dirnames[:] = sorted(
            d for d in dirnames if not _is_ignored(f"{prefix}/{d}" if prefix else d, patterns)
        )
        for name in sorted(filenames):
            rel = f"{prefix}/{name}" if prefix else name
            if _is_ignored(rel, patterns):
                continue
            full = Path(dirpath) / name
            if full.is_symlink() or not full.is_file():
                continue
            st = full.stat()
            entries.append(
                FileEntry(
                    path=_validate_path(rel),
                    sha256=_sha256_file(full),
                    size=st.st_size,
                    mode=stat.S_IMODE(st.st_mode) & _MAX_MODE,
                )
            )
    return DigestIndex.from_entries(entries)


def index_from_records(records: Iterable[FileEntry | Mapping[str, Any]]) -> DigestIndex:
    """Build an index from ``FileEntry`` objects or ``{path, sha256, size, mode}`` mappings."""
    _check_iterable(records, "records")
    entries: list[FileEntry] = []
    for record in records:
        if isinstance(record, FileEntry):
            entries.append(record)
            continue
        if not isinstance(record, Mapping):
            raise TypeError(f"record must be FileEntry or Mapping, not {type(record).__name__}")
        keys = set(record.keys())
        if keys != _RECORD_KEYS:
            missing = sorted(_RECORD_KEYS - keys, key=str)
            extra = sorted(keys - _RECORD_KEYS, key=repr)
            raise DigestIndexError(f"record keys must be {sorted(_RECORD_KEYS)}; missing {missing}, extra {extra}")
        entries.append(
            FileEntry(
                path=record["path"],
                sha256=record["sha256"],
                size=record["size"],
                mode=record["mode"],
            )
        )
    return DigestIndex.from_entries(entries)


# ---------------------------------------------------------------------------
# Canonical text
# ---------------------------------------------------------------------------


def _check_index(index: Any, name: str) -> DigestIndex:
    if not isinstance(index, DigestIndex):
        raise TypeError(f"{name} must be DigestIndex, not {type(index).__name__}")
    return index


def render_index(index: DigestIndex) -> str:
    """Canonical text: ``<sha256> <mode:04o> <size> <path>`` per line, sorted by path."""
    _check_index(index, "index")
    return "".join(f"{e.sha256} {e.mode:04o} {e.size} {e.path}\n" for e in index.entries)


def index_sha256(index: DigestIndex) -> str:
    """SHA-256 of the canonical text of ``index``."""
    return hashlib.sha256(render_index(index).encode("utf-8")).hexdigest()


def parse_index(text: str) -> DigestIndex:
    """Parse canonical text produced by :func:`render_index`; rejects anything else."""
    _check_str(text, "text")
    if text == "":
        return DigestIndex()
    if not text.endswith("\n"):
        raise DigestIndexError("canonical index text must end with a newline")
    entries: list[FileEntry] = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        fields = line.split(" ", 3)
        if len(fields) != 4:
            raise DigestIndexError(f"line {number}: expected 4 space-separated fields")
        sha, mode_text, size_text, path = fields
        if not _MODE_TEXT_RE.match(mode_text):
            raise DigestIndexError(f"line {number}: mode must be 4 octal digits")
        if not _SIZE_TEXT_RE.match(size_text):
            raise DigestIndexError(f"line {number}: size must be a decimal integer")
        entries.append(
            FileEntry(path=path, sha256=sha, size=int(size_text), mode=int(mode_text, 8))
        )
    return DigestIndex(tuple(entries))


# ---------------------------------------------------------------------------
# Mode checks and diffs
# ---------------------------------------------------------------------------


def check_modes(index: DigestIndex, allowed: Iterable[int] = DEFAULT_ALLOWED_MODES) -> tuple[ModeViolation, ...]:
    """Return entries whose mode is not in ``allowed``, sorted by path."""
    _check_index(index, "index")
    _check_iterable(allowed, "allowed")
    allowed_set = frozenset(_validate_mode(m) for m in allowed)
    if not allowed_set:
        raise DigestIndexError("allowed must contain at least one mode")
    return tuple(
        ModeViolation(path=e.path, mode=e.mode) for e in index.entries if e.mode not in allowed_set
    )


def diff_indexes(old: DigestIndex, new: DigestIndex, *, detect_renames: bool = True) -> IndexDiff:
    """Compare two indexes. Paths in both are checked for content and mode changes."""
    _check_index(old, "old")
    _check_index(new, "new")
    if not isinstance(detect_renames, bool):
        raise TypeError(f"detect_renames must be bool, not {type(detect_renames).__name__}")

    old_map = {e.path: e for e in old.entries}
    new_map = {e.path: e for e in new.entries}
    modified: list[str] = []
    mode_changed: list[ModeChange] = []
    for path in sorted(old_map.keys() & new_map.keys()):
        before, after = old_map[path], new_map[path]
        if before.sha256 != after.sha256:
            modified.append(path)
        if before.mode != after.mode:
            mode_changed.append(ModeChange(path=path, old_mode=before.mode, new_mode=after.mode))

    removed_paths = sorted(old_map.keys() - new_map.keys())
    added_paths = sorted(new_map.keys() - old_map.keys())
    renamed: list[RenamePair] = []
    if detect_renames and removed_paths and added_paths:
        removed_by_key: dict[tuple[str, int], list[str]] = {}
        for path in removed_paths:
            e = old_map[path]
            removed_by_key.setdefault((e.sha256, e.mode), []).append(path)
        added_by_key: dict[tuple[str, int], list[str]] = {}
        for path in added_paths:
            e = new_map[path]
            added_by_key.setdefault((e.sha256, e.mode), []).append(path)
        paired_old: set[str] = set()
        paired_new: set[str] = set()
        for key in sorted(removed_by_key.keys() & added_by_key.keys()):
            for old_path, new_path in zip(removed_by_key[key], added_by_key[key]):
                renamed.append(RenamePair(old_path=old_path, new_path=new_path, sha256=key[0], mode=key[1]))
                paired_old.add(old_path)
                paired_new.add(new_path)
        removed_paths = [p for p in removed_paths if p not in paired_old]
        added_paths = [p for p in added_paths if p not in paired_new]
    renamed.sort(key=lambda r: r.old_path)

    return IndexDiff(
        added=tuple(added_paths),
        removed=tuple(removed_paths),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
