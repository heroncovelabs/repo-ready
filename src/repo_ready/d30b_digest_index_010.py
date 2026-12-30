"""Canonical SHA-256 file indexes, index diffs, and rename pairing (d30b-010).

``build_index`` walks a directory tree (stdlib only, no symlinks followed) and
records, for every regular file that is not ignored, its POSIX-style relative
path, SHA-256 digest, size in bytes, and permission bits (``mode & 0o777``).

Ignore patterns are ``fnmatch``-style globs (``*`` also matches ``/``).  A
pattern applies to a path when it matches the full relative path or any
component-aligned suffix of it, so ``__pycache__`` ignores that directory at
any depth and ``*.pyc`` ignores matching files anywhere.  Ignored directories
are pruned without being read.

``canonical_text`` renders an index as one line per entry, sorted by path::

    <sha256> <mode as 4 octal digits> <size> <path>

``index_digest`` is the SHA-256 of that text, so two trees have the same digest
exactly when their canonical indexes match.  ``parse_canonical`` reverses the
rendering.

``diff_indexes`` compares two indexes and reports added, removed, content
modified (digest or size changed), and mode changed paths.  An added path and a
removed path with the same digest and mode are paired as a rename; pairing is
deterministic (sorted removed paths, each taking the first unpaired added path).

Invalid arguments and malformed records raise ``DigestIndexError``, a
``ValueError`` subclass whose message names the offending argument or field,
never file contents.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

__all__ = [
    "DigestIndex",
    "DigestIndexError",
    "FileEntry",
    "IndexDiff",
    "RenamePair",
    "build_index",
    "canonical_text",
    "diff_indexes",
    "index_digest",
    "parse_canonical",
]

_HEX64 = re.compile(r"[0-9a-f]{64}")
_CHUNK_SIZE = 1 << 16
_MAX_MODE = 0o777
_FORBIDDEN_PATH_CHARS = ("\x00", "\n", "\r")


class DigestIndexError(ValueError):
    """Raised for invalid arguments, malformed records, or unreadable trees."""


def _check_str(value: object, label: str) -> str:
    if type(value) is not str:
        raise DigestIndexError(f"{label} must be a str")
    return value


def _check_int(value: object, label: str, low: int, high: int) -> int:
    if type(value) is not int:
        raise DigestIndexError(f"{label} must be an int")
    if not low <= value <= high:
        raise DigestIndexError(f"{label} must be between {low} and {high}")
    return value


def _check_relpath(value: object, label: str) -> str:
    path = _check_str(value, label)
    if not path:
        raise DigestIndexError(f"{label} must not be empty")
    if any(ch in path for ch in _FORBIDDEN_PATH_CHARS):
        raise DigestIndexError(f"{label} must not contain NUL or line breaks")
    if path.startswith("/") or "\\" in path:
        raise DigestIndexError(f"{label} must be a relative POSIX path")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise DigestIndexError(f"{label} must not contain empty, '.', or '..' parts")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DigestIndexError(f"{label} must be valid UTF-8") from exc
    return path


@dataclass(frozen=True)
class FileEntry:
    """One regular file in an index."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _check_relpath(self.path, "path")
        if type(self.sha256) is not str or _HEX64.fullmatch(self.sha256) is None:
            raise DigestIndexError("sha256 must be 64 lowercase hex digits")
        _check_int(self.size, "size", 0, 1 << 62)
        _check_int(self.mode, "mode", 0, _MAX_MODE)


@dataclass(frozen=True)
class DigestIndex:
    """An immutable index: entries sorted by path with unique paths."""

    entries: tuple[FileEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, (list, tuple)):
            raise DigestIndexError("entries must be a list or tuple")
        for entry in self.entries:
            if type(entry) is not FileEntry:
                raise DigestIndexError("entries must contain only FileEntry values")
        ordered = tuple(sorted(self.entries, key=lambda e: e.path))
        for before, after in zip(ordered, ordered[1:]):
            if before.path == after.path:
                raise DigestIndexError("duplicate path in index")
        object.__setattr__(self, "entries", ordered)

    def __len__(self) -> int:
        return len(self.entries)

    def by_path(self) -> dict[str, FileEntry]:
        """Return a fresh ``path -> FileEntry`` mapping."""
        return {entry.path: entry for entry in self.entries}


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path with identical digest and mode."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences between an old and a new index; all tuples are sorted."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[str, ...] = ()
    renamed: tuple[RenamePair, ...] = ()
    unchanged: tuple[str, ...] = ()

    @property
    def identical(self) -> bool:
        """True when nothing was added, removed, modified, or mode-changed."""
        return not (self.added or self.removed or self.modified or self.mode_changed)


def _is_ignored(relpath: str, patterns: tuple[str, ...]) -> bool:
    parts = relpath.split("/")
    for start in range(len(parts)):
        candidate = "/".join(parts[start:])
        for pattern in patterns:
            if fnmatchcase(candidate, pattern):
                return True
    return False


def _check_patterns(ignore: object) -> tuple[str, ...]:
    if not isinstance(ignore, (list, tuple, frozenset, set)):
        raise DigestIndexError("ignore must be a list, tuple, or set of str")
    patterns: list[str] = []
    for pattern in ignore:
        text = _check_str(pattern, "ignore pattern")
        if not text or "\x00" in text or "\n" in text or "\r" in text:
            raise DigestIndexError(
                "ignore pattern must be non-empty without NUL or line breaks"
            )
        if text.startswith("/") or "\\" in text:
            raise DigestIndexError("ignore pattern must be a relative POSIX glob")
        patterns.append(text)
    return tuple(sorted(set(patterns)))


def _hash_file(path: str) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def build_index(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> DigestIndex:
    """Index every regular file under ``root`` that no ``ignore`` glob matches.

    Symlinks, sockets, and other non-regular files raise ``DigestIndexError``
    rather than being followed or silently skipped.
    """
    if isinstance(root, bool) or not isinstance(root, (str, os.PathLike)):
        raise DigestIndexError("root must be a str or path-like value")
    raw = os.fspath(root)
    if type(raw) is not str or not raw or "\x00" in raw:
        raise DigestIndexError("root must be a non-empty str path without NUL")
    root_path = Path(raw)
    if not root_path.is_dir():
        raise DigestIndexError("root must be an existing directory")
    patterns = _check_patterns(ignore)

    entries: list[FileEntry] = []
    stack: list[tuple[str, str]] = [(str(root_path), "")]
    while stack:
        directory, prefix = stack.pop()
        try:
            with os.scandir(directory) as scan:
                children = sorted(scan, key=lambda e: e.name)
        except OSError as exc:
            raise DigestIndexError("cannot read directory under root") from exc
        for child in children:
            relpath = f"{prefix}{child.name}"
            _check_relpath(relpath, "path")
            if _is_ignored(relpath, patterns):
                continue
            try:
                if child.is_symlink():
                    raise DigestIndexError(f"symlinks are not indexed: {relpath}")
                if child.is_dir(follow_symlinks=False):
                    stack.append((child.path, relpath + "/"))
                elif child.is_file(follow_symlinks=False):
                    sha, size = _hash_file(child.path)
                    mode = child.stat(follow_symlinks=False).st_mode & _MAX_MODE
                    entries.append(FileEntry(relpath, sha, size, mode))
                else:
                    raise DigestIndexError(f"not a regular file or directory: {relpath}")
            except OSError as exc:
                raise DigestIndexError(f"cannot read entry: {relpath}") from exc
    return DigestIndex(tuple(entries))


def canonical_text(index: DigestIndex) -> str:
    """Render ``index`` as canonical text, one entry per line, sorted by path."""
    if type(index) is not DigestIndex:
        raise DigestIndexError("index must be a DigestIndex")
    return "".join(
        f"{e.sha256} {e.mode:04o} {e.size} {e.path}\n" for e in index.entries
    )


def index_digest(index: DigestIndex) -> str:
    """Return the SHA-256 hex digest of ``canonical_text(index)``."""
    return hashlib.sha256(canonical_text(index).encode("utf-8")).hexdigest()


def parse_canonical(text: object) -> DigestIndex:
    """Parse text produced by ``canonical_text`` back into a ``DigestIndex``."""
    if type(text) is not str:
        raise DigestIndexError("text must be a str")
    if text == "":
        return DigestIndex(())
    if not text.endswith("\n"):
        raise DigestIndexError("canonical text must end with a newline")
    entries: list[FileEntry] = []
    for number, line in enumerate(text[:-1].split("\n"), 1):
        fields = line.split(" ", 3)
        if len(fields) != 4:
            raise DigestIndexError(f"malformed record on line {number}")
        sha, mode_text, size_text, path = fields
        if not re.fullmatch(r"[0-7]{4}", mode_text):
            raise DigestIndexError(f"malformed mode on line {number}")
        if not re.fullmatch(r"0|[1-9][0-9]*", size_text):
            raise DigestIndexError(f"malformed size on line {number}")
        entries.append(FileEntry(path, sha, int(size_text), int(mode_text, 8)))
    return DigestIndex(tuple(entries))


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes and pair renames by identical digest and mode."""
    if type(old) is not DigestIndex or type(new) is not DigestIndex:
        raise DigestIndexError("old and new must be DigestIndex values")
    old_map = old.by_path()
    new_map = new.by_path()

    removed_paths = sorted(old_map.keys() - new_map.keys())
    added_paths = sorted(new_map.keys() - old_map.keys())

    added_by_key: dict[tuple[str, int], deque[str]] = {}
    for path in added_paths:
        entry = new_map[path]
        added_by_key.setdefault((entry.sha256, entry.mode), deque()).append(path)

    renamed: list[RenamePair] = []
    paired_removed: set[str] = set()
    paired_added: set[str] = set()
    for path in removed_paths:
        entry = old_map[path]
        candidates = added_by_key.get((entry.sha256, entry.mode))
        if candidates:
            new_path = candidates.popleft()
            paired_removed.add(path)
            paired_added.add(new_path)
            renamed.append(RenamePair(path, new_path, entry.sha256))

    common = sorted(old_map.keys() & new_map.keys())
    modified: list[str] = []
    mode_changed: list[str] = []
    unchanged: list[str] = []
    for path in common:
        before, after = old_map[path], new_map[path]
        if before.sha256 != after.sha256 or before.size != after.size:
            modified.append(path)
        if before.mode != after.mode:
            mode_changed.append(path)
        if before.sha256 == after.sha256 and before.size == after.size and before.mode == after.mode:
            unchanged.append(path)

    return IndexDiff(
        added=tuple(p for p in added_paths if p not in paired_added),
        removed=tuple(p for p in removed_paths if p not in paired_removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
        unchanged=tuple(unchanged),
    )
