"""Canonical SHA-256 file indexes (digest_index, variant d30a-220).

An index records, for every regular file under a root, its POSIX relative
path, lower-case SHA-256 hex digest, size in bytes and permission bits.
Indexes are always sorted by path, so building, rendering and diffing them is
deterministic.

The canonical text form has one line per entry, each terminated by ``\\n``::

    <64 hex digest> <3 octal mode digits> <size> <path>

Ignore globs use :func:`fnmatch.fnmatchcase` semantics.  A glob without ``/``
is matched against every path segment (``*.pyc`` or ``__pycache__``); a glob
containing ``/`` is matched against the full path and each of its parent
directories (``docs/build``).

:func:`diff_indexes` reports ``added``, ``removed``, ``modified``, ``mode``
and ``renamed`` changes.  Removed and added files with identical digests are
paired into renames, in path order when several files share one digest.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Literal

ChangeKind = Literal["added", "removed", "modified", "mode", "renamed"]

DEFAULT_ALLOWED_MODES = frozenset({0o644, 0o755})
MAX_MODE = 0o777

_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_LINE_RE = re.compile(r"(?P<digest>[0-9a-f]{64}) (?P<mode>[0-7]{3}) (?P<size>0|[1-9][0-9]*) (?P<path>.+)")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


class DigestIndexError(ValueError):
    """Raised when an index, entry, glob or record is invalid."""


def _validate_path(path: object) -> str:
    if not isinstance(path, str):
        raise DigestIndexError(f"path must be a string, got {type(path).__name__}")
    if not path:
        raise DigestIndexError("path must not be empty")
    if _CONTROL_RE.search(path):
        raise DigestIndexError(f"path contains a control character: {path!r}")
    if "\\" in path:
        raise DigestIndexError(f"path must use '/' separators: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    for segment in path.split("/"):
        if segment.strip() in ("", ".", ".."):
            raise DigestIndexError(f"path has a blank, '.' or '..' segment: {path!r}")
    return path


def _validate_mode(mode: object) -> int:
    if isinstance(mode, bool) or not isinstance(mode, int):
        raise DigestIndexError(f"mode must be an integer, got {type(mode).__name__}")
    if not 0 <= mode <= MAX_MODE:
        raise DigestIndexError(f"mode must be between 0o000 and 0o777, got {mode:#o}")
    return mode


@dataclass(frozen=True)
class FileEntry:
    """One indexed file."""

    path: str
    digest: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.digest, str) or not _DIGEST_RE.fullmatch(self.digest):
            raise DigestIndexError(f"digest must be 64 lower-case hex characters: {self.digest!r}")
        if isinstance(self.size, bool) or not isinstance(self.size, int):
            raise DigestIndexError(f"size must be an integer, got {type(self.size).__name__}")
        if self.size < 0:
            raise DigestIndexError(f"size must not be negative, got {self.size}")
        _validate_mode(self.mode)


@dataclass(frozen=True)
class DigestIndex:
    """Entries sorted strictly by path (so paths are unique)."""

    entries: tuple[FileEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise DigestIndexError("entries must be a tuple")
        previous: str | None = None
        for entry in self.entries:
            if not isinstance(entry, FileEntry):
                raise DigestIndexError(f"entries must be FileEntry objects, got {type(entry).__name__}")
            if previous is not None and entry.path <= previous:
                if entry.path == previous:
                    raise DigestIndexError(f"duplicate path: {entry.path!r}")
                raise DigestIndexError(f"entries are not sorted by path at {entry.path!r}")
            previous = entry.path

    def paths(self) -> tuple[str, ...]:
        return tuple(entry.path for entry in self.entries)

    def get(self, path: str) -> FileEntry | None:
        return next((entry for entry in self.entries if entry.path == path), None)


@dataclass(frozen=True)
class Change:
    """A difference between two indexes.

    ``path`` is the new path (the old one for ``removed``); ``old_path`` is
    set only for ``renamed``.  Fields describing a missing side are ``None``.
    """

    kind: ChangeKind
    path: str
    old_path: str | None = None
    old_digest: str | None = None
    new_digest: str | None = None
    old_mode: int | None = None
    new_mode: int | None = None


def digest_bytes(data: bytes) -> str:
    """Return the lower-case SHA-256 hex digest of ``data``."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise DigestIndexError(f"data must be bytes, got {type(data).__name__}")
    return hashlib.sha256(data).hexdigest()


def entry_from_bytes(path: str, data: bytes, mode: int = 0o644) -> FileEntry:
    """Build a :class:`FileEntry` for in-memory file contents."""
    return FileEntry(path=path, digest=digest_bytes(data), size=len(data), mode=mode)


def validate_globs(ignore: Iterable[str]) -> tuple[str, ...]:
    """Validate ignore globs and return them as a tuple."""
    if isinstance(ignore, (str, bytes)):
        raise DigestIndexError("ignore must be a collection of globs, not a single string")
    try:
        globs = tuple(ignore)
    except TypeError:
        raise DigestIndexError(f"ignore must be iterable, got {type(ignore).__name__}") from None
    for glob in globs:
        if not isinstance(glob, str):
            raise DigestIndexError(f"ignore glob must be a string, got {type(glob).__name__}")
        if not glob.strip():
            raise DigestIndexError("ignore glob must not be blank")
        if _CONTROL_RE.search(glob) or "\\" in glob:
            raise DigestIndexError(f"ignore glob contains a control character or backslash: {glob!r}")
        if glob.startswith("/"):
            raise DigestIndexError(f"ignore glob must be relative: {glob!r}")
        if any(segment.strip() in ("", ".", "..") for segment in glob.split("/")):
            raise DigestIndexError(f"ignore glob has a blank, '.' or '..' segment: {glob!r}")
    return globs


def is_ignored(path: str, ignore: Iterable[str]) -> bool:
    """Return whether ``path`` or one of its parent directories matches a glob."""
    _validate_path(path)
    segments = path.split("/")
    prefixes = ["/".join(segments[: i + 1]) for i in range(len(segments))]
    for glob in validate_globs(ignore):
        candidates = prefixes if "/" in glob else segments
        if any(fnmatchcase(candidate, glob) for candidate in candidates):
            return True
    return False


def build_index(entries: Iterable[FileEntry], ignore: Iterable[str] = ()) -> DigestIndex:
    """Sort ``entries`` into an index, dropping those matched by ``ignore``."""
    globs = validate_globs(ignore)
    kept = []
    for entry in entries:
        if not isinstance(entry, FileEntry):
            raise DigestIndexError(f"entries must be FileEntry objects, got {type(entry).__name__}")
        if not is_ignored(entry.path, globs):
            kept.append(entry)
    return DigestIndex(tuple(sorted(kept, key=lambda entry: entry.path)))


def scan_directory(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> DigestIndex:
    """Index the regular files under ``root``.

    Symbolic links and special files are skipped and linked directories are
    not followed.  Ignored directories are not descended into.
    """
    globs = validate_globs(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not a directory: {str(base)!r}")
    entries = []
    for dirpath, dirnames, filenames in os.walk(base):
        rel_dir = Path(dirpath).relative_to(base).as_posix()
        prefix = "" if rel_dir == "." else rel_dir + "/"
        dirnames[:] = sorted(name for name in dirnames if not is_ignored(prefix + name, globs))
        for name in sorted(filenames):
            rel_path = prefix + name
            if is_ignored(rel_path, globs):
                continue
            full = Path(dirpath, name)
            info = full.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            entries.append(entry_from_bytes(rel_path, full.read_bytes(), stat.S_IMODE(info.st_mode) & MAX_MODE))
    return build_index(entries)


def render_index(index: DigestIndex) -> str:
    """Render ``index`` in its canonical text form."""
    if not isinstance(index, DigestIndex):
        raise DigestIndexError(f"index must be a DigestIndex, got {type(index).__name__}")
    return "".join(f"{e.digest} {e.mode:03o} {e.size} {e.path}\n" for e in index.entries)


def parse_index(text: str) -> DigestIndex:
    """Parse canonical index text; lines must be well formed and path-sorted."""
    if not isinstance(text, str):
        raise DigestIndexError(f"index text must be a string, got {type(text).__name__}")
    if text and not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    entries = []
    for number, line in enumerate(text.split("\n")[:-1], start=1):
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"line {number}: malformed record {line!r}")
        try:
            entries.append(
                FileEntry(
                    path=match["path"],
                    digest=match["digest"],
                    size=int(match["size"]),
                    mode=int(match["mode"], 8),
                )
            )
        except DigestIndexError as exc:
            raise DigestIndexError(f"line {number}: {exc}") from None
    return DigestIndex(tuple(entries))


def check_modes(index: DigestIndex, allowed: Iterable[int] = DEFAULT_ALLOWED_MODES) -> tuple[FileEntry, ...]:
    """Return the entries whose mode is not in ``allowed``, in path order."""
    if not isinstance(index, DigestIndex):
        raise DigestIndexError(f"index must be a DigestIndex, got {type(index).__name__}")
    try:
        allowed_modes = frozenset(_validate_mode(mode) for mode in allowed)
    except TypeError:
        raise DigestIndexError(f"allowed must be iterable, got {type(allowed).__name__}") from None
    if not allowed_modes:
        raise DigestIndexError("allowed modes must not be empty")
    return tuple(entry for entry in index.entries if entry.mode not in allowed_modes)


def diff_indexes(old: DigestIndex, new: DigestIndex) -> tuple[Change, ...]:
    """Diff two indexes, pairing removed and added files with equal digests.

    Changes are sorted by ``path`` (then ``kind``).  A file whose content and
    mode both change is reported once, as ``modified``.
    """
    for name, index in (("old", old), ("new", new)):
        if not isinstance(index, DigestIndex):
            raise DigestIndexError(f"{name} must be a DigestIndex, got {type(index).__name__}")
    old_by_path = {entry.path: entry for entry in old.entries}
    new_by_path = {entry.path: entry for entry in new.entries}
    changes: list[Change] = []

    for path in sorted(old_by_path.keys() & new_by_path.keys()):
        before, after = old_by_path[path], new_by_path[path]
        if before.digest != after.digest:
            kind: ChangeKind = "modified"
        elif before.mode != after.mode:
            kind = "mode"
        else:
            continue
        changes.append(Change(kind, path, None, before.digest, after.digest, before.mode, after.mode))

    removed = [old_by_path[path] for path in sorted(old_by_path.keys() - new_by_path.keys())]
    added = [new_by_path[path] for path in sorted(new_by_path.keys() - old_by_path.keys())]
    added_by_digest: dict[str, list[FileEntry]] = {}
    for entry in added:
        added_by_digest.setdefault(entry.digest, []).append(entry)

    paired: set[str] = set()
    for before in removed:
        candidates = added_by_digest.get(before.digest)
        if candidates:
            after = candidates.pop(0)
            paired.add(after.path)
            changes.append(
                Change("renamed", after.path, before.path, before.digest, after.digest, before.mode, after.mode)
            )
        else:
            changes.append(Change("removed", before.path, None, before.digest, None, before.mode, None))
    for after in added:
        if after.path not in paired:
            changes.append(Change("added", after.path, None, None, after.digest, None, after.mode))

    return tuple(sorted(changes, key=lambda change: (change.path, change.kind)))
