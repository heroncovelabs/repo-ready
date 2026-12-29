"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

Public API (stdlib only):

- ``FileRecord``: one regular file -- normalized POSIX relative ``path``,
  lowercase hex ``sha256``, ``size`` in bytes and permission ``mode`` bits.
- ``DigestIndex``: an immutable, path-sorted collection of unique records.
  ``to_text()`` gives the canonical text form (one line per record:
  ``<sha256> <mode:04o> <size> <path>``) and ``digest()`` the SHA-256 of that
  text, so equal trees always yield equal digests.
- ``parse_index(text)``: the inverse of ``DigestIndex.to_text()``.
- ``build_index(root, ignore=())``: walk a directory tree and index its
  regular files.  Symlinks, FIFOs, sockets and other non-regular files are
  skipped.  An ignore glob matches a path when it matches the whole relative
  path or any single path component (``fnmatch`` semantics, case-sensitive);
  matching directories are not descended into.
- ``diff_indexes(old, new)``: an ``IndexDiff`` listing added, removed,
  content-modified and mode-changed paths.  A removed path and an added path
  with the same SHA-256 are paired as a ``RenamePair`` (pairing is done in
  path order, so it is deterministic); paired paths are not also reported as
  added or removed.

Errors: a wrong argument type raises ``TypeError``; a wrong value or malformed
record raises ``DigestIndexError`` (a ``ValueError``).  Filesystem errors
while reading a tree propagate as ``OSError``.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DigestIndex",
    "DigestIndexError",
    "FileRecord",
    "IndexDiff",
    "RenamePair",
    "build_index",
    "diff_indexes",
    "parse_index",
    "validate_relpath",
]

_CHUNK_SIZE = 1 << 16
_MAX_MODE = 0o7777
_HEX64 = re.compile(r"[0-9a-f]{64}")
_OCTAL4 = re.compile(r"[0-7]{4}")
_DECIMAL = re.compile(r"0|[1-9][0-9]*")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


class DigestIndexError(ValueError):
    """Raised for a wrong value or a malformed record in a digest index."""


def _require_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    return value


def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    return value


def validate_relpath(path: object) -> str:
    """Return ``path`` if it is a normalized relative POSIX path, else raise.

    Rejects non-str values, empty paths, absolute paths, empty, ``.`` or ``..``
    components, backslashes, control characters, and text that is not UTF-8.
    """
    text = _require_str("path", path)
    if not text:
        raise DigestIndexError("path must not be empty")
    if text.startswith("/"):
        raise DigestIndexError("path must be relative")
    if "\\" in text or _CONTROL.search(text):
        raise DigestIndexError("path contains a backslash or control character")
    if any(part in ("", ".", "..") for part in text.split("/")):
        raise DigestIndexError("path must be normalized: no empty, '.' or '..' parts")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DigestIndexError("path is not valid UTF-8") from exc
    return text


@dataclass(frozen=True)
class FileRecord:
    """One regular file in a digest index."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        validate_relpath(self.path)
        sha = _require_str("sha256", self.sha256)
        if not _HEX64.fullmatch(sha):
            raise DigestIndexError("sha256 must be 64 lowercase hex characters")
        size = _require_int("size", self.size)
        if size < 0:
            raise DigestIndexError("size must not be negative")
        mode = _require_int("mode", self.mode)
        if not 0 <= mode <= _MAX_MODE:
            raise DigestIndexError("mode must be permission bits between 0 and 0o7777")

    def to_line(self) -> str:
        return f"{self.sha256} {self.mode:04o} {self.size} {self.path}\n"


@dataclass(frozen=True)
class DigestIndex:
    """Immutable set of records, sorted by path; paths must be unique."""

    entries: tuple[FileRecord, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.entries, (list, tuple)):
            raise TypeError(
                f"entries must be a list or tuple, not {type(self.entries).__name__}"
            )
        for record in self.entries:
            if not isinstance(record, FileRecord):
                raise TypeError(
                    f"entries must hold FileRecord, not {type(record).__name__}"
                )
        ordered = tuple(sorted(self.entries, key=lambda record: record.path))
        for before, after in zip(ordered, ordered[1:]):
            if before.path == after.path:
                raise DigestIndexError(f"duplicate path: {after.path}")
        object.__setattr__(self, "entries", ordered)

    def __len__(self) -> int:
        return len(self.entries)

    def to_text(self) -> str:
        """Canonical text form: one line per record, sorted by path."""
        return "".join(record.to_line() for record in self.entries)

    def digest(self) -> str:
        """SHA-256 hex digest of ``to_text()``."""
        return hashlib.sha256(self.to_text().encode("utf-8")).hexdigest()


def parse_index(text: object) -> DigestIndex:
    """Parse the canonical text form produced by ``DigestIndex.to_text()``."""
    body = _require_str("text", text)
    if body == "":
        return DigestIndex(())
    if not body.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    records: list[FileRecord] = []
    for number, line in enumerate(body[:-1].split("\n"), start=1):
        fields = line.split(" ", 3)
        if len(fields) != 4:
            raise DigestIndexError(f"line {number}: expected 4 space-separated fields")
        sha, mode_text, size_text, path = fields
        if not _OCTAL4.fullmatch(mode_text):
            raise DigestIndexError(f"line {number}: mode must be 4 octal digits")
        if not _DECIMAL.fullmatch(size_text):
            raise DigestIndexError(f"line {number}: size must be a decimal integer")
        try:
            records.append(
                FileRecord(path, sha, int(size_text), int(mode_text, 8))
            )
        except DigestIndexError as exc:
            raise DigestIndexError(f"line {number}: {exc}") from None
    return DigestIndex(tuple(records))


def _validate_patterns(ignore: object) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise TypeError("ignore must be an iterable of glob strings, not a single str")
    patterns: list[str] = []
    for pattern in ignore:
        text = _require_str("ignore pattern", pattern)
        if not text:
            raise DigestIndexError("ignore pattern must not be empty")
        if _CONTROL.search(text) or "\\" in text:
            raise DigestIndexError("ignore pattern contains a backslash or control character")
        patterns.append(text)
    return tuple(patterns)


def _ignored(relpath: str, patterns: tuple[str, ...]) -> bool:
    components = relpath.split("/")
    return any(
        fnmatch.fnmatchcase(relpath, pattern)
        or any(fnmatch.fnmatchcase(part, pattern) for part in components)
        for pattern in patterns
    )


def _sha256_file(path: str) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def build_index(root: object, ignore: object = ()) -> DigestIndex:
    """Index the regular files under directory ``root``.

    ``ignore`` is an iterable of glob strings (see the module docstring).
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError(f"root must be a str or path, not {type(root).__name__}")
    root_text = os.fspath(root)
    if not isinstance(root_text, str):
        raise TypeError("root must be a str or path, not bytes")
    if not os.path.isdir(root_text):
        raise DigestIndexError("root must be an existing directory")
    patterns = _validate_patterns(ignore)

    records: list[FileRecord] = []
    for dirpath, dirnames, filenames in os.walk(root_text, followlinks=False):
        kept_dirs = []
        for name in sorted(dirnames):
            rel = os.path.relpath(os.path.join(dirpath, name), root_text)
            if not _ignored(rel.replace(os.sep, "/"), patterns):
                kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root_text).replace(os.sep, "/")
            if _ignored(rel, patterns):
                continue
            info = os.lstat(full)
            if not stat.S_ISREG(info.st_mode):
                continue
            sha, size = _sha256_file(full)
            records.append(
                FileRecord(validate_relpath(rel), sha, size, stat.S_IMODE(info.st_mode))
            )
    return DigestIndex(tuple(records))


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path with identical content."""

    old_path: str
    new_path: str
    sha256: str
    mode_changed: bool


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[str, ...]
    renamed: tuple[RenamePair, ...]

    @property
    def is_clean(self) -> bool:
        """True when the two indexes hold the same paths, contents and modes."""
        return not (
            self.added or self.removed or self.modified or self.mode_changed or self.renamed
        )


def _require_index(name: str, value: object) -> DigestIndex:
    if not isinstance(value, DigestIndex):
        raise TypeError(f"{name} must be a DigestIndex, not {type(value).__name__}")
    return value


def diff_indexes(old: object, new: object) -> IndexDiff:
    """Compare two indexes and report what changed from ``old`` to ``new``."""
    old_index = _require_index("old", old)
    new_index = _require_index("new", new)
    old_map: Mapping[str, FileRecord] = {r.path: r for r in old_index.entries}
    new_map: Mapping[str, FileRecord] = {r.path: r for r in new_index.entries}

    removed = sorted(old_map.keys() - new_map.keys())
    added = sorted(new_map.keys() - old_map.keys())
    modified: list[str] = []
    mode_changed: list[str] = []
    for path in sorted(old_map.keys() & new_map.keys()):
        before, after = old_map[path], new_map[path]
        if before.sha256 != after.sha256:
            modified.append(path)
        if before.mode != after.mode:
            mode_changed.append(path)

    removed_by_sha: dict[str, list[str]] = {}
    for path in removed:
        removed_by_sha.setdefault(old_map[path].sha256, []).append(path)
    renamed: list[RenamePair] = []
    paired_new: set[str] = set()
    paired_old: set[str] = set()
    for path in added:
        sources = removed_by_sha.get(new_map[path].sha256)
        if sources:
            old_path = sources.pop(0)
            paired_old.add(old_path)
            paired_new.add(path)
            renamed.append(
                RenamePair(
                    old_path,
                    path,
                    new_map[path].sha256,
                    old_map[old_path].mode != new_map[path].mode,
                )
            )
    renamed.sort(key=lambda pair: pair.old_path)

    return IndexDiff(
        added=tuple(p for p in added if p not in paired_new),
        removed=tuple(p for p in removed if p not in paired_old),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
