"""Canonical SHA-256 file indexes, their diffs, and a stable text form.

Variant d29a-130 of the digest index utility.  Standard library only.

``build_index`` walks a directory and records, for every regular file, its
POSIX relative path, the SHA-256 of its contents and its permission bits
(``st_mode & 0o7777``).  Symbolic links are never followed or recorded.
Paths matching any ``ignore`` glob are left out; a glob is matched with
``fnmatchcase`` against the relative path, each of its ancestor prefixes, and
each path component, so ``"*.pyc"`` and ``"build"`` behave as expected at any
depth.

``diff_indexes`` compares two indexes and reports added, removed, modified
(content changed), and mode-changed paths.  Removed and added paths that share
a digest are paired as renames, in sorted order, one-to-one.

``render_index`` and ``parse_index`` convert an index to and from a canonical
text form: one ``"<sha256>  <mode:04o>  <path>"`` line per record, sorted by
path, newline-terminated.

Error contract: an argument or record of the wrong Python type raises
``TypeError``; a value of the right type that is invalid (bad digest, unsafe
path, out-of-range mode, duplicate path, missing directory, unreadable file,
malformed text) raises ``DigestIndexError``, a ``ValueError`` subclass.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import PurePosixPath
from typing import Union

__all__ = [
    "DigestIndexError",
    "FileRecord",
    "DigestIndex",
    "RenamePair",
    "IndexDiff",
    "build_index",
    "diff_indexes",
    "render_index",
    "parse_index",
]

_CHUNK_SIZE = 1 << 16
_MAX_MODE = 0o7777
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_MODE_TEXT = re.compile(r"[0-7]{4}\Z")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")

PathInput = Union[str, "os.PathLike[str]"]


class DigestIndexError(ValueError):
    """An invalid value, record, path, or text was given to this module."""


def _check_str(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be str, not {type(value).__name__}")
    return value


def _check_mode(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"mode must be int, not {type(value).__name__}")
    if not 0 <= value <= _MAX_MODE:
        raise DigestIndexError(f"mode must be between 0 and 0o7777, got {value!r}")
    return value


def _check_relpath(value: object) -> str:
    """Return ``value`` if it is a safe, canonical, relative POSIX path."""
    path = _check_str(value, "path")
    if not path:
        raise DigestIndexError("path must not be empty")
    if _CONTROL.search(path) or "\\" in path:
        raise DigestIndexError(f"path contains control character or backslash: {path!r}")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DigestIndexError(f"path is not valid UTF-8: {path!r}") from exc
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    if path.endswith("/") or any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"path is not canonical: {path!r}")
    return path


@dataclass(frozen=True)
class FileRecord:
    """One regular file: its relative POSIX path, SHA-256 hex digest, and mode."""

    path: str
    sha256: str
    mode: int

    def __post_init__(self) -> None:
        _check_relpath(self.path)
        digest = _check_str(self.sha256, "sha256")
        if not _HEX64.match(digest):
            raise DigestIndexError(f"sha256 must be 64 lowercase hex digits: {digest!r}")
        _check_mode(self.mode)


@dataclass(frozen=True)
class DigestIndex:
    """An immutable set of ``FileRecord`` sorted by path with unique paths."""

    records: tuple[FileRecord, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.records, (tuple, list)):
            raise TypeError(
                f"records must be a tuple or list, not {type(self.records).__name__}"
            )
        records = tuple(self.records)
        for record in records:
            if not isinstance(record, FileRecord):
                raise TypeError(
                    f"every record must be FileRecord, not {type(record).__name__}"
                )
        records = tuple(sorted(records, key=lambda r: r.path))
        for before, after in zip(records, records[1:]):
            if before.path == after.path:
                raise DigestIndexError(f"duplicate path in index: {after.path!r}")
        object.__setattr__(self, "records", records)

    def paths(self) -> tuple[str, ...]:
        return tuple(record.path for record in self.records)

    def get(self, path: str) -> FileRecord | None:
        """Return the record for ``path``, or ``None`` if it is not indexed."""
        _check_relpath(path)
        for record in self.records:
            if record.path == path:
                return record
        return None


@dataclass(frozen=True)
class RenamePair:
    """A path removed from the old index and a path added in the new one, same digest."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences between an old and a new ``DigestIndex``.

    All tuples are sorted.  ``removed`` and ``added`` exclude paths that appear
    in ``renamed``.  ``modified`` lists paths whose digest changed and
    ``mode_changed`` lists paths whose mode changed; a path may be in both.
    """

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[str, ...]
    renamed: tuple[RenamePair, ...]

    @property
    def identical(self) -> bool:
        return not (
            self.added or self.removed or self.modified or self.mode_changed or self.renamed
        )


def _is_ignored(parts: tuple[str, ...], patterns: tuple[str, ...]) -> bool:
    for depth in range(1, len(parts) + 1):
        prefix = "/".join(parts[:depth])
        name = parts[depth - 1]
        for pattern in patterns:
            if fnmatchcase(prefix, pattern) or fnmatchcase(name, pattern):
                return True
    return False


def _normalise_ignore(ignore: object) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise TypeError("ignore must be an iterable of glob strings")
    patterns: set[str] = set()
    for pattern in ignore:
        text = _check_str(pattern, "ignore pattern")
        if not text:
            raise DigestIndexError("ignore pattern must not be empty")
        if "\x00" in text:
            raise DigestIndexError("ignore pattern must not contain NUL")
        patterns.add(text)
    return tuple(sorted(patterns))


def _hash_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: PathInput, *, ignore: Iterable[str] = ()) -> DigestIndex:
    """Index every regular file under ``root`` that is not ignored.

    ``root`` must be an existing directory.  Symlinks are skipped.  Files that
    cannot be read raise ``DigestIndexError``.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError(f"root must be str or PathLike, not {type(root).__name__}")
    root_text = os.fspath(root)
    if not isinstance(root_text, str):
        raise TypeError("root must be a str path")
    patterns = _normalise_ignore(ignore)
    if not os.path.isdir(root_text):
        raise DigestIndexError(f"root is not an existing directory: {root_text!r}")

    records: list[FileRecord] = []
    for dirpath, dirnames, filenames in os.walk(root_text, followlinks=False):
        rel_dir = os.path.relpath(dirpath, root_text)
        rel_parts = () if rel_dir == os.curdir else tuple(rel_dir.split(os.sep))
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not os.path.islink(os.path.join(dirpath, d))
            and not (patterns and _is_ignored(rel_parts + (d,), patterns))
        )
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            if os.path.islink(full) or not os.path.isfile(full):
                continue
            parts = rel_parts + (name,)
            if patterns and _is_ignored(parts, patterns):
                continue
            rel = "/".join(parts)
            try:
                mode = os.stat(full).st_mode & _MAX_MODE
                digest = _hash_file(full)
            except OSError as exc:
                raise DigestIndexError(f"cannot read file {rel!r}: {exc.strerror}") from exc
            records.append(FileRecord(rel, digest, mode))
    return DigestIndex(tuple(records))


def _check_index(value: object, what: str) -> DigestIndex:
    if not isinstance(value, DigestIndex):
        raise TypeError(f"{what} must be DigestIndex, not {type(value).__name__}")
    return value


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes; see ``IndexDiff`` for the result layout."""
    _check_index(old, "old")
    _check_index(new, "new")
    old_by_path = {r.path: r for r in old.records}
    new_by_path = {r.path: r for r in new.records}

    only_old = sorted(p for p in old_by_path if p not in new_by_path)
    only_new = sorted(p for p in new_by_path if p not in old_by_path)
    shared = sorted(p for p in old_by_path if p in new_by_path)

    modified = tuple(p for p in shared if old_by_path[p].sha256 != new_by_path[p].sha256)
    mode_changed = tuple(p for p in shared if old_by_path[p].mode != new_by_path[p].mode)

    added_by_digest: dict[str, list[str]] = {}
    for path in only_new:
        added_by_digest.setdefault(new_by_path[path].sha256, []).append(path)

    renamed: list[RenamePair] = []
    paired_old: set[str] = set()
    paired_new: set[str] = set()
    for old_path in only_old:
        digest = old_by_path[old_path].sha256
        candidates = added_by_digest.get(digest)
        if candidates:
            new_path = candidates.pop(0)
            renamed.append(RenamePair(old_path, new_path, digest))
            paired_old.add(old_path)
            paired_new.add(new_path)

    return IndexDiff(
        added=tuple(p for p in only_new if p not in paired_new),
        removed=tuple(p for p in only_old if p not in paired_old),
        modified=modified,
        mode_changed=mode_changed,
        renamed=tuple(sorted(renamed, key=lambda r: (r.old_path, r.new_path))),
    )


def render_index(index: DigestIndex) -> str:
    """Return the canonical text form of ``index`` (empty string when empty)."""
    _check_index(index, "index")
    return "".join(f"{r.sha256}  {r.mode:04o}  {r.path}\n" for r in index.records)


def parse_index(text: object) -> DigestIndex:
    """Parse the canonical text form produced by ``render_index``.

    Input must be newline-terminated (or empty), with one well-formed line per
    record, sorted by path and free of duplicates.  Anything else raises
    ``DigestIndexError``.
    """
    body = _check_str(text, "text")
    if body == "":
        return DigestIndex(())
    if not body.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    records: list[FileRecord] = []
    for number, line in enumerate(body[:-1].split("\n"), start=1):
        fields = line.split("  ", 2)
        if len(fields) != 3:
            raise DigestIndexError(f"line {number}: expected '<sha256>  <mode>  <path>'")
        digest, mode_text, path = fields
        if not _HEX64.match(digest):
            raise DigestIndexError(f"line {number}: malformed sha256")
        if not _MODE_TEXT.match(mode_text):
            raise DigestIndexError(f"line {number}: malformed mode")
        records.append(FileRecord(path, digest, int(mode_text, 8)))
    for before, after in zip(records, records[1:]):
        if before.path >= after.path:
            raise DigestIndexError(
                f"index lines must be sorted by unique path: {after.path!r}"
            )
    return DigestIndex(tuple(records))
