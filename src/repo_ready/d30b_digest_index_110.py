"""Canonical SHA-256 file indexes of a directory tree, and diffs between them.

``build_digest_index`` walks a directory without following symlinks and
records, for every regular file, its POSIX relative path, the SHA-256 digest
of its contents, and its permission bits.  Paths matching any ignore glob are
skipped; a glob matches either the full relative path or the final path
component (``fnmatch`` syntax, case-sensitive).  Entries are always sorted by
path, so the same tree yields an identical ``DigestIndex`` every time.

``diff_digest_indexes`` compares two indexes and reports added, removed,
content-modified and (optionally) mode-changed paths.  A removed path and an
added path with the same digest, paired in sorted order, are reported as a
rename instead.  With ``check_mode=True`` a rename must also keep its mode.

Invalid arguments and unreadable or unsupported tree entries raise
``DigestIndexError``.  Its messages name the offending argument or entry
kind, never file contents.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from dataclasses import dataclass

__all__ = [
    "ContentChange",
    "DigestIndex",
    "DigestIndexError",
    "FileEntry",
    "IndexDiff",
    "ModeChange",
    "RenamePair",
    "build_digest_index",
    "diff_digest_indexes",
]

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_MAX_MODE = 0o777

PathLike = str | os.PathLike[str]


class DigestIndexError(ValueError):
    """Raised for invalid arguments, malformed records or unsupported tree entries."""


@dataclass(frozen=True)
class FileEntry:
    """One regular file: POSIX relative ``path``, lowercase hex ``sha256``, ``mode`` bits."""

    path: str
    sha256: str
    mode: int

    def __post_init__(self) -> None:
        _check_relative_path(self.path, "path")
        if not isinstance(self.sha256, str) or _SHA256_RE.fullmatch(self.sha256) is None:
            raise DigestIndexError("sha256 must be 64 lowercase hex characters")
        _check_mode(self.mode, "mode")


@dataclass(frozen=True)
class DigestIndex:
    """Immutable index of regular files, sorted by path with unique paths."""

    entries: tuple[FileEntry, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise DigestIndexError("entries must be a tuple of FileEntry")
        for entry in self.entries:
            if not isinstance(entry, FileEntry):
                raise DigestIndexError("entries must contain only FileEntry values")
        paths = [entry.path for entry in self.entries]
        if paths != sorted(paths):
            raise DigestIndexError("entries must be sorted by path")
        if len(set(paths)) != len(paths):
            raise DigestIndexError("entries must have unique paths")

    def get(self, path: str) -> FileEntry | None:
        """Return the entry for ``path``, or None when it is not indexed."""
        _check_relative_path(path, "path")
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None

    def __len__(self) -> int:
        return len(self.entries)


@dataclass(frozen=True)
class ContentChange:
    """A path present in both indexes whose SHA-256 digest differs."""

    path: str
    old_sha256: str
    new_sha256: str


@dataclass(frozen=True)
class ModeChange:
    """A path present in both indexes whose permission bits differ."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class RenamePair:
    """A path removed from the old index and a new path with identical content."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[ContentChange, ...]
    mode_changed: tuple[ModeChange, ...]
    renamed: tuple[RenamePair, ...]

    @property
    def identical(self) -> bool:
        """True when no path was added, removed, modified, renamed or mode-changed."""
        return not (
            self.added
            or self.removed
            or self.modified
            or self.mode_changed
            or self.renamed
        )


def build_digest_index(
    root: PathLike, ignore: list[str] | tuple[str, ...] | None = None
) -> DigestIndex:
    """Index every regular file under ``root`` that no ``ignore`` glob matches.

    ``ignore`` is None (nothing ignored) or a list/tuple of non-empty glob
    strings.  Symlinks and non-regular files (FIFOs, sockets, devices) are
    rejected rather than silently skipped.
    """
    root_path = _check_root(root)
    patterns = _check_ignore(ignore)

    entries: list[FileEntry] = []
    _walk(root_path, "", patterns, entries)
    entries.sort(key=lambda entry: entry.path)
    return DigestIndex(tuple(entries))


def diff_digest_indexes(
    old: DigestIndex, new: DigestIndex, *, check_mode: bool = True
) -> IndexDiff:
    """Compare two indexes; ``check_mode`` controls mode comparison and rename pairing."""
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("old and new must be DigestIndex values")
    if not isinstance(check_mode, bool):
        raise DigestIndexError("check_mode must be a bool")

    old_map = {entry.path: entry for entry in old.entries}
    new_map = {entry.path: entry for entry in new.entries}
    common = sorted(old_map.keys() & new_map.keys())

    modified: list[ContentChange] = []
    mode_changed: list[ModeChange] = []
    for path in common:
        before, after = old_map[path], new_map[path]
        if before.sha256 != after.sha256:
            modified.append(ContentChange(path, before.sha256, after.sha256))
        if check_mode and before.mode != after.mode:
            mode_changed.append(ModeChange(path, before.mode, after.mode))

    removed_entries = [old_map[p] for p in sorted(old_map.keys() - new_map.keys())]
    added_entries = [new_map[p] for p in sorted(new_map.keys() - old_map.keys())]

    renamed: list[RenamePair] = []
    unpaired_added = list(added_entries)
    unpaired_removed: list[FileEntry] = []
    for gone in removed_entries:
        match = next(
            (
                candidate
                for candidate in unpaired_added
                if candidate.sha256 == gone.sha256
                and (not check_mode or candidate.mode == gone.mode)
            ),
            None,
        )
        if match is None:
            unpaired_removed.append(gone)
        else:
            unpaired_added.remove(match)
            renamed.append(RenamePair(gone.path, match.path, gone.sha256))

    return IndexDiff(
        added=tuple(entry.path for entry in unpaired_added),
        removed=tuple(entry.path for entry in unpaired_removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )


def _check_root(root: object) -> str:
    if isinstance(root, bool) or not isinstance(root, (str, os.PathLike)):
        raise DigestIndexError("root must be a str or os.PathLike path")
    try:
        text = os.fspath(root)
    except TypeError as exc:
        raise DigestIndexError("root must be a str or os.PathLike path") from exc
    if not isinstance(text, str) or text == "" or "\x00" in text:
        raise DigestIndexError("root must be a non-empty path string without NUL")
    if not os.path.isdir(text):
        raise DigestIndexError("root must be an existing directory")
    return text


def _check_ignore(ignore: object) -> tuple[str, ...]:
    if ignore is None:
        return ()
    if not isinstance(ignore, (list, tuple)):
        raise DigestIndexError("ignore must be None, a list or a tuple of glob strings")
    for pattern in ignore:
        if not isinstance(pattern, str) or pattern == "" or "\x00" in pattern:
            raise DigestIndexError("each ignore glob must be a non-empty string without NUL")
    return tuple(ignore)


def _check_mode(value: object, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DigestIndexError(f"{label} must be an int")
    if not 0 <= value <= _MAX_MODE:
        raise DigestIndexError(f"{label} must be permission bits between 0 and 0o777")


def _check_relative_path(value: object, label: str) -> None:
    if not isinstance(value, str) or value == "":
        raise DigestIndexError(f"{label} must be a non-empty string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DigestIndexError(f"{label} must be valid UTF-8") from exc
    if "\x00" in value or "\\" in value or value.startswith("/") or value.endswith("/"):
        raise DigestIndexError(f"{label} must be a relative POSIX path")
    for part in value.split("/"):
        if part in ("", ".", ".."):
            raise DigestIndexError(f"{label} must not contain empty, '.' or '..' parts")


def _ignored(relpath: str, name: str, patterns: tuple[str, ...]) -> bool:
    return any(
        fnmatch.fnmatchcase(relpath, pattern) or fnmatch.fnmatchcase(name, pattern)
        for pattern in patterns
    )


def _walk(
    directory: str, prefix: str, patterns: tuple[str, ...], out: list[FileEntry]
) -> None:
    with os.scandir(directory) as iterator:
        children = sorted(iterator, key=lambda item: item.name)
    for child in children:
        try:
            child.name.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise DigestIndexError("tree entry name must be valid UTF-8") from exc
        relpath = f"{prefix}{child.name}"
        if _ignored(relpath, child.name, patterns):
            continue
        info = os.lstat(child.path)
        if stat.S_ISLNK(info.st_mode):
            raise DigestIndexError("symlinks are not supported in digest indexes")
        if stat.S_ISDIR(info.st_mode):
            _walk(child.path, f"{relpath}/", patterns, out)
        elif stat.S_ISREG(info.st_mode):
            out.append(
                FileEntry(
                    path=relpath,
                    sha256=_sha256_file(child.path),
                    mode=stat.S_IMODE(info.st_mode) & _MAX_MODE,
                )
            )
        else:
            raise DigestIndexError("only regular files and directories can be indexed")


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()
