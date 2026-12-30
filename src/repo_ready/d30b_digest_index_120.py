"""Canonical SHA-256 file indexes and their diffs (variant d30b-120).

An index records, for every file under a root directory, its POSIX relative
path, a git-style mode and the SHA-256 digest of its content:

* regular files are ``100644`` (or ``100755`` when any execute bit is set);
* symbolic links are ``120000`` and are never followed; their digest is taken
  over the link target string, encoded as UTF-8.

Indexes serialize to a canonical text form, one ``MODE DIGEST  PATH`` line per
entry sorted by path, and :func:`parse_index` accepts only that exact form.
:func:`diff_indexes` reports added, removed and changed entries, pairing a
removed and an added entry with identical digests as a rename.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

MODE_FILE = 0o100644
MODE_EXECUTABLE = 0o100755
MODE_SYMLINK = 0o120000
ALLOWED_MODES = frozenset({MODE_FILE, MODE_EXECUTABLE, MODE_SYMLINK})

_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_LINE_RE = re.compile(r"(100644|100755|120000) ([0-9a-f]{64})  ([^\n]+)")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}]")
_CHUNK_SIZE = 1 << 16


class DigestIndexError(ValueError):
    """Raised for malformed paths, digests, modes, patterns or index text."""


def _validate_path(path: object) -> str:
    if not isinstance(path, str):
        raise DigestIndexError(f"path must be a string, got {type(path).__name__}")
    if not path or _CONTROL_RE.search(path):
        raise DigestIndexError(f"path must be non-empty without control characters: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"path has an empty, '.' or '..' segment: {path!r}")
    return path


@dataclass(frozen=True)
class FileEntry:
    """One indexed file: relative POSIX ``path``, git-style ``mode`` and SHA-256 ``digest``."""

    path: str
    digest: str
    mode: int = MODE_FILE

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.digest, str) or not _DIGEST_RE.fullmatch(self.digest):
            raise DigestIndexError(f"digest must be 64 lowercase hex characters: {self.digest!r}")
        if isinstance(self.mode, bool) or not isinstance(self.mode, int) or self.mode not in ALLOWED_MODES:
            raise DigestIndexError(f"unsupported mode: {self.mode!r}")

    def to_line(self) -> str:
        """Return the canonical index line for this entry, without a newline."""
        return f"{self.mode:06o} {self.digest}  {self.path}"


@dataclass(frozen=True)
class DigestIndex:
    """An immutable set of :class:`FileEntry` objects, kept sorted by path."""

    entries: tuple[FileEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, (tuple, list)):
            raise DigestIndexError(f"index entries must be a tuple or list, got {type(self.entries).__name__}")
        entries = tuple(self.entries)
        for entry in entries:
            if not isinstance(entry, FileEntry):
                raise DigestIndexError(f"index entries must be FileEntry objects, got {type(entry).__name__}")
        ordered = tuple(sorted(entries, key=lambda entry: entry.path))
        for previous, current in zip(ordered, ordered[1:]):
            if previous.path == current.path:
                raise DigestIndexError(f"duplicate path in index: {current.path!r}")
        object.__setattr__(self, "entries", ordered)

    def paths(self) -> tuple[str, ...]:
        """Return the indexed paths in canonical order."""
        return tuple(entry.path for entry in self.entries)

    def to_text(self) -> str:
        """Return the canonical text form; empty for an empty index."""
        return "".join(entry.to_line() + "\n" for entry in self.entries)


@dataclass(frozen=True)
class EntryChange:
    """A path present in both indexes whose digest and/or mode differs."""

    old: FileEntry
    new: FileEntry

    @property
    def path(self) -> str:
        return self.new.path

    @property
    def content_changed(self) -> bool:
        return self.old.digest != self.new.digest

    @property
    def mode_changed(self) -> bool:
        return self.old.mode != self.new.mode


@dataclass(frozen=True)
class Rename:
    """A removed entry paired with an added entry that has the same digest."""

    old: FileEntry
    new: FileEntry

    @property
    def mode_changed(self) -> bool:
        return self.old.mode != self.new.mode


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes, each group sorted by path."""

    added: tuple[FileEntry, ...] = ()
    removed: tuple[FileEntry, ...] = ()
    changed: tuple[EntryChange, ...] = ()
    renamed: tuple[Rename, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.changed or self.renamed)


def validate_ignore_patterns(patterns: Sequence[str]) -> tuple[str, ...]:
    """Validate ``fnmatch`` ignore globs and return them as a tuple.

    Patterns must be non-empty, relative and free of control characters.
    """
    if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence):
        raise DigestIndexError("ignore patterns must be a sequence of strings")
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise DigestIndexError(f"ignore pattern must be a string, got {type(pattern).__name__}")
        if not pattern or _CONTROL_RE.search(pattern):
            raise DigestIndexError(f"ignore pattern must be non-empty without control characters: {pattern!r}")
        if pattern.startswith("/"):
            raise DigestIndexError(f"ignore pattern must be relative: {pattern!r}")
    return tuple(patterns)


def _matches(path: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)


def filter_index(index: DigestIndex, ignore: Sequence[str]) -> DigestIndex:
    """Drop entries whose path, or any parent directory, matches an ignore glob.

    This applies the same rules as :func:`build_index` to an existing index.
    """
    if not isinstance(index, DigestIndex):
        raise DigestIndexError("filter_index expects a DigestIndex")
    patterns = validate_ignore_patterns(ignore)

    def ignored(path: str) -> bool:
        parts = path.split("/")
        return any(_matches("/".join(parts[: depth + 1]), patterns) for depth in range(len(parts)))

    return DigestIndex(tuple(entry for entry in index.entries if not ignored(entry.path)))


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: str | os.PathLike[str], ignore: Sequence[str] = ()) -> DigestIndex:
    """Index every file below ``root``, skipping paths matched by ``ignore``.

    Globs are matched case-sensitively against POSIX relative paths and ``*``
    also matches ``/``, so ``*.pyc`` ignores compiled files at any depth and
    ``build`` ignores the top-level ``build`` directory, which is not
    descended into.  Symbolic links are recorded
    rather than followed.  Special files such as FIFOs or sockets raise
    :class:`DigestIndexError`, as do names that are not valid index paths.
    """
    patterns = validate_ignore_patterns(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not a directory: {str(base)!r}")

    entries: list[FileEntry] = []
    pending = [""]
    while pending:
        prefix = pending.pop()
        with os.scandir(base / prefix if prefix else base) as scan:
            children = sorted(scan, key=lambda child: child.name)
        for child in children:
            rel = _validate_path(f"{prefix}{child.name}")
            if _matches(rel, patterns):
                continue
            info = child.stat(follow_symlinks=False)
            if stat.S_ISLNK(info.st_mode):
                target = os.readlink(child.path).encode("utf-8", "surrogateescape")
                entries.append(FileEntry(rel, hashlib.sha256(target).hexdigest(), MODE_SYMLINK))
            elif stat.S_ISDIR(info.st_mode):
                pending.append(rel + "/")
            elif stat.S_ISREG(info.st_mode):
                mode = MODE_EXECUTABLE if info.st_mode & 0o111 else MODE_FILE
                entries.append(FileEntry(rel, _hash_file(Path(child.path)), mode))
            else:
                raise DigestIndexError(f"unsupported file type: {rel!r}")
    return DigestIndex(tuple(entries))


def parse_index(text: str) -> DigestIndex:
    """Parse canonical index text as produced by :meth:`DigestIndex.to_text`.

    Every line must end with ``\\n``; blank lines, unknown modes, malformed
    digests or paths, duplicates and out-of-order paths are rejected.
    """
    if not isinstance(text, str):
        raise DigestIndexError(f"index text must be a string, got {type(text).__name__}")
    if not text:
        return DigestIndex()
    if not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")

    entries: list[FileEntry] = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"line {number}: malformed index record: {line!r}")
        mode, digest, path = match.groups()
        entry = FileEntry(path, digest, int(mode, 8))
        if entries and entry.path <= entries[-1].path:
            raise DigestIndexError(f"line {number}: path out of order or duplicated: {path!r}")
        entries.append(entry)
    return DigestIndex(tuple(entries))


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes.

    Paths present in both with a different digest or mode are ``changed``.
    Removed and added entries sharing a digest are paired as ``renamed``: per
    digest, the sorted removed paths are zipped with the sorted added paths,
    and any surplus stays in ``removed`` or ``added``.
    """
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("diff_indexes expects two DigestIndex objects")

    old_by_path = {entry.path: entry for entry in old.entries}
    new_by_path = {entry.path: entry for entry in new.entries}

    changed = tuple(
        EntryChange(old_by_path[path], new_by_path[path])
        for path in sorted(old_by_path.keys() & new_by_path.keys())
        if old_by_path[path] != new_by_path[path]
    )

    removed_by_digest: dict[str, list[FileEntry]] = defaultdict(list)
    added_by_digest: dict[str, list[FileEntry]] = defaultdict(list)
    for entry in old.entries:
        if entry.path not in new_by_path:
            removed_by_digest[entry.digest].append(entry)
    for entry in new.entries:
        if entry.path not in old_by_path:
            added_by_digest[entry.digest].append(entry)

    renamed: list[Rename] = []
    removed: list[FileEntry] = []
    added: list[FileEntry] = []
    for digest in removed_by_digest.keys() | added_by_digest.keys():
        gone, came = removed_by_digest.get(digest, []), added_by_digest.get(digest, [])
        pairs = min(len(gone), len(came))
        renamed.extend(Rename(a, b) for a, b in zip(gone[:pairs], came[:pairs]))
        removed.extend(gone[pairs:])
        added.extend(came[pairs:])

    return IndexDiff(
        added=tuple(sorted(added, key=lambda entry: entry.path)),
        removed=tuple(sorted(removed, key=lambda entry: entry.path)),
        changed=changed,
        renamed=tuple(sorted(renamed, key=lambda rename: (rename.old.path, rename.new.path))),
    )
