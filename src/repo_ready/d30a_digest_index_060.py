"""Canonical SHA-256 file indexes and their diffs (digest_index, variant d30a-060).

An index lists regular files as ``(path, sha256, mode)``, sorted by path.
Paths are relative, ``/``-separated and free of ``.``/``..`` segments; ``mode``
holds the permission bits (``0`` to ``0o7777``).

Ignore globs are case-sensitive:

* ``*``, ``?`` and ``[...]``/``[!...]`` never cross a ``/``;
* a pattern without ``/`` matches a file or directory name at any depth;
* a pattern containing ``/`` is matched from the index root;
* ``**`` as a whole segment matches any number of directories (at least one
  segment when it ends the pattern);
* a trailing ``/`` restricts the pattern to directories;
* ignoring a directory ignores everything below it.

Negation (``!``), backslash escapes and leading ``/`` are not supported and
are rejected, as is any other malformed input, with :class:`DigestIndexError`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase

MAX_MODE = 0o7777
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_RECORD_KEYS = frozenset({"path", "sha256", "mode"})
_CHUNK = 1 << 16


class DigestIndexError(ValueError):
    """Raised for invalid records, patterns, indexes or file trees."""


@dataclass(frozen=True)
class IndexEntry:
    """One regular file: its path, content digest and permission bits."""

    path: str
    sha256: str
    mode: int

    def __post_init__(self) -> None:
        _check_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(f"sha256 must be 64 lower-case hex digits: {self.sha256!r}")
        # type() rather than isinstance(): True is not a file mode.
        if type(self.mode) is not int or not 0 <= self.mode <= MAX_MODE:
            raise DigestIndexError(f"mode must be an int from 0 to 0o7777: {self.mode!r}")


@dataclass(frozen=True)
class FileIndex:
    """An immutable index whose entries are unique and sorted by path."""

    entries: tuple[IndexEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple) or not all(
            isinstance(entry, IndexEntry) for entry in self.entries
        ):
            raise DigestIndexError("entries must be a tuple of IndexEntry")
        paths = [entry.path for entry in self.entries]
        if any(first >= second for first, second in zip(paths, paths[1:])):
            raise DigestIndexError("entries must have unique paths in sorted order")
        files = set(paths)
        for path in paths:
            parts = path.split("/")
            for depth in range(1, len(parts)):
                parent = "/".join(parts[:depth])
                if parent in files:
                    raise DigestIndexError(f"path is both a file and a directory: {parent!r}")

    def to_json(self) -> str:
        """Return the canonical JSON form (compact, ASCII, newline-terminated)."""
        files = [{"mode": e.mode, "path": e.path, "sha256": e.sha256} for e in self.entries]
        return json.dumps({"files": files}, sort_keys=True, separators=(",", ":")) + "\n"

    def digest(self) -> str:
        """Return the SHA-256 of the canonical JSON form."""
        return hashlib.sha256(self.to_json().encode("ascii")).hexdigest()


@dataclass(frozen=True)
class EntryChange:
    """An entry before and after a modification, mode change or rename."""

    old: IndexEntry
    new: IndexEntry


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes, each group sorted by path.

    ``modified`` holds same-path content changes (the mode may differ too),
    ``mode_changed`` holds same-path, same-content mode changes, and
    ``renamed`` pairs a removed and an added path with identical content,
    sorted by the old path.
    """

    added: tuple[IndexEntry, ...] = ()
    removed: tuple[IndexEntry, ...] = ()
    modified: tuple[EntryChange, ...] = ()
    mode_changed: tuple[EntryChange, ...] = ()
    renamed: tuple[EntryChange, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def build_index(
    records: Iterable[IndexEntry | Mapping[str, object]], ignore: Iterable[str] = ()
) -> FileIndex:
    """Build an index from entries or ``{"path", "sha256", "mode"}`` mappings.

    Every record is validated, including ignored ones; duplicate paths are an
    error.
    """
    patterns = _compile(ignore)
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise DigestIndexError("records must be an iterable of records")
    entries: dict[str, IndexEntry] = {}
    for record in records:
        entry = _to_entry(record)
        if entry.path in entries:
            raise DigestIndexError(f"duplicate path: {entry.path!r}")
        entries[entry.path] = entry
    # Check file/directory clashes before ignore globs can hide one.
    index = FileIndex(tuple(entries[path] for path in sorted(entries)))
    return FileIndex(
        tuple(e for e in index.entries if not _ignored(e.path.split("/"), False, patterns))
    )


def scan_directory(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> FileIndex:
    """Index the regular files below ``root``.

    Ignored directories are not entered.  A symlink or special file that is
    not ignored is an error, as is anything that cannot be read.
    """
    patterns = _compile(ignore)
    if not os.path.isdir(root):
        raise DigestIndexError(f"not a directory: {os.fspath(root)!r}")
    entries: list[IndexEntry] = []
    pending: list[tuple[str, list[str]]] = [(os.fspath(root), [])]
    try:
        while pending:
            directory, parents = pending.pop()
            with os.scandir(directory) as children:
                for child in children:
                    parts = [*parents, child.name]
                    is_dir = child.is_dir(follow_symlinks=False)
                    if _ignored(parts, is_dir, patterns):
                        continue
                    if is_dir:
                        pending.append((child.path, parts))
                        continue
                    info = child.stat(follow_symlinks=False)
                    path = "/".join(parts)
                    if not stat.S_ISREG(info.st_mode):
                        raise DigestIndexError(f"not a regular file: {path!r}")
                    entries.append(IndexEntry(path, _hash_file(child.path), stat.S_IMODE(info.st_mode)))
    except OSError as error:
        raise DigestIndexError(f"cannot read tree: {error}") from error
    return FileIndex(tuple(sorted(entries, key=lambda e: e.path)))


def diff_indexes(old: FileIndex, new: FileIndex, *, check_mode: bool = True) -> IndexDiff:
    """Diff two indexes; with ``check_mode=False`` mode differences are ignored.

    Removed and added files with the same digest are paired as renames,
    preferring the same file name, then (when checking modes) the same mode,
    then path order.  Unpaired files stay ``added``/``removed``.
    """
    if not isinstance(old, FileIndex) or not isinstance(new, FileIndex):
        raise DigestIndexError("old and new must be FileIndex instances")
    if not isinstance(check_mode, bool):
        raise DigestIndexError("check_mode must be a bool")
    before = {entry.path: entry for entry in old.entries}
    after = {entry.path: entry for entry in new.entries}
    modified: list[EntryChange] = []
    mode_changed: list[EntryChange] = []
    for path in sorted(before.keys() & after.keys()):
        change = EntryChange(before[path], after[path])
        if change.old.sha256 != change.new.sha256:
            modified.append(change)
        elif check_mode and change.old.mode != change.new.mode:
            mode_changed.append(change)

    removed = [entry for entry in old.entries if entry.path not in after]
    added = [entry for entry in new.entries if entry.path not in before]
    renamed: list[EntryChange] = []
    for same_name, same_mode in ((True, True), (True, False), (False, True), (False, False)):
        if same_mode and not check_mode:
            continue

        def key(entry: IndexEntry) -> tuple[str, str | None, int | None]:
            name = entry.path.rsplit("/", 1)[-1] if same_name else None
            return entry.sha256, name, entry.mode if same_mode else None

        candidates: dict[tuple[str, str | None, int | None], list[IndexEntry]] = {}
        for entry in reversed(added):
            candidates.setdefault(key(entry), []).append(entry)
        unpaired: list[IndexEntry] = []
        for entry in removed:
            matches = candidates.get(key(entry))
            if matches:
                renamed.append(EntryChange(entry, matches.pop()))
            else:
                unpaired.append(entry)
        removed = unpaired
        taken = {change.new.path for change in renamed}
        added = [entry for entry in added if entry.path not in taken]

    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(sorted(renamed, key=lambda change: change.old.path)),
    )


def _check_path(path: object) -> None:
    if not isinstance(path, str) or _CONTROL_RE.search(path) or "\\" in path:
        raise DigestIndexError(f"invalid path: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"path must be relative and normalised: {path!r}")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError as error:
        raise DigestIndexError(f"path is not valid UTF-8: {path!r}") from error


def _to_entry(record: object) -> IndexEntry:
    if isinstance(record, IndexEntry):
        return record
    if not isinstance(record, Mapping) or set(record) != _RECORD_KEYS:
        raise DigestIndexError(f"record must have exactly path, sha256 and mode: {record!r}")
    return IndexEntry(record["path"], record["sha256"], record["mode"])


def _compile(ignore: object) -> list[tuple[list[str], bool]]:
    """Validate globs into ``(segments, directory_only)`` pairs."""
    if isinstance(ignore, (str, bytes, Mapping)) or not isinstance(ignore, Iterable):
        raise DigestIndexError("ignore must be an iterable of glob strings")
    patterns: list[tuple[list[str], bool]] = []
    for pattern in ignore:
        if not isinstance(pattern, str) or pattern.startswith("!"):
            raise DigestIndexError(f"invalid ignore glob: {pattern!r}")
        body = pattern.removesuffix("/")
        _check_path(body)
        segments = body.split("/")
        for segment in segments:
            if segment != "**" and ("**" in segment or not _brackets_ok(segment)):
                raise DigestIndexError(f"invalid ignore glob: {pattern!r}")
        patterns.append((segments, body != pattern))
    return patterns


def _brackets_ok(segment: str) -> bool:
    """Tell whether every ``[...]`` class is closed and has no reversed range."""
    start = segment.find("[")
    while start != -1:
        first = start + 2 if segment.startswith("!", start + 1) else start + 1
        end = segment.find("]", first + 1)  # A leading "]" is a literal member.
        if end == -1:
            return False
        members = segment[first:end]
        # "[^...]" is not negation here, so reject it instead of misreading it.
        if segment.startswith("^", start + 1):
            return False
        index = 0
        while index < len(members):
            if index + 2 < len(members) and members[index + 1] == "-":
                if members[index] > members[index + 2]:
                    return False
                index += 3
            else:
                index += 1
        start = segment.find("[", end + 1)
    return True


def _ignored(parts: list[str], is_dir: bool, patterns: list[tuple[list[str], bool]]) -> bool:
    for depth in range(1, len(parts) + 1):
        prefix_is_dir = is_dir or depth < len(parts)
        for segments, directory_only in patterns:
            if directory_only and not prefix_is_dir:
                continue
            if len(segments) == 1 and segments[0] != "**":
                if fnmatchcase(parts[depth - 1], segments[0]):
                    return True
            elif _match(parts[:depth], segments):
                return True
    return False


def _match(parts: list[str], segments: list[str]) -> bool:
    # ``reached`` holds how many leading parts the pattern so far can consume.
    reached = {0}
    for position, segment in enumerate(segments):
        if not reached:
            return False
        if segment == "**":
            minimum = 1 if position == len(segments) - 1 else 0
            reached = set(range(min(reached) + minimum, len(parts) + 1))
        else:
            reached = {i + 1 for i in reached if i < len(parts) and fnmatchcase(parts[i], segment)}
    return len(parts) in reached


def _hash_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()
