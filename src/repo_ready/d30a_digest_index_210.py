"""Build and diff canonical SHA-256 file indexes (digest_index, variant d30a-210).

An index lists regular files by relative POSIX path with the SHA-256 digest of
their contents and their permission bits (``stat.S_IMODE``), sorted by path.
Build one from a directory with ``build_index`` or from records with
``index_from_records``; compare two with ``diff_indexes``.

Ignore globs are case-sensitive and matched segment by segment:

- ``*``, ``?`` and ``[...]`` never match across ``/``;
- ``**``, only as a whole segment, matches zero or more segments (at least one
  when it ends a longer pattern, so ``src/**`` does not match a file ``src``);
- a pattern without ``/`` matches a file or directory name at any depth;
- a pattern with ``/`` is anchored at the index root;
- matching a directory ignores everything below it.

Negation (``!``), backslashes, leading or trailing ``/``, ``.``/``..`` segments
and unterminated or reversed ``[...]`` sets are rejected.  All invalid input
raises ``DigestIndexError``.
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

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_RECORD_KEYS = frozenset({"path", "sha256", "mode"})
_MAX_MODE = 0o7777
_CHUNK_SIZE = 1 << 16
_OPEN_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_BINARY", 0)
)

_Pattern = tuple[str, ...]


class DigestIndexError(ValueError):
    """Raised for invalid input or a tree that cannot be indexed."""


@dataclass(frozen=True)
class FileEntry:
    """One indexed file."""

    path: str
    sha256: str
    mode: int

    def __post_init__(self) -> None:
        _check_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(f"sha256 of {self.path!r} must be 64 lowercase hex characters")
        # bool is an int subclass but is never a meaningful mode.
        if type(self.mode) is not int or not 0 <= self.mode <= _MAX_MODE:
            raise DigestIndexError(f"mode of {self.path!r} must be an integer from 0 to 0o7777")


@dataclass(frozen=True)
class DigestIndex:
    """A canonical index: unique paths, sorted, no file used as a directory."""

    entries: tuple[FileEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple) or not all(
            isinstance(entry, FileEntry) for entry in self.entries
        ):
            raise DigestIndexError("entries must be a tuple of FileEntry")
        paths: set[str] = set()
        for entry in self.entries:
            if entry.path in paths:
                raise DigestIndexError(f"duplicate path {entry.path!r}")
            paths.add(entry.path)
        for path in sorted(paths):
            parts = path.split("/")
            for end in range(1, len(parts)):
                parent = "/".join(parts[:end])
                if parent in paths:
                    raise DigestIndexError(f"{parent!r} is both a file and a directory")
        ordered = tuple(sorted(self.entries, key=lambda entry: entry.path))
        object.__setattr__(self, "entries", ordered)

    def to_json(self) -> str:
        """Canonical JSON: equal indexes always serialise to the same text."""
        records = [
            {"path": e.path, "sha256": e.sha256, "mode": e.mode} for e in self.entries
        ]
        return json.dumps(records, sort_keys=True, separators=(",", ":"))

    @property
    def digest(self) -> str:
        """SHA-256 of the canonical JSON."""
        return hashlib.sha256(self.to_json().encode("ascii")).hexdigest()


@dataclass(frozen=True)
class EntryPair:
    """The old and new entry of a modified, re-moded or renamed file."""

    old: FileEntry
    new: FileEntry

    @property
    def mode_changed(self) -> bool:
        return self.old.mode != self.new.mode


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; each path is reported once per side.

    ``modified`` holds same-path content changes (the mode may differ too),
    ``mode_changed`` holds same-path, same-content mode changes, and
    ``renamed`` pairs a removed and an added path with the same content.
    """

    added: tuple[FileEntry, ...] = ()
    removed: tuple[FileEntry, ...] = ()
    modified: tuple[EntryPair, ...] = ()
    mode_changed: tuple[EntryPair, ...] = ()
    renamed: tuple[EntryPair, ...] = ()

    @property
    def identical(self) -> bool:
        return not (
            self.added or self.removed or self.modified or self.mode_changed or self.renamed
        )


def index_from_records(
    records: Iterable[Mapping[str, object]], *, ignore: Iterable[str] = ()
) -> DigestIndex:
    """Build an index from ``{"path", "sha256", "mode"}`` records.

    Every record is validated, including those that ``ignore`` then drops.
    """
    patterns = _compile_ignore(ignore)
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise DigestIndexError("records must be an iterable of mappings")
    entries: list[FileEntry] = []
    for record in records:
        if not isinstance(record, Mapping) or set(record) != _RECORD_KEYS:
            raise DigestIndexError("each record must have exactly the keys path, sha256, mode")
        entries.append(FileEntry(record["path"], record["sha256"], record["mode"]))
    full = DigestIndex(tuple(entries))
    return DigestIndex(tuple(e for e in full.entries if not _ignored(e.path, patterns)))


def build_index(
    root: str | os.PathLike[str], *, ignore: Iterable[str] = ()
) -> DigestIndex:
    """Index every regular file under the directory ``root``.

    Ignored directories are not entered.  A symlink or special file that is not
    ignored raises ``DigestIndexError``, as does any read failure.  Empty
    directories are not recorded.
    """
    patterns = _compile_ignore(ignore)
    if not isinstance(root, (str, os.PathLike)) or not os.path.isdir(root):
        raise DigestIndexError("root must be an existing directory")
    entries: list[FileEntry] = []
    pending = [("", os.fspath(root))]
    try:
        while pending:
            prefix, directory = pending.pop()
            with os.scandir(directory) as children:
                for child in children:
                    path = prefix + child.name
                    if _ignored(path, patterns):
                        continue
                    if child.is_dir(follow_symlinks=False):
                        pending.append((path + "/", child.path))
                    elif child.is_file(follow_symlinks=False):
                        entries.append(_read_entry(path, child.path))
                    else:
                        raise DigestIndexError(f"{path!r} is not a regular file or directory")
    except OSError as exc:
        raise DigestIndexError("could not read the tree under root") from exc
    return DigestIndex(tuple(entries))


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes, pairing renames by identical content.

    Removed and added files with equal digests are paired one to one: first
    those that also share a mode, then the rest, each in path order.  This
    includes empty files.  Unpaired files stay in ``removed``/``added``.
    """
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("old and new must be DigestIndex instances")
    before = {entry.path: entry for entry in old.entries}
    after = {entry.path: entry for entry in new.entries}
    modified: list[EntryPair] = []
    mode_changed: list[EntryPair] = []
    for path in sorted(before.keys() & after.keys()):
        pair = EntryPair(before[path], after[path])
        if pair.old.sha256 != pair.new.sha256:
            modified.append(pair)
        elif pair.mode_changed:
            mode_changed.append(pair)

    removed = [e for e in old.entries if e.path not in after]
    added = [e for e in new.entries if e.path not in before]
    renamed: list[EntryPair] = []
    for key in (lambda e: (e.sha256, e.mode), lambda e: e.sha256):
        candidates: dict[object, list[FileEntry]] = {}
        for entry in reversed(added):
            candidates.setdefault(key(entry), []).append(entry)
        unpaired: list[FileEntry] = []
        for entry in removed:
            matches = candidates.get(key(entry))
            if matches:
                renamed.append(EntryPair(entry, matches.pop()))
            else:
                unpaired.append(entry)
        removed = unpaired
        paired = {pair.new.path for pair in renamed}
        added = [e for e in added if e.path not in paired]

    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(sorted(renamed, key=lambda pair: pair.old.path)),
    )


def _check_path(path: object) -> None:
    if (
        not isinstance(path, str)
        or "\0" in path
        or any(part in ("", ".", "..") for part in path.split("/"))
    ):
        raise DigestIndexError(f"invalid relative path {path!r}")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DigestIndexError(f"path {path!r} is not valid UTF-8") from exc


def _compile_ignore(ignore: Iterable[str]) -> tuple[_Pattern, ...]:
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise DigestIndexError("ignore must be an iterable of glob strings")
    patterns: list[_Pattern] = []
    for glob in ignore:
        if not isinstance(glob, str) or glob.startswith("!") or "\\" in glob or "\0" in glob:
            raise DigestIndexError(f"invalid ignore glob {glob!r}")
        parts = tuple(glob.split("/"))
        for part in parts:
            if part in ("", ".", "..") or ("**" in part and part != "**"):
                raise DigestIndexError(f"invalid ignore glob {glob!r}")
            _check_sets(part, glob)
        if len(parts) > 1 and parts[-1] == "**":
            # A trailing "**" means "below this", so it needs at least one segment.
            parts = (*parts[:-1], "*", "**")
        patterns.append(("**", *parts) if len(parts) == 1 else parts)
    return tuple(patterns)


def _check_sets(part: str, glob: str) -> None:
    """Reject ``[...]`` sets that ``fnmatch`` would silently reinterpret."""
    start = part.find("[")
    while start != -1:
        first = start + 2 if part[start + 1 : start + 2] == "!" else start + 1
        # A "]" in first position is a literal member of the set.
        end = part.find("]", first + 1)
        if end == -1:
            raise DigestIndexError(f"unterminated set in ignore glob {glob!r}")
        body = part[first:end]
        index = 0
        while index < len(body):
            if index + 2 < len(body) and body[index + 1] == "-":
                if body[index] > body[index + 2]:
                    raise DigestIndexError(f"reversed range in ignore glob {glob!r}")
                index += 3
            else:
                index += 1
        start = part.find("[", end + 1)


def _ignored(path: str, patterns: tuple[_Pattern, ...]) -> bool:
    """True when a pattern matches ``path`` or one of its parent directories."""
    parts = path.split("/")
    for pattern in patterns:
        # Positions in ``pattern`` reachable after consuming each path segment.
        states = _skip_globstars(pattern, {0})
        for part in parts:
            following: set[int] = set()
            for state in states:
                if state == len(pattern):
                    continue
                if pattern[state] == "**":
                    following.add(state)
                elif fnmatchcase(part, pattern[state]):
                    following.add(state + 1)
            states = _skip_globstars(pattern, following)
            if len(pattern) in states:
                return True
    return False


def _skip_globstars(pattern: _Pattern, states: set[int]) -> set[int]:
    """Add the positions reachable by letting ``**`` match no segments."""
    reached = set(states)
    for state in states:
        while state < len(pattern) and pattern[state] == "**":
            state += 1
            reached.add(state)
    return reached


def _read_entry(path: str, location: str) -> FileEntry:
    digest = hashlib.sha256()
    with os.fdopen(os.open(location, _OPEN_FLAGS), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise DigestIndexError(f"{path!r} is not a regular file or directory")
        while chunk := stream.read(_CHUNK_SIZE):
            digest.update(chunk)
    return FileEntry(path, digest.hexdigest(), stat.S_IMODE(info.st_mode))
