"""Build and diff canonical SHA-256 file indexes (variant d30b-230).

``build_index`` walks a directory tree without following symlinks and records,
for every regular file not excluded by an ignore glob, its relative POSIX path,
SHA-256 digest, size and normalised mode (``0o755`` when any execute bit is
set, otherwise ``0o644``).  Entries are always sorted by path, so the same tree
produces the same ``DigestIndex`` and the same canonical text.

The canonical text form has one line per entry::

    <sha256> <mode> <size> <path>\\n

where ``mode`` is ``644`` or ``755`` and ``size`` is a decimal integer without
leading zeros.  ``parse_index`` accepts only that exact form: lines must be
sorted, unique and newline-terminated, with no blank lines.

``diff_indexes`` reports added, removed, modified and mode-changed paths and
pairs removed/added files with identical content as renames.

Ignore globs use ``fnmatch`` case-sensitive syntax.  A pattern containing
``/`` is matched against the whole relative path; any other pattern is matched
against each path component, so ``"__pycache__"`` excludes the directory and
everything below it.  Invalid input raises ``DigestIndexError``.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

MODE_REGULAR = 0o644
MODE_EXECUTABLE = 0o755
ALLOWED_MODES = frozenset({MODE_REGULAR, MODE_EXECUTABLE})

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_LINE_RE = re.compile(r"([0-9a-f]{64}) (644|755) (0|[1-9][0-9]*) (.+)")
_FORBIDDEN_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\\]")


class DigestIndexError(ValueError):
    """Raised for malformed entries, indexes, ignore globs or directory roots."""


def _validate_path(path: object) -> str:
    if not isinstance(path, str):
        raise DigestIndexError(f"path must be a str, got {type(path).__name__}")
    if not path:
        raise DigestIndexError("path must not be empty")
    if _FORBIDDEN_CHARS_RE.search(path):
        raise DigestIndexError(f"path contains a control character or backslash: {path!r}")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError:
        raise DigestIndexError(f"path is not valid UTF-8: {path!r}") from None
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    for part in path.split("/"):
        if part in ("", ".", ".."):
            raise DigestIndexError(f"path has an empty, '.' or '..' component: {path!r}")
    return path


@dataclass(frozen=True)
class IndexEntry:
    """One regular file: relative POSIX path, content digest, size and mode."""

    path: str
    sha256: str
    size: int
    mode: int = MODE_REGULAR

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(
                f"sha256 must be 64 lowercase hex characters for {self.path!r}"
            )
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0:
            raise DigestIndexError(f"size must be a non-negative int for {self.path!r}")
        if isinstance(self.mode, bool) or self.mode not in ALLOWED_MODES:
            raise DigestIndexError(f"mode must be 0o644 or 0o755 for {self.path!r}")

    def to_line(self) -> str:
        """Return the canonical line for this entry, without the newline."""
        return f"{self.sha256} {self.mode:o} {self.size} {self.path}"


@dataclass(frozen=True)
class DigestIndex:
    """Entries sorted strictly by path, with no path nested under another."""

    entries: tuple[IndexEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise DigestIndexError("entries must be a tuple")
        previous: str | None = None
        for entry in self.entries:
            if not isinstance(entry, IndexEntry):
                raise DigestIndexError(
                    f"entries must be IndexEntry objects, got {type(entry).__name__}"
                )
            if previous is not None and entry.path <= previous:
                raise DigestIndexError(
                    f"entries must be sorted by unique path: {entry.path!r} after {previous!r}"
                )
            previous = entry.path
        paths = {entry.path for entry in self.entries}
        for entry in self.entries:
            parts = entry.path.split("/")
            for depth in range(1, len(parts)):
                parent = "/".join(parts[:depth])
                if parent in paths:
                    raise DigestIndexError(
                        f"path {entry.path!r} is nested under file {parent!r}"
                    )

    @classmethod
    def from_entries(cls, entries: Iterable[IndexEntry]) -> DigestIndex:
        """Build an index from entries in any order; duplicate paths are rejected."""
        items = list(entries)
        for entry in items:
            if not isinstance(entry, IndexEntry):
                raise DigestIndexError(
                    f"entries must be IndexEntry objects, got {type(entry).__name__}"
                )
        return cls(tuple(sorted(items, key=lambda entry: entry.path)))

    def to_canonical(self) -> str:
        """Return the canonical text form (empty string for an empty index)."""
        return "".join(entry.to_line() + "\n" for entry in self.entries)

    def digest(self) -> str:
        """Return the SHA-256 hex digest of the canonical text form."""
        return hashlib.sha256(self.to_canonical().encode("utf-8")).hexdigest()

    def get(self, path: str) -> IndexEntry | None:
        """Return the entry for ``path`` or ``None`` when it is not indexed."""
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None


@dataclass(frozen=True)
class EntryChange:
    """The same path present in both indexes with differing content or mode."""

    old: IndexEntry
    new: IndexEntry

    @property
    def path(self) -> str:
        return self.new.path


@dataclass(frozen=True)
class RenamedEntry:
    """A removed and an added path paired because their content is identical."""

    old: IndexEntry
    new: IndexEntry

    @property
    def mode_changed(self) -> bool:
        return self.old.mode != self.new.mode


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes.

    ``added``/``removed`` exclude paths paired as renames.  ``modified`` holds
    paths whose content changed (mode may also differ); ``mode_changed`` holds
    paths whose content is identical but whose mode changed.  Every tuple is
    sorted by path (renames by old path, then new path).
    """

    added: tuple[IndexEntry, ...] = ()
    removed: tuple[IndexEntry, ...] = ()
    modified: tuple[EntryChange, ...] = ()
    mode_changed: tuple[EntryChange, ...] = ()
    renamed: tuple[RenamedEntry, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (
            self.added or self.removed or self.modified or self.mode_changed or self.renamed
        )


def validate_ignore_globs(patterns: Sequence[str]) -> tuple[str, ...]:
    """Return ``patterns`` as a tuple after checking every glob is usable."""
    if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence):
        raise DigestIndexError("ignore globs must be a sequence of strings")
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise DigestIndexError(
                f"ignore glob must be a str, got {type(pattern).__name__}"
            )
        if not pattern or not pattern.strip():
            raise DigestIndexError("ignore glob must not be empty or blank")
        if _FORBIDDEN_CHARS_RE.search(pattern):
            raise DigestIndexError(
                f"ignore glob contains a control character or backslash: {pattern!r}"
            )
        if pattern.startswith("/") or pattern.endswith("/"):
            raise DigestIndexError(f"ignore glob must not start or end with '/': {pattern!r}")
        if "//" in pattern:
            raise DigestIndexError(f"ignore glob has an empty component: {pattern!r}")
    return tuple(patterns)


def is_ignored(path: str, patterns: Sequence[str]) -> bool:
    """Return whether ``path`` (relative POSIX) matches any ignore glob."""
    _validate_path(path)
    globs = validate_ignore_globs(patterns)
    return _matches(path, globs)


def _matches(path: str, globs: tuple[str, ...]) -> bool:
    parts = path.split("/")
    for pattern in globs:
        if "/" in pattern:
            if fnmatchcase(path, pattern):
                return True
        elif any(fnmatchcase(part, pattern) for part in parts):
            return True
    return False


def _hash_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def build_index(root: str | os.PathLike[str], ignore: Sequence[str] = ()) -> DigestIndex:
    """Index every regular file under ``root`` that no ignore glob excludes.

    Ignored directories are not descended into.  Symlinks, sockets and other
    non-regular files that are not ignored raise ``DigestIndexError``.
    """
    globs = validate_ignore_globs(ignore)
    if not isinstance(root, (str, os.PathLike)):
        raise DigestIndexError(f"root must be a path, got {type(root).__name__}")
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not a directory: {str(base)!r}")

    entries: list[IndexEntry] = []
    pending: list[tuple[Path, str]] = [(base, "")]
    try:
        while pending:
            directory, prefix = pending.pop()
            for child in sorted(directory.iterdir(), key=lambda item: item.name):
                rel = _validate_path(prefix + child.name)
                if _matches(rel, globs):
                    continue
                info = child.lstat()
                if stat.S_ISDIR(info.st_mode):
                    pending.append((child, rel + "/"))
                elif stat.S_ISREG(info.st_mode):
                    sha256, size = _hash_file(child)
                    mode = MODE_EXECUTABLE if info.st_mode & 0o111 else MODE_REGULAR
                    entries.append(IndexEntry(rel, sha256, size, mode))
                else:
                    raise DigestIndexError(f"not a regular file or directory: {rel!r}")
    except OSError as exc:
        raise DigestIndexError(f"cannot read tree under {str(base)!r}: {exc.strerror}") from None
    return DigestIndex.from_entries(entries)


def parse_index(text: str) -> DigestIndex:
    """Parse the canonical text form produced by ``DigestIndex.to_canonical``."""
    if not isinstance(text, str):
        raise DigestIndexError(f"index text must be a str, got {type(text).__name__}")
    if not text:
        return DigestIndex()
    if not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    entries: list[IndexEntry] = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"line {number}: malformed index record")
        sha256, mode, size, path = match.groups()
        try:
            entries.append(IndexEntry(path, sha256, int(size), int(mode, 8)))
        except DigestIndexError as exc:
            raise DigestIndexError(f"line {number}: {exc}") from None
    try:
        return DigestIndex(tuple(entries))
    except DigestIndexError as exc:
        raise DigestIndexError(f"index is not canonical: {exc}") from None


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes, pairing removed/added files with equal content as renames.

    Candidates sharing a digest and size are paired in sorted path order, so
    the result is deterministic; unpaired leftovers stay added or removed.
    """
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("diff_indexes expects two DigestIndex objects")
    old_by_path = {entry.path: entry for entry in old.entries}
    new_by_path = {entry.path: entry for entry in new.entries}

    modified: list[EntryChange] = []
    mode_changed: list[EntryChange] = []
    for path in sorted(old_by_path.keys() & new_by_path.keys()):
        before, after = old_by_path[path], new_by_path[path]
        if (before.sha256, before.size) != (after.sha256, after.size):
            modified.append(EntryChange(before, after))
        elif before.mode != after.mode:
            mode_changed.append(EntryChange(before, after))

    removed = [old_by_path[path] for path in sorted(old_by_path.keys() - new_by_path.keys())]
    added = [new_by_path[path] for path in sorted(new_by_path.keys() - old_by_path.keys())]

    candidates: dict[tuple[str, int], list[IndexEntry]] = {}
    for entry in added:
        candidates.setdefault((entry.sha256, entry.size), []).append(entry)
    renamed: list[RenamedEntry] = []
    unpaired_removed: list[IndexEntry] = []
    for entry in removed:
        pool = candidates.get((entry.sha256, entry.size))
        if pool:
            renamed.append(RenamedEntry(entry, pool.pop(0)))
        else:
            unpaired_removed.append(entry)
    paired_new = {rename.new.path for rename in renamed}

    return IndexDiff(
        added=tuple(entry for entry in added if entry.path not in paired_new),
        removed=tuple(unpaired_removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
