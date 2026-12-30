"""Build, serialise, check and diff canonical SHA-256 file indexes.

``build_index`` walks a directory tree (without following symlinks) and records
one ``IndexEntry`` per regular file: its relative POSIX path, the SHA-256 digest
of its contents, its size in bytes and its permission bits.  Ignore globs are
matched with ``fnmatch.fnmatchcase``; a pattern without ``/`` matches any single
path component (so ``__pycache__`` or ``*.pyc`` apply at every depth), while a
pattern with ``/`` matches the whole relative path or any of its leading
directories (so ``build/out`` also skips ``build/out/x``).

The canonical text form written by ``render_index`` and read by
``parse_index`` is one record per line, sorted by path, each terminated by
``"\\n"``::

    <64 lowercase hex sha256> <4 octal mode digits> <size> <path>

``check_modes`` reports entries whose mode is outside an allowed set and
``diff_indexes`` compares two indexes, pairing removed and added files with the
same content as renames.  Every result is sorted, so equal inputs always give
equal outputs.  Invalid input raises ``DigestIndexError``.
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

DEFAULT_ALLOWED_MODES = frozenset({0o644, 0o755})
MAX_MODE = 0o7777

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_RECORD_RE = re.compile(r"([0-9a-f]{64}) ([0-7]{4}) (0|[1-9][0-9]*) (.+)")


class DigestIndexError(ValueError):
    """Raised for invalid paths, patterns, entries, index text or directories."""


def _check_path(value: object, what: str) -> str:
    """Return ``value`` if it is a clean relative POSIX path, else raise."""
    if not isinstance(value, str) or not value:
        raise DigestIndexError(f"{what} must be a non-empty string")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise DigestIndexError(f"{what} contains a control character: {value!r}")
    if "\\" in value:
        raise DigestIndexError(f"{what} must use '/' separators: {value!r}")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise DigestIndexError(f"{what} is not valid UTF-8: {value!r}") from None
    if any(part in ("", ".", "..") for part in value.split("/")):
        raise DigestIndexError(f"{what} must be relative without empty, '.' or '..' parts: {value!r}")
    return value


@dataclass(frozen=True)
class IndexEntry:
    """One regular file: relative path, content digest, size and permission bits."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _check_path(self.path, "path")
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(f"sha256 must be 64 lowercase hex digits for {self.path!r}")
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0:
            raise DigestIndexError(f"size must be a non-negative integer for {self.path!r}")
        if isinstance(self.mode, bool) or not isinstance(self.mode, int) or not 0 <= self.mode <= MAX_MODE:
            raise DigestIndexError(f"mode must be an integer in 0..0o7777 for {self.path!r}")


@dataclass(frozen=True)
class EntryChange:
    """An entry before and after a change (same path, or a rename)."""

    old: IndexEntry
    new: IndexEntry

    @property
    def content_changed(self) -> bool:
        return (self.old.sha256, self.old.size) != (self.new.sha256, self.new.size)

    @property
    def mode_changed(self) -> bool:
        return self.old.mode != self.new.mode


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes.

    ``added``/``removed`` are sorted by path; ``modified`` holds same-path
    changes sorted by path; ``renamed`` pairs a removed and an added file with
    the same digest and size, sorted by old path.
    """

    added: tuple[IndexEntry, ...]
    removed: tuple[IndexEntry, ...]
    modified: tuple[EntryChange, ...]
    renamed: tuple[EntryChange, ...]

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.modified or self.renamed)


def _coerce_index(entries: Iterable[IndexEntry], what: str) -> tuple[IndexEntry, ...]:
    """Validate ``entries`` and return them sorted by path."""
    if isinstance(entries, (str, bytes)) or not isinstance(entries, Iterable):
        raise DigestIndexError(f"{what} must be an iterable of IndexEntry")
    by_path: dict[str, IndexEntry] = {}
    for entry in entries:
        if not isinstance(entry, IndexEntry):
            raise DigestIndexError(f"{what} must contain only IndexEntry items")
        if entry.path in by_path:
            raise DigestIndexError(f"{what} has duplicate path {entry.path!r}")
        by_path[entry.path] = entry
    return tuple(by_path[path] for path in sorted(by_path))


def _coerce_patterns(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise DigestIndexError("ignore must be an iterable of glob strings")
    return tuple(_check_path(pattern, "ignore pattern") for pattern in ignore)


def _matches(path: str, patterns: tuple[str, ...]) -> bool:
    parts = path.split("/")
    for pattern in patterns:
        if "/" in pattern:
            prefixes = ("/".join(parts[:end]) for end in range(1, len(parts) + 1))
            if any(fnmatchcase(prefix, pattern) for prefix in prefixes):
                return True
        elif any(fnmatchcase(part, pattern) for part in parts):
            return True
    return False


def is_ignored(path: str, ignore: Iterable[str]) -> bool:
    """Return whether relative ``path`` matches any of the ``ignore`` globs."""
    return _matches(_check_path(path, "path"), _coerce_patterns(ignore))


def _hash_file(path: str) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _walk(directory: str, prefix: str, patterns: tuple[str, ...], out: list[IndexEntry]) -> None:
    try:
        with os.scandir(directory) as iterator:
            children = sorted(iterator, key=lambda child: child.name)
    except OSError as exc:
        raise DigestIndexError(f"cannot read directory {prefix or '.'!r}") from exc
    for child in children:
        rel = prefix + child.name
        if _matches(rel, patterns):
            continue
        _check_path(rel, "file name")
        try:
            if child.is_symlink():
                raise DigestIndexError(f"symlinks are not supported: {rel!r}")
            if child.is_dir(follow_symlinks=False):
                _walk(child.path, rel + "/", patterns, out)
            elif child.is_file(follow_symlinks=False):
                mode = stat.S_IMODE(child.stat(follow_symlinks=False).st_mode)
                sha256, size = _hash_file(child.path)
                out.append(IndexEntry(rel, sha256, size, mode))
            else:
                raise DigestIndexError(f"unsupported file type: {rel!r}")
        except OSError as exc:
            raise DigestIndexError(f"cannot read {rel!r}") from exc


def build_index(root: str | os.PathLike[str], *, ignore: Iterable[str] = ()) -> tuple[IndexEntry, ...]:
    """Index every regular file under ``root`` not matched by ``ignore``.

    Symlinks and special files that are not ignored raise ``DigestIndexError``
    rather than being silently skipped.  The result is sorted by path.
    """
    if not isinstance(root, (str, os.PathLike)) or isinstance(os.fspath(root), bytes):
        raise DigestIndexError("root must be a str or path-like directory")
    patterns = _coerce_patterns(ignore)
    if not Path(root).is_dir():
        raise DigestIndexError(f"root is not a directory: {os.fspath(root)!r}")
    out: list[IndexEntry] = []
    _walk(os.fspath(root), "", patterns, out)
    return _coerce_index(out, "index")


def render_index(entries: Iterable[IndexEntry]) -> str:
    """Return the canonical text form of ``entries`` (empty string if none)."""
    return "".join(
        f"{entry.sha256} {entry.mode:04o} {entry.size} {entry.path}\n" for entry in _coerce_index(entries, "index")
    )


def parse_index(text: str) -> tuple[IndexEntry, ...]:
    """Parse canonical index text; records may be in any order but must be unique."""
    if not isinstance(text, str):
        raise DigestIndexError("index text must be a string")
    if not text:
        return ()
    if not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    entries = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        match = _RECORD_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"malformed record on line {number}")
        sha256, mode, size, path = match.groups()
        entries.append(IndexEntry(path, sha256, int(size), int(mode, 8)))
    return _coerce_index(entries, "index")


def check_modes(
    entries: Iterable[IndexEntry], allowed: Iterable[int] = DEFAULT_ALLOWED_MODES
) -> tuple[IndexEntry, ...]:
    """Return the entries whose mode is not in ``allowed``, sorted by path."""
    if isinstance(allowed, (str, bytes)) or not isinstance(allowed, Iterable):
        raise DigestIndexError("allowed must be an iterable of modes")
    modes = tuple(allowed)
    if not modes:
        raise DigestIndexError("allowed must contain at least one mode")
    for mode in modes:
        if isinstance(mode, bool) or not isinstance(mode, int) or not 0 <= mode <= MAX_MODE:
            raise DigestIndexError(f"allowed mode must be an integer in 0..0o7777: {mode!r}")
    return tuple(entry for entry in _coerce_index(entries, "index") if entry.mode not in modes)


def diff_indexes(old: Iterable[IndexEntry], new: Iterable[IndexEntry]) -> IndexDiff:
    """Compare two indexes, pairing same-content removals and additions as renames.

    When several removed and added files share one digest and size, they are
    paired in sorted path order; unpaired files stay in ``removed``/``added``.
    """
    old_by_path = {entry.path: entry for entry in _coerce_index(old, "old index")}
    new_by_path = {entry.path: entry for entry in _coerce_index(new, "new index")}

    modified = tuple(
        EntryChange(old_by_path[path], new_by_path[path])
        for path in sorted(old_by_path.keys() & new_by_path.keys())
        if old_by_path[path] != new_by_path[path]
    )
    removed = [old_by_path[path] for path in sorted(old_by_path.keys() - new_by_path.keys())]
    added = [new_by_path[path] for path in sorted(new_by_path.keys() - old_by_path.keys())]

    added_by_content: dict[tuple[str, int], list[IndexEntry]] = {}
    for entry in added:
        added_by_content.setdefault((entry.sha256, entry.size), []).append(entry)
    renamed = []
    unpaired_removed = []
    for entry in removed:
        candidates = added_by_content.get((entry.sha256, entry.size))
        if candidates:
            renamed.append(EntryChange(entry, candidates.pop(0)))
        else:
            unpaired_removed.append(entry)
    paired = {change.new.path for change in renamed}

    return IndexDiff(
        added=tuple(entry for entry in added if entry.path not in paired),
        removed=tuple(unpaired_removed),
        modified=modified,
        renamed=tuple(renamed),
    )
