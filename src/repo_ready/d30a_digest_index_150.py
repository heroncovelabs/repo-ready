"""Build, serialise and diff canonical SHA-256 file indexes (variant d30a-150).

An index is a tuple of ``IndexEntry`` records sorted by path.  Each entry holds
a POSIX-style relative path, the SHA-256 digest of the file contents, the
permission bits (``0o0000``-``0o7777``) and the size in bytes.

- ``build_index`` walks a directory tree (symlinks are neither followed nor
  indexed) and skips paths matching any ignore glob.
- ``format_index``/``parse_index`` convert to and from the canonical text form,
  one ``<sha256> <mode> <size> <path>\\n`` line per entry, e.g.
  ``e3b0...b855 0644 0 docs/empty.txt``.
- ``diff_indexes`` reports added, removed, modified, mode-changed and renamed
  files.  A removed and an added path with the same digest and size are paired
  as a rename; when several candidates share a digest they are paired in sorted
  path order so results are always deterministic.

Invalid input raises ``DigestIndexError``.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

MAX_MODE = 0o7777

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_LINE_RE = re.compile(r"([0-9a-f]{64}) ([0-7]{4}) (0|[1-9][0-9]*) (.+)")
_FORBIDDEN_PATH_CHARS = frozenset("\0\n\r")


class DigestIndexError(ValueError):
    """Raised for malformed entries, index text, ignore globs or roots."""


@dataclass(frozen=True)
class IndexEntry:
    """One indexed regular file."""

    path: str
    sha256: str
    mode: int
    size: int

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(
                f"sha256 for {self.path!r} must be 64 lowercase hex digits"
            )
        if not _is_int(self.mode) or not 0 <= self.mode <= MAX_MODE:
            raise DigestIndexError(
                f"mode for {self.path!r} must be an int in 0..0o7777"
            )
        if not _is_int(self.size) or self.size < 0:
            raise DigestIndexError(
                f"size for {self.path!r} must be a non-negative int"
            )


@dataclass(frozen=True)
class ModeChange:
    """A file whose permission bits differ between the two indexes."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class Rename:
    """A file that moved from ``old_path`` to ``new_path`` with equal content."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Every difference between two indexes; all fields are sorted by path."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[ModeChange, ...]
    renamed: tuple[Rename, ...]

    @property
    def identical(self) -> bool:
        """True when no difference was found."""
        return not (
            self.added
            or self.removed
            or self.modified
            or self.mode_changed
            or self.renamed
        )


def build_index(
    root: str | os.PathLike[str], ignore: Iterable[str] = ()
) -> tuple[IndexEntry, ...]:
    """Index every regular file below ``root`` not matched by an ignore glob.

    A glob matches a file when it matches the file's relative path or the path
    of any directory containing it, so ``build`` excludes ``build/out.bin``.
    Globs use ``fnmatch`` case-sensitively, where ``*`` also matches ``/``.
    """
    patterns = _validate_globs(ignore)
    if not isinstance(root, (str, os.PathLike)) or root == "":
        raise DigestIndexError("root must be a non-empty str or path")
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root {str(base)!r} is not a directory")
    entries: list[IndexEntry] = []
    for dirpath, dirnames, filenames in os.walk(base):
        current = Path(dirpath)
        rel_dir = current.relative_to(base).as_posix()
        prefix = "" if rel_dir == "." else rel_dir + "/"
        dirnames[:] = [
            name for name in dirnames if not _is_ignored(prefix + name, patterns)
        ]
        for name in filenames:
            rel_path = prefix + name
            if _is_ignored(rel_path, patterns):
                continue
            info = (current / name).lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            entries.append(
                IndexEntry(
                    path=rel_path,
                    sha256=_hash_file(current / name),
                    mode=stat.S_IMODE(info.st_mode),
                    size=info.st_size,
                )
            )
    return tuple(sorted(entries, key=lambda entry: entry.path))


def filter_index(
    entries: Iterable[IndexEntry], ignore: Iterable[str]
) -> tuple[IndexEntry, ...]:
    """Return ``entries`` without those matched by an ignore glob, sorted."""
    patterns = _validate_globs(ignore)
    index = _normalise(entries)
    return tuple(entry for entry in index if not _is_ignored(entry.path, patterns))


def format_index(entries: Iterable[IndexEntry]) -> str:
    """Render entries in canonical text form; an empty index renders as ``""``."""
    return "".join(
        f"{entry.sha256} {entry.mode:04o} {entry.size} {entry.path}\n"
        for entry in _normalise(entries)
    )


def parse_index(text: str) -> tuple[IndexEntry, ...]:
    """Parse canonical index text, rejecting malformed or duplicate records.

    Every line, including the last, must end with ``\\n``; blank lines are
    malformed.  Records may appear in any order and are returned sorted.
    """
    if not isinstance(text, str):
        raise DigestIndexError("index text must be a str")
    if not text:
        return ()
    if not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    entries: list[IndexEntry] = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"line {number}: malformed record")
        digest, mode, size, path = match.groups()
        try:
            entries.append(IndexEntry(path, digest, int(mode, 8), int(size)))
        except DigestIndexError as exc:
            raise DigestIndexError(f"line {number}: {exc}") from None
    return _normalise(entries)


def diff_indexes(
    old: Iterable[IndexEntry],
    new: Iterable[IndexEntry],
    *,
    check_modes: bool = True,
    detect_renames: bool = True,
) -> IndexDiff:
    """Compare two indexes.

    ``modified`` lists paths present in both whose digest or size changed.
    ``mode_changed`` is only populated when ``check_modes`` is true.  Renamed
    files are reported only in ``renamed``, not in ``added``/``removed``.
    """
    old_by_path = {entry.path: entry for entry in _normalise(old)}
    new_by_path = {entry.path: entry for entry in _normalise(new)}
    removed = sorted(old_by_path.keys() - new_by_path.keys())
    added = sorted(new_by_path.keys() - old_by_path.keys())
    modified: list[str] = []
    mode_changed: list[ModeChange] = []
    for path in sorted(old_by_path.keys() & new_by_path.keys()):
        before, after = old_by_path[path], new_by_path[path]
        if (before.sha256, before.size) != (after.sha256, after.size):
            modified.append(path)
        if check_modes and before.mode != after.mode:
            mode_changed.append(ModeChange(path, before.mode, after.mode))

    renamed: list[Rename] = []
    if detect_renames:
        candidates: dict[tuple[str, int], list[str]] = {}
        for path in added:
            entry = new_by_path[path]
            candidates.setdefault((entry.sha256, entry.size), []).append(path)
        for path in removed:
            entry = old_by_path[path]
            targets = candidates.get((entry.sha256, entry.size))
            if targets:
                renamed.append(Rename(path, targets.pop(0), entry.sha256))
        paired_old = {rename.old_path for rename in renamed}
        paired_new = {rename.new_path for rename in renamed}
        removed = [path for path in removed if path not in paired_old]
        added = [path for path in added if path not in paired_new]

    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )


def _normalise(entries: Iterable[IndexEntry]) -> tuple[IndexEntry, ...]:
    if isinstance(entries, (str, bytes)):
        raise DigestIndexError("entries must be an iterable of IndexEntry")
    seen: set[str] = set()
    result: list[IndexEntry] = []
    for entry in entries:
        if not isinstance(entry, IndexEntry):
            raise DigestIndexError("entries must be an iterable of IndexEntry")
        if entry.path in seen:
            raise DigestIndexError(f"duplicate path {entry.path!r}")
        seen.add(entry.path)
        result.append(entry)
    return tuple(sorted(result, key=lambda entry: entry.path))


def _validate_path(path: object) -> None:
    if not isinstance(path, str) or not path:
        raise DigestIndexError("path must be a non-empty str")
    if _FORBIDDEN_PATH_CHARS.intersection(path):
        raise DigestIndexError(f"path {path!r} contains a control character")
    if path.startswith("/"):
        raise DigestIndexError(f"path {path!r} must be relative")
    for part in path.split("/"):
        if part in ("", ".", ".."):
            raise DigestIndexError(f"path {path!r} is not canonical")


def _validate_globs(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)):
        raise DigestIndexError("ignore must be an iterable of glob strings")
    patterns = tuple(ignore)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern:
            raise DigestIndexError("ignore globs must be non-empty strings")
        if _FORBIDDEN_PATH_CHARS.intersection(pattern):
            raise DigestIndexError(f"ignore glob {pattern!r} has a control character")
    return patterns


def _is_ignored(rel_path: str, patterns: tuple[str, ...]) -> bool:
    parts = rel_path.split("/")
    prefixes = ("/".join(parts[: i + 1]) for i in range(len(parts)))
    return any(
        fnmatch.fnmatchcase(prefix, pattern)
        for prefix in prefixes
        for pattern in patterns
    )


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
