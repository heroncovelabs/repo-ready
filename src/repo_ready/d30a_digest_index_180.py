"""Build and diff canonical SHA-256 file indexes (variant d30a-180).

A ``DigestIndex`` is an immutable, path-sorted tuple of ``IndexEntry`` rows,
each holding a canonical POSIX relative path, the SHA-256 of the file
contents, its size, and its permission mode (``0o644`` or ``0o755``).

- ``build_index`` hashes in-memory records; ``scan_tree`` hashes a directory.
  Both drop paths matched by ignore globs (see ``is_ignored``).
- ``format_index``/``parse_index`` round-trip the canonical text form, one
  ``<sha256> <mode> <size> <path>`` line per entry.
- ``diff_indexes`` reports added, removed, modified, renamed and mode-changed
  paths.  A removed path and an added path with the same digest are paired as
  a rename; within one digest, sorted removed paths pair with sorted added
  paths in order, so the result never depends on input order.

Every malformed value raises ``DigestIndexError``.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

ALLOWED_MODES = (0o644, 0o755)
MAX_PATH_LENGTH = 4096
RECORD_KEYS = frozenset({"path", "content", "mode"})

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_FORBIDDEN_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\\]")
_LINE_RE = re.compile(r"([0-9a-f]{64}) (644|755) (0|[1-9][0-9]*) (.+)")


class DigestIndexError(ValueError):
    """Raised for malformed paths, digests, modes, records, globs or index text."""


@dataclass(frozen=True)
class IndexEntry:
    """One indexed file; every field is validated on construction."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _check_path(self.path, "path")
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(f"sha256 for {self.path!r} must be 64 lowercase hex digits")
        if not _is_int(self.size) or self.size < 0:
            raise DigestIndexError(f"size for {self.path!r} must be a non-negative integer")
        if not _is_int(self.mode) or self.mode not in ALLOWED_MODES:
            raise DigestIndexError(f"mode for {self.path!r} must be 0o644 or 0o755")


@dataclass(frozen=True)
class DigestIndex:
    """Entries strictly sorted by path, with no file also used as a directory."""

    entries: tuple[IndexEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise DigestIndexError("entries must be a tuple")
        for entry in self.entries:
            if not isinstance(entry, IndexEntry):
                raise DigestIndexError("entries must contain only IndexEntry values")
        paths = [entry.path for entry in self.entries]
        for previous, current in zip(paths, paths[1:]):
            if previous == current:
                raise DigestIndexError(f"duplicate path {current!r}")
            if previous > current:
                raise DigestIndexError("entries must be sorted by path")
        files = set(paths)
        for path in paths:
            parts = path.split("/")
            for depth in range(1, len(parts)):
                parent = "/".join(parts[:depth])
                if parent in files:
                    raise DigestIndexError(f"{parent!r} is both a file and a directory")

    @classmethod
    def from_entries(cls, entries: Iterable[IndexEntry]) -> DigestIndex:
        """Build an index from entries in any order."""
        items = list(entries)
        for entry in items:
            if not isinstance(entry, IndexEntry):
                raise DigestIndexError("entries must contain only IndexEntry values")
        return cls(tuple(sorted(items, key=lambda entry: entry.path)))

    def paths(self) -> tuple[str, ...]:
        """Indexed paths in canonical order."""
        return tuple(entry.path for entry in self.entries)


@dataclass(frozen=True)
class Rename:
    """A removed path paired with an added path holding identical contents."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class ModeChange:
    """A permission change; renamed files are reported under ``new_path``."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted by path."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    renamed: tuple[Rename, ...]
    mode_changes: tuple[ModeChange, ...]

    @property
    def identical(self) -> bool:
        """True when both indexes describe the same files."""
        return not (
            self.added or self.removed or self.modified or self.renamed or self.mode_changes
        )


def validate_globs(ignore: Sequence[str]) -> tuple[str, ...]:
    """Return ``ignore`` as a tuple after checking every glob is well formed.

    Globs use ``/``-separated segments matched with ``fnmatch``; ``*`` never
    crosses ``/`` and a ``**`` segment matches any number of segments.
    """
    if isinstance(ignore, str) or not isinstance(ignore, Sequence):
        raise DigestIndexError("ignore must be a sequence of glob strings")
    for pattern in ignore:
        _check_path(pattern, "ignore glob")
    return tuple(ignore)


def is_ignored(path: str, ignore: Sequence[str]) -> bool:
    """True when ``path`` or one of its parent directories matches a glob.

    A glob without ``/`` matches a single segment at any depth, so ``build``
    ignores ``build/x`` and ``src/build/y``; a glob with ``/`` is anchored at
    the index root.
    """
    _check_path(path, "path")
    parts = path.split("/")
    for pattern in validate_globs(ignore):
        segments = pattern.split("/")
        if len(segments) == 1:
            segments = ["**", *segments]
        if any(_match_segments(segments, parts[:depth]) for depth in range(1, len(parts) + 1)):
            return True
    return False


def build_index(
    records: Iterable[Mapping[str, object]], ignore: Sequence[str] = ()
) -> DigestIndex:
    """Hash ``{"path", "content", "mode"}`` records into a ``DigestIndex``.

    ``content`` must be ``bytes``.  Every record is validated, including those
    whose path is then dropped by ``ignore``.
    """
    globs = validate_globs(ignore)
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise DigestIndexError("records must be an iterable of mappings")
    entries: list[IndexEntry] = []
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DigestIndexError(f"record {position} must be a mapping")
        if set(record) != RECORD_KEYS:
            raise DigestIndexError(f"record {position} must have exactly the keys content, mode, path")
        content = record["content"]
        if not isinstance(content, bytes):
            raise DigestIndexError(f"record {position} content must be bytes")
        entry = IndexEntry(
            path=record["path"],  # type: ignore[arg-type]
            sha256=hashlib.sha256(content).hexdigest(),
            size=len(content),
            mode=record["mode"],  # type: ignore[arg-type]
        )
        if not is_ignored(entry.path, globs):
            entries.append(entry)
    return DigestIndex.from_entries(entries)


def scan_tree(root: str | os.PathLike[str], ignore: Sequence[str] = ()) -> DigestIndex:
    """Hash every regular file under ``root`` into a ``DigestIndex``.

    A file is ``0o755`` when any execute bit is set, else ``0o644``.  Ignored
    directories are not descended into; symlinks and other non-regular files
    that are not ignored raise ``DigestIndexError``.
    """
    globs = validate_globs(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError("root must be an existing directory")
    entries: list[IndexEntry] = []
    for dirpath, dirnames, filenames in os.walk(base):
        current = Path(dirpath)
        kept = []
        for name in sorted(dirnames):
            rel = (current / name).relative_to(base).as_posix()
            if is_ignored(rel, globs):
                continue
            if (current / name).is_symlink():
                raise DigestIndexError(f"{rel!r} is a symlink")
            kept.append(name)
        dirnames[:] = kept
        for name in sorted(filenames):
            full = current / name
            rel = full.relative_to(base).as_posix()
            if is_ignored(rel, globs):
                continue
            info = full.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise DigestIndexError(f"{rel!r} is not a regular file")
            mode = 0o755 if info.st_mode & 0o111 else 0o644
            entries.append(IndexEntry(rel, _hash_file(full), info.st_size, mode))
    return DigestIndex.from_entries(entries)


def format_index(index: DigestIndex) -> str:
    """Render ``index`` as canonical text, one newline-terminated line per entry."""
    if not isinstance(index, DigestIndex):
        raise DigestIndexError("index must be a DigestIndex")
    return "".join(
        f"{entry.sha256} {entry.mode:o} {entry.size} {entry.path}\n" for entry in index.entries
    )


def parse_index(text: str) -> DigestIndex:
    """Parse canonical text from ``format_index``; anything else is rejected."""
    if not isinstance(text, str):
        raise DigestIndexError("index text must be a string")
    if text and not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    entries = []
    for number, line in enumerate(text.split("\n")[:-1], start=1):
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"line {number} is malformed")
        digest, mode, size, path = match.groups()
        entries.append(IndexEntry(path, digest, int(size), int(mode, 8)))
    return DigestIndex(tuple(entries))


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes, pairing removed and added paths into renames."""
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("old and new must be DigestIndex values")
    old_by_path = {entry.path: entry for entry in old.entries}
    new_by_path = {entry.path: entry for entry in new.entries}

    modified: list[str] = []
    mode_changes: list[ModeChange] = []
    for path in sorted(old_by_path.keys() & new_by_path.keys()):
        before, after = old_by_path[path], new_by_path[path]
        if before.sha256 != after.sha256:
            modified.append(path)
        if before.mode != after.mode:
            mode_changes.append(ModeChange(path, before.mode, after.mode))

    removed = sorted(old_by_path.keys() - new_by_path.keys())
    added = sorted(new_by_path.keys() - old_by_path.keys())
    added_by_digest: dict[str, list[str]] = {}
    for path in added:
        added_by_digest.setdefault(new_by_path[path].sha256, []).append(path)

    renamed: list[Rename] = []
    for path in removed:
        candidates = added_by_digest.get(old_by_path[path].sha256)
        if candidates:
            target = candidates.pop(0)
            renamed.append(Rename(path, target, old_by_path[path].sha256))
            before, after = old_by_path[path], new_by_path[target]
            if before.mode != after.mode:
                mode_changes.append(ModeChange(target, before.mode, after.mode))

    paired_old = {rename.old_path for rename in renamed}
    paired_new = {rename.new_path for rename in renamed}
    return IndexDiff(
        added=tuple(path for path in added if path not in paired_new),
        removed=tuple(path for path in removed if path not in paired_old),
        modified=tuple(modified),
        renamed=tuple(renamed),
        mode_changes=tuple(sorted(mode_changes, key=lambda change: change.path)),
    )


def _check_path(value: object, label: str) -> None:
    """Require a canonical relative POSIX path (also used for globs)."""
    if not isinstance(value, str) or not value:
        raise DigestIndexError(f"{label} must be a non-empty string")
    if len(value) > MAX_PATH_LENGTH:
        raise DigestIndexError(f"{label} exceeds {MAX_PATH_LENGTH} characters")
    if _FORBIDDEN_CHARS_RE.search(value):
        raise DigestIndexError(f"{label} {value!r} contains a control character or backslash")
    if any(part in ("", ".", "..") for part in value.split("/")):
        raise DigestIndexError(f"{label} {value!r} must be relative with no empty, '.' or '..' segments")


def _match_segments(pattern: Sequence[str], parts: Sequence[str]) -> bool:
    if not pattern:
        return not parts
    if pattern[0] == "**":
        return any(_match_segments(pattern[1:], parts[skip:]) for skip in range(len(parts) + 1))
    return bool(parts) and fnmatchcase(parts[0], pattern[0]) and _match_segments(pattern[1:], parts[1:])


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            while chunk := stream.read(_CHUNK_SIZE):
                digest.update(chunk)
    except OSError as exc:
        raise DigestIndexError("a file under root could not be read") from exc
    return digest.hexdigest()


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
