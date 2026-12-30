"""Build, serialise and diff canonical SHA-256 file indexes (variant d30b-040).

An index is a tuple of ``IndexEntry`` records sorted by path.  Each entry
holds a POSIX-style relative path, the lowercase hex SHA-256 digest of the
file contents, the permission bits (``0o000``-``0o777``) and the size in bytes.

- ``build_index`` walks a directory tree, skipping paths matched by ignore
  globs, and refuses symlinks and other non-regular files.
- ``format_index``/``parse_index`` convert to and from the canonical text form,
  one ``<sha256> <mode> <size> <path>`` line per entry, each ending in ``\\n``.
- ``mode_violations`` lists entries whose mode is not in an allowed set.
- ``diff_indexes`` reports added, removed, modified and mode-changed paths and
  pairs removed/added files with identical content as renames.

Every function validates its input strictly and raises ``DigestIndexError``
on malformed values.  Outputs are sorted so equal inputs give equal results.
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

MAX_MODE = 0o777
DEFAULT_ALLOWED_MODES = frozenset({0o644, 0o755})

_CHUNK_SIZE = 1 << 16
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_LINE_RE = re.compile(r"([0-9a-f]{64}) ([0-7]{3}) (0|[1-9][0-9]*) (.+)")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class DigestIndexError(ValueError):
    """Raised when an index, entry, path, pattern or root is invalid."""


@dataclass(frozen=True)
class IndexEntry:
    """One regular file in an index."""

    path: str
    sha256: str
    mode: int
    size: int

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.sha256, str) or not _DIGEST_RE.fullmatch(self.sha256):
            raise DigestIndexError(f"invalid sha256 for {self.path!r}")
        if not _is_int(self.mode) or not 0 <= self.mode <= MAX_MODE:
            raise DigestIndexError(f"invalid mode for {self.path!r}")
        if not _is_int(self.size) or self.size < 0:
            raise DigestIndexError(f"invalid size for {self.path!r}")


@dataclass(frozen=True)
class ModeChange:
    """A path whose permission bits differ between two indexes."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path with identical contents."""

    source: str
    target: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class IndexDiff:
    """Every difference between an old and a new index.

    Path tuples are sorted; ``mode_changed`` is sorted by path and ``renamed``
    by source path.  Renamed paths do not appear in ``added`` or ``removed``.
    """

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[ModeChange, ...]
    renamed: tuple[RenamePair, ...]

    @property
    def identical(self) -> bool:
        """True when both indexes describe the same files."""
        return not (
            self.added or self.removed or self.modified or self.mode_changed or self.renamed
        )


def is_ignored(path: str, patterns: Sequence[str]) -> bool:
    """Return True if ``path`` or any of its parent directories matches a glob.

    Patterns use ``fnmatch`` syntax matched case-sensitively against the whole
    relative path, so ``*`` also matches ``/``.
    """
    _validate_path(path)
    checked = _validate_patterns(patterns)
    parts = path.split("/")
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    return any(fnmatchcase(prefix, pattern) for prefix in prefixes for pattern in checked)


def build_index(root: str | Path, *, ignore: Sequence[str] = ()) -> tuple[IndexEntry, ...]:
    """Index every regular file below ``root`` not matched by ``ignore``."""
    if isinstance(root, bool) or not isinstance(root, (str, Path)) or str(root) == "":
        raise DigestIndexError("root must be a non-empty str or Path")
    patterns = _validate_patterns(ignore)
    base = Path(root)
    if base.is_symlink() or not base.is_dir():
        raise DigestIndexError("root must be an existing directory")
    entries: list[IndexEntry] = []
    _walk(base, "", patterns, entries)
    return tuple(sorted(entries, key=lambda entry: entry.path))


def format_index(entries: Iterable[IndexEntry]) -> str:
    """Serialise ``entries`` in canonical form, sorted by path."""
    ordered = _validate_entries(entries)
    return "".join(f"{e.sha256} {e.mode:03o} {e.size} {e.path}\n" for e in ordered)


def parse_index(text: str) -> tuple[IndexEntry, ...]:
    """Parse canonical index text; lines must be sorted, unique and newline-terminated."""
    if not isinstance(text, str):
        raise DigestIndexError("index text must be a str")
    if text == "":
        return ()
    if not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    entries: list[IndexEntry] = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"malformed record on line {number}")
        digest, mode, size, path = match.groups()
        entry = IndexEntry(path=path, sha256=digest, mode=int(mode, 8), size=int(size))
        if entries and entry.path <= entries[-1].path:
            raise DigestIndexError(f"unsorted or duplicate path on line {number}")
        entries.append(entry)
    return tuple(entries)


def mode_violations(
    entries: Iterable[IndexEntry], allowed: Iterable[int] = DEFAULT_ALLOWED_MODES
) -> tuple[IndexEntry, ...]:
    """Return the entries whose mode is not in ``allowed``, sorted by path."""
    ordered = _validate_entries(entries)
    if isinstance(allowed, (str, bytes)) or not isinstance(allowed, Iterable):
        raise DigestIndexError("allowed must be an iterable of modes")
    modes = list(allowed)
    if not modes or not all(_is_int(m) and 0 <= m <= MAX_MODE for m in modes):
        raise DigestIndexError("allowed must hold at least one mode in 0o000-0o777")
    allowed_set = frozenset(modes)
    return tuple(entry for entry in ordered if entry.mode not in allowed_set)


def diff_indexes(old: Iterable[IndexEntry], new: Iterable[IndexEntry]) -> IndexDiff:
    """Compare two indexes, pairing removed and added files with equal content.

    Candidates sharing a digest and size are paired in sorted path order;
    unpaired paths stay in ``removed``/``added``.
    """
    old_by_path = {entry.path: entry for entry in _validate_entries(old)}
    new_by_path = {entry.path: entry for entry in _validate_entries(new)}

    modified: list[str] = []
    mode_changed: list[ModeChange] = []
    for path in sorted(old_by_path.keys() & new_by_path.keys()):
        before, after = old_by_path[path], new_by_path[path]
        if (before.sha256, before.size) != (after.sha256, after.size):
            modified.append(path)
        if before.mode != after.mode:
            mode_changed.append(ModeChange(path, before.mode, after.mode))

    removed = [old_by_path[p] for p in sorted(old_by_path.keys() - new_by_path.keys())]
    added = [new_by_path[p] for p in sorted(new_by_path.keys() - old_by_path.keys())]
    unmatched: dict[tuple[str, int], list[IndexEntry]] = {}
    for entry in added:
        unmatched.setdefault((entry.sha256, entry.size), []).append(entry)

    renamed: list[RenamePair] = []
    paired_targets: set[str] = set()
    still_removed: list[str] = []
    for entry in removed:
        candidates = unmatched.get((entry.sha256, entry.size))
        if candidates:
            target = candidates.pop(0)
            paired_targets.add(target.path)
            renamed.append(RenamePair(entry.path, target.path, entry.mode, target.mode))
        else:
            still_removed.append(entry.path)

    return IndexDiff(
        added=tuple(e.path for e in added if e.path not in paired_targets),
        removed=tuple(still_removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )


def _walk(directory: Path, prefix: str, patterns: tuple[str, ...], out: list[IndexEntry]) -> None:
    with os.scandir(directory) as scan:
        children = sorted(scan, key=lambda child: child.name)
    for child in children:
        relative = f"{prefix}{child.name}"
        _validate_path(relative)
        if patterns and is_ignored(relative, patterns):
            continue
        if child.is_symlink():
            raise DigestIndexError(f"symlinks are not supported: {relative!r}")
        if child.is_dir(follow_symlinks=False):
            _walk(Path(child.path), f"{relative}/", patterns, out)
        elif child.is_file(follow_symlinks=False):
            out.append(_hash_file(Path(child.path), relative))
        else:
            raise DigestIndexError(f"not a regular file: {relative!r}")


def _hash_file(path: Path, relative: str) -> IndexEntry:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    mode = stat.S_IMODE(path.lstat().st_mode) & MAX_MODE
    return IndexEntry(path=relative, sha256=digest.hexdigest(), mode=mode, size=size)


def _validate_entries(entries: Iterable[IndexEntry]) -> list[IndexEntry]:
    if isinstance(entries, (str, bytes)) or not isinstance(entries, Iterable):
        raise DigestIndexError("entries must be an iterable of IndexEntry")
    items = list(entries)
    if not all(isinstance(entry, IndexEntry) for entry in items):
        raise DigestIndexError("entries must be an iterable of IndexEntry")
    items.sort(key=lambda entry: entry.path)
    for previous, current in zip(items, items[1:]):
        if previous.path == current.path:
            raise DigestIndexError(f"duplicate path {current.path!r}")
    return items


def _validate_patterns(patterns: Sequence[str]) -> tuple[str, ...]:
    if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence):
        raise DigestIndexError("ignore patterns must be a sequence of str")
    for pattern in patterns:
        if (
            not isinstance(pattern, str)
            or not pattern.strip()
            or pattern != pattern.strip()
            or pattern.startswith("/")
            or _CONTROL_RE.search(pattern)
        ):
            raise DigestIndexError(f"invalid ignore pattern {pattern!r}")
    return tuple(patterns)


def _validate_path(path: str) -> None:
    if not isinstance(path, str) or path == "":
        raise DigestIndexError("path must be a non-empty str")
    if path.startswith("/") or "\\" in path or _CONTROL_RE.search(path):
        raise DigestIndexError(f"invalid path {path!r}")
    if any(part in ("", ".", "..") or part != part.strip() for part in path.split("/")):
        raise DigestIndexError(f"invalid path {path!r}")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
