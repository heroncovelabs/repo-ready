"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

Variant d29a-030 of the digest index utility.  Standard library only.

``build_index`` walks a directory tree and records, for every regular file, its
POSIX-style path relative to the root, the SHA-256 of its contents, and a
normalized mode (``0o755`` when the owner-execute bit is set, else ``0o644``,
matching git's canonical file modes).  Symbolic links are not followed and are
not recorded.  Paths matching any ignore glob are left out; a glob without a
``/`` is matched against both the relative path and the basename, and a
directory matching a glob is pruned with everything below it.

``diff_indexes`` compares two indexes and reports added, removed, modified
(content changed), and mode-changed paths.  Removed and added paths that share
both digest and mode are paired as renames, in sorted order, so the result is
deterministic.

``to_canonical_text`` / ``parse_canonical_text`` round-trip an index through a
line-based text form (``<mode-octal> <sha256> <path>`` per line, sorted by
path); ``index_digest`` is the SHA-256 of that text.

Errors: a wrong argument type raises ``TypeError``; a well-typed but invalid
value (bad path, bad digest, unsupported mode, malformed line, duplicate path)
raises ``DigestIndexError``, which subclasses ``ValueError``.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

__all__ = [
    "DigestIndex",
    "DigestIndexError",
    "FileEntry",
    "IndexDiff",
    "RenamePair",
    "build_index",
    "diff_indexes",
    "index_digest",
    "parse_canonical_text",
    "to_canonical_text",
]

MODE_REGULAR = 0o644
MODE_EXECUTABLE = 0o755
VALID_MODES = (MODE_REGULAR, MODE_EXECUTABLE)

_HEX_DIGITS = frozenset("0123456789abcdef")
_CHUNK_SIZE = 1 << 16


class DigestIndexError(ValueError):
    """Raised when a value is well-typed but invalid for the digest index."""


@dataclass(frozen=True)
class FileEntry:
    """One regular file: POSIX relative path, lowercase SHA-256 hex, normalized mode."""

    path: str
    sha256: str
    mode: int = MODE_REGULAR

    def __post_init__(self) -> None:
        _check_path(self.path)
        _check_digest(self.sha256)
        _check_mode(self.mode)


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path with identical digest and mode."""

    old_path: str
    new_path: str
    sha256: str
    mode: int


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; all tuples are sorted."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[str, ...]
    renames: tuple[RenamePair, ...]

    @property
    def identical(self) -> bool:
        """True when the two indexes hold the same files with the same digests and modes."""
        return not (self.added or self.removed or self.modified or self.mode_changed)


@dataclass(frozen=True)
class DigestIndex:
    """An immutable, path-sorted collection of ``FileEntry`` with unique paths."""

    entries: tuple[FileEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, (tuple, list)):
            raise TypeError("entries must be a tuple or list of FileEntry")
        for entry in self.entries:
            if not isinstance(entry, FileEntry):
                raise TypeError("every entry must be a FileEntry")
        ordered = tuple(sorted(self.entries, key=lambda e: e.path))
        _check_unique(ordered)
        object.__setattr__(self, "entries", ordered)

    def __len__(self) -> int:
        return len(self.entries)

    def paths(self) -> tuple[str, ...]:
        """Sorted relative paths in this index."""
        return tuple(entry.path for entry in self.entries)

    def get(self, path: str) -> FileEntry | None:
        """Return the entry for ``path`` or ``None`` when it is absent."""
        _check_path(path)
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None


# ---------------------------------------------------------------------------
# validation helpers


def _check_path(path: object) -> None:
    if not isinstance(path, str):
        raise TypeError("path must be a str")
    if not path or "\\" in path or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in path):
        raise DigestIndexError(f"invalid path: {path!r}")
    if path.startswith("/") or path.endswith("/"):
        raise DigestIndexError(f"path must be relative without trailing slash: {path!r}")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise DigestIndexError(f"path has empty, '.', or '..' component: {path!r}")


def _check_digest(digest: object) -> None:
    if not isinstance(digest, str):
        raise TypeError("sha256 must be a str")
    if len(digest) != 64 or not set(digest) <= _HEX_DIGITS:
        raise DigestIndexError("sha256 must be 64 lowercase hex characters")


def _check_mode(mode: object) -> None:
    if isinstance(mode, bool) or not isinstance(mode, int):
        raise TypeError("mode must be an int")
    if mode not in VALID_MODES:
        raise DigestIndexError(f"unsupported mode: {mode!r}")


def _check_unique(entries: Sequence[FileEntry]) -> None:
    seen: set[str] = set()
    for entry in entries:
        if entry.path in seen:
            raise DigestIndexError(f"duplicate path: {entry.path!r}")
        seen.add(entry.path)


def _check_index(value: object, name: str) -> DigestIndex:
    if not isinstance(value, DigestIndex):
        raise TypeError(f"{name} must be a DigestIndex")
    return value


def _check_globs(ignore: object) -> tuple[str, ...]:
    if ignore is None:
        return ()
    if not isinstance(ignore, (tuple, list)):
        raise TypeError("ignore must be a tuple or list of str or None")
    globs: list[str] = []
    for pattern in ignore:
        if not isinstance(pattern, str):
            raise TypeError("every ignore glob must be a str")
        if not pattern or "\x00" in pattern:
            raise DigestIndexError(f"invalid ignore glob: {pattern!r}")
        globs.append(pattern)
    return tuple(globs)


def _ignored(relpath: str, basename: str, globs: tuple[str, ...]) -> bool:
    for pattern in globs:
        if fnmatchcase(relpath, pattern):
            return True
        if "/" not in pattern and fnmatchcase(basename, pattern):
            return True
    return False


# ---------------------------------------------------------------------------
# building


def _hash_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: object, *, ignore: Sequence[str] | None = None) -> DigestIndex:
    """Index every regular file under ``root``.

    ``root`` must be a ``str`` or path-like naming an existing directory.
    ``ignore`` is an optional tuple or list of fnmatch-style globs.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError("root must be a str or path-like")
    root_path = Path(root)
    if not root_path.is_dir():
        raise DigestIndexError(f"root is not an existing directory: {str(root)!r}")
    globs = _check_globs(ignore)

    entries: list[FileEntry] = []
    for dirpath, dirnames, filenames in os.walk(root_path, followlinks=False):
        current = Path(dirpath)
        kept_dirs = []
        for name in sorted(dirnames):
            rel = (current / name).relative_to(root_path).as_posix()
            if not _ignored(rel, name, globs):
                kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            full = current / name
            rel = full.relative_to(root_path).as_posix()
            if _ignored(rel, name, globs):
                continue
            st = os.lstat(full)
            if not stat.S_ISREG(st.st_mode):
                continue
            mode = MODE_EXECUTABLE if st.st_mode & stat.S_IXUSR else MODE_REGULAR
            entries.append(FileEntry(rel, _hash_file(str(full)), mode))
    return DigestIndex(tuple(entries))


# ---------------------------------------------------------------------------
# diffing


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes; ``old`` is the baseline and ``new`` the candidate."""
    _check_index(old, "old")
    _check_index(new, "new")
    old_map = {e.path: e for e in old.entries}
    new_map = {e.path: e for e in new.entries}

    shared = sorted(old_map.keys() & new_map.keys())
    modified = tuple(p for p in shared if old_map[p].sha256 != new_map[p].sha256)
    mode_changed = tuple(
        p
        for p in shared
        if old_map[p].sha256 == new_map[p].sha256 and old_map[p].mode != new_map[p].mode
    )

    removed_candidates = sorted(old_map.keys() - new_map.keys())
    added_candidates = sorted(new_map.keys() - old_map.keys())

    # Pair renames in sorted order per (sha256, mode) bucket.
    removed_by_key: dict[tuple[str, int], list[str]] = {}
    for path in removed_candidates:
        entry = old_map[path]
        removed_by_key.setdefault((entry.sha256, entry.mode), []).append(path)
    renames: list[RenamePair] = []
    paired_new: set[str] = set()
    for path in added_candidates:
        entry = new_map[path]
        bucket = removed_by_key.get((entry.sha256, entry.mode))
        if bucket:
            old_path = bucket.pop(0)
            renames.append(RenamePair(old_path, path, entry.sha256, entry.mode))
            paired_new.add(path)
    paired_old = {r.old_path for r in renames}

    return IndexDiff(
        added=tuple(p for p in added_candidates if p not in paired_new),
        removed=tuple(p for p in removed_candidates if p not in paired_old),
        modified=modified,
        mode_changed=mode_changed,
        renames=tuple(sorted(renames, key=lambda r: (r.old_path, r.new_path))),
    )


# ---------------------------------------------------------------------------
# canonical text


_LINE_RE = re.compile(r"([0-7]{3,4}) ([0-9a-f]{64}) (.+)")


def to_canonical_text(index: DigestIndex) -> str:
    """Render ``index`` as ``<mode-octal> <sha256> <path>`` lines sorted by path."""
    _check_index(index, "index")
    return "".join(f"{e.mode:o} {e.sha256} {e.path}\n" for e in index.entries)


def parse_canonical_text(text: object) -> DigestIndex:
    """Parse text produced by ``to_canonical_text``; blank text is an empty index."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    entries: list[FileEntry] = []
    for number, line in enumerate(text.splitlines(), start=1):
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"malformed record on line {number}")
        try:
            mode = int(match.group(1), 8)
        except ValueError as exc:  # pragma: no cover - regex guarantees octal
            raise DigestIndexError(f"malformed mode on line {number}") from exc
        entries.append(FileEntry(match.group(3), match.group(2), mode))
    return DigestIndex(tuple(entries))


def index_digest(index: DigestIndex) -> str:
    """SHA-256 hex digest of the canonical text of ``index``."""
    return hashlib.sha256(to_canonical_text(index).encode("utf-8")).hexdigest()
