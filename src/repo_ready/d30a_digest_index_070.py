"""Canonical SHA-256 file indexes, index diffs, and mode checks (variant d30a-070).

``build_index`` walks a directory and records, for every regular file, its
POSIX-style relative path, the SHA-256 of its contents, and its permission
bits.  Files matching any ignore glob are skipped; symbolic links are not
followed and are not recorded.

``diff_indexes`` compares two indexes and reports added, removed, content
modified, and mode-changed paths.  A removed path and an added path with the
same SHA-256 and mode are paired as a rename, one-to-one, in sorted order.

``index_digest`` gives a single SHA-256 over the canonical text form of an
index, so two indexes are equal exactly when their digests are equal.

Everything is stdlib-only.  Invalid arguments raise ``DigestIndexError``
(a ``ValueError``).  Every result is sorted, so identical inputs always give
identical output.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "DigestEntry",
    "DigestIndex",
    "DigestIndexError",
    "IndexDiff",
    "RenamePair",
    "build_index",
    "check_modes",
    "diff_indexes",
    "index_digest",
]

MAX_MODE = 0o7777
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_CHUNK_SIZE = 1 << 16


class DigestIndexError(ValueError):
    """Raised for invalid arguments, records, or unreadable inputs."""


@dataclass(frozen=True)
class DigestEntry:
    """One indexed file: relative POSIX path, SHA-256 hex digest, permission bits."""

    path: str
    sha256: str
    mode: int

    def __post_init__(self) -> None:
        _check_path(self.path, "path")
        if not isinstance(self.sha256, str) or _SHA256_RE.fullmatch(self.sha256) is None:
            raise DigestIndexError("sha256 must be 64 lowercase hex characters")
        _check_mode(self.mode, "mode")


@dataclass(frozen=True)
class DigestIndex:
    """An immutable, path-sorted collection of ``DigestEntry`` with unique paths."""

    entries: tuple[DigestEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise DigestIndexError("entries must be a tuple of DigestEntry")
        for entry in self.entries:
            if not isinstance(entry, DigestEntry):
                raise DigestIndexError("entries must contain only DigestEntry values")
        ordered = tuple(sorted(self.entries, key=lambda e: e.path))
        seen: set[str] = set()
        for entry in ordered:
            if entry.path in seen:
                raise DigestIndexError(f"duplicate path in index: {entry.path!r}")
            seen.add(entry.path)
        # Normalise ordering so equal indexes compare equal.
        object.__setattr__(self, "entries", ordered)

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, Any]]) -> DigestIndex:
        """Build an index from mappings with ``path``, ``sha256`` and ``mode`` keys."""
        if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
            raise DigestIndexError("records must be an iterable of mappings")
        entries: list[DigestEntry] = []
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise DigestIndexError(f"record {index} is not a mapping")
            extra = set(record) - {"path", "sha256", "mode"}
            missing = {"path", "sha256", "mode"} - set(record)
            if missing:
                raise DigestIndexError(f"record {index} is missing {sorted(missing)}")
            if extra:
                raise DigestIndexError(f"record {index} has unknown keys {sorted(extra)}")
            entries.append(DigestEntry(record["path"], record["sha256"], record["mode"]))
        return cls(tuple(entries))

    def paths(self) -> tuple[str, ...]:
        """Sorted relative paths in this index."""
        return tuple(entry.path for entry in self.entries)

    def by_path(self) -> dict[str, DigestEntry]:
        """Mapping from path to entry."""
        return {entry.path: entry for entry in self.entries}


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path with identical content and mode."""

    old_path: str
    new_path: str
    sha256: str
    mode: int


@dataclass(frozen=True)
class IndexDiff:
    """Differences from an old index to a new index, every tuple sorted."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[str, ...] = ()
    renamed: tuple[RenamePair, ...] = ()

    @property
    def identical(self) -> bool:
        """True when the two indexes hold the same paths, contents and modes."""
        return not (
            self.added or self.removed or self.modified or self.mode_changed or self.renamed
        )


def build_index(
    root: str | os.PathLike[str],
    ignore: Iterable[str] = (),
) -> DigestIndex:
    """Hash every regular file under ``root`` that no ignore glob matches.

    A glob matches a path when it matches the full relative POSIX path, or,
    for globs with no ``/``, the file or directory basename.  Matching
    directories are pruned.  Symbolic links are skipped.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise DigestIndexError("root must be a path")
    root_path = Path(root)
    if not root_path.is_dir():
        raise DigestIndexError("root must be an existing directory")
    patterns = _check_globs(ignore)

    entries: list[DigestEntry] = []
    for dirpath, dirnames, filenames in os.walk(root_path, followlinks=False):
        current = Path(dirpath)
        kept_dirs = []
        for name in sorted(dirnames):
            full = current / name
            if full.is_symlink():
                continue
            rel = _relative(full, root_path)
            if not _ignored(rel, patterns):
                kept_dirs.append(name)
        dirnames[:] = kept_dirs

        for name in sorted(filenames):
            full = current / name
            if full.is_symlink() or not full.is_file():
                continue
            rel = _relative(full, root_path)
            if _ignored(rel, patterns):
                continue
            mode = stat.S_IMODE(full.stat().st_mode) & MAX_MODE
            entries.append(DigestEntry(rel, _sha256_file(full), mode))
    return DigestIndex(tuple(entries))


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes and pair renames of identical content and mode."""
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("old and new must be DigestIndex values")
    old_map = old.by_path()
    new_map = new.by_path()

    common = sorted(old_map.keys() & new_map.keys())
    modified = tuple(p for p in common if old_map[p].sha256 != new_map[p].sha256)
    mode_changed = tuple(p for p in common if old_map[p].mode != new_map[p].mode)

    removed_paths = sorted(old_map.keys() - new_map.keys())
    added_paths = sorted(new_map.keys() - old_map.keys())

    removed_by_key: dict[tuple[str, int], list[str]] = {}
    for path in removed_paths:
        entry = old_map[path]
        removed_by_key.setdefault((entry.sha256, entry.mode), []).append(path)
    added_by_key: dict[tuple[str, int], list[str]] = {}
    for path in added_paths:
        entry = new_map[path]
        added_by_key.setdefault((entry.sha256, entry.mode), []).append(path)

    renamed: list[RenamePair] = []
    paired_old: set[str] = set()
    paired_new: set[str] = set()
    for key in sorted(removed_by_key.keys() & added_by_key.keys()):
        for old_path, new_path in zip(removed_by_key[key], added_by_key[key]):
            renamed.append(RenamePair(old_path, new_path, key[0], key[1]))
            paired_old.add(old_path)
            paired_new.add(new_path)
    renamed.sort(key=lambda pair: (pair.old_path, pair.new_path))

    return IndexDiff(
        added=tuple(p for p in added_paths if p not in paired_new),
        removed=tuple(p for p in removed_paths if p not in paired_old),
        modified=modified,
        mode_changed=mode_changed,
        renamed=tuple(renamed),
    )


def check_modes(index: DigestIndex, allowed: Iterable[int]) -> tuple[DigestEntry, ...]:
    """Return the entries whose mode is not in ``allowed``, sorted by path."""
    if not isinstance(index, DigestIndex):
        raise DigestIndexError("index must be a DigestIndex")
    if isinstance(allowed, (str, bytes)) or not isinstance(allowed, Iterable):
        raise DigestIndexError("allowed must be an iterable of modes")
    modes = set()
    for mode in allowed:
        _check_mode(mode, "allowed mode")
        modes.add(mode)
    return tuple(entry for entry in index.entries if entry.mode not in modes)


def index_digest(index: DigestIndex) -> str:
    """SHA-256 hex digest of the canonical text form of ``index``.

    Each entry becomes one line, ``"<mode as %04o> <sha256> <path>\\n"``, in
    path order.  The empty index has a fixed, well-defined digest.
    """
    if not isinstance(index, DigestIndex):
        raise DigestIndexError("index must be a DigestIndex")
    text = "".join(
        f"{entry.mode:04o} {entry.sha256} {entry.path}\n" for entry in index.entries
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# helpers


def _check_path(value: object, label: str) -> None:
    if not isinstance(value, str):
        raise DigestIndexError(f"{label} must be a string")
    if not value or "\x00" in value or "\\" in value:
        raise DigestIndexError(f"{label} must be a non-empty POSIX path without NUL or backslash")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DigestIndexError(f"{label} must be valid UTF-8") from exc
    if value.startswith("/"):
        raise DigestIndexError(f"{label} must be relative: {value!r}")
    if any(part in ("", ".", "..") for part in value.split("/")):
        raise DigestIndexError(f"{label} must be a normalised relative path: {value!r}")


def _check_mode(value: object, label: str) -> None:
    if type(value) is not int:
        raise DigestIndexError(f"{label} must be an int")
    if not 0 <= value <= MAX_MODE:
        raise DigestIndexError(f"{label} must be between 0 and 0o7777")


def _check_globs(ignore: object) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise DigestIndexError("ignore must be an iterable of glob strings")
    patterns: list[str] = []
    for pattern in ignore:
        if not isinstance(pattern, str) or not pattern or "\x00" in pattern:
            raise DigestIndexError("each ignore glob must be a non-empty string")
        normalised = pattern.strip("/")
        if not normalised:
            raise DigestIndexError("ignore glob must not be only slashes")
        patterns.append(normalised)
    return tuple(patterns)


def _ignored(rel: str, patterns: tuple[str, ...]) -> bool:
    base = rel.rsplit("/", 1)[-1]
    for pattern in patterns:
        if fnmatch.fnmatchcase(rel, pattern):
            return True
        if "/" not in pattern and fnmatch.fnmatchcase(base, pattern):
            return True
    return False


def _relative(full: Path, root: Path) -> str:
    rel = full.relative_to(root).as_posix()
    _check_path(rel, "path")
    return rel


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()

