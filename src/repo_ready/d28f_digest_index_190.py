"""Digest index: build and diff canonical SHA-256 file indexes (variant d28f-190).

An index records, for every regular file below a root directory, its
repository-relative POSIX path, SHA-256 digest, size in bytes and permission
bits.  Entries are always kept sorted by path so equal trees produce
byte-identical canonical JSON regardless of filesystem iteration order.

``build_index`` walks a directory, skipping paths matched by ignore globs and
never following symlinks.  ``index_from_records`` rebuilds an index from
JSON-style records with strict validation, and ``diff_indexes`` compares two
indexes, reporting added, removed, modified and mode-changed paths and pairing
removed/added files with identical content as renames.

Ignore globs use :func:`fnmatch.fnmatchcase` against the relative path and
each of its ancestor directories, so ``build`` ignores a whole directory and
``*.pyc`` ignores matching files at any depth (``*`` also matches ``/``).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_RECORD_KEYS = frozenset({"path", "sha256", "size", "mode"})
_MAX_MODE = 0o7777
_CHUNK_SIZE = 1 << 16


class DigestIndexError(ValueError):
    """Raised when an index, record, path or ignore glob is invalid."""


@dataclass(frozen=True, order=True)
class IndexEntry:
    """One indexed file; ordering compares ``path`` first."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.sha256, str) or not _DIGEST_RE.match(self.sha256):
            raise DigestIndexError(f"{self.path}: sha256 must be 64 lowercase hex characters")
        if not _is_int(self.size) or self.size < 0:
            raise DigestIndexError(f"{self.path}: size must be a non-negative integer")
        if not _is_int(self.mode) or not 0 <= self.mode <= _MAX_MODE:
            raise DigestIndexError(f"{self.path}: mode must be an integer in 0..0o7777")

    def to_record(self) -> dict[str, object]:
        return {"path": self.path, "sha256": self.sha256, "size": self.size, "mode": self.mode}


@dataclass(frozen=True)
class DigestIndex:
    """An immutable set of entries, sorted by path with unique paths."""

    entries: tuple[IndexEntry, ...] = ()

    def __post_init__(self) -> None:
        entries = tuple(self.entries)
        for entry in entries:
            if not isinstance(entry, IndexEntry):
                raise DigestIndexError("index entries must be IndexEntry instances")
        entries = tuple(sorted(entries))
        for previous, current in zip(entries, entries[1:]):
            if previous.path == current.path:
                raise DigestIndexError(f"duplicate path in index: {current.path}")
        object.__setattr__(self, "entries", entries)

    def paths(self) -> tuple[str, ...]:
        return tuple(entry.path for entry in self.entries)

    def get(self, path: str) -> IndexEntry | None:
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None

    def to_records(self) -> list[dict[str, object]]:
        return [entry.to_record() for entry in self.entries]

    def to_json(self) -> str:
        """Return canonical JSON: sorted keys, compact separators, sorted entries."""
        return json.dumps(self.to_records(), sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class ModeChange:
    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class Rename:
    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted by path."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[ModeChange, ...] = ()
    renamed: tuple[Rename, ...] = ()

    @property
    def is_clean(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def is_ignored(path: str, ignore: Sequence[str]) -> bool:
    """Return True when ``path`` or any ancestor directory matches a glob."""
    _validate_path(path)
    patterns = _validate_globs(ignore)
    return _matches(path, patterns)


def build_index(root: str | os.PathLike[str], *, ignore: Sequence[str] = ()) -> DigestIndex:
    """Hash every regular file under ``root`` that no ignore glob matches.

    Symlinks and other non-regular files are skipped.  Raises
    ``DigestIndexError`` when ``root`` is not a directory or a glob is invalid.
    """
    patterns = _validate_globs(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"index root is not a directory: {base}")

    entries: list[IndexEntry] = []
    for dirpath, dirnames, filenames in os.walk(base):
        rel_dir = Path(dirpath).relative_to(base).as_posix()
        prefix = "" if rel_dir == "." else rel_dir + "/"
        dirnames[:] = sorted(
            name
            for name in dirnames
            if not os.path.islink(os.path.join(dirpath, name))
            and not _matches(prefix + name, patterns)
        )
        for name in sorted(filenames):
            relpath = prefix + name
            if _matches(relpath, patterns):
                continue
            full = os.path.join(dirpath, name)
            info = os.lstat(full)
            if not stat.S_ISREG(info.st_mode):
                continue
            entries.append(
                IndexEntry(
                    path=relpath,
                    sha256=_hash_file(full),
                    size=info.st_size,
                    mode=stat.S_IMODE(info.st_mode),
                )
            )
    return DigestIndex(tuple(entries))


def index_from_records(records: Iterable[Mapping[str, object]]) -> DigestIndex:
    """Build an index from ``{"path", "sha256", "size", "mode"}`` records.

    Records must be mappings with exactly those keys; anything else raises
    ``DigestIndexError`` naming the record position.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise DigestIndexError("records must be an iterable of mappings")
    entries: list[IndexEntry] = []
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DigestIndexError(f"record {position}: must be a mapping")
        keys = set(record)
        if keys != _RECORD_KEYS:
            missing = sorted(_RECORD_KEYS - keys, key=str)
            extra = sorted(keys - _RECORD_KEYS, key=str)
            raise DigestIndexError(f"record {position}: missing keys {missing}, unexpected keys {extra}")
        try:
            entries.append(
                IndexEntry(
                    path=record["path"],  # type: ignore[arg-type]
                    sha256=record["sha256"],  # type: ignore[arg-type]
                    size=record["size"],  # type: ignore[arg-type]
                    mode=record["mode"],  # type: ignore[arg-type]
                )
            )
        except DigestIndexError as exc:
            raise DigestIndexError(f"record {position}: {exc}") from None
    return DigestIndex(tuple(entries))


def diff_indexes(old: DigestIndex, new: DigestIndex, *, check_mode: bool = True) -> IndexDiff:
    """Compare ``old`` to ``new``.

    A removed path and an added path with the same digest are reported as a
    rename instead.  When several candidates share a digest they are paired in
    sorted path order; leftovers stay added or removed.  Mode changes are
    reported only when ``check_mode`` is true and only for paths present in
    both indexes.
    """
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("diff_indexes expects two DigestIndex instances")
    if not isinstance(check_mode, bool):
        raise DigestIndexError("check_mode must be a bool")

    old_by_path = {entry.path: entry for entry in old.entries}
    new_by_path = {entry.path: entry for entry in new.entries}

    modified: list[str] = []
    mode_changed: list[ModeChange] = []
    for path in sorted(old_by_path.keys() & new_by_path.keys()):
        before, after = old_by_path[path], new_by_path[path]
        if before.sha256 != after.sha256 or before.size != after.size:
            modified.append(path)
        if check_mode and before.mode != after.mode:
            mode_changed.append(ModeChange(path, before.mode, after.mode))

    removed = sorted(old_by_path.keys() - new_by_path.keys())
    added = sorted(new_by_path.keys() - old_by_path.keys())

    added_by_digest: dict[str, list[str]] = {}
    for path in added:
        added_by_digest.setdefault(new_by_path[path].sha256, []).append(path)

    renamed: list[Rename] = []
    paired: set[str] = set()
    for path in removed:
        candidates = added_by_digest.get(old_by_path[path].sha256)
        if candidates:
            new_path = candidates.pop(0)
            renamed.append(Rename(path, new_path, old_by_path[path].sha256))
            paired.update((path, new_path))

    return IndexDiff(
        added=tuple(path for path in added if path not in paired),
        removed=tuple(path for path in removed if path not in paired),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )


def _hash_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _matches(path: str, patterns: tuple[str, ...]) -> bool:
    parts = path.split("/")
    candidates = ["/".join(parts[: index + 1]) for index in range(len(parts))]
    return any(fnmatchcase(candidate, pattern) for candidate in candidates for pattern in patterns)


def _validate_globs(ignore: Sequence[str]) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)):
        raise DigestIndexError("ignore must be a sequence of glob strings, not a single string")
    patterns = tuple(ignore)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip():
            raise DigestIndexError("ignore globs must be non-empty strings")
    return patterns


def _validate_path(path: object) -> None:
    if not isinstance(path, str) or not path:
        raise DigestIndexError("path must be a non-empty string")
    if "\\" in path or "\x00" in path:
        raise DigestIndexError(f"path contains a forbidden character: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"path must be normalized: {path}")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
