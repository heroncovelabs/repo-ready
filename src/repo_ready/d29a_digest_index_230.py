"""Build canonical SHA-256 file indexes and diff them.

``build_index`` walks a directory and returns one ``FileRecord`` per regular
file (sorted by POSIX relative path), skipping paths matched by any ignore glob.
``index_digest`` gives a canonical SHA-256 over an index, so identical trees
always yield identical digests.  ``diff_indexes`` compares two indexes and
reports added, removed, content-changed, mode-changed and renamed files; a
rename is an added and a removed file with the same SHA-256 and size, paired
one-to-one in sorted order.

Invalid records, paths, globs or roots raise ``DigestError`` (a ``ValueError``)
whose message describes the problem without echoing file contents.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_MAX_MODE = 0o7777


class DigestError(ValueError):
    """Raised for invalid roots, globs, paths, or malformed records."""


@dataclass(frozen=True)
class FileRecord:
    """One regular file: POSIX relative ``path``, content ``sha256``, ``size`` in bytes and permission ``mode`` bits."""

    path: str
    sha256: str
    size: int
    mode: int


@dataclass(frozen=True)
class RenamePair:
    """A file that moved from ``old`` to ``new`` with identical content."""

    old: str
    new: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted by path."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    changed: tuple[str, ...] = ()
    mode_changed: tuple[str, ...] = ()
    renamed: tuple[RenamePair, ...] = field(default_factory=tuple)

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.changed or self.mode_changed or self.renamed)


def _validate_path(path: object) -> str:
    if not isinstance(path, str):
        raise DigestError("path must be a str")
    if not path or path.startswith("/") or "\\" in path or "\x00" in path:
        raise DigestError("path must be a non-empty relative POSIX path")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise DigestError("path must not contain empty, '.' or '..' segments")
    return path


def _validate_record(record: object) -> FileRecord:
    if not isinstance(record, FileRecord):
        raise DigestError("records must be FileRecord instances")
    _validate_path(record.path)
    if not isinstance(record.sha256, str) or not _SHA256_RE.fullmatch(record.sha256):
        raise DigestError(f"invalid sha256 for {record.path!r}: expected 64 lowercase hex digits")
    if isinstance(record.size, bool) or not isinstance(record.size, int) or record.size < 0:
        raise DigestError(f"invalid size for {record.path!r}: must be a non-negative int")
    if isinstance(record.mode, bool) or not isinstance(record.mode, int) or not 0 <= record.mode <= _MAX_MODE:
        raise DigestError(f"invalid mode for {record.path!r}: must be an int in 0..0o7777")
    return record


def _index_by_path(records: Iterable[FileRecord]) -> dict[str, FileRecord]:
    result: dict[str, FileRecord] = {}
    for record in records:
        _validate_record(record)
        if record.path in result:
            raise DigestError(f"duplicate path in index: {record.path!r}")
        result[record.path] = record
    return result


def _validate_globs(ignore: Sequence[str]) -> tuple[str, ...]:
    if isinstance(ignore, str):
        raise DigestError("ignore must be a sequence of glob strings, not a str")
    globs = tuple(ignore)
    for glob in globs:
        if not isinstance(glob, str) or not glob.strip():
            raise DigestError("ignore globs must be non-empty strings")
    return globs


def _is_ignored(rel: str, globs: tuple[str, ...]) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatchcase(rel, g) or fnmatch.fnmatchcase(name, g) for g in globs)


def hash_file(path: str | os.PathLike[str]) -> tuple[str, int]:
    """Return ``(sha256_hex, size)`` for the file at ``path``."""
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def build_index(root: str | os.PathLike[str], ignore: Sequence[str] = ()) -> tuple[FileRecord, ...]:
    """Index every regular file under ``root`` that no ``ignore`` glob matches.

    Globs are matched case-sensitively against the full relative path and the
    basename.  Symlinks are not followed and are not indexed.
    """
    globs = _validate_globs(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestError("root must be an existing directory")
    records: list[FileRecord] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames.sort()
        for filename in sorted(filenames):
            full = Path(dirpath) / filename
            if full.is_symlink() or not full.is_file():
                continue
            rel = full.relative_to(base).as_posix()
            if _is_ignored(rel, globs):
                continue
            sha, size = hash_file(full)
            records.append(FileRecord(rel, sha, size, full.stat().st_mode & _MAX_MODE))
    records.sort(key=lambda r: r.path)
    return tuple(records)


def canonical_json(records: Iterable[FileRecord]) -> str:
    """Serialise an index as sorted, compact JSON with one object per file."""
    ordered = sorted((_validate_record(r) for r in records), key=lambda r: r.path)
    _index_by_path(ordered)
    return json.dumps(
        [{"path": r.path, "sha256": r.sha256, "size": r.size, "mode": r.mode} for r in ordered],
        separators=(",", ":"),
        sort_keys=True,
    )


def index_digest(records: Iterable[FileRecord]) -> str:
    """Return the SHA-256 hex digest of the canonical JSON form of an index."""
    return hashlib.sha256(canonical_json(records).encode("utf-8")).hexdigest()


def diff_indexes(old: Iterable[FileRecord], new: Iterable[FileRecord]) -> IndexDiff:
    """Compare two indexes by path, then pair renames by identical sha256 and size."""
    a = _index_by_path(old)
    b = _index_by_path(new)
    added = sorted(set(b) - set(a))
    removed = sorted(set(a) - set(b))
    changed: list[str] = []
    mode_changed: list[str] = []
    for path in sorted(set(a) & set(b)):
        ra, rb = a[path], b[path]
        if ra.sha256 != rb.sha256 or ra.size != rb.size:
            changed.append(path)
        if ra.mode != rb.mode:
            mode_changed.append(path)

    pool: dict[tuple[str, int], list[str]] = {}
    for path in removed:
        pool.setdefault((a[path].sha256, a[path].size), []).append(path)
    renamed: list[RenamePair] = []
    paired_new: set[str] = set()
    for path in added:
        candidates = pool.get((b[path].sha256, b[path].size))
        if candidates:
            old_path = candidates.pop(0)
            renamed.append(RenamePair(old_path, path))
            paired_new.add(path)
    paired_old = {p.old for p in renamed}
    return IndexDiff(
        added=tuple(p for p in added if p not in paired_new),
        removed=tuple(p for p in removed if p not in paired_old),
        changed=tuple(changed),
        mode_changed=tuple(mode_changed),
        renamed=tuple(sorted(renamed, key=lambda p: (p.new, p.old))),
    )
