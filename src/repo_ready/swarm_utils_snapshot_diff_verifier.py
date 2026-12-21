"""Verify that two file-hash snapshots agree outside a job's allowed paths.

A snapshot maps repository-relative POSIX paths to hex content digests, for
example a public repo or private repo checkout hashed before and after a
Graded job.  :func:`verify_snapshots` compares two snapshots and reports every
file that was added, removed or modified outside ``allowed_paths``; changes
inside ``allowed_paths`` are listed separately and never count as violations.

Allowed path entries grant their whole subtree (``src/pkg`` covers
``src/pkg/a.py``) and may use :mod:`fnmatch` patterns matched one segment at a
time, so ``*``, ``?`` and ``[...]`` never cross ``/``.  ``"."`` is the
repository root and allows everything.  :func:`snapshot_directory` builds a
snapshot from a directory on disk.  All results are sorted by path, so the
same inputs always produce the same verdict and report.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath, PureWindowsPath

ADDED = "added"
REMOVED = "removed"
MODIFIED = "modified"

_ROOT = "."
_HEX_DIGITS = frozenset("0123456789abcdef")
_CHUNK_SIZE = 1 << 16


class SnapshotDiffError(ValueError):
    """Raised for malformed snapshots, paths or arguments."""


class SnapshotMismatchError(SnapshotDiffError):
    """Raised by :func:`assert_snapshots_agree` when violations exist."""

    def __init__(self, verdict: SnapshotVerdict) -> None:
        self.verdict = verdict
        super().__init__(verdict.render())


@dataclass(frozen=True, order=True)
class FileChange:
    """One path whose digest differs between the two snapshots.

    ``kind`` is ``"added"``, ``"removed"`` or ``"modified"``; ``before`` or
    ``after`` is ``None`` when the path is missing from that snapshot.
    """

    path: str
    kind: str
    before: str | None
    after: str | None

    def describe(self) -> str:
        return f"{self.kind} {self.path}"


@dataclass(frozen=True)
class SnapshotVerdict:
    """Outcome of comparing two snapshots.

    ``violations`` are changes outside the allowed paths, ``allowed_changes``
    are changes inside them and ``unchanged_checked`` counts the paths outside
    the allowed paths whose digests agree in both snapshots.
    """

    violations: tuple[FileChange, ...]
    allowed_changes: tuple[FileChange, ...]
    unchanged_checked: int

    @property
    def ok(self) -> bool:
        return not self.violations

    def render(self) -> str:
        """Return a deterministic plain-text report of the verdict."""
        status = "PASS" if self.ok else "FAIL"
        lines = [
            f"Graded snapshot check: {status}",
            f"unchanged files checked: {self.unchanged_checked}",
            f"allowed changes: {len(self.allowed_changes)}",
            f"violations: {len(self.violations)}",
        ]
        lines.extend(f"  {change.describe()}" for change in self.violations)
        return "\n".join(lines)


def normalize_path(path: str) -> str:
    """Return ``path`` as a normalized repository-relative POSIX path.

    Backslashes become ``/``, ``.`` and empty components are dropped and the
    repository root is returned as ``"."``.  Raises :class:`SnapshotDiffError`
    for non-strings, empty strings, absolute paths and ``..`` components.
    """
    if not isinstance(path, str):
        raise SnapshotDiffError(f"path must be a string, got {type(path).__name__}")
    text = path.strip().replace("\\", "/")
    if not text:
        raise SnapshotDiffError("path must be a non-empty string")
    if PurePosixPath(text).is_absolute() or PureWindowsPath(text).drive:
        raise SnapshotDiffError(f"path must be repository-relative: {path!r}")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise SnapshotDiffError(f"path must not escape the repository: {path!r}")
    return "/".join(parts) or _ROOT


def normalize_snapshot(snapshot: Mapping[str, str]) -> dict[str, str]:
    """Return a validated copy of ``snapshot`` with normalized keys.

    Paths are normalized with :func:`normalize_path` and digests are lowercased.
    Raises :class:`SnapshotDiffError` for non-mappings, the root path, empty or
    non-hex digests and two spellings of one path with different digests.
    """
    if not isinstance(snapshot, Mapping):
        raise SnapshotDiffError(
            f"snapshot must be a mapping, got {type(snapshot).__name__}"
        )
    normalized: dict[str, str] = {}
    for raw_path, raw_digest in snapshot.items():
        path = normalize_path(raw_path)
        if path == _ROOT:
            raise SnapshotDiffError("snapshot paths must name files, not the root")
        digest = _normalize_digest(path, raw_digest)
        if normalized.get(path, digest) != digest:
            raise SnapshotDiffError(f"conflicting digests for path {path!r}")
        normalized[path] = digest
    return normalized


def is_allowed(path: str, allowed_paths: Iterable[str]) -> bool:
    """Return whether ``path`` lies inside any entry of ``allowed_paths``."""
    parts = _segments(normalize_path(path))
    return any(_covers(entry, parts) for entry in _normalize_allowed(allowed_paths))


def diff_snapshots(
    before: Mapping[str, str], after: Mapping[str, str]
) -> tuple[FileChange, ...]:
    """Return every added, removed or modified path, sorted by path."""
    old = normalize_snapshot(before)
    new = normalize_snapshot(after)
    changes = []
    for path in sorted(old.keys() | new.keys()):
        old_digest = old.get(path)
        new_digest = new.get(path)
        if old_digest == new_digest:
            continue
        if old_digest is None:
            kind = ADDED
        elif new_digest is None:
            kind = REMOVED
        else:
            kind = MODIFIED
        changes.append(FileChange(path, kind, old_digest, new_digest))
    return tuple(changes)


def verify_snapshots(
    before: Mapping[str, str],
    after: Mapping[str, str],
    allowed_paths: Iterable[str] = (),
) -> SnapshotVerdict:
    """Compare two snapshots, treating changes in ``allowed_paths`` as permitted."""
    entries = _normalize_allowed(allowed_paths)
    old = normalize_snapshot(before)
    new = normalize_snapshot(after)
    violations: list[FileChange] = []
    allowed_changes: list[FileChange] = []
    for change in diff_snapshots(old, new):
        parts = _segments(change.path)
        if any(_covers(entry, parts) for entry in entries):
            allowed_changes.append(change)
        else:
            violations.append(change)
    unchanged_checked = sum(
        1
        for path, digest in old.items()
        if new.get(path) == digest
        and not any(_covers(entry, _segments(path)) for entry in entries)
    )
    return SnapshotVerdict(tuple(violations), tuple(allowed_changes), unchanged_checked)


def assert_snapshots_agree(
    before: Mapping[str, str],
    after: Mapping[str, str],
    allowed_paths: Iterable[str] = (),
) -> SnapshotVerdict:
    """Return the verdict, raising :class:`SnapshotMismatchError` on violations."""
    verdict = verify_snapshots(before, after, allowed_paths)
    if not verdict.ok:
        raise SnapshotMismatchError(verdict)
    return verdict


def snapshot_directory(
    root: str | os.PathLike[str],
    *,
    algorithm: str = "sha256",
    exclude: Iterable[str] = (),
) -> dict[str, str]:
    """Hash every regular file under ``root`` into a snapshot.

    Paths are relative to ``root`` and use ``/``.  Symbolic links are not
    followed; their target text is hashed instead.  Entries matching
    ``exclude`` (same rules as ``allowed_paths``, e.g. ``.git``) are skipped.
    Raises :class:`SnapshotDiffError` if ``root`` is not a directory or
    ``algorithm`` is not available in :mod:`hashlib`.
    """
    base = Path(root)
    if not base.is_dir():
        raise SnapshotDiffError(f"snapshot root is not a directory: {str(base)!r}")
    if not isinstance(algorithm, str) or algorithm not in hashlib.algorithms_available:
        raise SnapshotDiffError(f"unsupported hash algorithm: {algorithm!r}")
    if hashlib.new(algorithm).digest_size == 0:
        raise SnapshotDiffError(f"variable-length hash algorithm: {algorithm!r}")
    excluded = _normalize_allowed(exclude)

    def is_excluded(path: Path) -> bool:
        parts = _segments(path.relative_to(base).as_posix())
        return any(_covers(entry, parts) for entry in excluded)

    snapshot: dict[str, str] = {}
    for directory, dirnames, filenames in os.walk(base):
        current = Path(directory)
        # os.walk lists symlinked directories without descending into them,
        # so hash them as links alongside the regular files.
        linked_dirs = [name for name in dirnames if (current / name).is_symlink()]
        for name in filenames + linked_dirs:
            file_path = current / name
            if not is_excluded(file_path):
                snapshot[file_path.relative_to(base).as_posix()] = _hash_file(
                    file_path, algorithm
                )
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in linked_dirs and not is_excluded(current / name)
        )
    return dict(sorted(snapshot.items()))


def _normalize_digest(path: str, digest: object) -> str:
    if not isinstance(digest, str):
        raise SnapshotDiffError(
            f"digest for {path!r} must be a string, got {type(digest).__name__}"
        )
    value = digest.strip().lower()
    if not value or not set(value) <= _HEX_DIGITS:
        raise SnapshotDiffError(f"digest for {path!r} must be non-empty hex: {digest!r}")
    return value


def _normalize_allowed(allowed_paths: Iterable[str]) -> tuple[tuple[str, ...], ...]:
    if isinstance(allowed_paths, str):
        raise SnapshotDiffError("allowed paths must be a sequence of strings")
    try:
        entries = {normalize_path(entry) for entry in allowed_paths}
    except TypeError:
        raise SnapshotDiffError("allowed paths must be a sequence of strings") from None
    return tuple(_segments(entry) for entry in sorted(entries))


def _segments(path: str) -> tuple[str, ...]:
    return () if path == _ROOT else tuple(path.split("/"))


def _covers(entry: tuple[str, ...], parts: tuple[str, ...]) -> bool:
    if len(entry) > len(parts):
        return False
    return all(fnmatchcase(part, pattern) for part, pattern in zip(parts, entry))


def _hash_file(path: Path, algorithm: str) -> str:
    hasher = hashlib.new(algorithm)
    if path.is_symlink():
        hasher.update(os.readlink(path).encode("utf-8", "surrogateescape"))
        return hasher.hexdigest()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            hasher.update(chunk)
    return hasher.hexdigest()
