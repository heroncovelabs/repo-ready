"""Canonical SHA-256 directory manifests (variant d28c-076).

Builds a deterministic manifest of every regular file below a root directory,
honouring glob exclusions and rejecting symlinks, and compares two manifests.

Exclusion patterns use :func:`fnmatch.fnmatchcase` semantics.  A pattern that
contains ``/`` is matched against the POSIX path relative to the root; a
pattern without ``/`` is matched against each entry's base name as well.  An
excluded directory is pruned entirely.

Only the standard library is used.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

__all__ = [
    "ManifestDiff",
    "ManifestEntry",
    "TreeDigestError",
    "TreeManifest",
    "build_manifest",
    "diff_manifests",
    "manifest_from_records",
]

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_CHUNK_SIZE = 1 << 16


class TreeDigestError(ValueError):
    """Raised for invalid input, malformed records or rejected tree contents."""


def _validate_path(path: object) -> str:
    if not isinstance(path, str) or not path:
        raise TreeDigestError(f"path must be a non-empty string, got {path!r}")
    if "\\" in path or "\x00" in path:
        raise TreeDigestError(f"path contains a forbidden character: {path!r}")
    pure = PurePosixPath(path)
    if pure.is_absolute() or str(pure) != path or any(part in (".", "..") for part in pure.parts):
        raise TreeDigestError(f"path must be a normalised relative POSIX path: {path!r}")
    return path


@dataclass(frozen=True, order=True)
class ManifestEntry:
    """One regular file: relative POSIX path, size in bytes and SHA-256 hex digest."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0:
            raise TreeDigestError(f"size must be a non-negative integer, got {self.size!r}")
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise TreeDigestError(
                f"sha256 must be 64 lowercase hex characters, got {self.sha256!r}"
            )

    def to_line(self) -> str:
        """Return the canonical manifest line (without trailing newline)."""
        return f"{self.sha256}  {self.size}  {self.path}"


@dataclass(frozen=True)
class TreeManifest:
    """An immutable manifest whose entries are sorted by path and unique."""

    entries: tuple[ManifestEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple) or not all(
            isinstance(entry, ManifestEntry) for entry in self.entries
        ):
            raise TreeDigestError("entries must be a tuple of ManifestEntry")
        paths = [entry.path for entry in self.entries]
        if len(set(paths)) != len(paths):
            raise TreeDigestError("manifest contains duplicate paths")
        object.__setattr__(self, "entries", tuple(sorted(self.entries)))

    def render(self) -> str:
        """Return the canonical text form: one line per entry, newline terminated."""
        return "".join(entry.to_line() + "\n" for entry in self.entries)

    @property
    def digest(self) -> str:
        """SHA-256 of the canonical text form; stable for identical trees."""
        return hashlib.sha256(self.render().encode("utf-8")).hexdigest()

    @property
    def total_size(self) -> int:
        return sum(entry.size for entry in self.entries)

    def by_path(self) -> dict[str, ManifestEntry]:
        return {entry.path: entry for entry in self.entries}


@dataclass(frozen=True)
class ManifestDiff:
    """Sorted path differences between an old and a new manifest."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    changed: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.changed)


def _validate_patterns(exclude: Iterable[str]) -> tuple[str, ...]:
    if isinstance(exclude, str):
        raise TreeDigestError("exclude must be an iterable of patterns, not a string")
    patterns = tuple(exclude)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip():
            raise TreeDigestError(f"exclude pattern must be a non-empty string, got {pattern!r}")
    return patterns


def _is_excluded(rel_path: str, name: str, patterns: tuple[str, ...]) -> bool:
    for pattern in patterns:
        if fnmatchcase(rel_path, pattern):
            return True
        if "/" not in pattern and fnmatchcase(name, pattern):
            return True
    return False


def _hash_file(path: Path) -> tuple[int, str]:
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            hasher.update(chunk)
            size += len(chunk)
    return size, hasher.hexdigest()


def build_manifest(root: str | os.PathLike[str], exclude: Iterable[str] = ()) -> TreeManifest:
    """Hash every regular file below ``root`` that no ``exclude`` pattern matches.

    Raises :class:`TreeDigestError` if ``root`` is not a directory, if any
    non-excluded entry is a symlink, or if a non-regular file is encountered.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TreeDigestError(f"root must be a path, got {root!r}")
    root_path = Path(root)
    if root_path.is_symlink():
        raise TreeDigestError(f"root must not be a symlink: {root_path}")
    if not root_path.is_dir():
        raise TreeDigestError(f"root is not a directory: {root_path}")
    patterns = _validate_patterns(exclude)

    entries: list[ManifestEntry] = []
    pending: list[tuple[Path, PurePosixPath]] = [(root_path, PurePosixPath())]
    while pending:
        directory, rel_dir = pending.pop()
        with os.scandir(directory) as scan:
            children = sorted(scan, key=lambda item: item.name)
        for child in children:
            rel = (rel_dir / child.name).as_posix()
            if _is_excluded(rel, child.name, patterns):
                continue
            if child.is_symlink():
                raise TreeDigestError(f"symlinks are not allowed: {rel}")
            if child.is_dir(follow_symlinks=False):
                pending.append((Path(child.path), PurePosixPath(rel)))
            elif child.is_file(follow_symlinks=False):
                size, digest = _hash_file(Path(child.path))
                entries.append(ManifestEntry(path=rel, size=size, sha256=digest))
            else:
                raise TreeDigestError(f"unsupported file type: {rel}")
    return TreeManifest(tuple(entries))


def manifest_from_records(records: Iterable[Mapping[str, object]]) -> TreeManifest:
    """Build a manifest from mappings with exactly ``path``, ``size`` and ``sha256`` keys."""
    if isinstance(records, (str, bytes, Mapping)):
        raise TreeDigestError("records must be an iterable of mappings")
    expected = {"path", "size", "sha256"}
    entries: list[ManifestEntry] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TreeDigestError(f"record {index} is not a mapping")
        keys = set(record)
        if keys != expected:
            raise TreeDigestError(
                f"record {index} must have keys {sorted(expected)}, got {sorted(map(str, keys))}"
            )
        try:
            entries.append(
                ManifestEntry(
                    path=record["path"],  # type: ignore[arg-type]
                    size=record["size"],  # type: ignore[arg-type]
                    sha256=record["sha256"],  # type: ignore[arg-type]
                )
            )
        except TreeDigestError as exc:
            raise TreeDigestError(f"record {index}: {exc}") from None
    return TreeManifest(tuple(entries))


def diff_manifests(old: TreeManifest, new: TreeManifest) -> ManifestDiff:
    """Return the paths added, removed and changed (size or digest) from ``old`` to ``new``."""
    if not isinstance(old, TreeManifest) or not isinstance(new, TreeManifest):
        raise TreeDigestError("diff_manifests expects two TreeManifest instances")
    old_map = old.by_path()
    new_map = new.by_path()
    return ManifestDiff(
        added=tuple(sorted(new_map.keys() - old_map.keys())),
        removed=tuple(sorted(old_map.keys() - new_map.keys())),
        changed=tuple(
            sorted(path for path in old_map.keys() & new_map.keys() if old_map[path] != new_map[path])
        ),
    )
