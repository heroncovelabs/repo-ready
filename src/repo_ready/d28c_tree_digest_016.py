"""Canonical SHA-256 directory manifests with glob exclusions and diffs.

Pure standard library.  :func:`build_tree_manifest` walks a directory tree and
returns a :class:`TreeManifest` mapping every included regular file (as a
POSIX relative path) to its SHA-256 hex digest.  Entries are sorted by path,
so the manifest and its :attr:`TreeManifest.digest` are deterministic.

- ``exclude`` is a sequence of glob patterns matched against POSIX relative
  paths (``fnmatch`` semantics, ``*`` also matches ``/``).  A pattern matches
  a file when it matches the full relative path or any of its parent
  directories, so ``"build"`` excludes ``build/a.txt``.
- Symbolic links anywhere in the included tree raise :class:`TreeDigestError`.
- :func:`diff_manifests` compares two manifests and reports added, removed and
  changed paths, each sorted.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "ManifestDiff",
    "TreeDigestError",
    "TreeManifest",
    "build_tree_manifest",
    "diff_manifests",
]

_CHUNK_SIZE = 1024 * 1024
_HEX_LEN = 64
_HEX_DIGITS = frozenset("0123456789abcdef")


class TreeDigestError(ValueError):
    """Raised for invalid input, symlinks or unreadable trees."""


@dataclass(frozen=True)
class TreeManifest:
    """Sorted mapping of relative POSIX paths to SHA-256 hex digests."""

    entries: Mapping[str, str] = field(default_factory=dict)

    @property
    def digest(self) -> str:
        """SHA-256 over the canonical ``path NUL hash LF`` listing."""
        hasher = hashlib.sha256()
        for path, file_hash in self.entries.items():
            hasher.update(path.encode("utf-8") + b"\0" + file_hash.encode("ascii") + b"\n")
        return hasher.hexdigest()

    def __len__(self) -> int:
        return len(self.entries)


@dataclass(frozen=True)
class ManifestDiff:
    """Differences from an old manifest to a new one, each sorted."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.changed)


def _validate_patterns(exclude: Iterable[str]) -> tuple[str, ...]:
    if isinstance(exclude, (str, bytes)):
        raise TreeDigestError("exclude must be a sequence of glob strings, not a single string")
    patterns = []
    for pattern in exclude:
        if not isinstance(pattern, str):
            raise TreeDigestError(f"exclude pattern must be a string, got {pattern!r}")
        if not pattern.strip():
            raise TreeDigestError("exclude pattern must not be empty")
        patterns.append(pattern)
    return tuple(patterns)


def _is_excluded(rel: str, patterns: tuple[str, ...]) -> bool:
    parts = rel.split("/")
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    return any(fnmatch.fnmatchcase(p, pattern) for pattern in patterns for p in prefixes)


def _hash_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def build_tree_manifest(root: str | os.PathLike[str], *, exclude: Iterable[str] = ()) -> TreeManifest:
    """Hash every regular file under ``root`` that is not excluded.

    Raises :class:`TreeDigestError` when ``root`` is not an existing directory,
    when an exclude pattern is empty or not a string, or when any symbolic
    link is found inside the tree (excluded paths are not inspected).
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TreeDigestError(f"root must be a path, got {root!r}")
    base = Path(root)
    if not base.is_dir() or base.is_symlink():
        raise TreeDigestError(f"root is not a directory: {str(base)!r}")
    patterns = _validate_patterns(exclude)

    found: dict[str, str] = {}
    for current, dirnames, filenames in os.walk(base, followlinks=False):
        current_path = Path(current)
        rel_dir = current_path.relative_to(base).as_posix()
        kept_dirs = []
        for name in sorted(dirnames):
            rel = name if rel_dir == "." else f"{rel_dir}/{name}"
            full = current_path / name
            if full.is_symlink():
                raise TreeDigestError(f"symbolic links are not allowed: {rel!r}")
            if _is_excluded(rel, patterns):
                continue
            kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            rel = name if rel_dir == "." else f"{rel_dir}/{name}"
            full = current_path / name
            if _is_excluded(rel, patterns):
                continue
            if full.is_symlink():
                raise TreeDigestError(f"symbolic links are not allowed: {rel!r}")
            if not full.is_file():
                continue
            found[rel] = _hash_file(full)

    return TreeManifest(entries=dict(sorted(found.items())))


def _check_manifest(manifest: object, label: str) -> Mapping[str, str]:
    if not isinstance(manifest, TreeManifest):
        raise TreeDigestError(f"{label} must be a TreeManifest, got {type(manifest).__name__}")
    for path, digest in manifest.entries.items():
        if not isinstance(path, str) or not path:
            raise TreeDigestError(f"{label} has an invalid path: {path!r}")
        if not isinstance(digest, str) or len(digest) != _HEX_LEN or not set(digest) <= _HEX_DIGITS:
            raise TreeDigestError(f"{label} has a malformed digest for {path!r}")
    return manifest.entries


def diff_manifests(old: TreeManifest, new: TreeManifest) -> ManifestDiff:
    """Compare two manifests; return sorted added, removed and changed paths."""
    old_entries = _check_manifest(old, "old")
    new_entries = _check_manifest(new, "new")
    added = sorted(p for p in new_entries if p not in old_entries)
    removed = sorted(p for p in old_entries if p not in new_entries)
    changed = sorted(p for p in new_entries if p in old_entries and new_entries[p] != old_entries[p])
    return ManifestDiff(added=tuple(added), removed=tuple(removed), changed=tuple(changed))
