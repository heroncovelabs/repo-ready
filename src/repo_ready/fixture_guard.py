"""SHA-256 manifests guarding immutable test fixtures against drift.

``build_fixture_manifest`` records a digest for every regular file (and
symlink) under the given repository-relative fixture paths; each path may name
a single file or a directory walked recursively.  ``verify_fixture_manifest``
re-scans the same paths and reports files that were added, modified, or
deleted since the manifest was built.

Symlinks are never followed: a symlink is digested by its target text, so
retargeting it counts as a modification.  Paths that are absolute, escape the
repository, or pass through a symlinked directory leading outside it raise
``ValueError``.  Error messages only ever mention paths, never file contents.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .models import repo_path

MANIFEST_VERSION = 1

_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_CHUNK_SIZE = 65_536
_SYMLINK_PREFIX = b"symlink\0"


@dataclass(frozen=True)
class FixtureManifest:
    """Sorted SHA-256 digests of the files under ``roots``.

    ``roots`` are the normalized fixture paths that were scanned and ``files``
    holds ``(relpath, hex_digest)`` pairs sorted by path.  Both are validated
    and normalized on construction, so equal inputs give equal manifests.
    """

    roots: tuple[str, ...]
    files: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        roots = _normalize_roots(self.roots)
        files: dict[str, str] = {}
        for item in self.files:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError("manifest files must be (path, digest) pairs")
            path, digest = item
            relpath = _normalize_path(path)
            if not isinstance(digest, str) or not _DIGEST_RE.match(digest):
                raise ValueError(f"invalid SHA-256 digest for {relpath!r}")
            if not any(_is_within(relpath, root) for root in roots):
                raise ValueError(f"manifest file outside fixture roots: {relpath!r}")
            if relpath in files:
                raise ValueError(f"duplicate manifest entry: {relpath!r}")
            files[relpath] = digest
        object.__setattr__(self, "roots", roots)
        object.__setattr__(self, "files", tuple(sorted(files.items())))

    @property
    def digests(self) -> dict[str, str]:
        """Return a fresh ``{relpath: digest}`` mapping."""
        return dict(self.files)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "version": MANIFEST_VERSION,
            "roots": list(self.roots),
            "files": dict(self.files),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> FixtureManifest:
        """Build a manifest from :meth:`to_dict` output, validating its shape."""
        if not isinstance(data, Mapping):
            raise ValueError("manifest must be a mapping")
        if data.get("version") != MANIFEST_VERSION:
            raise ValueError(f"unsupported manifest version: {data.get('version')!r}")
        roots = data.get("roots")
        files = data.get("files")
        if not isinstance(roots, (list, tuple)):
            raise ValueError("manifest roots must be a list of paths")
        if not isinstance(files, Mapping):
            raise ValueError("manifest files must map paths to digests")
        return cls(roots=tuple(roots), files=tuple(files.items()))


@dataclass(frozen=True)
class FixtureDrift:
    """Sorted relpaths that changed relative to a :class:`FixtureManifest`."""

    added: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    deleted: tuple[str, ...] = ()

    @property
    def clean(self) -> bool:
        """Return ``True`` when no fixture was added, modified, or deleted."""
        return not (self.added or self.modified or self.deleted)


def build_fixture_manifest(repo_root: Path, paths: Sequence[str]) -> FixtureManifest:
    """Digest every file under ``paths`` relative to ``repo_root``.

    Missing paths contribute no files, so fixtures created there later are
    reported as added by :func:`verify_fixture_manifest`.
    """
    roots = _normalize_roots(paths)
    return FixtureManifest(roots=roots, files=tuple(_scan(Path(repo_root), roots).items()))


def verify_fixture_manifest(
    repo_root: Path, manifest: FixtureManifest | Mapping[str, object]
) -> FixtureDrift:
    """Compare the current fixtures under ``repo_root`` against ``manifest``.

    ``manifest`` may be a :class:`FixtureManifest` or its :meth:`to_dict` form.
    """
    if not isinstance(manifest, FixtureManifest):
        manifest = FixtureManifest.from_dict(manifest)
    expected = manifest.digests
    actual = _scan(Path(repo_root), manifest.roots)
    return FixtureDrift(
        added=tuple(sorted(actual.keys() - expected.keys())),
        modified=tuple(
            sorted(p for p in actual.keys() & expected.keys() if actual[p] != expected[p])
        ),
        deleted=tuple(sorted(expected.keys() - actual.keys())),
    )


def _normalize_path(path: object) -> str:
    if not isinstance(path, str):
        raise ValueError(f"fixture path must be a string: {path!r}")
    relpath = repo_path(path)
    if relpath == ".":
        raise ValueError(f"fixture path must name a file or directory: {path!r}")
    return relpath


def _normalize_roots(paths: object) -> tuple[str, ...]:
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Sequence):
        raise ValueError("fixture paths must be a sequence of strings")
    return tuple(sorted({_normalize_path(path) for path in paths}))


def _is_within(relpath: str, root: str) -> bool:
    return relpath == root or PurePosixPath(relpath).is_relative_to(root)


def _scan(repo_root: Path, roots: Sequence[str]) -> dict[str, str]:
    root = repo_root.resolve()
    if not root.is_dir():
        raise ValueError(f"repository root is not a directory: {str(repo_root)!r}")
    digests: dict[str, str] = {}
    for relpath in roots:
        path = root / relpath
        if not path.parent.resolve().is_relative_to(root):
            raise ValueError(f"fixture path escapes the repository: {relpath!r}")
        _collect(root, path, digests)
    return digests


def _collect(root: Path, path: Path, digests: dict[str, str]) -> None:
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(mode):
        _record(root, path, mode, digests)
        return
    for dirpath, dirnames, filenames in os.walk(path):
        dirnames.sort()
        base = Path(dirpath)
        for name in sorted(dirnames + filenames):
            entry = base / name
            _record(root, entry, os.lstat(entry).st_mode, digests)


def _record(root: Path, path: Path, mode: int, digests: dict[str, str]) -> None:
    if stat.S_ISLNK(mode):
        digest = hashlib.sha256(_SYMLINK_PREFIX + os.fsencode(os.readlink(path)))
    elif stat.S_ISREG(mode):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
                digest.update(chunk)
    else:
        return
    digests[path.relative_to(root).as_posix()] = digest.hexdigest()
