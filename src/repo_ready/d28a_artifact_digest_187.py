"""Deterministic SHA-256 digests of directory file trees.

``digest_tree`` walks a directory without following symlinks and hashes every
regular file.  Entries are ordered by their POSIX relative path, so the same
tree contents always produce the same ``TreeDigest``.  Ignore patterns are
``fnmatch`` globs matched against either the entry's basename or its full
relative POSIX path; an ignored directory is pruned and never inspected.

Symlinks that are not ignored (the root included) raise ``SymlinkError``.
Other invalid inputs raise ``ArtifactDigestError``.  ``manifest_json`` and
``parse_manifest`` round-trip a tree digest through a JSON manifest.  The
module uses only the standard library and performs no writes.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

MANIFEST_VERSION = 1
_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class ArtifactDigestError(ValueError):
    """Raised for invalid inputs, malformed records, or unreadable trees."""


class SymlinkError(ArtifactDigestError):
    """Raised when a non-ignored symlink is found in the tree or as the root."""


@dataclass(frozen=True)
class FileDigest:
    """Digest of one regular file, identified by its relative POSIX path."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _validate_relpath(self.path)
        if isinstance(self.size, bool) or not isinstance(self.size, int):
            raise ArtifactDigestError(f"size for {self.path!r} must be an integer")
        if self.size < 0:
            raise ArtifactDigestError(f"size for {self.path!r} must be non-negative")
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise ArtifactDigestError(f"sha256 for {self.path!r} must be 64 lowercase hex characters")


@dataclass(frozen=True)
class TreeDigest:
    """Ordered file digests of a tree plus an aggregate digest over them."""

    files: tuple[FileDigest, ...]
    tree_sha256: str

    @property
    def total_size(self) -> int:
        return sum(f.size for f in self.files)


def _validate_relpath(path: object) -> None:
    if not isinstance(path, str) or not path:
        raise ArtifactDigestError("file path must be a non-empty string")
    if "\x00" in path or "\\" in path:
        raise ArtifactDigestError(f"file path {path!r} contains a NUL or backslash")
    posix = PurePosixPath(path)
    if posix.is_absolute() or any(part in ("", ".", "..") for part in posix.parts) or str(posix) != path:
        raise ArtifactDigestError(f"file path {path!r} must be a normalized relative POSIX path")


def _validate_patterns(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)):
        raise ArtifactDigestError("ignore must be an iterable of patterns, not a string")
    patterns = []
    for pattern in ignore:
        if not isinstance(pattern, str) or not pattern.strip():
            raise ArtifactDigestError("ignore patterns must be non-empty strings")
        if "\x00" in pattern:
            raise ArtifactDigestError(f"ignore pattern {pattern!r} contains a NUL byte")
        patterns.append(pattern)
    return tuple(patterns)


def _is_ignored(rel: str, name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(name, p) or fnmatch.fnmatchcase(rel, p) for p in patterns)


def _hash_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(_CHUNK_SIZE):
                digest.update(chunk)
                size += len(chunk)
    except OSError as exc:
        raise ArtifactDigestError(f"cannot read file {path.name!r}: {exc.strerror}") from exc
    return size, digest.hexdigest()


def _aggregate(files: tuple[FileDigest, ...]) -> str:
    digest = hashlib.sha256()
    for f in files:
        digest.update(f"{f.path}\0{f.size}\0{f.sha256}\n".encode("utf-8"))
    return digest.hexdigest()


def digest_tree(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> TreeDigest:
    """Hash every regular file under ``root``, skipping ``ignore`` matches.

    Raises ``ArtifactDigestError`` if ``root`` is missing or not a directory,
    ``SymlinkError`` if a non-ignored symlink is encountered, and
    ``ArtifactDigestError`` for unreadable entries or invalid patterns.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise ArtifactDigestError("root must be a path string or PathLike")
    root_path = Path(root)
    patterns = _validate_patterns(ignore)
    if root_path.is_symlink():
        raise SymlinkError(f"root {root_path.name!r} is a symlink")
    if not root_path.is_dir():
        raise ArtifactDigestError(f"root {root_path.name!r} is not an existing directory")

    collected: list[FileDigest] = []

    def walk(directory: Path, prefix: str) -> None:
        try:
            with os.scandir(directory) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError as exc:
            raise ArtifactDigestError(f"cannot list directory {directory.name!r}: {exc.strerror}") from exc
        for entry in entries:
            rel = f"{prefix}{entry.name}"
            if _is_ignored(rel, entry.name, patterns):
                continue
            if entry.is_symlink():
                raise SymlinkError(f"symlink {rel!r} is not allowed in artifact tree")
            if entry.is_dir(follow_symlinks=False):
                walk(Path(entry.path), rel + "/")
            elif entry.is_file(follow_symlinks=False):
                size, sha = _hash_file(Path(entry.path))
                collected.append(FileDigest(path=rel, size=size, sha256=sha))
            else:
                raise ArtifactDigestError(f"unsupported non-regular entry {rel!r}")

    walk(root_path, "")
    files = tuple(sorted(collected, key=lambda f: f.path))
    return TreeDigest(files=files, tree_sha256=_aggregate(files))


def build_manifest(tree: TreeDigest) -> dict[str, object]:
    """Return a JSON-serialisable manifest dict for ``tree``."""
    if not isinstance(tree, TreeDigest):
        raise ArtifactDigestError("build_manifest expects a TreeDigest")
    return {
        "version": MANIFEST_VERSION,
        "tree_sha256": tree.tree_sha256,
        "files": [{"path": f.path, "size": f.size, "sha256": f.sha256} for f in tree.files],
    }


def manifest_json(tree: TreeDigest) -> str:
    """Serialise ``tree`` as deterministic, sorted-key JSON with a trailing newline."""
    return json.dumps(build_manifest(tree), indent=2, sort_keys=True) + "\n"


def parse_manifest(text: str) -> TreeDigest:
    """Parse and validate a manifest produced by ``manifest_json``.

    Verifies the version, record shape, path ordering, and that the stored
    ``tree_sha256`` matches the records.
    """
    if not isinstance(text, str):
        raise ArtifactDigestError("manifest must be a string")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ArtifactDigestError(f"manifest is not valid JSON: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise ArtifactDigestError("manifest must be a JSON object")
    if data.get("version") != MANIFEST_VERSION:
        raise ArtifactDigestError(f"unsupported manifest version {data.get('version')!r}")
    records = data.get("files")
    if not isinstance(records, list):
        raise ArtifactDigestError("manifest 'files' must be a list")
    files: list[FileDigest] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict) or set(record) != {"path", "size", "sha256"}:
            raise ArtifactDigestError(f"manifest record {index} must have exactly path, size, sha256")
        files.append(FileDigest(path=record["path"], size=record["size"], sha256=record["sha256"]))
    paths = [f.path for f in files]
    if paths != sorted(paths) or len(set(paths)) != len(paths):
        raise ArtifactDigestError("manifest records must be unique and sorted by path")
    tree_files = tuple(files)
    tree_sha = data.get("tree_sha256")
    if tree_sha != _aggregate(tree_files):
        raise ArtifactDigestError("manifest tree_sha256 does not match its records")
    return TreeDigest(files=tree_files, tree_sha256=tree_sha)
