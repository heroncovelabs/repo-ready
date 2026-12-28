"""Deterministic SHA-256 digests of directory file trees (variant d28a-127).

``compute_directory_digest`` walks a directory and hashes every regular file.
Results are independent of filesystem enumeration order:

- files are reported sorted by their POSIX-style relative path;
- ``tree_sha256`` hashes one NUL/LF-delimited record per file
  (``path NUL size NUL sha256 LF``), so it changes when any path, size or
  content changes and is unambiguous for any valid relative path.

Ignore patterns are ``fnmatch``-style globs (case-sensitive).  A pattern is
tested against both the relative POSIX path and the final path component of
every file and directory; a matching directory is pruned without descending.

Symbolic links are rejected anywhere in the tree (ignored or not), as are the
root itself and non-regular files such as FIFOs or sockets.  Malformed input
raises ``ArtifactDigestError`` with a message naming the offending argument.

The module only reads the filesystem: it never writes, creates or deletes
files, and it has no third-party dependencies.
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

__all__ = [
    "ALGORITHM",
    "SCHEMA_VERSION",
    "ArtifactDigestError",
    "DirectoryDigest",
    "FileDigest",
    "compute_directory_digest",
    "render_manifest_json",
    "validate_ignore_patterns",
]

ALGORITHM = "sha256"
SCHEMA_VERSION = 1

_CHUNK_SIZE = 1 << 16
_HEX64 = re.compile(r"[0-9a-f]{64}")


class ArtifactDigestError(ValueError):
    """Raised for invalid inputs, symlinks, or unsupported filesystem entries."""


def _check_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ArtifactDigestError(f"{name} must be a str, got {type(value).__name__}")
    return value


def _check_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ArtifactDigestError(f"{name} must be an int, got {type(value).__name__}")
    return value


def validate_ignore_patterns(patterns: Iterable[object]) -> tuple[str, ...]:
    """Return ``patterns`` as a tuple of validated glob strings.

    Each pattern must be a non-empty ``str`` without NUL characters.
    """
    if isinstance(patterns, (str, bytes)):
        raise ArtifactDigestError("ignore_patterns must be a sequence of str, not a single string")
    result: list[str] = []
    for index, pattern in enumerate(patterns):
        name = f"ignore_patterns[{index}]"
        _check_str(pattern, name)
        if not pattern:
            raise ArtifactDigestError(f"{name} must not be empty")
        if "\0" in pattern:
            raise ArtifactDigestError(f"{name} must not contain NUL characters")
        result.append(pattern)
    return tuple(result)


def _validate_relative_path(value: str) -> None:
    if not value:
        raise ArtifactDigestError("path must not be empty")
    if "\0" in value:
        raise ArtifactDigestError("path must not contain NUL characters")
    if "\\" in value:
        raise ArtifactDigestError(f"path must use '/' separators: {value!r}")
    if value.startswith("/"):
        raise ArtifactDigestError(f"path must be relative: {value!r}")
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ArtifactDigestError(f"path must be normalised with no empty, '.' or '..' parts: {value!r}")


@dataclass(frozen=True)
class FileDigest:
    """Digest of one regular file, identified by its relative POSIX path."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _check_str(self.path, "path")
        _validate_relative_path(self.path)
        _check_int(self.size, "size")
        if self.size < 0:
            raise ArtifactDigestError(f"size must be non-negative, got {self.size}")
        _check_str(self.sha256, "sha256")
        if not _HEX64.fullmatch(self.sha256):
            raise ArtifactDigestError("sha256 must be 64 lowercase hexadecimal characters")


@dataclass(frozen=True)
class DirectoryDigest:
    """Digest of a whole tree: per-file digests plus one combined tree digest."""

    files: tuple[FileDigest, ...] = field(default_factory=tuple)
    tree_sha256: str = ""

    def __post_init__(self) -> None:
        files = tuple(self.files)
        for item in files:
            if not isinstance(item, FileDigest):
                raise ArtifactDigestError(
                    f"files must contain FileDigest items, got {type(item).__name__}"
                )
        paths = [item.path for item in files]
        if paths != sorted(paths):
            raise ArtifactDigestError("files must be sorted by path")
        if len(set(paths)) != len(paths):
            raise ArtifactDigestError("files must not contain duplicate paths")
        object.__setattr__(self, "files", files)
        expected = _tree_digest(files)
        if self.tree_sha256 == "":
            object.__setattr__(self, "tree_sha256", expected)
        elif self.tree_sha256 != expected:
            raise ArtifactDigestError("tree_sha256 does not match the file digests")

    @property
    def file_count(self) -> int:
        return len(self.files)

    @property
    def total_bytes(self) -> int:
        return sum(item.size for item in self.files)


def _tree_digest(files: Sequence[FileDigest]) -> str:
    hasher = hashlib.sha256()
    for item in files:
        hasher.update(f"{item.path}\0{item.size}\0{item.sha256}\n".encode("utf-8"))
    return hasher.hexdigest()


def _hash_file(path: str) -> tuple[int, str]:
    hasher = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            size += len(chunk)
            hasher.update(chunk)
    return size, hasher.hexdigest()


def _is_ignored(rel: str, name: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatchcase(rel, p) or fnmatch.fnmatchcase(name, p) for p in patterns)


def compute_directory_digest(
    root: str | os.PathLike[str],
    ignore_patterns: Iterable[object] = (),
) -> DirectoryDigest:
    """Hash every regular file under ``root`` (excluding ignored entries).

    Raises ``ArtifactDigestError`` if ``root`` is not an existing, non-symlink
    directory, if any symlink or non-regular file is found in the tree, or if
    ``ignore_patterns`` is malformed.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise ArtifactDigestError(f"root must be a str or path, got {type(root).__name__}")
    root_path = Path(root)
    patterns = validate_ignore_patterns(ignore_patterns)
    if root_path.is_symlink():
        raise ArtifactDigestError(f"root must not be a symbolic link: {root_path}")
    if not root_path.exists():
        raise ArtifactDigestError(f"root does not exist: {root_path}")
    if not root_path.is_dir():
        raise ArtifactDigestError(f"root is not a directory: {root_path}")

    collected: list[FileDigest] = []

    def walk(directory: str, prefix: str) -> None:
        with os.scandir(directory) as it:
            entries = sorted(it, key=lambda e: e.name)
        for entry in entries:
            rel = f"{prefix}{entry.name}"
            if entry.is_symlink():
                raise ArtifactDigestError(f"symbolic links are not allowed: {rel}")
            if _is_ignored(rel, entry.name, patterns):
                continue
            if entry.is_dir(follow_symlinks=False):
                walk(entry.path, rel + "/")
            elif entry.is_file(follow_symlinks=False):
                size, digest = _hash_file(entry.path)
                collected.append(FileDigest(path=rel, size=size, sha256=digest))
            else:
                raise ArtifactDigestError(f"unsupported non-regular file: {rel}")

    walk(str(root_path), "")
    files = tuple(sorted(collected, key=lambda item: item.path))
    return DirectoryDigest(files=files, tree_sha256=_tree_digest(files))


def render_manifest_json(digest: DirectoryDigest) -> str:
    """Render ``digest`` as a deterministic JSON manifest string (no file I/O)."""
    if not isinstance(digest, DirectoryDigest):
        raise ArtifactDigestError(f"digest must be a DirectoryDigest, got {type(digest).__name__}")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "algorithm": ALGORITHM,
        "file_count": digest.file_count,
        "total_bytes": digest.total_bytes,
        "tree_sha256": digest.tree_sha256,
        "files": [
            {"path": item.path, "size": item.size, "sha256": item.sha256}
            for item in digest.files
        ],
    }
    return json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
