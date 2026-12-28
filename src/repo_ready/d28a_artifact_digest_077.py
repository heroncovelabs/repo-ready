"""Deterministic SHA-256 digests of directory file trees (variant d28a-077).

``hash_directory`` walks a directory, skips paths matching ``fnmatch``-style
ignore patterns, and hashes every regular file.  Symbolic links and other
non-regular files are rejected with ``SymlinkRejectedError`` /
``ArtifactDigestError`` rather than followed or skipped.  Results are sorted by
POSIX relative path, so the same tree always yields the same ``DirectoryDigest``
regardless of directory enumeration order.

``render_manifest`` serialises a digest to canonical JSON and
``parse_manifest`` validates such JSON back into a ``DirectoryDigest``.

The module is stdlib-only and has no side effects: it only reads the tree it is
asked to hash and never writes to disk.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

__all__ = [
    "ALGORITHM",
    "MANIFEST_VERSION",
    "ArtifactDigestError",
    "DirectoryDigest",
    "FileDigest",
    "SymlinkRejectedError",
    "hash_directory",
    "parse_manifest",
    "render_manifest",
]

ALGORITHM = "sha256"
MANIFEST_VERSION = 1

_HEX64 = re.compile(r"[0-9a-f]{64}")
_READ_CHUNK = 1 << 16


class ArtifactDigestError(ValueError):
    """Raised for invalid inputs, unreadable trees, or malformed manifests."""


class SymlinkRejectedError(ArtifactDigestError):
    """Raised when a symbolic link is found inside (or as) the hashed root."""


@dataclass(frozen=True)
class FileDigest:
    """Digest of one regular file, identified by its POSIX relative path."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _validate_relpath(self.path)
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0:
            raise ArtifactDigestError(f"file size must be a non-negative int: {self.path!r}")
        if not isinstance(self.sha256, str) or _HEX64.fullmatch(self.sha256) is None:
            raise ArtifactDigestError(f"sha256 must be 64 lowercase hex chars: {self.path!r}")


@dataclass(frozen=True)
class DirectoryDigest:
    """Digest of a whole tree: sorted file records plus one aggregate tree hash."""

    files: tuple[FileDigest, ...] = field(default_factory=tuple)
    ignore_patterns: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        files = tuple(self.files)
        for item in files:
            if not isinstance(item, FileDigest):
                raise ArtifactDigestError("files must contain FileDigest instances")
        paths = [item.path for item in files]
        if paths != sorted(paths):
            raise ArtifactDigestError("files must be sorted by path")
        if len(set(paths)) != len(paths):
            raise ArtifactDigestError("duplicate file path in digest")
        object.__setattr__(self, "files", files)
        patterns = tuple(_validate_pattern(p) for p in self.ignore_patterns)
        object.__setattr__(self, "ignore_patterns", patterns)

    @property
    def tree_sha256(self) -> str:
        """SHA-256 over the canonical ``path\\tsize\\tsha256\\n`` record lines."""
        hasher = hashlib.sha256()
        for item in self.files:
            hasher.update(f"{item.path}\t{item.size}\t{item.sha256}\n".encode("utf-8"))
        return hasher.hexdigest()

    @property
    def total_size(self) -> int:
        return sum(item.size for item in self.files)


def _validate_pattern(pattern: Any) -> str:
    if not isinstance(pattern, str):
        raise ArtifactDigestError(f"ignore pattern must be a str, got {type(pattern).__name__}")
    if not pattern.strip():
        raise ArtifactDigestError("ignore pattern must not be empty or blank")
    if "\x00" in pattern or "\n" in pattern:
        raise ArtifactDigestError(f"ignore pattern contains control characters: {pattern!r}")
    if pattern.startswith("/"):
        raise ArtifactDigestError(f"ignore pattern must be relative: {pattern!r}")
    return pattern


def _validate_relpath(path: Any) -> None:
    if not isinstance(path, str) or not path:
        raise ArtifactDigestError("file path must be a non-empty str")
    if "\\" in path or "\x00" in path or "\n" in path or "\t" in path:
        raise ArtifactDigestError(f"file path contains forbidden characters: {path!r}")
    posix = PurePosixPath(path)
    if posix.is_absolute() or path != posix.as_posix() or any(p in ("", ".", "..") for p in posix.parts):
        raise ArtifactDigestError(f"file path must be a normalised relative POSIX path: {path!r}")


def _is_ignored(rel: str, name: str, patterns: tuple[str, ...]) -> bool:
    """A path is ignored if the full relative path or any component matches a pattern."""
    parts = rel.split("/")
    for pattern in patterns:
        if fnmatch.fnmatchcase(rel, pattern):
            return True
        if any(fnmatch.fnmatchcase(part, pattern) for part in parts):
            return True
    return False


def _hash_file(path: str) -> tuple[int, str]:
    hasher = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_READ_CHUNK)
            if not chunk:
                break
            size += len(chunk)
            hasher.update(chunk)
    return size, hasher.hexdigest()


def hash_directory(
    root: str | os.PathLike[str],
    ignore_patterns: Iterable[str] = (),
) -> DirectoryDigest:
    """Hash every regular file under ``root`` that is not ignored.

    ``ignore_patterns`` are ``fnmatch`` patterns matched against each file's
    relative POSIX path and against each of its path components; a matching
    directory is pruned together with its contents.  Symbolic links (to files
    or directories) and special files raise an error instead of being followed.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise ArtifactDigestError(f"root must be a path, got {type(root).__name__}")
    root_str = os.fspath(root)
    if not root_str:
        raise ArtifactDigestError("root must not be an empty path")
    if os.path.islink(root_str):
        raise SymlinkRejectedError(f"root is a symbolic link: {root_str!r}")
    if not os.path.isdir(root_str):
        raise ArtifactDigestError(f"root is not an existing directory: {root_str!r}")

    if isinstance(ignore_patterns, str):
        raise ArtifactDigestError("ignore_patterns must be an iterable of str, not a single str")
    patterns = tuple(_validate_pattern(p) for p in ignore_patterns)
    records: list[FileDigest] = []

    def walk(current: str, rel_prefix: str) -> None:
        try:
            with os.scandir(current) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError as exc:
            raise ArtifactDigestError(f"cannot list directory {rel_prefix or '.'!r}: {exc.strerror}") from exc
        for entry in entries:
            rel = f"{rel_prefix}/{entry.name}" if rel_prefix else entry.name
            if _is_ignored(rel, entry.name, patterns):
                continue
            if entry.is_symlink():
                raise SymlinkRejectedError(f"symbolic link is not allowed: {rel!r}")
            if entry.is_dir(follow_symlinks=False):
                walk(entry.path, rel)
            elif entry.is_file(follow_symlinks=False):
                try:
                    size, digest = _hash_file(entry.path)
                except OSError as exc:
                    raise ArtifactDigestError(f"cannot read file {rel!r}: {exc.strerror}") from exc
                records.append(FileDigest(path=rel, size=size, sha256=digest))
            else:
                raise ArtifactDigestError(f"special file is not allowed: {rel!r}")

    walk(root_str, "")
    records.sort(key=lambda item: item.path)
    return DirectoryDigest(files=tuple(records), ignore_patterns=tuple(sorted(set(patterns))))


def _to_mapping(digest: DirectoryDigest) -> dict[str, Any]:
    return {
        "version": MANIFEST_VERSION,
        "algorithm": ALGORITHM,
        "tree_sha256": digest.tree_sha256,
        "total_size": digest.total_size,
        "ignore_patterns": list(digest.ignore_patterns),
        "files": [
            {"path": item.path, "size": item.size, "sha256": item.sha256}
            for item in digest.files
        ],
    }


def render_manifest(digest: DirectoryDigest) -> str:
    """Return canonical JSON (sorted keys, 2-space indent, trailing newline)."""
    if not isinstance(digest, DirectoryDigest):
        raise ArtifactDigestError("render_manifest expects a DirectoryDigest")
    return json.dumps(_to_mapping(digest), indent=2, sort_keys=True) + "\n"


def _require(mapping: Mapping[str, Any], key: str, kind: type) -> Any:
    if key not in mapping:
        raise ArtifactDigestError(f"manifest is missing key {key!r}")
    value = mapping[key]
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise ArtifactDigestError(f"manifest key {key!r} must be {kind.__name__}")
    return value


def parse_manifest(text: str) -> DirectoryDigest:
    """Parse and validate a manifest produced by ``render_manifest``.

    The stored ``tree_sha256`` and ``total_size`` must agree with the file
    records, otherwise the manifest is rejected as tampered or malformed.
    """
    if not isinstance(text, str):
        raise ArtifactDigestError("manifest must be a str")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ArtifactDigestError(f"manifest is not valid JSON: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise ArtifactDigestError("manifest must be a JSON object")
    if _require(data, "version", int) != MANIFEST_VERSION:
        raise ArtifactDigestError(f"unsupported manifest version: {data['version']!r}")
    if _require(data, "algorithm", str) != ALGORITHM:
        raise ArtifactDigestError(f"unsupported algorithm: {data['algorithm']!r}")
    raw_files = _require(data, "files", list)
    raw_patterns = _require(data, "ignore_patterns", list)

    files: list[FileDigest] = []
    for index, raw in enumerate(raw_files):
        if not isinstance(raw, dict):
            raise ArtifactDigestError(f"manifest file record {index} must be an object")
        files.append(
            FileDigest(
                path=_require(raw, "path", str),
                size=_require(raw, "size", int),
                sha256=_require(raw, "sha256", str),
            )
        )
    digest = DirectoryDigest(files=tuple(files), ignore_patterns=tuple(raw_patterns))
    if _require(data, "tree_sha256", str) != digest.tree_sha256:
        raise ArtifactDigestError("manifest tree_sha256 does not match its file records")
    if _require(data, "total_size", int) != digest.total_size:
        raise ArtifactDigestError("manifest total_size does not match its file records")
    return digest
