"""Deterministic SHA-256 digests for directory file trees (variant d28a-027).

``digest_directory`` walks a directory without following symlinks and hashes
every regular file it finds.  Entries are visited and reported in sorted
POSIX-relative-path order, so identical trees always produce identical
``DirectoryDigest`` values and identical JSON manifests.

- Ignore patterns are ``fnmatch``-style globs (case-sensitive).  A pattern
  excludes an entry when it matches the entry's relative POSIX path or any
  single path component.  Excluded directories are not descended into.
- Symlinks (including a symlinked root) and special files such as FIFOs or
  sockets raise ``ArtifactDigestError``; they are never followed or hashed.
- ``render_manifest`` produces canonical JSON; ``parse_manifest`` validates
  such JSON strictly and recomputes the tree digest to detect tampering.

The module is stdlib-only and performs no writes; it only reads the files it
hashes.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ALGORITHM = "sha256"
MANIFEST_VERSION = 1
_CHUNK_SIZE = 1 << 16
_HEX64 = re.compile(r"[0-9a-f]{64}")


class ArtifactDigestError(ValueError):
    """Raised for invalid arguments, unsafe tree entries, or malformed manifests."""


@dataclass(frozen=True)
class FileDigest:
    """Digest of one regular file; ``path`` is a relative POSIX path."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _check_relpath(self.path, "path")
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0:
            raise ArtifactDigestError(f"size for {self.path!r} must be a non-negative int")
        if not isinstance(self.sha256, str) or not _HEX64.fullmatch(self.sha256):
            raise ArtifactDigestError(f"sha256 for {self.path!r} must be 64 lowercase hex chars")


@dataclass(frozen=True)
class DirectoryDigest:
    """Ordered file digests of a tree plus the digest covering all of them."""

    files: tuple[FileDigest, ...]
    tree_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.files, tuple) or not all(
            isinstance(f, FileDigest) for f in self.files
        ):
            raise ArtifactDigestError("files must be a tuple of FileDigest")
        paths = [f.path for f in self.files]
        if paths != sorted(set(paths)):
            raise ArtifactDigestError("files must be unique and sorted by path")
        if not isinstance(self.tree_sha256, str) or not _HEX64.fullmatch(self.tree_sha256):
            raise ArtifactDigestError("tree_sha256 must be 64 lowercase hex chars")
        if self.tree_sha256 != _tree_digest(self.files):
            raise ArtifactDigestError("tree_sha256 does not match file entries")


def _check_relpath(value: object, label: str) -> None:
    if not isinstance(value, str) or not value:
        raise ArtifactDigestError(f"{label} must be a non-empty string")
    if "\x00" in value or "\\" in value:
        raise ArtifactDigestError(f"{label} {value!r} contains NUL or backslash")
    if value.startswith("/"):
        raise ArtifactDigestError(f"{label} {value!r} must be relative")
    if any(part in ("", ".", "..") for part in value.split("/")):
        raise ArtifactDigestError(f"{label} {value!r} has empty, '.' or '..' segments")


def normalize_ignore_patterns(patterns: Iterable[str] | None) -> tuple[str, ...]:
    """Validate ignore globs and return them as a sorted, de-duplicated tuple."""
    if patterns is None:
        return ()
    if isinstance(patterns, (str, bytes)):
        raise ArtifactDigestError("ignore patterns must be an iterable of strings, not a string")
    result: set[str] = set()
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise ArtifactDigestError(f"ignore pattern must be a string, got {type(pattern).__name__}")
        if not pattern.strip():
            raise ArtifactDigestError("ignore pattern must not be empty or blank")
        if "\x00" in pattern:
            raise ArtifactDigestError("ignore pattern must not contain NUL")
        result.add(pattern)
    return tuple(sorted(result))


def _is_ignored(rel: str, patterns: tuple[str, ...]) -> bool:
    if not patterns:
        return False
    parts = rel.split("/")
    for pattern in patterns:
        if fnmatch.fnmatchcase(rel, pattern):
            return True
        if any(fnmatch.fnmatchcase(part, pattern) for part in parts):
            return True
    return False


def _hash_file(path: str) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _tree_digest(files: Iterable[FileDigest]) -> str:
    digest = hashlib.sha256()
    for entry in files:
        digest.update(f"{entry.path}\x00{entry.size}\x00{entry.sha256}\n".encode("utf-8"))
    return digest.hexdigest()


def digest_directory(
    root: str | os.PathLike[str], ignore: Iterable[str] | None = None
) -> DirectoryDigest:
    """Hash every regular file under ``root`` except ignored entries.

    Raises ``ArtifactDigestError`` if ``root`` is not an existing real
    directory, if any non-ignored entry is a symlink or special file, or if
    an argument is malformed.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise ArtifactDigestError(f"root must be a path, got {type(root).__name__}")
    root_str = os.fspath(root)
    if not isinstance(root_str, str) or not root_str or "\x00" in root_str:
        raise ArtifactDigestError("root must be a non-empty path without NUL")
    patterns = normalize_ignore_patterns(ignore)

    try:
        root_mode = os.lstat(root_str).st_mode
    except OSError as exc:
        raise ArtifactDigestError(f"root {root_str!r} cannot be read: {exc.strerror}") from None
    if stat.S_ISLNK(root_mode):
        raise ArtifactDigestError(f"root {root_str!r} is a symlink; symlinks are rejected")
    if not stat.S_ISDIR(root_mode):
        raise ArtifactDigestError(f"root {root_str!r} is not a directory")

    entries: list[FileDigest] = []

    def walk(directory: str, prefix: str) -> None:
        try:
            with os.scandir(directory) as it:
                children = sorted(it, key=lambda e: e.name)
        except OSError as exc:
            where = prefix or "."
            raise ArtifactDigestError(f"cannot list directory {where!r}: {exc.strerror}") from None
        for child in children:
            rel = f"{prefix}/{child.name}" if prefix else child.name
            if _is_ignored(rel, patterns):
                continue
            try:
                mode = child.stat(follow_symlinks=False).st_mode
            except OSError as exc:
                raise ArtifactDigestError(f"cannot stat {rel!r}: {exc.strerror}") from None
            if stat.S_ISLNK(mode):
                raise ArtifactDigestError(f"symlink {rel!r} is rejected")
            if stat.S_ISDIR(mode):
                walk(child.path, rel)
            elif stat.S_ISREG(mode):
                try:
                    size, sha = _hash_file(child.path)
                except OSError as exc:
                    raise ArtifactDigestError(f"cannot read {rel!r}: {exc.strerror}") from None
                entries.append(FileDigest(path=rel, size=size, sha256=sha))
            else:
                raise ArtifactDigestError(f"special file {rel!r} is rejected")

    walk(root_str, "")
    entries.sort(key=lambda f: f.path)
    files = tuple(entries)
    return DirectoryDigest(files=files, tree_sha256=_tree_digest(files))


def manifest_dict(digest: DirectoryDigest) -> dict[str, Any]:
    """Return the manifest as plain JSON-compatible data."""
    return {
        "version": MANIFEST_VERSION,
        "algorithm": ALGORITHM,
        "tree_sha256": digest.tree_sha256,
        "files": [
            {"path": f.path, "size": f.size, "sha256": f.sha256} for f in digest.files
        ],
    }


def render_manifest(digest: DirectoryDigest) -> str:
    """Serialize a digest to canonical JSON (sorted keys, 2-space indent, trailing newline)."""
    if not isinstance(digest, DirectoryDigest):
        raise ArtifactDigestError("render_manifest expects a DirectoryDigest")
    return json.dumps(manifest_dict(digest), indent=2, sort_keys=True) + "\n"


def parse_manifest(text: str) -> DirectoryDigest:
    """Parse and strictly validate JSON produced by ``render_manifest``."""
    if not isinstance(text, str):
        raise ArtifactDigestError("manifest must be a string")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ArtifactDigestError(f"manifest is not valid JSON: {exc.msg}") from None
    if not isinstance(data, dict):
        raise ArtifactDigestError("manifest must be a JSON object")
    expected = {"version", "algorithm", "tree_sha256", "files"}
    if set(data) != expected:
        raise ArtifactDigestError(
            f"manifest keys must be {sorted(expected)}, got {sorted(data)}"
        )
    if data["version"] != MANIFEST_VERSION or isinstance(data["version"], bool):
        raise ArtifactDigestError(f"unsupported manifest version {data['version']!r}")
    if data["algorithm"] != ALGORITHM:
        raise ArtifactDigestError(f"unsupported algorithm {data['algorithm']!r}")
    records = data["files"]
    if not isinstance(records, list):
        raise ArtifactDigestError("manifest files must be a list")
    files = tuple(_parse_record(r, i) for i, r in enumerate(records))
    return DirectoryDigest(files=files, tree_sha256=data["tree_sha256"])


def _parse_record(record: object, index: int) -> FileDigest:
    if not isinstance(record, Mapping):
        raise ArtifactDigestError(f"file record {index} must be an object")
    if set(record) != {"path", "size", "sha256"}:
        raise ArtifactDigestError(f"file record {index} must have keys path, size, sha256")
    return FileDigest(path=record["path"], size=record["size"], sha256=record["sha256"])
