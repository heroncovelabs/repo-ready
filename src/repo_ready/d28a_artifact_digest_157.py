"""Deterministic SHA-256 digests of directory file trees (variant d28a-157).

``digest_tree`` walks a directory, hashes every regular file, and returns a
``TreeDigest`` whose entries are sorted by POSIX-style relative path, so the
same tree always yields the same result regardless of filesystem ordering.

- Ignore patterns are ``fnmatch`` globs (case-sensitive) matched against the
  relative POSIX path and against the bare entry name; an ignored directory
  is pruned entirely.
- Symbolic links (including a symlinked root) and special files such as FIFOs
  are rejected with ``ArtifactDigestError`` rather than followed.
- ``render_manifest`` serialises a digest to canonical JSON and
  ``parse_manifest`` validates and loads it back, rejecting malformed records.

Nothing is written to disk; the only side effect is reading the tree.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

MANIFEST_VERSION = 1

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class ArtifactDigestError(ValueError):
    """Raised for invalid arguments, unsupported tree entries, or bad manifests."""


@dataclass(frozen=True)
class FileDigest:
    """Digest of one regular file; ``path`` is relative and POSIX-style."""

    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class TreeDigest:
    """Digest of a whole tree; ``files`` is sorted by ``path``.

    ``root_sha256`` covers every file's path and content digest, so it changes
    when any file is added, removed, renamed, or modified.
    """

    root_sha256: str
    files: tuple[FileDigest, ...]


def digest_tree(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> TreeDigest:
    """Hash every regular file under ``root`` that no ``ignore`` glob matches."""
    if not isinstance(root, (str, os.PathLike)):
        raise ArtifactDigestError(f"root must be a path, got {type(root).__name__}")
    patterns = _validate_patterns(ignore)
    root_path = Path(root)
    if root_path.is_symlink():
        raise ArtifactDigestError(f"root must not be a symlink: {root_path}")
    if not root_path.is_dir():
        raise ArtifactDigestError(f"root is not a directory: {root_path}")

    files: list[FileDigest] = []
    _walk(root_path, "", patterns, files)
    files.sort(key=lambda entry: entry.path)
    return TreeDigest(root_sha256=_combine(files), files=tuple(files))


def render_manifest(tree: TreeDigest) -> str:
    """Return canonical JSON (sorted keys, two-space indent, trailing newline)."""
    if not isinstance(tree, TreeDigest):
        raise ArtifactDigestError(f"tree must be a TreeDigest, got {type(tree).__name__}")
    document = {
        "version": MANIFEST_VERSION,
        "root_sha256": tree.root_sha256,
        "files": [
            {"path": entry.path, "size": entry.size, "sha256": entry.sha256}
            for entry in tree.files
        ],
    }
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


def parse_manifest(text: str) -> TreeDigest:
    """Load a manifest produced by ``render_manifest``, validating every record."""
    if not isinstance(text, str):
        raise ArtifactDigestError(f"manifest must be a str, got {type(text).__name__}")
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ArtifactDigestError(f"manifest is not valid JSON: {exc.msg}") from None
    if not isinstance(document, dict):
        raise ArtifactDigestError("manifest must be a JSON object")
    if set(document) != {"version", "root_sha256", "files"}:
        raise ArtifactDigestError(
            "manifest must have exactly the keys: files, root_sha256, version"
        )
    if isinstance(document["version"], bool) or document["version"] != MANIFEST_VERSION:
        raise ArtifactDigestError(f"unsupported manifest version: {document['version']!r}")
    if not isinstance(document["files"], list):
        raise ArtifactDigestError("manifest 'files' must be a list")

    files = tuple(
        _parse_record(index, record) for index, record in enumerate(document["files"])
    )
    paths = [entry.path for entry in files]
    if paths != sorted(set(paths)):
        raise ArtifactDigestError("manifest file paths must be unique and sorted")
    expected = _combine(files)
    if document["root_sha256"] != expected:
        raise ArtifactDigestError("manifest root_sha256 does not match its file records")
    return TreeDigest(root_sha256=expected, files=files)


def _validate_patterns(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, str):
        raise ArtifactDigestError("ignore must be an iterable of patterns, not a str")
    try:
        patterns = tuple(ignore)
    except TypeError:
        raise ArtifactDigestError(
            f"ignore must be an iterable of patterns, got {type(ignore).__name__}"
        ) from None
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise ArtifactDigestError(
                f"ignore pattern must be a str, got {type(pattern).__name__}"
            )
        if not pattern.strip():
            raise ArtifactDigestError("ignore pattern must not be empty")
        if pattern.startswith("/"):
            raise ArtifactDigestError(f"ignore pattern must be relative: {pattern!r}")
    return patterns


def _is_ignored(rel_path: str, name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatchcase(rel_path, p) or fnmatchcase(name, p) for p in patterns)


def _walk(directory: Path, prefix: str, patterns: tuple[str, ...], out: list[FileDigest]) -> None:
    try:
        entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
    except OSError as exc:
        raise ArtifactDigestError(f"cannot read directory {directory}: {exc.strerror}") from None
    for entry in entries:
        rel_path = f"{prefix}{entry.name}"
        if _is_ignored(rel_path, entry.name, patterns):
            continue
        mode = entry.stat(follow_symlinks=False).st_mode
        if stat.S_ISLNK(mode):
            raise ArtifactDigestError(f"symlinks are not supported: {rel_path}")
        if stat.S_ISDIR(mode):
            _walk(Path(entry.path), f"{rel_path}/", patterns, out)
        elif stat.S_ISREG(mode):
            out.append(_hash_file(Path(entry.path), rel_path))
        else:
            raise ArtifactDigestError(f"unsupported file type: {rel_path}")


def _hash_file(path: Path, rel_path: str) -> FileDigest:
    digest = hashlib.sha256()
    size = 0
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(_CHUNK_SIZE):
                digest.update(chunk)
                size += len(chunk)
    except OSError as exc:
        raise ArtifactDigestError(f"cannot read file {rel_path}: {exc.strerror}") from None
    return FileDigest(path=rel_path, size=size, sha256=digest.hexdigest())


def _combine(files: Iterable[FileDigest]) -> str:
    digest = hashlib.sha256()
    for entry in files:
        digest.update(f"{entry.sha256}  {entry.path}\n".encode("utf-8", "surrogateescape"))
    return digest.hexdigest()


def _parse_record(index: int, record: object) -> FileDigest:
    where = f"manifest file record {index}"
    if not isinstance(record, dict) or set(record) != {"path", "size", "sha256"}:
        raise ArtifactDigestError(f"{where} must be an object with keys path, sha256, size")
    path, size, sha256 = record["path"], record["size"], record["sha256"]
    if not isinstance(path, str) or not path:
        raise ArtifactDigestError(f"{where} has an invalid path")
    if path.startswith("/") or any(part in ("", ".", "..") for part in path.split("/")):
        raise ArtifactDigestError(f"{where} path must be a normalised relative path: {path!r}")
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise ArtifactDigestError(f"{where} size must be a non-negative integer")
    if not isinstance(sha256, str) or not _SHA256_RE.fullmatch(sha256):
        raise ArtifactDigestError(f"{where} sha256 must be 64 lowercase hex characters")
    return FileDigest(path=path, size=size, sha256=sha256)
