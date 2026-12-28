"""Deterministic SHA-256 digests of directory file trees (variant d28a-047).

``digest_tree`` walks a directory and hashes every regular file beneath it,
skipping anything matched by an ignore pattern.  A pattern is matched with
``fnmatch.fnmatchcase`` against the file's POSIX-style relative path and
against each of its path components, so ``"*.pyc"`` and ``"__pycache__"``
both behave as expected; a matching directory is pruned entirely.

Symbolic links (including a symlinked root) and special files such as FIFOs
are rejected with ``ArtifactDigestError`` rather than followed, so a digest
only ever describes bytes that physically live inside the tree.

Files are always ordered by relative path, and the tree digest is the SHA-256
of one ``<path>\\0<sha256>\\n`` record per file, so the same tree produces the
same ``TreeDigest`` and the same JSON manifest on every platform.  Nothing is
written to disk; ``render_manifest_json`` returns text and
``parse_manifest_json`` validates it back into a ``TreeDigest``.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

VARIANT = "d28a-047"
MANIFEST_VERSION = 1

_CHUNK_SIZE = 1 << 16
_HEX_DIGITS = frozenset("0123456789abcdef")


class ArtifactDigestError(ValueError):
    """Raised for invalid arguments, unsupported tree entries, or bad manifests."""


@dataclass(frozen=True)
class FileDigest:
    """One regular file: POSIX relative path, size in bytes, and SHA-256 hex."""

    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class TreeDigest:
    """Every hashed file, sorted by path, plus the digest of the whole tree."""

    root_sha256: str
    files: tuple[FileDigest, ...]

    @property
    def total_bytes(self) -> int:
        return sum(entry.size for entry in self.files)


def digest_tree(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> TreeDigest:
    """Hash every non-ignored regular file under ``root``."""
    base = _validate_root(root)
    patterns = _validate_patterns(ignore)
    files: list[FileDigest] = []
    _walk(base, (), patterns, files)
    files.sort(key=lambda entry: entry.path)
    return TreeDigest(root_sha256=_combine(files), files=tuple(files))


def render_manifest_json(tree: TreeDigest) -> str:
    """Serialize ``tree`` as a stable, indented JSON manifest."""
    if not isinstance(tree, TreeDigest):
        raise ArtifactDigestError(
            f"tree must be a TreeDigest, got {type(tree).__name__}"
        )
    manifest = {
        "version": MANIFEST_VERSION,
        "variant": VARIANT,
        "root_sha256": tree.root_sha256,
        "file_count": len(tree.files),
        "total_bytes": tree.total_bytes,
        "files": [
            {"path": entry.path, "size": entry.size, "sha256": entry.sha256}
            for entry in tree.files
        ],
    }
    return json.dumps(manifest, indent=2, sort_keys=True) + "\n"


def parse_manifest_json(text: str) -> TreeDigest:
    """Validate a manifest produced by ``render_manifest_json``."""
    if not isinstance(text, str):
        raise ArtifactDigestError(
            f"manifest must be a str, got {type(text).__name__}"
        )
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ArtifactDigestError(f"manifest is not valid JSON: {exc.msg}") from None
    if not isinstance(data, dict):
        raise ArtifactDigestError("manifest must be a JSON object")
    if data.get("version") != MANIFEST_VERSION:
        raise ArtifactDigestError(
            f"unsupported manifest version: {data.get('version')!r}"
        )
    records = data.get("files")
    if not isinstance(records, list):
        raise ArtifactDigestError("manifest 'files' must be a list")
    files = tuple(_parse_record(index, record) for index, record in enumerate(records))
    paths = [entry.path for entry in files]
    if paths != sorted(set(paths)):
        raise ArtifactDigestError("manifest files must be unique and sorted by path")
    tree = TreeDigest(root_sha256=_combine(files), files=files)
    if data.get("root_sha256") != tree.root_sha256:
        raise ArtifactDigestError("manifest root_sha256 does not match its files")
    if data.get("file_count") != len(files):
        raise ArtifactDigestError("manifest file_count does not match its files")
    if data.get("total_bytes") != tree.total_bytes:
        raise ArtifactDigestError("manifest total_bytes does not match its files")
    return tree


def _validate_root(root: object) -> Path:
    if not isinstance(root, (str, os.PathLike)):
        raise ArtifactDigestError(
            f"root must be a str or path, got {type(root).__name__}"
        )
    if isinstance(root, str) and not root:
        raise ArtifactDigestError("root must not be empty")
    base = Path(root)
    if base.is_symlink():
        raise ArtifactDigestError(f"root is a symlink: {base}")
    if not base.exists():
        raise ArtifactDigestError(f"root does not exist: {base}")
    if not base.is_dir():
        raise ArtifactDigestError(f"root is not a directory: {base}")
    return base


def _validate_patterns(ignore: object) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise ArtifactDigestError("ignore must be an iterable of pattern strings")
    patterns: list[str] = []
    for pattern in ignore:
        if not isinstance(pattern, str):
            raise ArtifactDigestError(
                f"ignore pattern must be a str, got {type(pattern).__name__}"
            )
        if not pattern.strip():
            raise ArtifactDigestError("ignore pattern must not be blank")
        if "\0" in pattern:
            raise ArtifactDigestError(f"ignore pattern contains NUL: {pattern!r}")
        if pattern.startswith("/"):
            raise ArtifactDigestError(f"ignore pattern must be relative: {pattern!r}")
        patterns.append(pattern)
    return tuple(patterns)


def _is_ignored(parts: tuple[str, ...], patterns: tuple[str, ...]) -> bool:
    relative = "/".join(parts)
    return any(
        fnmatchcase(relative, pattern) or fnmatchcase(parts[-1], pattern)
        for pattern in patterns
    )


def _walk(
    directory: Path,
    prefix: tuple[str, ...],
    patterns: tuple[str, ...],
    files: list[FileDigest],
) -> None:
    with os.scandir(directory) as entries:
        for entry in sorted(entries, key=lambda item: item.name):
            parts = (*prefix, entry.name)
            if _is_ignored(parts, patterns):
                continue
            relative = "/".join(parts)
            mode = entry.stat(follow_symlinks=False).st_mode
            if stat.S_ISLNK(mode):
                raise ArtifactDigestError(f"symlinks are not allowed: {relative}")
            if stat.S_ISDIR(mode):
                _walk(Path(entry.path), parts, patterns, files)
            elif stat.S_ISREG(mode):
                size, digest = _hash_file(Path(entry.path))
                files.append(FileDigest(path=relative, size=size, sha256=digest))
            else:
                raise ArtifactDigestError(f"unsupported file type: {relative}")


def _hash_file(path: Path) -> tuple[int, str]:
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            hasher.update(chunk)
            size += len(chunk)
    return size, hasher.hexdigest()


def _combine(files: Iterable[FileDigest]) -> str:
    hasher = hashlib.sha256()
    for entry in files:
        hasher.update(os.fsencode(entry.path) + b"\0" + entry.sha256.encode() + b"\n")
    return hasher.hexdigest()


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HEX_DIGITS


def _parse_record(index: int, record: object) -> FileDigest:
    if not isinstance(record, dict):
        raise ArtifactDigestError(f"file record {index} must be an object")
    path, size, digest = record.get("path"), record.get("size"), record.get("sha256")
    if not isinstance(path, str) or not path:
        raise ArtifactDigestError(f"file record {index} has an invalid path")
    if path.startswith("/") or ".." in path.split("/") or "\0" in path:
        raise ArtifactDigestError(f"file record {index} path is not relative: {path!r}")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ArtifactDigestError(f"file record {index} has an invalid size")
    if not _is_sha256(digest):
        raise ArtifactDigestError(f"file record {index} has an invalid sha256")
    return FileDigest(path=path, size=size, sha256=digest)
