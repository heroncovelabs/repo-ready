"""Deterministic SHA-256 digests of directory file trees (variant d28a-177).

``digest_tree`` walks a directory, hashes every regular file and combines the
per-file digests into a single ``root_digest``.  Files are ordered by their
POSIX-style relative path, so the same tree always yields the same result
regardless of filesystem enumeration order.

Ignore patterns use ``fnmatch`` syntax (case-sensitive).  A pattern without a
``/`` matches any single path component, pruning whole directories when a
directory name matches; a pattern containing ``/`` matches the full relative
path.  Symbolic links anywhere in the tree, including the root itself, are
rejected rather than followed, as are other non-regular files.

``manifest_to_json`` renders a ``TreeDigest`` as canonical JSON and
``manifest_from_json`` parses and validates such a document.  Nothing here
writes to disk.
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

MANIFEST_VERSION = 1
ALGORITHM = "sha256"

_CHUNK_SIZE = 1 << 16
_HEX_DIGITS = frozenset("0123456789abcdef")
_MANIFEST_KEYS = frozenset({"version", "algorithm", "root_digest", "files"})
_FILE_KEYS = frozenset({"path", "size", "sha256"})


class DigestError(ValueError):
    """Raised for invalid arguments, unsupported tree entries, or bad manifests."""


@dataclass(frozen=True)
class FileDigest:
    """SHA-256 digest and byte size of one file, keyed by POSIX relative path."""

    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class TreeDigest:
    """Digest of a whole tree; ``files`` is sorted by ``path``."""

    root_digest: str
    files: tuple[FileDigest, ...]

    @property
    def total_size(self) -> int:
        return sum(entry.size for entry in self.files)


def digest_tree(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> TreeDigest:
    """Hash every regular file under ``root`` that no ``ignore`` pattern matches."""
    root_path = _validate_root(root)
    patterns = _validate_patterns(ignore)
    files: list[FileDigest] = []
    _walk(root_path, (), patterns, files)
    files.sort(key=lambda entry: entry.path)
    return TreeDigest(root_digest=_combine(files), files=tuple(files))


def manifest_to_json(tree: TreeDigest) -> str:
    """Render ``tree`` as canonical JSON with sorted keys and a trailing newline."""
    if not isinstance(tree, TreeDigest):
        raise DigestError(f"tree must be a TreeDigest, got {type(tree).__name__}")
    document = {
        "version": MANIFEST_VERSION,
        "algorithm": ALGORITHM,
        "root_digest": tree.root_digest,
        "files": [
            {"path": entry.path, "size": entry.size, "sha256": entry.sha256}
            for entry in tree.files
        ],
    }
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


def manifest_from_json(text: str) -> TreeDigest:
    """Parse a manifest produced by ``manifest_to_json``, validating every record."""
    if not isinstance(text, str):
        raise DigestError(f"manifest must be a str, got {type(text).__name__}")
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DigestError(f"manifest is not valid JSON: {exc.msg}") from None
    if not isinstance(document, dict):
        raise DigestError("manifest must be a JSON object")
    if set(document) != _MANIFEST_KEYS:
        raise DigestError(f"manifest keys must be exactly {sorted(_MANIFEST_KEYS)}")
    version = document["version"]
    if type(version) is not int or version != MANIFEST_VERSION:
        raise DigestError(f"unsupported manifest version: {version!r}")
    if document["algorithm"] != ALGORITHM:
        raise DigestError(f"unsupported algorithm: {document['algorithm']!r}")
    if not _is_hex_digest(document["root_digest"]):
        raise DigestError("root_digest must be a 64-character lowercase hex string")
    records = document["files"]
    if not isinstance(records, list):
        raise DigestError("files must be a JSON array")

    files = tuple(_parse_record(index, record) for index, record in enumerate(records))
    paths = [entry.path for entry in files]
    if paths != sorted(set(paths)):
        raise DigestError("files must be sorted by path with no duplicates")
    tree = TreeDigest(root_digest=document["root_digest"], files=files)
    if _combine(files) != tree.root_digest:
        raise DigestError("root_digest does not match the listed files")
    return tree


def _validate_root(root: str | os.PathLike[str]) -> Path:
    if not isinstance(root, (str, os.PathLike)):
        raise DigestError(f"root must be a str or os.PathLike, got {type(root).__name__}")
    if isinstance(root, str) and not root:
        raise DigestError("root must not be empty")
    path = Path(root)
    if path.is_symlink():
        raise DigestError(f"root is a symlink: {path}")
    if not path.exists():
        raise DigestError(f"root does not exist: {path}")
    if not path.is_dir():
        raise DigestError(f"root is not a directory: {path}")
    return path


def _validate_patterns(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)):
        raise DigestError("ignore must be an iterable of patterns, not a single string")
    try:
        patterns = tuple(ignore)
    except TypeError:
        raise DigestError(f"ignore must be iterable, got {type(ignore).__name__}") from None
    for index, pattern in enumerate(patterns):
        if not isinstance(pattern, str):
            raise DigestError(f"ignore[{index}] must be a str, got {type(pattern).__name__}")
        if not pattern:
            raise DigestError(f"ignore[{index}] must not be empty")
        if pattern.startswith("/") or pattern.endswith("/"):
            raise DigestError(f"ignore[{index}] must not start or end with '/': {pattern!r}")
    return patterns


def _is_ignored(parts: tuple[str, ...], patterns: tuple[str, ...]) -> bool:
    relative = "/".join(parts)
    for pattern in patterns:
        target = relative if "/" in pattern else parts[-1]
        if fnmatchcase(target, pattern):
            return True
    return False


def _walk(
    directory: Path,
    parts: tuple[str, ...],
    patterns: tuple[str, ...],
    files: list[FileDigest],
) -> None:
    with os.scandir(directory) as entries:
        children = sorted(entries, key=lambda entry: entry.name)
    for child in children:
        child_parts = (*parts, child.name)
        if _is_ignored(child_parts, patterns):
            continue
        relative = "/".join(child_parts)
        mode = child.stat(follow_symlinks=False).st_mode
        if stat.S_ISLNK(mode):
            raise DigestError(f"symlinks are not supported: {relative}")
        if stat.S_ISDIR(mode):
            _walk(Path(child.path), child_parts, patterns, files)
        elif stat.S_ISREG(mode):
            files.append(_hash_file(Path(child.path), relative))
        else:
            raise DigestError(f"unsupported file type: {relative}")


def _hash_file(path: Path, relative: str) -> FileDigest:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    return FileDigest(path=relative, size=size, sha256=digest.hexdigest())


def _combine(files: Iterable[FileDigest]) -> str:
    # Hex digests are fixed-width and paths cannot contain NUL, so each record
    # "<sha256> <size> <path>\0" is unambiguous.
    digest = hashlib.sha256()
    for entry in files:
        digest.update(f"{entry.sha256} {entry.size} {entry.path}\0".encode("utf-8", "surrogateescape"))
    return digest.hexdigest()


def _is_hex_digest(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HEX_DIGITS


def _parse_record(index: int, record: object) -> FileDigest:
    if not isinstance(record, dict) or set(record) != _FILE_KEYS:
        raise DigestError(f"files[{index}] must be an object with keys {sorted(_FILE_KEYS)}")
    path, size, sha256 = record["path"], record["size"], record["sha256"]
    if not isinstance(path, str) or not path or "\0" in path:
        raise DigestError(f"files[{index}].path must be a non-empty string")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestError(f"files[{index}].path must be a normalized relative path: {path!r}")
    if type(size) is not int or size < 0:
        raise DigestError(f"files[{index}].size must be a non-negative integer")
    if not _is_hex_digest(sha256):
        raise DigestError(f"files[{index}].sha256 must be a 64-character lowercase hex string")
    return FileDigest(path=path, size=size, sha256=sha256)
