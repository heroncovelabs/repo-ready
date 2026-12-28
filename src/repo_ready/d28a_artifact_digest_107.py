"""Deterministic SHA-256 digests of directory trees (variant d28a-107).

``digest_tree`` walks a directory, hashes every regular file and combines the
results into a single tree digest.  The outcome depends only on relative
paths (POSIX separators) and file contents, never on walk order, timestamps,
permissions, or the absolute location of the root.

- ``ignore`` takes ``fnmatch`` patterns (case-sensitive) matched against both
  the relative path and the base name of every file and directory; a matching
  directory is skipped entirely.
- Symbolic links and special files (FIFOs, sockets, devices) are rejected with
  ``DigestError`` rather than silently followed or skipped.

``render_manifest_json`` serialises a ``TreeDigest`` to stable JSON and
``parse_manifest_json`` reads it back, validating every record and the tree
digest.  Nothing is written to disk.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

MANIFEST_VERSION = 1
ALGORITHM = "sha256"

_CHUNK_SIZE = 1 << 16
_HEX_DIGEST = re.compile(r"[0-9a-f]{64}")


class DigestError(ValueError):
    """Raised for invalid arguments, unsupported tree entries, or bad manifests."""


@dataclass(frozen=True)
class FileDigest:
    """Digest of one regular file; ``path`` is relative and POSIX-style."""

    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class TreeDigest:
    """Digests of every included file, sorted by path, plus the tree digest."""

    digest: str
    files: tuple[FileDigest, ...]

    @property
    def total_size(self) -> int:
        """Combined size in bytes of all included files."""
        return sum(f.size for f in self.files)


def combine_digests(files: Iterable[FileDigest]) -> str:
    """Return the tree digest for ``files``, independent of their order.

    Each file contributes ``path NUL size NUL sha256 LF`` in path order, so
    renaming, resizing, or editing any file changes the result.
    """
    hasher = hashlib.sha256()
    for entry in sorted(files, key=lambda f: f.path):
        hasher.update(f"{entry.path}\0{entry.size}\0{entry.sha256}\n".encode("utf-8"))
    return hasher.hexdigest()


def digest_tree(root: str | os.PathLike[str], *, ignore: Iterable[str] = ()) -> TreeDigest:
    """Hash every regular file below ``root`` that no ``ignore`` pattern matches."""
    patterns = _validate_patterns(ignore)
    base = _validate_root(root)
    files = [
        FileDigest(path=rel, size=size, sha256=sha)
        for rel, size, sha in _walk(base, "", patterns)
    ]
    files.sort(key=lambda f: f.path)
    return TreeDigest(digest=combine_digests(files), files=tuple(files))


def render_manifest_json(tree: TreeDigest) -> str:
    """Serialise ``tree`` as indented JSON with sorted keys and a final newline."""
    if not isinstance(tree, TreeDigest):
        raise DigestError(f"expected a TreeDigest, got {type(tree).__name__}")
    manifest = {
        "version": MANIFEST_VERSION,
        "algorithm": ALGORITHM,
        "digest": tree.digest,
        "files": [
            {"path": f.path, "size": f.size, "sha256": f.sha256} for f in tree.files
        ],
    }
    return json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def parse_manifest_json(text: str) -> TreeDigest:
    """Rebuild a ``TreeDigest`` from ``render_manifest_json`` output.

    Raises ``DigestError`` naming the first malformed field or record, a
    duplicate path, or a tree digest that does not match the file records.
    """
    if not isinstance(text, str):
        raise DigestError(f"manifest must be a str, got {type(text).__name__}")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DigestError(f"manifest is not valid JSON: {exc.msg}") from None
    if not isinstance(data, dict):
        raise DigestError("manifest must be a JSON object")
    version = data.get("version")
    if type(version) is not int or version != MANIFEST_VERSION:
        raise DigestError(f"unsupported manifest version: {version!r}")
    if data.get("algorithm") != ALGORITHM:
        raise DigestError(f"unsupported manifest algorithm: {data.get('algorithm')!r}")
    digest = data.get("digest")
    if not isinstance(digest, str) or not _HEX_DIGEST.fullmatch(digest):
        raise DigestError("manifest digest must be 64 lowercase hex characters")
    records = data.get("files")
    if not isinstance(records, list):
        raise DigestError("manifest files must be a list")

    files = [_parse_record(index, record) for index, record in enumerate(records)]
    seen: set[str] = set()
    for entry in files:
        if entry.path in seen:
            raise DigestError(f"duplicate path in manifest: {entry.path!r}")
        seen.add(entry.path)
    files.sort(key=lambda f: f.path)
    if combine_digests(files) != digest:
        raise DigestError("manifest digest does not match its file records")
    return TreeDigest(digest=digest, files=tuple(files))


def _parse_record(index: int, record: object) -> FileDigest:
    if not isinstance(record, dict):
        raise DigestError(f"files[{index}] must be an object")
    path = record.get("path")
    if not isinstance(path, str) or not _is_relative_posix(path):
        raise DigestError(f"files[{index}].path must be a relative POSIX path")
    size = record.get("size")
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise DigestError(f"files[{index}].size must be a non-negative integer")
    sha = record.get("sha256")
    if not isinstance(sha, str) or not _HEX_DIGEST.fullmatch(sha):
        raise DigestError(f"files[{index}].sha256 must be 64 lowercase hex characters")
    return FileDigest(path=path, size=size, sha256=sha)


def _is_relative_posix(path: str) -> bool:
    if not path or path.startswith("/") or "\\" in path or "\0" in path:
        return False
    return all(part not in ("", ".", "..") for part in path.split("/"))


def _validate_patterns(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)):
        raise DigestError("ignore must be an iterable of patterns, not a single string")
    try:
        patterns = tuple(ignore)
    except TypeError:
        raise DigestError(f"ignore must be iterable, got {type(ignore).__name__}") from None
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip():
            raise DigestError(f"ignore patterns must be non-empty strings, got {pattern!r}")
    return patterns


def _validate_root(root: str | os.PathLike[str]) -> Path:
    if not isinstance(root, (str, os.PathLike)) or isinstance(root, bytes):
        raise DigestError(f"root must be a str or path, got {type(root).__name__}")
    if root == "":
        raise DigestError("root must not be empty")
    base = Path(root)
    if base.is_symlink():
        raise DigestError(f"root is a symbolic link: {base}")
    if not base.is_dir():
        raise DigestError(f"root is not a directory: {base}")
    return base


def _is_ignored(rel: str, name: str, patterns: tuple[str, ...]) -> bool:
    return any(
        fnmatch.fnmatchcase(rel, p) or fnmatch.fnmatchcase(name, p) for p in patterns
    )


def _walk(directory: Path, prefix: str, patterns: tuple[str, ...]) -> Iterable[tuple[str, int, str]]:
    with os.scandir(directory) as entries:
        ordered = sorted(entries, key=lambda e: e.name)
    for entry in ordered:
        rel = prefix + entry.name
        if _is_ignored(rel, entry.name, patterns):
            continue
        mode = entry.stat(follow_symlinks=False).st_mode
        if stat.S_ISLNK(mode):
            raise DigestError(f"symbolic links are not supported: {rel}")
        if stat.S_ISDIR(mode):
            yield from _walk(Path(entry.path), rel + "/", patterns)
        elif stat.S_ISREG(mode):
            yield rel, *_hash_file(Path(entry.path))
        else:
            raise DigestError(f"unsupported file type: {rel}")


def _hash_file(path: Path) -> tuple[int, str]:
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            hasher.update(chunk)
            size += len(chunk)
    return size, hasher.hexdigest()
