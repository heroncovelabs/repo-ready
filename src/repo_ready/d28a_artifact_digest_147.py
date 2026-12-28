"""Deterministic SHA-256 digests of directory file trees (variant d28a-147).

``digest_tree`` walks a directory, hashes every regular file and combines the
results into a single root digest.  The result depends only on relative file
paths and file contents, never on traversal order, timestamps, permissions or
the absolute location of the tree, so the same tree always yields the same
``TreeDigest``.

- ``ignore`` holds ``fnmatch``-style patterns.  A pattern matches an entry when
  it matches the entry's POSIX relative path or its base name; ignored
  directories are skipped entirely.
- Symlinks are rejected anywhere in the tree (including the root) unless they
  are ignored, as are other non-regular files such as FIFOs and sockets.
- ``TreeDigest.to_json`` renders a canonical JSON manifest and
  ``parse_manifest`` reads one back, validating every record.

The module only reads from the filesystem.  All problems raise ``DigestError``.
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
ALGORITHM = "sha256"

_CHUNK_SIZE = 1 << 16
_HEX_DIGEST = re.compile(r"[0-9a-f]{64}")
_MANIFEST_KEYS = frozenset(
    {"version", "algorithm", "root_digest", "file_count", "total_size", "files"}
)
_RECORD_KEYS = frozenset({"path", "size", "sha256"})


class DigestError(ValueError):
    """Raised for invalid arguments, unsupported tree entries or bad manifests."""


@dataclass(frozen=True)
class FileDigest:
    """Digest of one regular file; ``path`` is POSIX-style and relative to the root."""

    path: str
    size: int
    sha256: str

    def to_record(self) -> dict[str, str | int]:
        return {"path": self.path, "size": self.size, "sha256": self.sha256}


@dataclass(frozen=True)
class TreeDigest:
    """Digest of a whole tree; ``files`` is sorted by ``path``."""

    root_digest: str
    files: tuple[FileDigest, ...]

    @property
    def total_size(self) -> int:
        return sum(f.size for f in self.files)

    def to_manifest(self) -> dict[str, object]:
        return {
            "version": MANIFEST_VERSION,
            "algorithm": ALGORITHM,
            "root_digest": self.root_digest,
            "file_count": len(self.files),
            "total_size": self.total_size,
            "files": [f.to_record() for f in self.files],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        """Render the manifest as JSON with sorted keys and a trailing newline."""
        if indent is not None and (isinstance(indent, bool) or not isinstance(indent, int) or indent < 0):
            raise DigestError(f"indent must be a non-negative integer or None, got {indent!r}")
        return json.dumps(self.to_manifest(), indent=indent, sort_keys=True) + "\n"


def compute_root_digest(files: Iterable[FileDigest]) -> str:
    """Combine file digests into one digest, independent of input order."""
    records = sorted((f.to_record() for f in files), key=lambda r: r["path"])
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def digest_tree(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> TreeDigest:
    """Hash every regular file under ``root`` that no ``ignore`` pattern matches."""
    patterns = _validate_patterns(ignore)
    root_path = _validate_root(root)
    files: list[FileDigest] = []
    _walk(root_path, "", patterns, files)
    files.sort(key=lambda f: f.path)
    return TreeDigest(root_digest=compute_root_digest(files), files=tuple(files))


def parse_manifest(text: str) -> TreeDigest:
    """Parse and fully validate a JSON manifest produced by ``TreeDigest.to_json``."""
    if not isinstance(text, str):
        raise DigestError(f"manifest must be a str, got {type(text).__name__}")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DigestError(f"manifest is not valid JSON: {exc.msg} at line {exc.lineno}") from None
    if not isinstance(data, dict):
        raise DigestError("manifest must be a JSON object")
    if set(data) != _MANIFEST_KEYS:
        raise DigestError(f"manifest keys must be exactly {sorted(_MANIFEST_KEYS)}, got {sorted(data)}")
    if data["version"] != MANIFEST_VERSION or isinstance(data["version"], bool):
        raise DigestError(f"unsupported manifest version {data['version']!r}")
    if data["algorithm"] != ALGORITHM:
        raise DigestError(f"unsupported algorithm {data['algorithm']!r}")
    if not isinstance(data["files"], list):
        raise DigestError("manifest 'files' must be a list")

    files = tuple(_parse_record(index, record) for index, record in enumerate(data["files"]))
    paths = [f.path for f in files]
    if paths != sorted(set(paths)):
        raise DigestError("manifest files must be sorted by path with no duplicates")
    if data["file_count"] != len(files) or isinstance(data["file_count"], bool):
        raise DigestError(f"file_count {data['file_count']!r} does not match {len(files)} records")
    tree = TreeDigest(root_digest=compute_root_digest(files), files=files)
    if data["total_size"] != tree.total_size or isinstance(data["total_size"], bool):
        raise DigestError(f"total_size {data['total_size']!r} does not match records ({tree.total_size})")
    if data["root_digest"] != tree.root_digest:
        raise DigestError("root_digest does not match the file records")
    return tree


def _validate_patterns(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)):
        raise DigestError("ignore must be an iterable of patterns, not a single string")
    try:
        patterns = tuple(ignore)
    except TypeError:
        raise DigestError(f"ignore must be an iterable of patterns, got {type(ignore).__name__}") from None
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise DigestError(f"ignore pattern must be a str, got {type(pattern).__name__}")
        if not pattern or not pattern.strip():
            raise DigestError("ignore pattern must not be empty")
        if "\x00" in pattern:
            raise DigestError(f"ignore pattern must not contain NUL: {pattern!r}")
        if pattern.startswith("/"):
            raise DigestError(f"ignore pattern must be relative, got {pattern!r}")
    return patterns


def _validate_root(root: str | os.PathLike[str]) -> Path:
    if not isinstance(root, (str, os.PathLike)) or isinstance(root, bytes):
        raise DigestError(f"root must be a str or path, got {type(root).__name__}")
    path = Path(root)
    if not str(root):
        raise DigestError("root must not be empty")
    if path.is_symlink():
        raise DigestError(f"root is a symlink: {path}")
    if not path.exists():
        raise DigestError(f"root does not exist: {path}")
    if not path.is_dir():
        raise DigestError(f"root is not a directory: {path}")
    return path


def _is_ignored(rel_path: str, name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatchcase(rel_path, p) or fnmatchcase(name, p) for p in patterns)


def _walk(directory: Path, prefix: str, patterns: tuple[str, ...], out: list[FileDigest]) -> None:
    try:
        entries = sorted(os.scandir(directory), key=lambda e: e.name)
    except OSError as exc:
        raise DigestError(f"cannot list directory {prefix or '.'}: {exc.strerror}") from None
    for entry in entries:
        rel_path = f"{prefix}{entry.name}"
        if _is_ignored(rel_path, entry.name, patterns):
            continue
        try:
            rel_path.encode("utf-8")
        except UnicodeEncodeError:
            raise DigestError(f"path is not valid UTF-8: {rel_path!r}") from None
        mode = entry.stat(follow_symlinks=False).st_mode
        if stat.S_ISLNK(mode):
            raise DigestError(f"symlinks are not allowed: {rel_path}")
        if stat.S_ISDIR(mode):
            _walk(Path(entry.path), f"{rel_path}/", patterns, out)
        elif stat.S_ISREG(mode):
            out.append(_digest_file(Path(entry.path), rel_path))
        else:
            raise DigestError(f"unsupported file type: {rel_path}")


def _digest_file(path: Path, rel_path: str) -> FileDigest:
    hasher = hashlib.sha256()
    size = 0
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(_CHUNK_SIZE):
                hasher.update(chunk)
                size += len(chunk)
    except OSError as exc:
        raise DigestError(f"cannot read file {rel_path}: {exc.strerror}") from None
    return FileDigest(path=rel_path, size=size, sha256=hasher.hexdigest())


def _parse_record(index: int, record: object) -> FileDigest:
    if not isinstance(record, dict) or set(record) != _RECORD_KEYS:
        raise DigestError(f"file record {index}: must be an object with keys {sorted(_RECORD_KEYS)}")
    path, size, digest = record["path"], record["size"], record["sha256"]
    if not isinstance(path, str) or not path:
        raise DigestError(f"file record {index}: path must be a non-empty string")
    parts = path.split("/")
    if path.startswith("/") or any(part in ("", ".", "..") for part in parts):
        raise DigestError(f"file record {index}: path must be a normalized relative path, got {path!r}")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise DigestError(f"file record {index}: size must be a non-negative integer")
    if not isinstance(digest, str) or not _HEX_DIGEST.fullmatch(digest):
        raise DigestError(f"file record {index}: sha256 must be 64 lowercase hex characters")
    return FileDigest(path=path, size=size, sha256=digest)
