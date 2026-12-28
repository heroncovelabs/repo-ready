"""Deterministic SHA-256 digests of directory file trees (variant d28a-037).

``digest_tree`` walks a directory without following symlinks and hashes every
regular file.  Paths are reported relative to the root using ``/`` separators
and sorted, so the same tree always yields an identical ``TreeDigest``
regardless of filesystem enumeration order or host platform.

Ignore patterns use ``fnmatch`` syntax (case-sensitive).  A pattern containing
``/`` is matched against the whole relative path; any other pattern is matched
against each path component, so ``".git"`` or ``"*.pyc"`` apply at any depth.
Ignored directories are not descended into.

Symlinks and special files (FIFOs, sockets, devices) that are not ignored
raise ``DigestError``, as do undecodable file names.  The tree is only read.

``manifest_to_json`` renders a stable JSON manifest and ``parse_manifest``
validates and loads one back, rejecting malformed records and manifests whose
root digest does not match their file list.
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


class DigestError(ValueError):
    """Raised for invalid arguments, unsupported tree entries or bad manifests."""


@dataclass(frozen=True)
class FileDigest:
    """One regular file: its ``/``-separated path relative to the root."""

    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class TreeDigest:
    """Every hashed file, sorted by path, plus a digest over the whole list."""

    root_sha256: str
    files: tuple[FileDigest, ...]


def digest_tree(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> TreeDigest:
    """Hash every regular file under ``root`` that no ``ignore`` pattern matches."""
    root_path = _validate_root(root)
    patterns = _validate_patterns(ignore)
    files: list[FileDigest] = []
    _walk(root_path, (), patterns, files)
    files.sort(key=lambda item: item.path)
    return TreeDigest(root_sha256=_root_digest(files), files=tuple(files))


def manifest_to_json(digest: TreeDigest) -> str:
    """Render ``digest`` as a JSON manifest with stable key and file order."""
    if not isinstance(digest, TreeDigest):
        raise DigestError(f"digest must be a TreeDigest, got {type(digest).__name__}")
    manifest = {
        "version": MANIFEST_VERSION,
        "algorithm": ALGORITHM,
        "root_sha256": digest.root_sha256,
        "files": [
            {"path": item.path, "size": item.size, "sha256": item.sha256}
            for item in digest.files
        ],
    }
    return json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def parse_manifest(text: str) -> TreeDigest:
    """Load a manifest produced by ``manifest_to_json``, validating every field."""
    if not isinstance(text, str):
        raise DigestError(f"manifest must be a str, got {type(text).__name__}")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DigestError(f"manifest is not valid JSON: {exc.msg}") from None
    if not isinstance(data, dict):
        raise DigestError("manifest must be a JSON object")
    expected_keys = {"version", "algorithm", "root_sha256", "files"}
    if set(data) != expected_keys:
        raise DigestError(f"manifest keys must be exactly {sorted(expected_keys)}")
    if type(data["version"]) is not int or data["version"] != MANIFEST_VERSION:
        raise DigestError(f"unsupported manifest version: {data['version']!r}")
    if data["algorithm"] != ALGORITHM:
        raise DigestError(f"unsupported algorithm: {data['algorithm']!r}")
    if not isinstance(data["files"], list):
        raise DigestError("manifest 'files' must be a list")
    files = tuple(_parse_record(index, record) for index, record in enumerate(data["files"]))
    paths = [item.path for item in files]
    if paths != sorted(set(paths)):
        raise DigestError("manifest file paths must be unique and sorted")
    root_sha256 = data["root_sha256"]
    if root_sha256 != _root_digest(files):
        raise DigestError("manifest root_sha256 does not match its file list")
    return TreeDigest(root_sha256=root_sha256, files=files)


def _validate_root(root: str | os.PathLike[str]) -> Path:
    if not isinstance(root, (str, os.PathLike)):
        raise DigestError(f"root must be a str or path, got {type(root).__name__}")
    if isinstance(root, str) and not root:
        raise DigestError("root must not be empty")
    root_path = Path(root)
    if root_path.is_symlink():
        raise DigestError(f"root must not be a symlink: {root_path}")
    if not root_path.is_dir():
        raise DigestError(f"root is not a directory: {root_path}")
    return root_path


def _validate_patterns(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)):
        raise DigestError("ignore must be an iterable of patterns, not a single string")
    try:
        patterns = tuple(ignore)
    except TypeError:
        raise DigestError(f"ignore must be iterable, got {type(ignore).__name__}") from None
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise DigestError(f"ignore pattern must be a str, got {type(pattern).__name__}")
        if not pattern.strip():
            raise DigestError("ignore pattern must not be empty")
        if "\0" in pattern:
            raise DigestError(f"ignore pattern must not contain NUL: {pattern!r}")
        if pattern.startswith("/"):
            raise DigestError(f"ignore pattern must be relative: {pattern!r}")
    return patterns


def _is_ignored(parts: tuple[str, ...], patterns: tuple[str, ...]) -> bool:
    rel = "/".join(parts)
    for pattern in patterns:
        if "/" in pattern:
            if fnmatchcase(rel, pattern.rstrip("/")):
                return True
        elif fnmatchcase(parts[-1], pattern):
            return True
    return False


def _walk(
    directory: Path,
    prefix: tuple[str, ...],
    patterns: tuple[str, ...],
    files: list[FileDigest],
) -> None:
    try:
        with os.scandir(directory) as entries:
            children = sorted(entries, key=lambda entry: entry.name)
    except OSError as exc:
        raise DigestError(f"cannot list directory {directory}: {exc.strerror}") from None
    for entry in children:
        parts = (*prefix, entry.name)
        rel = "/".join(parts)
        try:
            rel.encode("utf-8")
        except UnicodeEncodeError:
            raise DigestError(f"file name is not valid UTF-8: {rel!r}") from None
        if _is_ignored(parts, patterns):
            continue
        mode = entry.stat(follow_symlinks=False).st_mode
        if stat.S_ISLNK(mode):
            raise DigestError(f"symlinks are not supported: {rel}")
        if stat.S_ISDIR(mode):
            _walk(Path(entry.path), parts, patterns, files)
        elif stat.S_ISREG(mode):
            files.append(_hash_file(Path(entry.path), rel))
        else:
            raise DigestError(f"unsupported file type: {rel}")


def _hash_file(path: Path, rel: str) -> FileDigest:
    hasher = hashlib.sha256()
    size = 0
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(_CHUNK_SIZE):
                hasher.update(chunk)
                size += len(chunk)
    except OSError as exc:
        raise DigestError(f"cannot read file {rel}: {exc.strerror}") from None
    return FileDigest(path=rel, size=size, sha256=hasher.hexdigest())


def _root_digest(files: Iterable[FileDigest]) -> str:
    # NUL cannot occur in file names, so each record is unambiguous.
    hasher = hashlib.sha256()
    for item in files:
        hasher.update(f"{item.path}\0{item.size}\0{item.sha256}\n".encode("utf-8"))
    return hasher.hexdigest()


def _parse_record(index: int, record: object) -> FileDigest:
    where = f"files[{index}]"
    if not isinstance(record, dict):
        raise DigestError(f"{where} must be a JSON object")
    if set(record) != {"path", "size", "sha256"}:
        raise DigestError(f"{where} keys must be exactly ['path', 'sha256', 'size']")
    path, size, sha256 = record["path"], record["size"], record["sha256"]
    if not isinstance(path, str) or not path:
        raise DigestError(f"{where}.path must be a non-empty string")
    if path.startswith("/") or "\0" in path or any(
        part in ("", ".", "..") for part in path.split("/")
    ):
        raise DigestError(f"{where}.path is not a normalized relative path: {path!r}")
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise DigestError(f"{where}.size must be a non-negative integer")
    if not isinstance(sha256, str) or not _HEX_DIGEST.fullmatch(sha256):
        raise DigestError(f"{where}.sha256 must be 64 lowercase hex characters")
    return FileDigest(path=path, size=size, sha256=sha256)
