"""Deterministic SHA-256 digests of directory file trees (variant d28a-137).

``digest_tree`` walks a directory, hashes every regular file and returns a
``TreeDigest`` whose ``files`` are sorted by POSIX relative path.  The tree's
``root_digest`` is the SHA-256 of the canonical JSON encoding of those file
records, so identical trees always produce identical digests regardless of
filesystem iteration order, timestamps or permissions.

Ignore patterns are ``fnmatch`` globs (case-sensitive) matched against both the
full relative path and each individual path component; an ignored directory is
skipped entirely.  Symlinks and other non-regular entries are rejected with
``DigestError`` rather than followed.

``manifest_json`` renders a ``TreeDigest`` as stable JSON text and
``parse_manifest`` reads it back, validating every record and the root digest.
Nothing is written to disk.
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
from pathlib import Path, PurePosixPath

MANIFEST_VERSION = 1

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class DigestError(ValueError):
    """Raised for invalid arguments, unsupported tree entries or bad manifests."""


@dataclass(frozen=True)
class FileDigest:
    """One regular file: its POSIX path relative to the root, size and SHA-256."""

    path: str
    size: int
    sha256: str

    def to_dict(self) -> dict[str, object]:
        return {"path": self.path, "size": self.size, "sha256": self.sha256}


@dataclass(frozen=True)
class TreeDigest:
    """Digest of a whole tree; ``files`` is sorted by ``path``."""

    root_digest: str
    files: tuple[FileDigest, ...]

    @property
    def total_size(self) -> int:
        return sum(entry.size for entry in self.files)

    def to_dict(self) -> dict[str, object]:
        return {
            "version": MANIFEST_VERSION,
            "root_digest": self.root_digest,
            "files": [entry.to_dict() for entry in self.files],
        }


def digest_tree(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> TreeDigest:
    """Hash every regular file under ``root`` that no ``ignore`` pattern matches."""
    root_path = _validate_root(root)
    patterns = _validate_patterns(ignore)
    files: list[FileDigest] = []
    _walk(root_path, PurePosixPath(), patterns, files)
    return _build_tree(files)


def manifest_json(tree: TreeDigest) -> str:
    """Render ``tree`` as indented JSON with sorted keys and a trailing newline."""
    if not isinstance(tree, TreeDigest):
        raise DigestError(f"tree must be a TreeDigest, got {type(tree).__name__}")
    return json.dumps(tree.to_dict(), indent=2, sort_keys=True) + "\n"


def parse_manifest(text: str) -> TreeDigest:
    """Parse and validate manifest JSON produced by ``manifest_json``."""
    if not isinstance(text, str):
        raise DigestError(f"manifest must be a str, got {type(text).__name__}")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DigestError(f"manifest is not valid JSON: {exc.msg}") from None
    if not isinstance(data, dict):
        raise DigestError("manifest must be a JSON object")
    expected_keys = {"version", "root_digest", "files"}
    if set(data) != expected_keys:
        raise DigestError(f"manifest keys must be exactly {sorted(expected_keys)}")
    if type(data["version"]) is not int or data["version"] != MANIFEST_VERSION:
        raise DigestError(f"unsupported manifest version: {data['version']!r}")
    if not isinstance(data["files"], list):
        raise DigestError("manifest 'files' must be a list")

    files = [_parse_record(index, record) for index, record in enumerate(data["files"])]
    paths = [entry.path for entry in files]
    if len(set(paths)) != len(paths):
        raise DigestError("manifest contains duplicate file paths")
    tree = _build_tree(files)
    if data["root_digest"] != tree.root_digest:
        raise DigestError("manifest root_digest does not match its file records")
    return tree


def _validate_root(root: object) -> Path:
    if not isinstance(root, (str, os.PathLike)):
        raise DigestError(f"root must be a str or path, got {type(root).__name__}")
    if isinstance(root, str) and not root:
        raise DigestError("root must not be empty")
    path = Path(root)
    if path.is_symlink():
        raise DigestError(f"root is a symlink: {path}")
    if not path.is_dir():
        raise DigestError(f"root is not a directory: {path}")
    return path


def _validate_patterns(ignore: object) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise DigestError("ignore must be an iterable of pattern strings")
    patterns = tuple(ignore)
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise DigestError(f"ignore pattern must be a str, got {type(pattern).__name__}")
        if not pattern:
            raise DigestError("ignore pattern must not be empty")
    return patterns


def _is_ignored(rel: PurePosixPath, patterns: tuple[str, ...]) -> bool:
    text = rel.as_posix()
    return any(
        fnmatchcase(text, pattern) or fnmatchcase(rel.name, pattern) for pattern in patterns
    )


def _walk(
    directory: Path,
    rel_dir: PurePosixPath,
    patterns: tuple[str, ...],
    files: list[FileDigest],
) -> None:
    with os.scandir(directory) as entries:
        children = sorted(entries, key=lambda entry: entry.name)
    for entry in children:
        rel = rel_dir / entry.name
        if _is_ignored(rel, patterns):
            continue
        mode = entry.stat(follow_symlinks=False).st_mode
        if stat.S_ISLNK(mode):
            raise DigestError(f"symlinks are not supported: {rel.as_posix()}")
        if stat.S_ISDIR(mode):
            _walk(Path(entry.path), rel, patterns, files)
        elif stat.S_ISREG(mode):
            files.append(_hash_file(Path(entry.path), rel.as_posix()))
        else:
            raise DigestError(f"unsupported file type: {rel.as_posix()}")


def _hash_file(path: Path, rel: str) -> FileDigest:
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            hasher.update(chunk)
            size += len(chunk)
    return FileDigest(path=rel, size=size, sha256=hasher.hexdigest())


def _build_tree(files: Iterable[FileDigest]) -> TreeDigest:
    ordered = tuple(sorted(files, key=lambda entry: entry.path))
    canonical = json.dumps(
        [entry.to_dict() for entry in ordered], sort_keys=True, separators=(",", ":")
    )
    root_digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return TreeDigest(root_digest=root_digest, files=ordered)


def _parse_record(index: int, record: object) -> FileDigest:
    where = f"files[{index}]"
    if not isinstance(record, dict):
        raise DigestError(f"{where} must be a JSON object")
    if set(record) != {"path", "size", "sha256"}:
        raise DigestError(f"{where} keys must be exactly ['path', 'sha256', 'size']")
    path, size, sha256 = record["path"], record["size"], record["sha256"]
    if not isinstance(path, str) or not _is_clean_relative(path):
        raise DigestError(f"{where}.path must be a normalized relative POSIX path")
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise DigestError(f"{where}.size must be a non-negative integer")
    if not isinstance(sha256, str) or not _SHA256_RE.fullmatch(sha256):
        raise DigestError(f"{where}.sha256 must be 64 lowercase hex characters")
    return FileDigest(path=path, size=size, sha256=sha256)


def _is_clean_relative(path: str) -> bool:
    if not path or path.startswith("/") or "\\" in path:
        return False
    return all(part not in ("", ".", "..") for part in path.split("/"))
