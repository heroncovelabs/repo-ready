"""Deterministic SHA-256 digests of directory file trees (variant d28a-017).

``digest_tree`` walks a directory, hashes every regular file and returns a
``TreeDigest`` whose files are sorted by their POSIX-style relative path, so
the same tree always yields the same result regardless of filesystem order.

- Ignore patterns are ``fnmatch`` globs matched case-sensitively against the
  relative POSIX path; patterns without ``/`` also match any single path
  component, so ``"__pycache__"`` prunes that directory at every depth.
- Symlinks (and other non-regular entries such as FIFOs) are rejected with
  ``ArtifactDigestError`` unless an ignore pattern excludes them first.
- ``TreeDigest.to_json`` renders a stable JSON manifest and ``parse_manifest``
  reads one back, rejecting malformed records and mismatched root digests.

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
ALGORITHM = "sha256"

_CHUNK_SIZE = 1 << 16
_HEX_DIGEST = re.compile(r"[0-9a-f]{64}")
_RECORD_KEYS = frozenset({"path", "size", "sha256"})
_MANIFEST_KEYS = frozenset({"version", "algorithm", "root_digest", "files"})


class ArtifactDigestError(ValueError):
    """Raised for invalid arguments, unsupported tree entries or bad manifests."""


@dataclass(frozen=True)
class FileDigest:
    """Digest of one regular file, identified by its relative POSIX path."""

    path: str
    size: int
    sha256: str

    def to_record(self) -> dict[str, object]:
        """Return the JSON manifest record for this file."""
        return {"path": self.path, "size": self.size, "sha256": self.sha256}


@dataclass(frozen=True)
class TreeDigest:
    """Digests of every file in a tree plus one digest covering all of them.

    ``files`` is sorted by path; ``root_digest`` changes whenever any path,
    size or file content changes.
    """

    root_digest: str
    files: tuple[FileDigest, ...]

    def to_manifest(self) -> dict[str, object]:
        """Return the manifest as plain JSON-compatible data."""
        return {
            "version": MANIFEST_VERSION,
            "algorithm": ALGORITHM,
            "root_digest": self.root_digest,
            "files": [entry.to_record() for entry in self.files],
        }

    def to_json(self) -> str:
        """Render the manifest as stable, sorted, newline-terminated JSON."""
        return json.dumps(self.to_manifest(), indent=2, sort_keys=True) + "\n"


def compute_root_digest(files: Iterable[FileDigest]) -> str:
    """Combine file digests, in the given order, into one SHA-256 hex digest."""
    hasher = hashlib.sha256()
    for entry in files:
        hasher.update(_encode_path(entry.path))
        hasher.update(b"\0%d\0" % entry.size)
        hasher.update(entry.sha256.encode("ascii"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def digest_tree(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> TreeDigest:
    """Hash every regular file under ``root``, skipping ``ignore`` matches.

    Raises ``ArtifactDigestError`` when ``root`` is not a real directory, when
    an ignore pattern is invalid, or when a symlink, special file or
    non-UTF-8 name is found among the entries that are not ignored.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise ArtifactDigestError(f"root must be a path, got {type(root).__name__}")
    patterns = _validate_patterns(ignore)
    root_path = Path(root)
    if root_path.is_symlink():
        raise ArtifactDigestError(f"root is a symlink: {root_path}")
    if not root_path.is_dir():
        raise ArtifactDigestError(f"root is not a directory: {root_path}")

    files = sorted(_walk(root_path, "", patterns), key=lambda entry: entry.path)
    return TreeDigest(root_digest=compute_root_digest(files), files=tuple(files))


def parse_manifest(text: str) -> TreeDigest:
    """Parse and validate a JSON manifest produced by ``TreeDigest.to_json``."""
    if not isinstance(text, str):
        raise ArtifactDigestError(f"manifest must be str, got {type(text).__name__}")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ArtifactDigestError(f"manifest is not valid JSON: {exc.msg}") from None
    if not isinstance(data, dict):
        raise ArtifactDigestError("manifest must be a JSON object")
    if set(data) != _MANIFEST_KEYS:
        raise ArtifactDigestError(
            f"manifest keys must be exactly {sorted(_MANIFEST_KEYS)}, got {sorted(data)}"
        )
    if type(data["version"]) is not int or data["version"] != MANIFEST_VERSION:
        raise ArtifactDigestError(f"unsupported manifest version: {data['version']!r}")
    if data["algorithm"] != ALGORITHM:
        raise ArtifactDigestError(f"unsupported algorithm: {data['algorithm']!r}")
    if not isinstance(data["files"], list):
        raise ArtifactDigestError("manifest 'files' must be a list")

    files = tuple(_parse_record(index, record) for index, record in enumerate(data["files"]))
    paths = [entry.path for entry in files]
    if paths != sorted(set(paths)):
        raise ArtifactDigestError("manifest file paths must be unique and sorted")
    root_digest = data["root_digest"]
    if not _is_hex_digest(root_digest):
        raise ArtifactDigestError("manifest 'root_digest' must be 64 lowercase hex chars")
    if root_digest != compute_root_digest(files):
        raise ArtifactDigestError("manifest 'root_digest' does not match its files")
    return TreeDigest(root_digest=root_digest, files=files)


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
                f"ignore pattern must be str, got {type(pattern).__name__}"
            )
        if not pattern or pattern.startswith("/") or "\0" in pattern:
            raise ArtifactDigestError(f"invalid ignore pattern: {pattern!r}")
    return patterns


def _is_ignored(rel_path: str, name: str, patterns: tuple[str, ...]) -> bool:
    for pattern in patterns:
        if fnmatchcase(rel_path, pattern):
            return True
        if "/" not in pattern and fnmatchcase(name, pattern):
            return True
    return False


def _walk(directory: Path, prefix: str, patterns: tuple[str, ...]) -> Iterable[FileDigest]:
    try:
        with os.scandir(directory) as scan:
            entries = sorted(scan, key=lambda entry: entry.name)
    except OSError as exc:
        raise ArtifactDigestError(f"cannot list directory {directory}: {exc.strerror}") from None

    for entry in entries:
        rel_path = prefix + entry.name
        if _is_ignored(rel_path, entry.name, patterns):
            continue
        _encode_path(rel_path)
        mode = entry.stat(follow_symlinks=False).st_mode
        if stat.S_ISLNK(mode):
            raise ArtifactDigestError(f"symlinks are not allowed: {rel_path}")
        if stat.S_ISDIR(mode):
            yield from _walk(Path(entry.path), rel_path + "/", patterns)
        elif stat.S_ISREG(mode):
            yield _digest_file(Path(entry.path), rel_path)
        else:
            raise ArtifactDigestError(f"unsupported file type: {rel_path}")


def _digest_file(path: Path, rel_path: str) -> FileDigest:
    hasher = hashlib.sha256()
    size = 0
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(_CHUNK_SIZE):
                hasher.update(chunk)
                size += len(chunk)
    except OSError as exc:
        raise ArtifactDigestError(f"cannot read file {rel_path}: {exc.strerror}") from None
    return FileDigest(path=rel_path, size=size, sha256=hasher.hexdigest())


def _parse_record(index: int, record: object) -> FileDigest:
    where = f"manifest file record {index}"
    if not isinstance(record, dict):
        raise ArtifactDigestError(f"{where} must be a JSON object")
    if set(record) != _RECORD_KEYS:
        raise ArtifactDigestError(
            f"{where} keys must be exactly {sorted(_RECORD_KEYS)}, got {sorted(record)}"
        )
    path, size, digest = record["path"], record["size"], record["sha256"]
    if not _is_valid_rel_path(path):
        raise ArtifactDigestError(f"{where} has invalid path: {path!r}")
    if type(size) is not int or size < 0:
        raise ArtifactDigestError(f"{where} size must be a non-negative int, got {size!r}")
    if not _is_hex_digest(digest):
        raise ArtifactDigestError(f"{where} sha256 must be 64 lowercase hex chars")
    return FileDigest(path=path, size=size, sha256=digest)


def _is_valid_rel_path(path: object) -> bool:
    if not isinstance(path, str) or "\0" in path:
        return False
    return all(part not in ("", ".", "..") for part in path.split("/"))


def _is_hex_digest(value: object) -> bool:
    return isinstance(value, str) and _HEX_DIGEST.fullmatch(value) is not None


def _encode_path(rel_path: str) -> bytes:
    try:
        return rel_path.encode("utf-8")
    except UnicodeEncodeError:
        raise ArtifactDigestError(f"path is not valid UTF-8: {rel_path!r}") from None
