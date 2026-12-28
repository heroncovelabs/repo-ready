"""Deterministic SHA-256 digests of directory file trees (variant d28a-197).

``digest_tree`` walks a directory without modifying anything and returns a
``TreeDigest``: one ``FileDigest`` per regular file, sorted by POSIX-style
relative path, plus a single tree digest computed over that sorted listing.
The same tree contents therefore always produce the same result regardless of
filesystem enumeration order, timestamps, or permissions.

Ignore patterns are ``fnmatch`` globs (case-sensitive).  A pattern matches an
entry when it matches the entry's full relative path or any single component
of it, so ``"*.pyc"`` skips compiled files everywhere and ``"build"`` prunes
every ``build`` directory.  Symbolic links and special files (sockets, FIFOs,
devices) that are not ignored raise ``DigestError``; nothing is followed.

``manifest_json`` renders a ``TreeDigest`` as canonical JSON and
``parse_manifest`` validates such a document back into a ``TreeDigest``,
rejecting malformed records and manifests whose tree digest does not match
their file list.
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

ALGORITHM = "sha256"
MANIFEST_VERSION = 1

_CHUNK_SIZE = 1 << 16
_HEX_DIGEST = re.compile(r"[0-9a-f]{64}")
_MANIFEST_KEYS = frozenset({"version", "algorithm", "digest", "files"})
_RECORD_KEYS = frozenset({"path", "size", "sha256"})


class DigestError(ValueError):
    """Raised for invalid arguments, unreadable trees, or malformed manifests."""


@dataclass(frozen=True)
class FileDigest:
    """Content digest of one regular file, keyed by its relative POSIX path."""

    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class TreeDigest:
    """Digests of every included file, sorted by path, and the tree digest."""

    files: tuple[FileDigest, ...]
    digest: str
    algorithm: str = ALGORITHM

    @property
    def total_size(self) -> int:
        """Sum of the sizes of all included files."""
        return sum(entry.size for entry in self.files)


def digest_tree(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> TreeDigest:
    """Hash every regular file under ``root`` that no ``ignore`` pattern matches."""
    patterns = _validate_patterns(ignore)
    base = Path(root)
    if base.is_symlink():
        raise DigestError(f"root must not be a symbolic link: {base}")
    if not base.is_dir():
        raise DigestError(f"root is not a directory: {base}")
    files: list[FileDigest] = []
    _walk(base, (), patterns, files)
    files.sort(key=lambda entry: entry.path)
    return TreeDigest(files=tuple(files), digest=_tree_digest(files))


def manifest_json(tree: TreeDigest) -> str:
    """Render ``tree`` as canonical, newline-terminated JSON."""
    if not isinstance(tree, TreeDigest):
        raise DigestError(f"expected TreeDigest, got {type(tree).__name__}")
    document = {
        "version": MANIFEST_VERSION,
        "algorithm": tree.algorithm,
        "digest": tree.digest,
        "files": [
            {"path": entry.path, "size": entry.size, "sha256": entry.sha256}
            for entry in tree.files
        ],
    }
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


def parse_manifest(text: str) -> TreeDigest:
    """Validate a JSON manifest produced by ``manifest_json``."""
    if not isinstance(text, str):
        raise DigestError(f"manifest must be str, got {type(text).__name__}")
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DigestError(f"manifest is not valid JSON: {exc.msg}") from None
    if not isinstance(document, dict):
        raise DigestError("manifest must be a JSON object")
    if set(document) != _MANIFEST_KEYS:
        raise DigestError(f"manifest keys must be exactly {sorted(_MANIFEST_KEYS)}")
    if isinstance(document["version"], bool) or document["version"] != MANIFEST_VERSION:
        raise DigestError(f"unsupported manifest version: {document['version']!r}")
    if document["algorithm"] != ALGORITHM:
        raise DigestError(f"unsupported algorithm: {document['algorithm']!r}")
    if not isinstance(document["files"], list):
        raise DigestError("manifest 'files' must be a list")
    files = [_parse_record(index, record) for index, record in enumerate(document["files"])]
    paths = [entry.path for entry in files]
    for previous, current in zip(paths, paths[1:]):
        if previous >= current:
            raise DigestError(f"file paths must be unique and sorted: {current!r}")
    digest = _require_hex(document["digest"], "manifest 'digest'")
    if digest != _tree_digest(files):
        raise DigestError("manifest digest does not match its file records")
    return TreeDigest(files=tuple(files), digest=digest)


def _validate_patterns(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)):
        raise DigestError("ignore must be an iterable of patterns, not a single string")
    try:
        patterns = tuple(ignore)
    except TypeError:
        raise DigestError(f"ignore must be iterable, got {type(ignore).__name__}") from None
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise DigestError(f"ignore pattern must be str, got {type(pattern).__name__}")
        if not pattern:
            raise DigestError("ignore pattern must not be empty")
    return patterns


def _is_ignored(parts: tuple[str, ...], patterns: tuple[str, ...]) -> bool:
    relative = "/".join(parts)
    return any(
        fnmatchcase(relative, pattern) or any(fnmatchcase(part, pattern) for part in parts)
        for pattern in patterns
    )


def _walk(
    directory: Path,
    parts: tuple[str, ...],
    patterns: tuple[str, ...],
    files: list[FileDigest],
) -> None:
    try:
        with os.scandir(directory) as entries:
            children = sorted(entry.name for entry in entries)
    except OSError as exc:
        raise DigestError(f"cannot list directory {_display(parts)}: {exc.strerror}") from None
    for name in children:
        child_parts = (*parts, name)
        if _is_ignored(child_parts, patterns):
            continue
        child = directory / name
        relative = "/".join(child_parts)
        try:
            mode = child.lstat().st_mode
        except OSError as exc:
            raise DigestError(f"cannot stat {relative!r}: {exc.strerror}") from None
        if stat.S_ISLNK(mode):
            raise DigestError(f"symbolic links are not allowed: {relative!r}")
        if stat.S_ISDIR(mode):
            _walk(child, child_parts, patterns, files)
        elif stat.S_ISREG(mode):
            files.append(_digest_file(child, relative))
        else:
            raise DigestError(f"unsupported file type: {relative!r}")


def _digest_file(path: Path, relative: str) -> FileDigest:
    hasher = hashlib.sha256()
    size = 0
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(_CHUNK_SIZE):
                hasher.update(chunk)
                size += len(chunk)
    except OSError as exc:
        raise DigestError(f"cannot read {relative!r}: {exc.strerror}") from None
    return FileDigest(path=relative, size=size, sha256=hasher.hexdigest())


def _tree_digest(files: Iterable[FileDigest]) -> str:
    listing = [[entry.path, entry.size, entry.sha256] for entry in files]
    canonical = json.dumps(listing, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def _parse_record(index: int, record: object) -> FileDigest:
    label = f"files[{index}]"
    if not isinstance(record, dict):
        raise DigestError(f"{label} must be a JSON object")
    if set(record) != _RECORD_KEYS:
        raise DigestError(f"{label} keys must be exactly {sorted(_RECORD_KEYS)}")
    path = record["path"]
    if not isinstance(path, str) or not path:
        raise DigestError(f"{label}.path must be a non-empty string")
    if path.startswith("/") or any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestError(f"{label}.path must be a normalized relative path: {path!r}")
    size = record["size"]
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise DigestError(f"{label}.size must be a non-negative integer")
    sha256 = _require_hex(record["sha256"], f"{label}.sha256")
    return FileDigest(path=path, size=size, sha256=sha256)


def _require_hex(value: object, label: str) -> str:
    if not isinstance(value, str) or not _HEX_DIGEST.fullmatch(value):
        raise DigestError(f"{label} must be 64 lowercase hex characters")
    return value


def _display(parts: tuple[str, ...]) -> str:
    return repr("/".join(parts)) if parts else "root"
