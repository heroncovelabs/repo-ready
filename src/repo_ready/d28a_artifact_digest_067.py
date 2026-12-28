"""Deterministic SHA-256 digests of directory file trees (variant d28a-067).

``digest_tree`` walks a directory, hashes every regular file and returns a
``TreeDigest`` whose files are sorted by their POSIX relative path, so the
same tree always yields the same result regardless of filesystem order.

- Ignore patterns are ``fnmatch`` globs (case-sensitive) matched against the
  full relative path and against each path component, so ``"*.pyc"`` skips
  matching files anywhere and ``"build"`` skips a whole directory.
- Symbolic links (including a symlinked root) and special files such as FIFOs
  are rejected with ``DigestError`` unless an ignore pattern skips them first.
- The tree digest is the SHA-256 of ``"<sha256>  <path>\\n"`` lines in
  manifest order, matching ``sha256sum`` output for the same files.

``to_manifest_json`` renders a stable JSON manifest and ``parse_manifest``
reads one back, rejecting malformed records.  Nothing is written to disk.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

MANIFEST_VERSION = 1

_CHUNK_SIZE = 1 << 16
_HEX_DIGEST = re.compile(r"[0-9a-f]{64}")


class DigestError(ValueError):
    """Raised for invalid arguments, unsupported tree entries or bad manifests."""


@dataclass(frozen=True)
class FileDigest:
    """Digest of one regular file; ``path`` is POSIX and relative to the root."""

    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class TreeDigest:
    """Digests of every included file, sorted by ``path``, plus the tree digest."""

    files: tuple[FileDigest, ...]
    tree_sha256: str

    @property
    def total_size(self) -> int:
        return sum(entry.size for entry in self.files)


def digest_tree(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> TreeDigest:
    """Hash every regular file under ``root`` that no ``ignore`` pattern matches."""
    patterns = _validate_patterns(ignore)
    if not isinstance(root, (str, os.PathLike)):
        raise DigestError(f"root must be a path, got {type(root).__name__}")
    if os.fspath(root) == "":
        raise DigestError("root must not be empty")
    root_path = Path(root)
    try:
        root_mode = root_path.lstat().st_mode
    except FileNotFoundError:
        raise DigestError(f"root does not exist: {root_path}") from None
    if stat.S_ISLNK(root_mode):
        raise DigestError(f"root is a symlink: {root_path}")
    if not stat.S_ISDIR(root_mode):
        raise DigestError(f"root is not a directory: {root_path}")

    files = [
        _digest_file(path, relative)
        for path, relative in _walk(root_path, PurePosixPath(), patterns)
    ]
    files.sort(key=lambda entry: entry.path)
    return TreeDigest(files=tuple(files), tree_sha256=_tree_sha256(files))


def to_manifest(tree: TreeDigest) -> dict[str, object]:
    """Return the manifest as plain JSON-compatible data."""
    return {
        "version": MANIFEST_VERSION,
        "tree_sha256": tree.tree_sha256,
        "total_size": tree.total_size,
        "files": [
            {"path": entry.path, "size": entry.size, "sha256": entry.sha256}
            for entry in tree.files
        ],
    }


def to_manifest_json(tree: TreeDigest) -> str:
    """Render the manifest as stable, indented JSON ending in a newline."""
    return json.dumps(to_manifest(tree), indent=2, sort_keys=True) + "\n"


def parse_manifest(text: str) -> TreeDigest:
    """Parse ``to_manifest_json`` output, validating every record and the digests."""
    if not isinstance(text, str):
        raise DigestError(f"manifest must be a str, got {type(text).__name__}")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DigestError(f"manifest is not valid JSON: {exc.msg}") from None
    if not isinstance(data, dict):
        raise DigestError("manifest must be a JSON object")
    if data.get("version") != MANIFEST_VERSION:
        raise DigestError(f"unsupported manifest version: {data.get('version')!r}")
    records = data.get("files")
    if not isinstance(records, list):
        raise DigestError("manifest 'files' must be a list")

    files = [_parse_record(index, record) for index, record in enumerate(records)]
    paths = [entry.path for entry in files]
    if paths != sorted(set(paths)):
        raise DigestError("manifest files must be sorted by path without duplicates")
    tree = TreeDigest(files=tuple(files), tree_sha256=_tree_sha256(files))
    if data.get("tree_sha256") != tree.tree_sha256:
        raise DigestError("manifest tree_sha256 does not match its files")
    if data.get("total_size") != tree.total_size:
        raise DigestError("manifest total_size does not match its files")
    return tree


def _validate_patterns(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, str):
        raise DigestError("ignore must be an iterable of patterns, not a single str")
    try:
        patterns = tuple(ignore)
    except TypeError:
        raise DigestError(f"ignore must be iterable, got {type(ignore).__name__}") from None
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise DigestError(f"ignore pattern must be a str, got {type(pattern).__name__}")
        if not pattern.strip():
            raise DigestError("ignore pattern must not be empty")
        if pattern.startswith("/") or "\\" in pattern:
            raise DigestError(f"ignore pattern must be a relative POSIX glob: {pattern!r}")
    return patterns


def _is_ignored(relative: PurePosixPath, patterns: tuple[str, ...]) -> bool:
    text = relative.as_posix()
    return any(
        fnmatchcase(text, pattern) or any(fnmatchcase(part, pattern) for part in relative.parts)
        for pattern in patterns
    )


def _walk(
    directory: Path, relative: PurePosixPath, patterns: tuple[str, ...]
) -> Iterator[tuple[Path, str]]:
    with os.scandir(directory) as entries:
        children = sorted(entries, key=lambda entry: entry.name)
    for child in children:
        child_relative = relative / child.name
        if _is_ignored(child_relative, patterns):
            continue
        if child.is_symlink():
            raise DigestError(f"symlinks are not supported: {child_relative.as_posix()}")
        if child.is_dir(follow_symlinks=False):
            yield from _walk(Path(child.path), child_relative, patterns)
        elif child.is_file(follow_symlinks=False):
            yield Path(child.path), child_relative.as_posix()
        else:
            raise DigestError(f"unsupported file type: {child_relative.as_posix()}")


def _digest_file(path: Path, relative: str) -> FileDigest:
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            hasher.update(chunk)
            size += len(chunk)
    return FileDigest(path=relative, size=size, sha256=hasher.hexdigest())


def _tree_sha256(files: Iterable[FileDigest]) -> str:
    hasher = hashlib.sha256()
    for entry in files:
        hasher.update(f"{entry.sha256}  {entry.path}\n".encode())
    return hasher.hexdigest()


def _parse_record(index: int, record: object) -> FileDigest:
    if not isinstance(record, dict) or set(record) != {"path", "size", "sha256"}:
        raise DigestError(f"file record {index} must have exactly path, size and sha256")
    path, size, sha256 = record["path"], record["size"], record["sha256"]
    if not isinstance(path, str) or not _is_clean_relative(path):
        raise DigestError(f"file record {index} has an invalid path: {path!r}")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise DigestError(f"file record {index} has an invalid size: {size!r}")
    if not isinstance(sha256, str) or not _HEX_DIGEST.fullmatch(sha256):
        raise DigestError(f"file record {index} has an invalid sha256: {sha256!r}")
    return FileDigest(path=path, size=size, sha256=sha256)


def _is_clean_relative(path: str) -> bool:
    parts = path.split("/")
    return bool(path) and "\\" not in path and all(part not in ("", ".", "..") for part in parts)
