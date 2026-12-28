"""Deterministic SHA-256 digests for directory file trees (variant d28a-167).

``hash_tree`` walks a directory without following symlinks and hashes every
regular file.  The result is a frozen ``DirectoryDigest`` whose files are
sorted by their POSIX relative path, so the same tree always yields the same
manifest and the same aggregate ``digest``.

- ``ignore_patterns`` are ``fnmatch`` globs.  A pattern is tested against the
  entry's relative POSIX path and against its basename; a matching directory is
  pruned, and a matching file is skipped.  Ignored entries are never inspected,
  so an ignored symlink does not cause an error.
- Any symlink that is not ignored, and any entry that is neither a regular file
  nor a directory (FIFO, socket, device), raises ``ArtifactDigestError``.
- ``manifest_to_json`` renders a manifest; ``parse_manifest`` validates one back
  into a ``DirectoryDigest`` and rejects malformed records.

The module is stdlib-only and performs no writes; it only reads the tree.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from os import PathLike
from typing import Any

MANIFEST_VERSION = 1
ALGORITHM = "sha256"

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class ArtifactDigestError(ValueError):
    """Raised for invalid arguments, symlinks, unsupported entries, or bad manifests."""


@dataclass(frozen=True)
class FileDigest:
    """One regular file: POSIX relative path, byte size, and SHA-256 hex digest."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _check_relative_path(self.path)
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0:
            raise ArtifactDigestError(f"size of {self.path!r} must be a non-negative int")
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise ArtifactDigestError(f"sha256 of {self.path!r} must be 64 lowercase hex chars")


@dataclass(frozen=True)
class DirectoryDigest:
    """Ordered file digests plus an aggregate digest over the whole tree."""

    files: tuple[FileDigest, ...]
    digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.files, tuple) or not all(isinstance(f, FileDigest) for f in self.files):
            raise ArtifactDigestError("files must be a tuple of FileDigest")
        paths = [f.path for f in self.files]
        if paths != sorted(paths) or len(set(paths)) != len(paths):
            raise ArtifactDigestError("files must be unique and sorted by path")
        if not isinstance(self.digest, str) or not _SHA256_RE.fullmatch(self.digest):
            raise ArtifactDigestError("tree digest must be 64 lowercase hex chars")
        if _aggregate(self.files) != self.digest:
            raise ArtifactDigestError("tree digest does not match file digests")


def _check_relative_path(path: object) -> None:
    if not isinstance(path, str) or not path:
        raise ArtifactDigestError("path must be a non-empty string")
    if "\x00" in path or "\\" in path:
        raise ArtifactDigestError(f"path {path!r} contains NUL or backslash")
    parts = path.split("/")
    if path.startswith("/") or any(p in ("", ".", "..") for p in parts):
        raise ArtifactDigestError(f"path {path!r} must be a normalized relative POSIX path")


def _aggregate(files: Iterable[FileDigest]) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(f"{f.path}\x00{f.size}\x00{f.sha256}\n".encode("utf-8"))
    return h.hexdigest()


def _validate_patterns(ignore_patterns: Iterable[str] | None) -> tuple[str, ...]:
    if ignore_patterns is None:
        return ()
    if isinstance(ignore_patterns, (str, bytes)):
        raise ArtifactDigestError("ignore_patterns must be an iterable of str, not a single string")
    try:
        patterns = tuple(ignore_patterns)
    except TypeError as exc:
        raise ArtifactDigestError("ignore_patterns must be an iterable of str") from exc
    for p in patterns:
        if not isinstance(p, str) or not p.strip():
            raise ArtifactDigestError("ignore pattern must be a non-empty string")
        if "\x00" in p:
            raise ArtifactDigestError(f"ignore pattern {p!r} contains NUL")
    return patterns


def _is_ignored(rel: str, name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(rel, p) or fnmatch.fnmatchcase(name, p) for p in patterns)


def hash_file(path: str | PathLike[str], record_path: str | None = None) -> FileDigest:
    """Hash one regular file (symlinks are rejected).

    The returned record uses ``record_path`` when given, otherwise the file's
    basename, so absolute input paths never leak into manifests.
    """
    if not isinstance(path, (str, PathLike)):
        raise ArtifactDigestError("path must be str or PathLike")
    p = os.fspath(path)
    if not isinstance(p, str) or not p:
        raise ArtifactDigestError("path must be a non-empty string")
    if os.path.islink(p):
        raise ArtifactDigestError(f"refusing to hash symlink {p!r}")
    if not os.path.isfile(p):
        raise ArtifactDigestError(f"{p!r} is not a regular file")
    rec = record_path if record_path is not None else os.path.basename(p)
    h = hashlib.sha256()
    size = 0
    with open(p, "rb") as fh:
        while chunk := fh.read(_CHUNK_SIZE):
            size += len(chunk)
            h.update(chunk)
    return FileDigest(path=rec, size=size, sha256=h.hexdigest())


def hash_tree(
    root: str | PathLike[str],
    ignore_patterns: Iterable[str] | None = None,
) -> DirectoryDigest:
    """Hash every regular file under ``root`` (a directory) deterministically.

    Raises ``ArtifactDigestError`` if ``root`` is not an existing non-symlink
    directory, if a non-ignored symlink or special file is encountered, or if
    arguments are invalid.
    """
    if not isinstance(root, (str, PathLike)):
        raise ArtifactDigestError("root must be str or PathLike")
    base = os.fspath(root)
    if not isinstance(base, str) or not base:
        raise ArtifactDigestError("root must be a non-empty path")
    patterns = _validate_patterns(ignore_patterns)
    if os.path.islink(base):
        raise ArtifactDigestError(f"root {base!r} is a symlink")
    if not os.path.exists(base):
        raise ArtifactDigestError(f"root {base!r} does not exist")
    if not os.path.isdir(base):
        raise ArtifactDigestError(f"root {base!r} is not a directory")

    records: list[FileDigest] = []
    stack: list[tuple[str, str]] = [(base, "")]
    while stack:
        abs_dir, rel_dir = stack.pop()
        with os.scandir(abs_dir) as it:
            entries = sorted(it, key=lambda e: e.name)
        for entry in entries:
            rel = f"{rel_dir}{entry.name}"
            if _is_ignored(rel, entry.name, patterns):
                continue
            if entry.is_symlink():
                raise ArtifactDigestError(f"symlink not allowed: {rel!r}")
            if entry.is_dir(follow_symlinks=False):
                stack.append((entry.path, rel + "/"))
            elif entry.is_file(follow_symlinks=False):
                size = entry.stat(follow_symlinks=False).st_size
                h = hashlib.sha256()
                with open(entry.path, "rb") as fh:
                    while chunk := fh.read(_CHUNK_SIZE):
                        h.update(chunk)
                records.append(FileDigest(path=rel, size=size, sha256=h.hexdigest()))
            else:
                raise ArtifactDigestError(f"unsupported special file: {rel!r}")

    records.sort(key=lambda f: f.path)
    return DirectoryDigest(files=tuple(records), digest=_aggregate(records))


def manifest_dict(digest: DirectoryDigest) -> dict[str, Any]:
    """Return the JSON-ready manifest mapping for ``digest``."""
    if not isinstance(digest, DirectoryDigest):
        raise ArtifactDigestError("digest must be a DirectoryDigest")
    return {
        "version": MANIFEST_VERSION,
        "algorithm": ALGORITHM,
        "digest": digest.digest,
        "files": [{"path": f.path, "size": f.size, "sha256": f.sha256} for f in digest.files],
    }


def manifest_to_json(digest: DirectoryDigest) -> str:
    """Serialize ``digest`` as canonical JSON (sorted keys, 2-space indent, trailing newline)."""
    return json.dumps(manifest_dict(digest), sort_keys=True, indent=2) + "\n"


def parse_manifest(text: str) -> DirectoryDigest:
    """Parse and validate a manifest produced by ``manifest_to_json``."""
    if not isinstance(text, str):
        raise ArtifactDigestError("manifest must be a str")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ArtifactDigestError(f"manifest is not valid JSON: {exc.msg}") from exc
    if not isinstance(data, Mapping):
        raise ArtifactDigestError("manifest must be a JSON object")
    if data.get("version") != MANIFEST_VERSION or isinstance(data.get("version"), bool):
        raise ArtifactDigestError(f"unsupported manifest version: {data.get('version')!r}")
    if data.get("algorithm") != ALGORITHM:
        raise ArtifactDigestError(f"unsupported algorithm: {data.get('algorithm')!r}")
    raw_files = data.get("files")
    if not isinstance(raw_files, list):
        raise ArtifactDigestError("manifest 'files' must be a list")
    files: list[FileDigest] = []
    for i, rec in enumerate(raw_files):
        if not isinstance(rec, Mapping) or set(rec) != {"path", "size", "sha256"}:
            raise ArtifactDigestError(f"file record {i} must have exactly path, size, sha256")
        files.append(FileDigest(path=rec["path"], size=rec["size"], sha256=rec["sha256"]))
    return DirectoryDigest(files=tuple(files), digest=_expect_str(data, "digest"))


def _expect_str(data: Mapping[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str):
        raise ArtifactDigestError(f"manifest {key!r} must be a string")
    return value
