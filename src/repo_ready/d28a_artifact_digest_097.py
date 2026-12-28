"""Deterministic SHA-256 digests of directory file trees (variant d28a-097).

``digest_tree`` walks a directory without following symlinks and hashes every
regular file.  Entries are sorted by their POSIX relative path, so the same
tree always yields the same ``DirectoryDigest``.  Ignore patterns are shell
globs matched (case-sensitively) against either an entry's basename or its
full relative POSIX path; a matching directory is pruned wholesale.

Symlinks, special files (FIFOs, sockets, devices) and unreadable entries are
rejected with ``DigestError``.  Nothing is written to disk and no external
dependencies are used; ``to_manifest`` and ``parse_manifest`` only convert
between a ``DirectoryDigest`` and a JSON string.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import PurePosixPath
from typing import Any

__all__ = [
    "MANIFEST_VERSION",
    "DigestError",
    "FileDigest",
    "DirectoryDigest",
    "digest_tree",
    "to_manifest",
    "parse_manifest",
]

MANIFEST_VERSION = 1

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class DigestError(ValueError):
    """Raised for invalid arguments, unsafe trees, or malformed manifests."""


@dataclass(frozen=True)
class FileDigest:
    """Digest of one regular file; ``path`` is a relative POSIX path."""

    path: str
    sha256: str
    size: int

    def __post_init__(self) -> None:
        _check_relpath(self.path, "path")
        if not isinstance(self.sha256, str) or _SHA256_RE.fullmatch(self.sha256) is None:
            raise DigestError(f"sha256 for {self.path!r} must be 64 lowercase hex characters")
        if not _is_plain_int(self.size) or self.size < 0:
            raise DigestError(f"size for {self.path!r} must be a non-negative integer")


@dataclass(frozen=True)
class DirectoryDigest:
    """Ordered file digests plus a single digest over the whole tree."""

    files: tuple[FileDigest, ...]
    tree_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.files, tuple) or not all(
            isinstance(f, FileDigest) for f in self.files
        ):
            raise DigestError("files must be a tuple of FileDigest")
        paths = [f.path for f in self.files]
        if paths != sorted(paths) or len(set(paths)) != len(paths):
            raise DigestError("files must be sorted by path with no duplicates")
        if not isinstance(self.tree_sha256, str) or _SHA256_RE.fullmatch(self.tree_sha256) is None:
            raise DigestError("tree_sha256 must be 64 lowercase hex characters")
        if self.tree_sha256 != _tree_hash(self.files):
            raise DigestError("tree_sha256 does not match the file digests")


def _is_plain_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_relpath(path: object, label: str) -> None:
    if not isinstance(path, str) or not path:
        raise DigestError(f"{label} must be a non-empty string")
    if "\\" in path or "\x00" in path:
        raise DigestError(f"{label} {path!r} must use '/' and contain no NUL or backslash")
    pure = PurePosixPath(path)
    if pure.is_absolute() or any(part in ("", ".", "..") for part in pure.parts):
        raise DigestError(f"{label} {path!r} must be a clean relative path")
    if pure.as_posix() != path:
        raise DigestError(f"{label} {path!r} must be a normalized relative path")


def _tree_hash(files: Iterable[FileDigest]) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(f"{f.path}\x00{f.sha256}\x00{f.size}\n".encode("utf-8"))
    return h.hexdigest()


def _normalize_patterns(ignore_patterns: Sequence[str] | None) -> tuple[str, ...]:
    if ignore_patterns is None:
        return ()
    if isinstance(ignore_patterns, (str, bytes)) or not isinstance(ignore_patterns, Sequence):
        raise DigestError("ignore_patterns must be a sequence of strings")
    out: list[str] = []
    for pat in ignore_patterns:
        if not isinstance(pat, str) or not pat.strip():
            raise DigestError("each ignore pattern must be a non-blank string")
        out.append(pat)
    return tuple(out)


def _is_ignored(rel: str, name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatchcase(name, p) or fnmatchcase(rel, p) for p in patterns)


def _hash_file(path: str) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_SIZE)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def digest_tree(root: str | os.PathLike[str], ignore_patterns: Sequence[str] | None = None) -> DirectoryDigest:
    """Hash every regular file under ``root`` and return a deterministic digest.

    ``root`` must be an existing directory that is not itself a symlink.
    Symlinks and special files found under ``root`` raise ``DigestError``.
    An empty directory yields an empty ``files`` tuple.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise DigestError("root must be a path string or os.PathLike")
    root_s = os.fspath(root)
    if not isinstance(root_s, str) or not root_s:
        raise DigestError("root must be a non-empty path")
    patterns = _normalize_patterns(ignore_patterns)
    try:
        root_st = os.lstat(root_s)
    except OSError as exc:
        raise DigestError(f"root {root_s!r} cannot be accessed: {exc.strerror}") from None
    if stat.S_ISLNK(root_st.st_mode):
        raise DigestError(f"root {root_s!r} is a symlink; symlinks are rejected")
    if not stat.S_ISDIR(root_st.st_mode):
        raise DigestError(f"root {root_s!r} is not a directory")

    files: list[FileDigest] = []

    def walk(dir_path: str, rel_prefix: str) -> None:
        try:
            with os.scandir(dir_path) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError as exc:
            raise DigestError(f"cannot list directory {rel_prefix or '.'!r}: {exc.strerror}") from None
        for entry in entries:
            rel = f"{rel_prefix}{entry.name}"
            if _is_ignored(rel, entry.name, patterns):
                continue
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError as exc:
                raise DigestError(f"cannot stat {rel!r}: {exc.strerror}") from None
            mode = st.st_mode
            if stat.S_ISLNK(mode):
                raise DigestError(f"symlink {rel!r} is rejected")
            if stat.S_ISDIR(mode):
                walk(entry.path, rel + "/")
            elif stat.S_ISREG(mode):
                try:
                    sha, size = _hash_file(entry.path)
                except OSError as exc:
                    raise DigestError(f"cannot read {rel!r}: {exc.strerror}") from None
                files.append(FileDigest(path=rel, sha256=sha, size=size))
            else:
                raise DigestError(f"special file {rel!r} is rejected")

    walk(root_s, "")
    files.sort(key=lambda f: f.path)
    ordered = tuple(files)
    return DirectoryDigest(files=ordered, tree_sha256=_tree_hash(ordered))


def to_manifest(digest: DirectoryDigest) -> str:
    """Serialize ``digest`` as deterministic JSON text ending in a newline."""
    if not isinstance(digest, DirectoryDigest):
        raise DigestError("to_manifest expects a DirectoryDigest")
    doc = {
        "version": MANIFEST_VERSION,
        "tree_sha256": digest.tree_sha256,
        "files": [
            {"path": f.path, "sha256": f.sha256, "size": f.size} for f in digest.files
        ],
    }
    return json.dumps(doc, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def _record(obj: Any, index: int) -> FileDigest:
    if not isinstance(obj, dict):
        raise DigestError(f"manifest file record {index} must be an object")
    keys = set(obj)
    if keys != {"path", "sha256", "size"}:
        raise DigestError(f"manifest file record {index} must have exactly path, sha256, size")
    path, sha, size = obj["path"], obj["sha256"], obj["size"]
    if not isinstance(path, str):
        raise DigestError(f"manifest file record {index} path must be a string")
    return FileDigest(path=path, sha256=sha, size=size)


def parse_manifest(text: str) -> DirectoryDigest:
    """Parse JSON produced by ``to_manifest``, validating every record."""
    if not isinstance(text, str):
        raise DigestError("manifest must be a string")
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DigestError(f"manifest is not valid JSON: {exc.msg}") from None
    if not isinstance(doc, dict):
        raise DigestError("manifest must be a JSON object")
    if set(doc) != {"version", "tree_sha256", "files"}:
        raise DigestError("manifest must have exactly version, tree_sha256, files")
    if doc["version"] != MANIFEST_VERSION or not _is_plain_int(doc["version"]):
        raise DigestError(f"unsupported manifest version {doc['version']!r}")
    if not isinstance(doc["files"], list):
        raise DigestError("manifest files must be a list")
    files = tuple(_record(obj, i) for i, obj in enumerate(doc["files"]))
    return DirectoryDigest(files=files, tree_sha256=doc["tree_sha256"])
