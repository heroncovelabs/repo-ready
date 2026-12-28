"""Deterministic SHA-256 digests of directory trees with a JSON manifest.

``hash_tree`` walks a directory and hashes every regular file it finds.
Entries are reported sorted by their POSIX relative path, so the same tree
always yields the same ``TreeDigest`` and manifest regardless of directory
listing order.

- ``ignore`` takes fnmatch-style patterns.  A pattern matches an entry when it
  matches the entry's relative POSIX path or its base name.  Matching
  directories are not descended into.
- Symlinks are rejected with ``DigestError`` (the root included); ignored
  paths are skipped before they are inspected.  Other non-regular entries
  such as FIFOs and sockets are rejected too.
- ``tree_sha256`` covers the ordered ``[path, size, sha256]`` triples, so it
  changes when any file is added, removed, renamed, or edited.

Nothing is written to disk.  ``manifest_json`` returns the manifest as a
string and the caller decides where it goes.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase

MANIFEST_VERSION = 1
ALGORITHM = "sha256"

_CHUNK_SIZE = 1 << 16


class DigestError(ValueError):
    """Raised for invalid arguments, symlinks, or unreadable or unsupported entries."""


@dataclass(frozen=True)
class FileDigest:
    """One regular file: its POSIX relative path, byte size, and SHA-256 hex digest."""

    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class TreeDigest:
    """Every hashed file sorted by path, plus the digest over all of them."""

    files: tuple[FileDigest, ...]
    tree_sha256: str


def _normalize_patterns(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, str) or not isinstance(ignore, Iterable):
        raise TypeError("ignore must be an iterable of str patterns")
    patterns: set[str] = set()
    for pattern in ignore:
        if not isinstance(pattern, str):
            raise TypeError(f"ignore patterns must be str, not {type(pattern).__name__}")
        if not pattern.strip():
            raise DigestError("ignore patterns must not be empty or whitespace")
        patterns.add(pattern)
    return tuple(sorted(patterns))


def _is_ignored(rel: str, name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatchcase(rel, p) or fnmatchcase(name, p) for p in patterns)


def _hash_file(full: str, rel: str) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    try:
        with open(full, "rb") as handle:
            while chunk := handle.read(_CHUNK_SIZE):
                size += len(chunk)
                digest.update(chunk)
    except OSError as exc:
        raise DigestError(f"cannot read file {rel!r}: {exc.strerror or exc}") from exc
    return size, digest.hexdigest()


def _walk(
    full_dir: str,
    rel_dir: str,
    patterns: tuple[str, ...],
    out: list[FileDigest],
) -> None:
    try:
        with os.scandir(full_dir) as it:
            entries = sorted(it, key=lambda entry: entry.name)
    except OSError as exc:
        label = rel_dir or "."
        raise DigestError(f"cannot list directory {label!r}: {exc.strerror or exc}") from exc

    for entry in entries:
        name = entry.name
        try:
            name.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise DigestError(f"entry name is not valid UTF-8: {name!r}") from exc

        rel = f"{rel_dir}/{name}" if rel_dir else name
        if _is_ignored(rel, name, patterns):
            continue
        if entry.is_symlink():
            raise DigestError(f"symlinks are not allowed: {rel!r}")
        if entry.is_dir(follow_symlinks=False):
            _walk(entry.path, rel, patterns, out)
        elif entry.is_file(follow_symlinks=False):
            size, sha = _hash_file(entry.path, rel)
            out.append(FileDigest(path=rel, size=size, sha256=sha))
        else:
            raise DigestError(f"unsupported file type (not a regular file): {rel!r}")


def hash_tree(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> TreeDigest:
    """Hash every regular file under ``root`` that is not matched by ``ignore``.

    Raises ``TypeError`` for a non-path ``root`` or non-str ignore entries.
    Raises ``DigestError`` for an empty root, a missing or non-directory root,
    a symlink anywhere in the walked tree, unsupported entry types, invalid
    patterns, or any read failure.
    """
    root_path = os.fspath(root)
    if isinstance(root_path, bytes):
        raise TypeError("root must be a str or path-like, not bytes")
    if not root_path:
        raise DigestError("root must be a non-empty path")
    patterns = _normalize_patterns(ignore)

    if os.path.islink(root_path):
        raise DigestError(f"symlinks are not allowed: root {root_path!r}")
    if not os.path.exists(root_path):
        raise DigestError(f"root does not exist: {root_path!r}")
    if not os.path.isdir(root_path):
        raise DigestError(f"root is not a directory: {root_path!r}")

    files: list[FileDigest] = []
    _walk(root_path, "", patterns, files)
    files.sort(key=lambda f: f.path)

    canonical = json.dumps(
        [[f.path, f.size, f.sha256] for f in files],
        separators=(",", ":"),
    )
    tree_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return TreeDigest(files=tuple(files), tree_sha256=tree_sha)


def manifest_json(tree: TreeDigest) -> str:
    """Render ``tree`` as a deterministic JSON manifest ending in a newline."""
    if not isinstance(tree, TreeDigest):
        raise TypeError(f"tree must be a TreeDigest, not {type(tree).__name__}")
    document = {
        "algorithm": ALGORITHM,
        "files": [
            {"path": f.path, "sha256": f.sha256, "size": f.size} for f in tree.files
        ],
        "tree_sha256": tree.tree_sha256,
        "version": MANIFEST_VERSION,
    }
    return json.dumps(document, sort_keys=True, indent=2) + "\n"
