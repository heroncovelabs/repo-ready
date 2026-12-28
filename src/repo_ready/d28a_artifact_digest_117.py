"""Deterministic SHA-256 digests for directory file trees (variant d28a-117).

``hash_tree`` walks a directory, hashes every regular file, and returns a
``Manifest`` whose entries are sorted by POSIX-style relative path.  The
``tree_digest`` is a SHA-256 over the sorted ``path NUL sha256 NEWLINE``
records, so identical trees always yield identical manifests.

Rules:

- Ignore patterns are ``fnmatch`` globs matched against the relative POSIX
  path and against the final path component.  Ignored directories are not
  descended into.
- Symbolic links anywhere under the root raise ``ArtifactDigestError``; they
  are never followed.
- Non-regular, non-directory entries (sockets, FIFOs, devices) are rejected.
- Reading is read-only; nothing is written to disk.

Standard library only.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence, Union

__all__ = [
    "ArtifactDigestError",
    "FileDigest",
    "Manifest",
    "compute_file_digest",
    "hash_tree",
    "manifest_from_json",
    "manifest_to_json",
    "tree_digest_from_entries",
]

MANIFEST_VERSION = 1
_CHUNK_SIZE = 1 << 16
_HEX = frozenset("0123456789abcdef")
PathInput = Union[str, "os.PathLike[str]"]


class ArtifactDigestError(ValueError):
    """Raised for invalid arguments, unsafe trees, or malformed manifests."""


@dataclass(frozen=True)
class FileDigest:
    """One hashed regular file: relative POSIX path, SHA-256 hex, byte size."""

    path: str
    sha256: str
    size: int

    def __post_init__(self) -> None:
        _check_relpath(self.path, "path")
        _check_sha256(self.sha256, "sha256")
        if isinstance(self.size, bool) or not isinstance(self.size, int):
            raise ArtifactDigestError("size must be an int")
        if self.size < 0:
            raise ArtifactDigestError("size must be non-negative")


@dataclass(frozen=True)
class Manifest:
    """Sorted file digests plus the aggregate tree digest."""

    entries: tuple[FileDigest, ...]
    tree_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise ArtifactDigestError("entries must be a tuple")
        for entry in self.entries:
            if not isinstance(entry, FileDigest):
                raise ArtifactDigestError("entries must contain FileDigest items")
        paths = [e.path for e in self.entries]
        if paths != sorted(paths):
            raise ArtifactDigestError("entries must be sorted by path")
        if len(set(paths)) != len(paths):
            raise ArtifactDigestError("entries contain duplicate paths")
        _check_sha256(self.tree_digest, "tree_digest")
        if self.tree_digest != tree_digest_from_entries(self.entries):
            raise ArtifactDigestError("tree_digest does not match entries")


def _check_sha256(value: object, name: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or not set(value) <= _HEX
    ):
        raise ArtifactDigestError(f"{name} must be 64 lowercase hex characters")


def _check_relpath(value: object, name: str) -> None:
    if not isinstance(value, str) or not value:
        raise ArtifactDigestError(f"{name} must be a non-empty string")
    if "\\" in value or "\x00" in value:
        raise ArtifactDigestError(f"{name} must use forward slashes and no NUL")
    pure = PurePosixPath(value)
    if pure.is_absolute() or any(part in ("", ".", "..") for part in pure.parts):
        raise ArtifactDigestError(f"{name} must be a clean relative path: {value!r}")
    if pure.as_posix() != value:
        raise ArtifactDigestError(f"{name} must be a clean relative path: {value!r}")


def _validate_patterns(patterns: Iterable[str] | None) -> tuple[str, ...]:
    if patterns is None:
        return ()
    if isinstance(patterns, (str, bytes)):
        raise ArtifactDigestError("ignore_patterns must be an iterable of strings, not a string")
    result: list[str] = []
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip():
            raise ArtifactDigestError("ignore pattern must be a non-empty string")
        result.append(pattern)
    return tuple(result)


def _is_ignored(rel: str, name: str, patterns: Sequence[str]) -> bool:
    return any(
        fnmatch.fnmatchcase(rel, p) or fnmatch.fnmatchcase(name, p) for p in patterns
    )


def compute_file_digest(path: PathInput) -> str:
    """Return the SHA-256 hex digest of a regular file's contents."""
    if not isinstance(path, (str, os.PathLike)):
        raise ArtifactDigestError("path must be a str or PathLike")
    p = Path(path)
    try:
        st = os.lstat(p)
    except OSError as exc:
        raise ArtifactDigestError(f"cannot stat file: {p}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise ArtifactDigestError(f"symbolic links are not allowed: {p}")
    if not stat.S_ISREG(st.st_mode):
        raise ArtifactDigestError(f"not a regular file: {p}")
    digest = hashlib.sha256()
    try:
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(_CHUNK_SIZE), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ArtifactDigestError(f"cannot read file: {p}") from exc
    return digest.hexdigest()


def tree_digest_from_entries(entries: Iterable[FileDigest]) -> str:
    """Aggregate digest over sorted ``path NUL sha256 NEWLINE`` records."""
    records = sorted(entries, key=lambda e: e.path)
    h = hashlib.sha256()
    for e in records:
        h.update(f"{e.path}\x00{e.sha256}\n".encode("utf-8"))
    return h.hexdigest()


def hash_tree(
    root: PathInput,
    ignore_patterns: Iterable[str] | None = None,
) -> Manifest:
    """Hash every regular file under ``root`` (excluding ignored paths).

    An empty directory yields an empty manifest.  Raises
    ``ArtifactDigestError`` if ``root`` is not a real directory, if any
    symlink or special file is found, or if an ignore pattern is invalid.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise ArtifactDigestError("root must be a str or PathLike")
    patterns = _validate_patterns(ignore_patterns)
    base = Path(root)
    try:
        st = os.lstat(base)
    except OSError as exc:
        raise ArtifactDigestError(f"root does not exist: {base}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise ArtifactDigestError(f"root must not be a symbolic link: {base}")
    if not stat.S_ISDIR(st.st_mode):
        raise ArtifactDigestError(f"root is not a directory: {base}")

    entries: list[FileDigest] = []
    stack: list[tuple[Path, str]] = [(base, "")]
    while stack:
        current, prefix = stack.pop()
        try:
            children = sorted(os.listdir(current))
        except OSError as exc:
            raise ArtifactDigestError(f"cannot list directory: {current}") from exc
        for name in children:
            full = current / name
            rel = f"{prefix}{name}"
            if _is_ignored(rel, name, patterns):
                continue
            try:
                cst = os.lstat(full)
            except OSError as exc:
                raise ArtifactDigestError(f"cannot stat entry: {full}") from exc
            if stat.S_ISLNK(cst.st_mode):
                raise ArtifactDigestError(f"symbolic links are not allowed: {rel}")
            if stat.S_ISDIR(cst.st_mode):
                stack.append((full, rel + "/"))
            elif stat.S_ISREG(cst.st_mode):
                entries.append(
                    FileDigest(
                        path=rel,
                        sha256=compute_file_digest(full),
                        size=cst.st_size,
                    )
                )
            else:
                raise ArtifactDigestError(f"unsupported special file: {rel}")

    entries.sort(key=lambda e: e.path)
    return Manifest(entries=tuple(entries), tree_digest=tree_digest_from_entries(entries))


def manifest_to_json(manifest: Manifest) -> str:
    """Serialise a manifest to canonical JSON (sorted keys, 2-space indent)."""
    if not isinstance(manifest, Manifest):
        raise ArtifactDigestError("manifest must be a Manifest")
    payload = {
        "version": MANIFEST_VERSION,
        "tree_digest": manifest.tree_digest,
        "files": [
            {"path": e.path, "sha256": e.sha256, "size": e.size}
            for e in manifest.entries
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ArtifactDigestError(f"{name} must be a JSON object")
    return value


def manifest_from_json(text: str) -> Manifest:
    """Parse and validate JSON produced by ``manifest_to_json``."""
    if not isinstance(text, str):
        raise ArtifactDigestError("manifest text must be a str")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ArtifactDigestError(f"manifest is not valid JSON: {exc.msg}") from exc
    obj = _require_mapping(data, "manifest")
    if set(obj) != {"version", "tree_digest", "files"}:
        raise ArtifactDigestError("manifest must have exactly version, tree_digest, files")
    if obj["version"] != MANIFEST_VERSION or isinstance(obj["version"], bool):
        raise ArtifactDigestError(f"unsupported manifest version: {obj['version']!r}")
    files = obj["files"]
    if not isinstance(files, list):
        raise ArtifactDigestError("files must be a list")
    entries: list[FileDigest] = []
    for i, rec in enumerate(files):
        r = _require_mapping(rec, f"files[{i}]")
        if set(r) != {"path", "sha256", "size"}:
            raise ArtifactDigestError(f"files[{i}] must have exactly path, sha256, size")
        entries.append(FileDigest(path=r["path"], sha256=r["sha256"], size=r["size"]))
    return Manifest(entries=tuple(entries), tree_digest=obj["tree_digest"])
