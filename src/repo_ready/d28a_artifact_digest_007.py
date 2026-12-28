"""Deterministic SHA-256 digests for directory file trees (variant d28a-007).

``compute_artifact_digest`` walks a directory without following links and
returns an :class:`ArtifactManifest` listing every regular file as a
:class:`FileDigest` (relative POSIX path, size, SHA-256 of contents), plus a
``tree_sha256`` that commits to the full set of paths, sizes and content
digests.

Rules:

- Entries are visited and reported sorted by their relative POSIX path, so the
  same tree always yields the same manifest and JSON text.
- ``ignore_patterns`` are ``fnmatch``-style (case-sensitive) globs. An entry is
  ignored when a pattern matches its name or its path relative to the root.
  Ignored directories are pruned without being read; ignored entries are never
  inspected, even if they are symlinks.
- Symbolic links (to files or directories), FIFOs, sockets and device nodes
  are rejected with :class:`ArtifactDigestError`. The root itself must be a
  real directory, not a symlink.
- Nothing is written to disk and no environment is consulted.

:func:`manifest_from_dict` parses and validates a manifest produced by
:func:`manifest_to_dict`, rejecting malformed records.

Only the standard library is used.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

ALGORITHM = "sha256"
MANIFEST_VERSION = 1

_CHUNK_SIZE = 1 << 16
_HEX64 = re.compile(r"[0-9a-f]{64}")
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)

PathInput = Union[str, "os.PathLike[str]"]


class ArtifactDigestError(ValueError):
    """Raised for invalid arguments, unsafe entries, I/O failures or bad manifests."""


@dataclass(frozen=True)
class FileDigest:
    """One regular file: relative POSIX ``path``, byte ``size`` and ``sha256`` hex."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _validate_relative_path(self.path)
        if not _is_plain_int(self.size) or self.size < 0:
            raise ArtifactDigestError(f"file {self.path!r}: size must be a non-negative int")
        if not isinstance(self.sha256, str) or _HEX64.fullmatch(self.sha256) is None:
            raise ArtifactDigestError(f"file {self.path!r}: sha256 must be 64 lowercase hex chars")


@dataclass(frozen=True)
class ArtifactManifest:
    """Digest of a whole tree.

    ``files`` is sorted by path and unique. ``ignore_patterns`` is the sorted,
    de-duplicated pattern set that was applied. ``tree_sha256`` commits to every
    record in ``files``.
    """

    files: tuple[FileDigest, ...] = ()
    ignore_patterns: tuple[str, ...] = ()
    tree_sha256: str = field(default="")
    algorithm: str = ALGORITHM

    def __post_init__(self) -> None:
        if self.algorithm != ALGORITHM:
            raise ArtifactDigestError(f"unsupported algorithm {self.algorithm!r}")
        if not isinstance(self.files, tuple) or not all(isinstance(f, FileDigest) for f in self.files):
            raise ArtifactDigestError("files must be a tuple of FileDigest")
        paths = [f.path for f in self.files]
        if paths != sorted(set(paths)):
            raise ArtifactDigestError("files must be sorted by path with no duplicates")
        patterns = tuple(_validate_pattern(p) for p in self.ignore_patterns)
        if patterns != tuple(sorted(set(patterns))):
            raise ArtifactDigestError("ignore_patterns must be sorted and unique")
        if self.tree_sha256 != _tree_hash(self.files):
            raise ArtifactDigestError("tree_sha256 does not match files")


def compute_artifact_digest(
    root: PathInput,
    ignore_patterns: Iterable[str] = (),
) -> ArtifactManifest:
    """Hash the file tree under ``root`` and return its manifest.

    Raises :class:`ArtifactDigestError` if ``root`` is not a real directory, a
    pattern is invalid, any symlink or special file is found, a name is not
    valid UTF-8, or a file cannot be read.
    """
    root_path = _coerce_root(root)
    patterns = _normalize_patterns(ignore_patterns)

    records: list[FileDigest] = []
    _walk(root_path, "", patterns, records)
    records.sort(key=lambda f: f.path)
    files = tuple(records)
    return ArtifactManifest(
        files=files,
        ignore_patterns=patterns,
        tree_sha256=_tree_hash(files),
    )


def manifest_to_dict(manifest: ArtifactManifest) -> dict[str, Any]:
    """Return a JSON-ready dict for ``manifest``."""
    if not isinstance(manifest, ArtifactManifest):
        raise ArtifactDigestError("manifest must be an ArtifactManifest")
    return {
        "version": MANIFEST_VERSION,
        "algorithm": manifest.algorithm,
        "tree_sha256": manifest.tree_sha256,
        "ignore_patterns": list(manifest.ignore_patterns),
        "files": [
            {"path": f.path, "size": f.size, "sha256": f.sha256} for f in manifest.files
        ],
    }


def manifest_to_json(manifest: ArtifactManifest) -> str:
    """Serialize ``manifest`` to deterministic, indented JSON text (sorted keys)."""
    return json.dumps(manifest_to_dict(manifest), indent=2, sort_keys=True) + "\n"


def manifest_from_dict(data: Mapping[str, Any]) -> ArtifactManifest:
    """Validate and convert a dict produced by :func:`manifest_to_dict`.

    Raises :class:`ArtifactDigestError` naming the offending field for any
    missing, extra or wrongly typed key, bad record, or inconsistent hash.
    """
    if not isinstance(data, Mapping):
        raise ArtifactDigestError("manifest must be a mapping")
    expected = {"version", "algorithm", "tree_sha256", "ignore_patterns", "files"}
    keys = set(data.keys())
    if keys != expected:
        missing = sorted(expected - keys)
        extra = sorted(str(k) for k in keys - expected)
        raise ArtifactDigestError(f"manifest keys wrong: missing={missing} extra={extra}")
    if not _is_plain_int(data["version"]) or data["version"] != MANIFEST_VERSION:
        raise ArtifactDigestError(f"unsupported manifest version {data['version']!r}")

    raw_patterns = data["ignore_patterns"]
    if not isinstance(raw_patterns, list):
        raise ArtifactDigestError("ignore_patterns must be a list")
    raw_files = data["files"]
    if not isinstance(raw_files, list):
        raise ArtifactDigestError("files must be a list")

    files: list[FileDigest] = []
    for index, record in enumerate(raw_files):
        if not isinstance(record, Mapping) or set(record.keys()) != {"path", "size", "sha256"}:
            raise ArtifactDigestError(f"files[{index}] must have exactly path, size, sha256")
        path = record["path"]
        if not isinstance(path, str):
            raise ArtifactDigestError(f"files[{index}].path must be a string")
        files.append(FileDigest(path=path, size=record["size"], sha256=record["sha256"]))

    if not isinstance(data["algorithm"], str):
        raise ArtifactDigestError("algorithm must be a string")
    if not isinstance(data["tree_sha256"], str) or _HEX64.fullmatch(data["tree_sha256"]) is None:
        raise ArtifactDigestError("tree_sha256 must be 64 lowercase hex chars")
    return ArtifactManifest(
        files=tuple(files),
        ignore_patterns=tuple(_validate_pattern(p) for p in raw_patterns),
        tree_sha256=data["tree_sha256"],
        algorithm=data["algorithm"],
    )


# ---------------------------------------------------------------------------
# internals


def _is_plain_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_relative_path(path: object) -> None:
    if not isinstance(path, str) or not path:
        raise ArtifactDigestError("path must be a non-empty string")
    if "\x00" in path or "\\" in path:
        raise ArtifactDigestError(f"path {path!r} contains NUL or backslash")
    if path.startswith("/"):
        raise ArtifactDigestError(f"path {path!r} must be relative")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ArtifactDigestError(f"path {path!r} has empty, '.' or '..' segments")


def _validate_pattern(pattern: object) -> str:
    if not isinstance(pattern, str) or not pattern.strip():
        raise ArtifactDigestError("ignore pattern must be a non-empty string")
    if "\x00" in pattern or "\\" in pattern:
        raise ArtifactDigestError(f"ignore pattern {pattern!r} contains NUL or backslash")
    if pattern.startswith("/"):
        raise ArtifactDigestError(f"ignore pattern {pattern!r} must be relative")
    if pattern != pattern.strip():
        raise ArtifactDigestError(f"ignore pattern {pattern!r} has surrounding whitespace")
    return pattern


def _normalize_patterns(ignore_patterns: object) -> tuple[str, ...]:
    if isinstance(ignore_patterns, (str, bytes)) or not isinstance(ignore_patterns, Iterable):
        raise ArtifactDigestError("ignore_patterns must be an iterable of strings, not a string")
    return tuple(sorted({_validate_pattern(p) for p in ignore_patterns}))


def _coerce_root(root: object) -> Path:
    if isinstance(root, bytes) or not isinstance(root, (str, os.PathLike)):
        raise ArtifactDigestError("root must be a str or path-like object")
    path = Path(root)
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise ArtifactDigestError(f"root {str(path)!r} cannot be accessed: {exc.strerror}") from None
    if stat.S_ISLNK(st.st_mode):
        raise ArtifactDigestError(f"root {str(path)!r} is a symbolic link")
    if not stat.S_ISDIR(st.st_mode):
        raise ArtifactDigestError(f"root {str(path)!r} is not a directory")
    return path


def _is_ignored(rel: str, name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(rel, p) or fnmatch.fnmatchcase(name, p) for p in patterns)


def _check_name(name: str) -> None:
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        raise ArtifactDigestError(f"name {name!r} is not valid UTF-8") from None
    if "\\" in name or "\x00" in name:
        raise ArtifactDigestError(f"name {name!r} contains backslash or NUL")


def _walk(directory: Path, rel_dir: str, patterns: tuple[str, ...], out: list[FileDigest]) -> None:
    try:
        with os.scandir(directory) as it:
            entries = sorted(it, key=lambda e: e.name)
    except OSError as exc:
        raise ArtifactDigestError(f"cannot list directory {rel_dir or '.'!r}: {exc.strerror}") from None

    for entry in entries:
        name = entry.name
        rel = f"{rel_dir}/{name}" if rel_dir else name
        if _is_ignored(rel, name, patterns):
            continue
        _check_name(name)
        if entry.is_symlink():
            raise ArtifactDigestError(f"symbolic link rejected: {rel!r}")
        if entry.is_dir(follow_symlinks=False):
            _walk(Path(entry.path), rel, patterns, out)
            continue
        if not entry.is_file(follow_symlinks=False):
            raise ArtifactDigestError(f"special file rejected: {rel!r}")
        out.append(_digest_file(Path(entry.path), rel))


def _digest_file(path: Path, rel: str) -> FileDigest:
    flags = os.O_RDONLY | _O_NOFOLLOW
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ArtifactDigestError(f"cannot open {rel!r}: {exc.strerror}") from None
    try:
        with os.fdopen(fd, "rb") as handle:
            st = os.fstat(handle.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise ArtifactDigestError(f"special file rejected: {rel!r}")
            h = hashlib.sha256()
            size = 0
            while True:
                chunk = handle.read(_CHUNK_SIZE)
                if not chunk:
                    break
                h.update(chunk)
                size += len(chunk)
    except OSError as exc:
        raise ArtifactDigestError(f"cannot read {rel!r}: {exc.strerror}") from None
    return FileDigest(path=rel, size=size, sha256=h.hexdigest())


def _tree_hash(files: tuple[FileDigest, ...]) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(f"{f.path}\0{f.sha256}\0{f.size}\n".encode("utf-8"))
    return h.hexdigest()
