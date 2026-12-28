"""Deterministic SHA-256 digests of directory trees (variant d28a-087).

``digest_tree`` walks a directory without following or tolerating symlinks,
hashes every regular file, and returns a ``TreeDigest`` whose files are sorted
by their POSIX-style relative path.  The combined ``root_digest`` is the
SHA-256 of ``"<sha256>  <path>\\n"`` lines in that order, so the same tree
always yields the same digest regardless of filesystem listing order.

Ignore patterns are ``fnmatch``-style (case-sensitive) and are matched against
both the full relative path and each single path component, so ``"*.pyc"``,
``"__pycache__"`` and ``"build/*.log"`` all work.  An ignored directory is not
descended into.

``TreeDigest.to_json`` renders a stable JSON manifest and ``load_manifest``
parses one back, rejecting malformed records.  Nothing is written to disk.
Every failure raises ``DigestError`` with a message naming the offending path
or field.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

MANIFEST_VERSION = 1
ALGORITHM = "sha256"

_CHUNK_SIZE = 1 << 16
_HEX_DIGEST = re.compile(r"[0-9a-f]{64}")
_MANIFEST_KEYS = frozenset({"version", "algorithm", "root_digest", "files"})
_RECORD_KEYS = frozenset({"path", "size", "sha256"})


class DigestError(ValueError):
    """Raised for invalid arguments, unsupported tree entries, or bad manifests."""


@dataclass(frozen=True)
class FileDigest:
    """Digest of one regular file, identified by its POSIX relative path."""

    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class TreeDigest:
    """Digests of every non-ignored file in a tree, sorted by ``path``."""

    files: tuple[FileDigest, ...]
    root_digest: str

    def to_manifest(self) -> dict[str, object]:
        """Return the manifest as plain JSON-compatible data."""
        return {
            "version": MANIFEST_VERSION,
            "algorithm": ALGORITHM,
            "root_digest": self.root_digest,
            "files": [
                {"path": f.path, "size": f.size, "sha256": f.sha256}
                for f in self.files
            ],
        }

    def to_json(self) -> str:
        """Render the manifest as stable, indented JSON ending in a newline."""
        return json.dumps(self.to_manifest(), indent=2, sort_keys=True) + "\n"


def digest_tree(
    root: str | os.PathLike[str], ignore: Iterable[str] = ()
) -> TreeDigest:
    """Hash every regular file under ``root`` that no ``ignore`` pattern matches.

    Raises ``DigestError`` if ``root`` is not an existing, non-symlink
    directory, if a pattern is invalid, or if the tree contains a symlink or
    any entry that is neither a regular file nor a directory.
    """
    root_path = _validate_root(root)
    patterns = _validate_patterns(ignore)
    files: list[FileDigest] = []
    _walk(root_path, "", patterns, files)
    files.sort(key=lambda f: f.path)
    return TreeDigest(files=tuple(files), root_digest=_combine(files))


def load_manifest(text: str) -> TreeDigest:
    """Parse a JSON manifest produced by ``TreeDigest.to_json``.

    Records are returned sorted by path; duplicates, unknown or missing keys,
    unsafe paths, bad sizes or digests, and a ``root_digest`` that does not
    match the records all raise ``DigestError``.
    """
    if not isinstance(text, str):
        raise DigestError("manifest text must be a str")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DigestError(f"manifest is not valid JSON: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise DigestError("manifest must be a JSON object")
    _check_keys(data, _MANIFEST_KEYS, "manifest")
    version = data["version"]
    if type(version) is not int or version != MANIFEST_VERSION:
        raise DigestError(f"unsupported manifest version: {version!r}")
    if data["algorithm"] != ALGORITHM:
        raise DigestError(f"unsupported algorithm: {data['algorithm']!r}")
    root_digest = _check_hex(data["root_digest"], "root_digest")
    records = data["files"]
    if not isinstance(records, list):
        raise DigestError("manifest 'files' must be a list")

    files = [_parse_record(record, index) for index, record in enumerate(records)]
    files.sort(key=lambda f: f.path)
    for previous, current in zip(files, files[1:]):
        if previous.path == current.path:
            raise DigestError(f"duplicate path in manifest: {current.path!r}")
    if _combine(files) != root_digest:
        raise DigestError("root_digest does not match the file records")
    return TreeDigest(files=tuple(files), root_digest=root_digest)


def _validate_root(root: object) -> Path:
    if not isinstance(root, (str, os.PathLike)):
        raise DigestError(f"root must be a str or os.PathLike, got {type(root).__name__}")
    if isinstance(root, str) and not root:
        raise DigestError("root must not be empty")
    path = Path(root)
    if path.is_symlink():
        raise DigestError(f"root must not be a symlink: {path}")
    if not path.exists():
        raise DigestError(f"root does not exist: {path}")
    if not path.is_dir():
        raise DigestError(f"root is not a directory: {path}")
    return path


def _validate_patterns(ignore: object) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)):
        raise DigestError("ignore must be an iterable of patterns, not a single string")
    try:
        patterns = tuple(ignore)  # type: ignore[arg-type]
    except TypeError as exc:
        raise DigestError("ignore must be an iterable of str patterns") from exc
    for index, pattern in enumerate(patterns):
        if not isinstance(pattern, str):
            raise DigestError(f"ignore[{index}] must be a str, got {type(pattern).__name__}")
        if not pattern:
            raise DigestError(f"ignore[{index}] must not be empty")
    return patterns


def _is_ignored(rel_path: str, name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatchcase(rel_path, p) or fnmatchcase(name, p) for p in patterns)


def _walk(
    directory: Path, prefix: str, patterns: tuple[str, ...], out: list[FileDigest]
) -> None:
    try:
        with os.scandir(directory) as entries:
            listing = sorted(entries, key=lambda e: e.name)
    except OSError as exc:
        raise DigestError(f"cannot list directory {prefix or '.'!r}: {exc.strerror}") from exc
    for entry in listing:
        rel_path = f"{prefix}{entry.name}"
        if _is_ignored(rel_path, entry.name, patterns):
            continue
        if entry.is_symlink():
            raise DigestError(f"symlinks are not allowed: {rel_path!r}")
        if entry.is_dir(follow_symlinks=False):
            _walk(Path(entry.path), f"{rel_path}/", patterns, out)
        elif entry.is_file(follow_symlinks=False):
            out.append(_hash_file(Path(entry.path), rel_path))
        else:
            raise DigestError(f"unsupported file type: {rel_path!r}")


def _hash_file(path: Path, rel_path: str) -> FileDigest:
    digest = hashlib.sha256()
    size = 0
    try:
        with path.open("rb") as stream:
            while chunk := stream.read(_CHUNK_SIZE):
                digest.update(chunk)
                size += len(chunk)
    except OSError as exc:
        raise DigestError(f"cannot read file {rel_path!r}: {exc.strerror}") from exc
    return FileDigest(path=rel_path, size=size, sha256=digest.hexdigest())


def _combine(files: list[FileDigest]) -> str:
    digest = hashlib.sha256()
    for f in files:
        digest.update(f"{f.sha256}  {f.path}\n".encode("utf-8", "surrogateescape"))
    return digest.hexdigest()


def _check_keys(data: dict[str, object], expected: frozenset[str], label: str) -> None:
    missing = sorted(expected - data.keys())
    if missing:
        raise DigestError(f"{label} is missing keys: {', '.join(missing)}")
    unknown = sorted(data.keys() - expected)
    if unknown:
        raise DigestError(f"{label} has unknown keys: {', '.join(unknown)}")


def _check_hex(value: object, label: str) -> str:
    if not isinstance(value, str) or not _HEX_DIGEST.fullmatch(value):
        raise DigestError(f"{label} must be 64 lowercase hex characters")
    return value


def _parse_record(record: object, index: int) -> FileDigest:
    label = f"files[{index}]"
    if not isinstance(record, dict):
        raise DigestError(f"{label} must be an object")
    _check_keys(record, _RECORD_KEYS, label)
    path = record["path"]
    if not isinstance(path, str) or not path:
        raise DigestError(f"{label}.path must be a non-empty str")
    parts = path.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise DigestError(f"{label}.path is not a safe relative POSIX path: {path!r}")
    size = record["size"]
    if type(size) is not int or size < 0:
        raise DigestError(f"{label}.size must be a non-negative int")
    sha256 = _check_hex(record["sha256"], f"{label}.sha256")
    return FileDigest(path=path, size=size, sha256=sha256)
