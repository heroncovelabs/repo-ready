"""Canonical SHA-256 manifests of directory trees (variant d28c-206).

``build_manifest`` walks a directory and records every regular file as a
``FileEntry`` (relative POSIX path, size in bytes, SHA-256 of the contents).
Entries are sorted by path so the same tree always yields an identical
``Manifest``, whose canonical text form is one ``"<sha256> <size> <path>"``
line per file and whose ``digest`` is the SHA-256 of that text.

Exclusion patterns are ``fnmatch`` globs (case-sensitive) matched against both
the relative POSIX path and the final path component; a matching directory is
skipped together with everything below it.  Symbolic links and other
non-regular files that are not excluded raise ``TreeDigestError``, so a
manifest never silently depends on content outside the tree.

``parse_manifest`` reads the canonical text form back with strict validation,
and ``diff_manifests`` reports added, removed, and changed paths in sorted
order.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_SIZE_RE = re.compile(r"0|[1-9][0-9]*")


class TreeDigestError(ValueError):
    """Raised for invalid inputs, unsupported tree contents, or bad manifests."""


def _validate_path(path: object) -> str:
    if not isinstance(path, str):
        raise TreeDigestError("path must be a string")
    if not path:
        raise TreeDigestError("path must not be empty")
    if any(ch in path for ch in "\n\r\0\\"):
        raise TreeDigestError(f"path contains a forbidden character: {path!r}")
    if path.startswith("/"):
        raise TreeDigestError(f"path must be relative: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise TreeDigestError(f"path is not normalized: {path!r}")
    return path


@dataclass(frozen=True)
class FileEntry:
    """One regular file: relative POSIX path, size in bytes, content SHA-256."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if type(self.size) is not int or self.size < 0:
            raise TreeDigestError(f"size must be a non-negative int: {self.size!r}")
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise TreeDigestError(
                f"sha256 must be 64 lowercase hex characters: {self.sha256!r}"
            )

    def to_line(self) -> str:
        """Canonical manifest line for this entry, without a newline."""
        return f"{self.sha256} {self.size} {self.path}"


@dataclass(frozen=True)
class Manifest:
    """Files of a tree, sorted by path with no duplicates."""

    entries: tuple[FileEntry, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise TreeDigestError("entries must be a tuple")
        for entry in self.entries:
            if not isinstance(entry, FileEntry):
                raise TreeDigestError("entries must contain only FileEntry values")
        paths = [entry.path for entry in self.entries]
        for previous, current in zip(paths, paths[1:]):
            if previous == current:
                raise TreeDigestError(f"duplicate path: {current!r}")
            if previous > current:
                raise TreeDigestError("entries must be sorted by path")

    @classmethod
    def from_entries(cls, entries: Iterable[FileEntry]) -> Manifest:
        """Build a manifest from entries in any order."""
        return cls(tuple(sorted(entries, key=lambda entry: entry.path)))

    def to_text(self) -> str:
        """Canonical text form: one line per entry, each ending in a newline."""
        return "".join(entry.to_line() + "\n" for entry in self.entries)

    @property
    def digest(self) -> str:
        """SHA-256 hex digest of the canonical text form."""
        return hashlib.sha256(self.to_text().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ManifestDiff:
    """Differences from manifest ``a`` to manifest ``b``.

    ``added`` and ``removed`` are sorted paths present only in ``b`` or only
    in ``a``; ``changed`` holds sorted paths whose size or digest differ.
    """

    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]

    @property
    def identical(self) -> bool:
        """True when both manifests describe the same files and contents."""
        return not (self.added or self.removed or self.changed)


def _validate_patterns(exclude: Iterable[str]) -> tuple[str, ...]:
    if isinstance(exclude, (str, bytes)):
        raise TreeDigestError("exclude must be an iterable of patterns, not a string")
    patterns = tuple(exclude)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern:
            raise TreeDigestError(
                f"exclude pattern must be a non-empty string: {pattern!r}"
            )
    return patterns


def _is_excluded(rel_path: str, patterns: tuple[str, ...]) -> bool:
    name = rel_path.rsplit("/", 1)[-1]
    return any(
        fnmatchcase(rel_path, pattern) or fnmatchcase(name, pattern)
        for pattern in patterns
    )


def _hash_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def build_manifest(root: str | os.PathLike[str], exclude: Iterable[str] = ()) -> Manifest:
    """Hash every regular file under ``root`` not matched by ``exclude``.

    Raises ``TreeDigestError`` if ``root`` is not a real directory, a pattern
    is invalid, or a non-excluded entry is a symlink or non-regular file.
    """
    patterns = _validate_patterns(exclude)
    root_path = Path(root)
    if root_path.is_symlink():
        raise TreeDigestError(f"root must not be a symlink: {str(root_path)!r}")
    if not root_path.is_dir():
        raise TreeDigestError(f"root is not a directory: {str(root_path)!r}")

    entries: list[FileEntry] = []
    pending = [root_path]
    while pending:
        directory = pending.pop()
        for child in directory.iterdir():
            rel_path = child.relative_to(root_path).as_posix()
            if _is_excluded(rel_path, patterns):
                continue
            mode = child.lstat().st_mode
            if stat.S_ISLNK(mode):
                raise TreeDigestError(f"symlinks are not allowed: {rel_path!r}")
            if stat.S_ISDIR(mode):
                pending.append(child)
            elif stat.S_ISREG(mode):
                size, sha256 = _hash_file(child)
                entries.append(FileEntry(rel_path, size, sha256))
            else:
                raise TreeDigestError(f"unsupported file type: {rel_path!r}")
    return Manifest.from_entries(entries)


def parse_manifest(text: str) -> Manifest:
    """Parse the canonical text form produced by ``Manifest.to_text``.

    Every line must be ``"<sha256> <size> <path>"`` terminated by a newline,
    with paths sorted and unique; anything else raises ``TreeDigestError``.
    """
    if not isinstance(text, str):
        raise TreeDigestError("manifest text must be a string")
    if text and not text.endswith("\n"):
        raise TreeDigestError("manifest text must end with a newline")
    entries = []
    for number, line in enumerate(text.split("\n")[:-1], start=1):
        fields = line.split(" ", 2)
        if len(fields) != 3:
            raise TreeDigestError(f"line {number}: expected '<sha256> <size> <path>'")
        sha256, size, path = fields
        if not _SIZE_RE.fullmatch(size):
            raise TreeDigestError(f"line {number}: invalid size {size!r}")
        try:
            entries.append(FileEntry(path, int(size), sha256))
        except TreeDigestError as exc:
            raise TreeDigestError(f"line {number}: {exc}") from None
    try:
        return Manifest(tuple(entries))
    except TreeDigestError as exc:
        raise TreeDigestError(f"invalid manifest: {exc}") from None


def diff_manifests(a: Manifest, b: Manifest) -> ManifestDiff:
    """Compare two manifests; every result tuple is sorted by path."""
    if not isinstance(a, Manifest) or not isinstance(b, Manifest):
        raise TreeDigestError("diff_manifests expects two Manifest values")
    by_path_a = {entry.path: entry for entry in a.entries}
    by_path_b = {entry.path: entry for entry in b.entries}
    return ManifestDiff(
        added=tuple(sorted(by_path_b.keys() - by_path_a.keys())),
        removed=tuple(sorted(by_path_a.keys() - by_path_b.keys())),
        changed=tuple(
            sorted(
                path
                for path in by_path_a.keys() & by_path_b.keys()
                if by_path_a[path] != by_path_b[path]
            )
        ),
    )
