"""Canonical SHA-256 manifests of directory trees (variant d28c-166).

``build_manifest`` walks a directory and records the size and SHA-256 digest
of every regular file, keyed by its POSIX path relative to the root.  Paths
matching any ``exclude`` glob (``fnmatch`` syntax, matched case-sensitively
against the relative path; ``*`` also matches ``/``) are skipped, and excluded
directories are not descended into.  Symlinks and other non-regular entries
are rejected rather than followed, so a manifest only ever describes bytes
stored inside the tree.

Manifests serialise to a canonical text form, one ``<sha256> <size> <path>``
record per line sorted by path, which ``parse_manifest`` reads back with
strict validation.  ``Manifest.digest`` hashes that canonical text, giving a
single fingerprint for the whole tree, and ``diff_manifests`` reports added,
removed and changed paths in sorted order.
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
    """Raised for invalid roots, rejected entries, or malformed manifests."""


@dataclass(frozen=True)
class ManifestEntry:
    """One regular file: relative POSIX path, size in bytes, and digest."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if type(self.size) is not int or self.size < 0:
            raise TreeDigestError(f"invalid size for {self.path!r}")
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise TreeDigestError(f"invalid sha256 for {self.path!r}")

    def to_line(self) -> str:
        """The canonical manifest record for this entry, without newline."""
        return f"{self.sha256} {self.size} {self.path}"


@dataclass(frozen=True)
class Manifest:
    """Entries sorted by path with no duplicates."""

    entries: tuple[ManifestEntry, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple) or not all(
            isinstance(entry, ManifestEntry) for entry in self.entries
        ):
            raise TypeError("entries must be a tuple of ManifestEntry")
        paths = [entry.path for entry in self.entries]
        if len(set(paths)) != len(paths):
            raise TreeDigestError("duplicate path in manifest")
        if paths != sorted(paths):
            raise TreeDigestError("manifest entries must be sorted by path")

    @classmethod
    def from_entries(cls, entries: Iterable[ManifestEntry]) -> Manifest:
        """Build a manifest from entries in any order."""
        return cls(tuple(sorted(entries, key=lambda entry: entry.path)))

    def to_text(self) -> str:
        """Canonical text form: one record per line, each newline-terminated."""
        return "".join(f"{entry.to_line()}\n" for entry in self.entries)

    @property
    def digest(self) -> str:
        """SHA-256 of the canonical text form."""
        return hashlib.sha256(self.to_text().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ManifestDiff:
    """Sorted paths that differ between manifest ``a`` and manifest ``b``."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]

    @property
    def identical(self) -> bool:
        return not (self.added or self.removed or self.changed)


def build_manifest(root: str | os.PathLike[str], exclude: Iterable[str] = ()) -> Manifest:
    """Hash every regular file under ``root`` that no ``exclude`` glob matches."""
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError("root must be a str or os.PathLike")
    patterns = _validate_patterns(exclude)
    root_path = Path(root)
    if root_path.is_symlink():
        raise TreeDigestError("root must not be a symlink")
    if not root_path.is_dir():
        raise TreeDigestError("root is not a directory")

    entries: list[ManifestEntry] = []
    _walk(root_path, "", patterns, entries)
    return Manifest.from_entries(entries)


def parse_manifest(text: str) -> Manifest:
    """Parse canonical manifest text, rejecting any malformed record."""
    if not isinstance(text, str):
        raise TypeError("manifest text must be a str")
    if text and not text.endswith("\n"):
        raise TreeDigestError("manifest must end with a newline")

    entries: list[ManifestEntry] = []
    for number, line in enumerate(text.splitlines(), start=1):
        parts = line.split(" ", 2)
        if len(parts) != 3:
            raise TreeDigestError(f"line {number}: expected '<sha256> <size> <path>'")
        sha256, size, path = parts
        if not _SIZE_RE.fullmatch(size):
            raise TreeDigestError(f"line {number}: invalid size")
        try:
            entries.append(ManifestEntry(path, int(size), sha256))
        except TreeDigestError as exc:
            raise TreeDigestError(f"line {number}: {exc}") from exc
    manifest = Manifest.from_entries(entries)
    if manifest.to_text() != text:
        raise TreeDigestError("manifest is not in canonical form")
    return manifest


def diff_manifests(a: Manifest, b: Manifest) -> ManifestDiff:
    """Compare two manifests; ``changed`` lists paths whose size or digest differ."""
    if not isinstance(a, Manifest) or not isinstance(b, Manifest):
        raise TypeError("diff_manifests expects two Manifest instances")
    by_path_a = {entry.path: entry for entry in a.entries}
    by_path_b = {entry.path: entry for entry in b.entries}
    common = by_path_a.keys() & by_path_b.keys()
    return ManifestDiff(
        added=tuple(sorted(by_path_b.keys() - by_path_a.keys())),
        removed=tuple(sorted(by_path_a.keys() - by_path_b.keys())),
        changed=tuple(sorted(p for p in common if by_path_a[p] != by_path_b[p])),
    )


def _validate_patterns(exclude: Iterable[str]) -> tuple[str, ...]:
    if isinstance(exclude, (str, bytes)):
        raise TypeError("exclude must be an iterable of glob strings, not a single string")
    patterns = tuple(exclude)
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise TypeError("exclude patterns must be strings")
        if not pattern:
            raise TreeDigestError("exclude patterns must be non-empty")
    return patterns


def _validate_path(path: str) -> None:
    if not isinstance(path, str) or not path:
        raise TreeDigestError("path must be a non-empty string")
    if "\n" in path or "\r" in path or "\\" in path or "\x00" in path:
        raise TreeDigestError(f"path contains a forbidden character: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise TreeDigestError(f"path is not a normalised relative path: {path!r}")


def _walk(
    directory: Path, prefix: str, patterns: tuple[str, ...], entries: list[ManifestEntry]
) -> None:
    with os.scandir(directory) as scan:
        children = sorted(scan, key=lambda child: child.name)
    for child in children:
        relative = f"{prefix}{child.name}"
        if any(fnmatchcase(relative, pattern) for pattern in patterns):
            continue
        mode = child.stat(follow_symlinks=False).st_mode
        if stat.S_ISLNK(mode):
            raise TreeDigestError(f"symlink not allowed: {relative}")
        if stat.S_ISDIR(mode):
            _walk(Path(child.path), f"{relative}/", patterns, entries)
        elif stat.S_ISREG(mode):
            size, sha256 = _hash_file(Path(child.path))
            entries.append(ManifestEntry(relative, size, sha256))
        else:
            raise TreeDigestError(f"unsupported file type: {relative}")


def _hash_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK_SIZE):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()
