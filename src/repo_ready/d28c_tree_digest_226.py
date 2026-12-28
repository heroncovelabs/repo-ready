"""Canonical SHA-256 manifests of directory trees (variant d28c-226).

``build_manifest`` walks a directory and records every regular file as a
``ManifestEntry`` (POSIX relative path, size in bytes, SHA-256 of contents).
Entries are always sorted by path, so the same tree yields the same
``Manifest`` and the same ``Manifest.digest`` on every run and platform.

- ``exclude`` takes ``fnmatch`` glob patterns matched case-sensitively against
  the POSIX relative path; ``*`` also matches ``/``, so ``"*.pyc"`` excludes at
  any depth.  An excluded directory is skipped along with everything below it.
- Symbolic links (including a symlinked root) and special files such as FIFOs
  raise ``TreeDigestError`` unless excluded; empty directories are not recorded.
- ``Manifest.to_text`` renders one ``"<sha256> <size> <path>\\n"`` line per
  entry; ``parse_manifest`` accepts exactly that canonical form and nothing else.
- ``diff_manifests`` reports added, removed and changed paths, each sorted.

Wrong argument types raise ``TypeError``; invalid values, malformed manifest
text and unsupported trees raise ``TreeDigestError`` (a ``ValueError``).
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_SIZE_RE = re.compile(r"0|[1-9][0-9]*")


class TreeDigestError(ValueError):
    """Raised for invalid values, malformed manifests and unsupported trees."""


def _validate_path(path: object) -> str:
    if not isinstance(path, str):
        raise TypeError("path must be a str")
    if not path:
        raise TreeDigestError("path must not be empty")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in path):
        raise TreeDigestError(f"path contains control characters: {path!r}")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError:
        raise TreeDigestError(f"path is not valid UTF-8: {path!r}") from None
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise TreeDigestError(f"path must be a normalized relative POSIX path: {path!r}")
    return path


@dataclass(frozen=True)
class ManifestEntry:
    """One regular file: relative POSIX path, size in bytes and content digest."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if isinstance(self.size, bool) or not isinstance(self.size, int):
            raise TypeError("size must be an int")
        if self.size < 0:
            raise TreeDigestError(f"size must be non-negative: {self.size}")
        if not isinstance(self.sha256, str):
            raise TypeError("sha256 must be a str")
        if not _SHA256_RE.fullmatch(self.sha256):
            raise TreeDigestError("sha256 must be 64 lowercase hex characters")


@dataclass(frozen=True)
class Manifest:
    """Entries of a tree, stored sorted by path; duplicate paths are rejected."""

    entries: tuple[ManifestEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, (tuple, list)):
            raise TypeError("entries must be a tuple or list of ManifestEntry")
        for entry in self.entries:
            if not isinstance(entry, ManifestEntry):
                raise TypeError("entries must contain only ManifestEntry objects")
        ordered = tuple(sorted(self.entries, key=lambda entry: entry.path))
        for previous, current in zip(ordered, ordered[1:]):
            if previous.path == current.path:
                raise TreeDigestError(f"duplicate path: {current.path!r}")
        object.__setattr__(self, "entries", ordered)

    def to_text(self) -> str:
        """Return the canonical text form, one line per entry."""
        return "".join(f"{e.sha256} {e.size} {e.path}\n" for e in self.entries)

    @property
    def digest(self) -> str:
        """SHA-256 of the canonical text form; identifies the whole tree."""
        return hashlib.sha256(self.to_text().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ManifestDiff:
    """Sorted paths only in ``b`` (added), only in ``a`` (removed), or differing."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]

    @property
    def identical(self) -> bool:
        return not (self.added or self.removed or self.changed)


def _validate_patterns(exclude: object) -> tuple[str, ...]:
    if isinstance(exclude, (str, bytes)) or not isinstance(exclude, Sequence):
        raise TypeError("exclude must be a sequence of glob pattern strings")
    for pattern in exclude:
        if not isinstance(pattern, str):
            raise TypeError("exclude patterns must be str")
        if not pattern:
            raise TreeDigestError("exclude patterns must not be empty")
    return tuple(exclude)


def _hash_file(path: str) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def build_manifest(root: str | os.PathLike[str], exclude: Sequence[str] = ()) -> Manifest:
    """Hash every regular file under ``root`` not matched by ``exclude``."""
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError("root must be a str or path-like object")
    patterns = _validate_patterns(exclude)
    root_path = Path(root)
    if root_path.is_symlink():
        raise TreeDigestError("root must not be a symlink")
    if not root_path.is_dir():
        raise TreeDigestError("root must be an existing directory")

    entries: list[ManifestEntry] = []

    def walk(directory: str, prefix: str) -> None:
        with os.scandir(directory) as scanner:
            children = sorted(scanner, key=lambda child: child.name)
        for child in children:
            rel = prefix + child.name
            if any(fnmatch.fnmatchcase(rel, pattern) for pattern in patterns):
                continue
            mode = child.stat(follow_symlinks=False).st_mode
            if stat.S_ISLNK(mode):
                raise TreeDigestError(f"symlinks are not allowed: {rel!r}")
            if stat.S_ISDIR(mode):
                walk(child.path, rel + "/")
            elif stat.S_ISREG(mode):
                _validate_path(rel)
                try:
                    size, sha256 = _hash_file(child.path)
                except OSError:
                    raise TreeDigestError(f"cannot read file: {rel!r}") from None
                entries.append(ManifestEntry(rel, size, sha256))
            else:
                raise TreeDigestError(f"unsupported file type: {rel!r}")

    try:
        walk(os.fspath(root_path), "")
    except OSError:
        raise TreeDigestError("cannot read directory tree") from None
    return Manifest(tuple(entries))


def parse_manifest(text: str) -> Manifest:
    """Parse canonical manifest text as produced by ``Manifest.to_text``."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if text and not text.endswith("\n"):
        raise TreeDigestError("manifest text must end with a newline")
    entries: list[ManifestEntry] = []
    for number, line in enumerate(text.split("\n")[:-1], start=1):
        fields = line.split(" ", 2)
        if len(fields) != 3:
            raise TreeDigestError(f"line {number}: expected '<sha256> <size> <path>'")
        sha256, size, path = fields
        if not _SHA256_RE.fullmatch(sha256):
            raise TreeDigestError(f"line {number}: invalid sha256")
        if not _SIZE_RE.fullmatch(size):
            raise TreeDigestError(f"line {number}: invalid size")
        try:
            entry = ManifestEntry(path, int(size), sha256)
        except TreeDigestError as exc:
            raise TreeDigestError(f"line {number}: {exc}") from None
        if entries and entry.path <= entries[-1].path:
            raise TreeDigestError(f"line {number}: paths must be unique and sorted")
        entries.append(entry)
    return Manifest(tuple(entries))


def diff_manifests(a: Manifest, b: Manifest) -> ManifestDiff:
    """Compare two manifests by path, size and digest."""
    if not isinstance(a, Manifest) or not isinstance(b, Manifest):
        raise TypeError("a and b must be Manifest objects")
    in_a = {entry.path: entry for entry in a.entries}
    in_b = {entry.path: entry for entry in b.entries}
    return ManifestDiff(
        added=tuple(sorted(in_b.keys() - in_a.keys())),
        removed=tuple(sorted(in_a.keys() - in_b.keys())),
        changed=tuple(sorted(p for p in in_a.keys() & in_b.keys() if in_a[p] != in_b[p])),
    )
