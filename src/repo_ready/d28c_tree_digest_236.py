"""Canonical SHA-256 manifests of directory trees (variant d28c-236).

``build_manifest`` walks a directory and records, for every regular file, its
POSIX relative path, size in bytes, and the SHA-256 digest of its contents.
Entries are always sorted by path, so the same tree yields an identical
``TreeManifest`` and ``TreeManifest.digest`` on every platform.

Exclusions are ``fnmatch`` glob patterns (case-sensitive) tested against both
the relative path and the base name of each file or directory; an excluded
directory is skipped entirely.  Symbolic links and special files (FIFOs,
sockets, devices) that are not excluded raise ``TreeDigestError`` instead of
being followed or silently ignored.

``render_manifest`` and ``parse_manifest`` convert to and from the canonical
text form, one ``<sha256> <size> <path>`` record per line, and
``diff_manifests`` reports which paths were added, removed, or changed.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_SIZE_RE = re.compile(r"0|[1-9][0-9]*")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class TreeDigestError(ValueError):
    """Raised for invalid arguments, unsupported tree contents, or malformed manifests."""


def _validate_path(path: object) -> str:
    if not isinstance(path, str) or not path:
        raise TreeDigestError("path must be a non-empty string")
    if _CONTROL_RE.search(path):
        raise TreeDigestError(f"path contains control characters: {path!r}")
    if "\\" in path:
        raise TreeDigestError(f"path must use '/' separators: {path!r}")
    if path.startswith("/"):
        raise TreeDigestError(f"path must be relative: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise TreeDigestError(f"path must be normalized: {path!r}")
    return path


@dataclass(frozen=True)
class FileEntry:
    """One regular file: normalized POSIX relative path, byte size, and SHA-256 hex digest."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0:
            raise TreeDigestError(f"size must be a non-negative integer: {self.size!r}")
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise TreeDigestError(f"sha256 must be 64 lowercase hex characters: {self.sha256!r}")


@dataclass(frozen=True)
class TreeManifest:
    """Every file of a tree, sorted by path; duplicate paths are rejected."""

    entries: tuple[FileEntry, ...] = ()

    def __post_init__(self) -> None:
        entries = tuple(self.entries)
        if not all(isinstance(entry, FileEntry) for entry in entries):
            raise TreeDigestError("entries must all be FileEntry instances")
        ordered = tuple(sorted(entries, key=lambda entry: entry.path))
        for previous, current in zip(ordered, ordered[1:]):
            if previous.path == current.path:
                raise TreeDigestError(f"duplicate path: {current.path!r}")
        object.__setattr__(self, "entries", ordered)

    @property
    def digest(self) -> str:
        """SHA-256 hex digest of the canonical text form of this manifest."""
        return hashlib.sha256(render_manifest(self).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ManifestDiff:
    """Sorted paths only in the new manifest, only in the old one, or present in both with different contents."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.changed)


def _validate_patterns(exclude: Iterable[str]) -> tuple[str, ...]:
    if isinstance(exclude, (str, bytes)):
        raise TreeDigestError("exclude must be an iterable of patterns, not a single string")
    patterns = tuple(exclude)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern:
            raise TreeDigestError(f"exclude patterns must be non-empty strings: {pattern!r}")
    return patterns


def _is_excluded(relative: str, name: str, patterns: tuple[str, ...]) -> bool:
    return any(
        fnmatch.fnmatchcase(relative, pattern) or fnmatch.fnmatchcase(name, pattern)
        for pattern in patterns
    )


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _walk(directory: Path, prefix: str, patterns: tuple[str, ...], entries: list[FileEntry]) -> None:
    with os.scandir(directory) as iterator:
        children = sorted(iterator, key=lambda child: child.name)
    for child in children:
        relative = f"{prefix}{child.name}"
        if _is_excluded(relative, child.name, patterns):
            continue
        if child.is_symlink():
            raise TreeDigestError(f"symlinks are not supported: {relative!r}")
        mode = child.stat(follow_symlinks=False).st_mode
        if stat.S_ISDIR(mode):
            _walk(Path(child.path), f"{relative}/", patterns, entries)
        elif stat.S_ISREG(mode):
            path = Path(child.path)
            entries.append(FileEntry(_validate_path(relative), path.stat().st_size, _hash_file(path)))
        else:
            raise TreeDigestError(f"unsupported file type: {relative!r}")


def build_manifest(root: str | os.PathLike[str], exclude: Iterable[str] = ()) -> TreeManifest:
    """Hash every regular file under ``root`` that no ``exclude`` glob matches."""
    patterns = _validate_patterns(exclude)
    if not isinstance(root, (str, os.PathLike)):
        raise TreeDigestError("root must be a path")
    root_path = Path(root)
    if root_path.is_symlink():
        raise TreeDigestError("root must not be a symlink")
    if not root_path.is_dir():
        raise TreeDigestError("root must be an existing directory")
    entries: list[FileEntry] = []
    try:
        _walk(root_path, "", patterns, entries)
    except OSError as exc:
        raise TreeDigestError(f"cannot read tree: {exc.strerror or exc}") from exc
    return TreeManifest(tuple(entries))


def render_manifest(manifest: TreeManifest) -> str:
    """Return the canonical text form: one ``<sha256> <size> <path>`` line per entry."""
    if not isinstance(manifest, TreeManifest):
        raise TreeDigestError("manifest must be a TreeManifest")
    return "".join(f"{entry.sha256} {entry.size} {entry.path}\n" for entry in manifest.entries)


def parse_manifest(text: str) -> TreeManifest:
    """Parse the text form produced by ``render_manifest``; record order does not matter."""
    if not isinstance(text, str):
        raise TreeDigestError("manifest text must be a string")
    if text and not text.endswith("\n"):
        raise TreeDigestError("manifest text must end with a newline")
    lines = text[:-1].split("\n") if text else []
    entries = []
    for number, line in enumerate(lines, start=1):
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
    return TreeManifest(tuple(entries))


def diff_manifests(old: TreeManifest, new: TreeManifest) -> ManifestDiff:
    """Compare two manifests by path; a change in size or digest counts as changed."""
    if not isinstance(old, TreeManifest) or not isinstance(new, TreeManifest):
        raise TreeDigestError("diff_manifests requires two TreeManifest instances")
    before = {entry.path: entry for entry in old.entries}
    after = {entry.path: entry for entry in new.entries}
    return ManifestDiff(
        added=tuple(sorted(after.keys() - before.keys())),
        removed=tuple(sorted(before.keys() - after.keys())),
        changed=tuple(sorted(path for path in before.keys() & after.keys() if before[path] != after[path])),
    )
