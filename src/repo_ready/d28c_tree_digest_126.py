"""Canonical SHA-256 manifests of directory trees (variant d28c-126).

``build_manifest`` walks a directory without following links and records the
size and SHA-256 digest of every regular file, keyed by its POSIX path
relative to the root.  Entries are sorted by path, so the same tree always
yields the same ``Manifest`` and the same ``Manifest.digest``.

Exclusion patterns use ``fnmatch`` syntax (case-sensitive) and are matched
against both the relative path and the final path component.  An excluded
directory is pruned without being read; excluded entries are never inspected.

Symbolic links and other non-regular entries (FIFOs, sockets, devices) raise
``TreeDigestError`` rather than being silently skipped or followed.

The canonical text form is one ``"<sha256> <size> <path>\\n"`` line per entry;
``parse_manifest`` reads it back with strict validation, and
``diff_manifests`` compares two manifests.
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
    """Raised for invalid arguments, unsupported entries, or malformed manifests."""


@dataclass(frozen=True)
class FileEntry:
    """One regular file: relative POSIX path, size in bytes, and SHA-256 hex digest."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0:
            raise TreeDigestError(f"size must be a non-negative int for {self.path!r}")
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise TreeDigestError(f"sha256 must be 64 lowercase hex digits for {self.path!r}")

    def to_line(self) -> str:
        """Return the canonical manifest line for this entry, without newline."""
        return f"{self.sha256} {self.size} {self.path}"


@dataclass(frozen=True)
class Manifest:
    """Entries sorted by path with unique paths; ``digest`` covers ``to_text()``."""

    entries: tuple[FileEntry, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise TreeDigestError("entries must be a tuple of FileEntry")
        previous: str | None = None
        for entry in self.entries:
            if not isinstance(entry, FileEntry):
                raise TreeDigestError("entries must be a tuple of FileEntry")
            if previous is not None and entry.path <= previous:
                raise TreeDigestError(
                    f"entries must be sorted with unique paths: {entry.path!r} after {previous!r}"
                )
            previous = entry.path

    def to_text(self) -> str:
        """Return the canonical text form: one line per entry, each newline-terminated."""
        return "".join(entry.to_line() + "\n" for entry in self.entries)

    @property
    def digest(self) -> str:
        """SHA-256 hex digest of the UTF-8 encoded canonical text."""
        return hashlib.sha256(self.to_text().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ManifestDiff:
    """Differences from ``old`` to ``new``; every tuple is sorted by path."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]

    @property
    def is_empty(self) -> bool:
        """True when both manifests describe identical trees."""
        return not (self.added or self.removed or self.changed)


def build_manifest(root: str | os.PathLike[str], exclude: Iterable[str] = ()) -> Manifest:
    """Hash every regular file under ``root`` not matched by an ``exclude`` pattern."""
    patterns = _validate_patterns(exclude)
    root_path = Path(root)
    if root_path.is_symlink():
        raise TreeDigestError(f"root must not be a symlink: {os.fspath(root)!r}")
    if not root_path.is_dir():
        raise TreeDigestError(f"root is not a directory: {os.fspath(root)!r}")
    entries: list[FileEntry] = []
    _walk(root_path, "", patterns, entries)
    entries.sort(key=lambda entry: entry.path)
    return Manifest(tuple(entries))


def parse_manifest(text: str) -> Manifest:
    """Parse canonical manifest text, rejecting any malformed or out-of-order record."""
    if not isinstance(text, str):
        raise TreeDigestError("manifest text must be a str")
    if not text:
        return Manifest(())
    if not text.endswith("\n"):
        raise TreeDigestError("manifest text must end with a newline")
    entries: list[FileEntry] = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        parts = line.split(" ", 2)
        if len(parts) != 3 or not _SIZE_RE.fullmatch(parts[1]):
            raise TreeDigestError(f"malformed manifest record on line {number}")
        sha256, size, path = parts
        try:
            entries.append(FileEntry(path=path, size=int(size), sha256=sha256))
        except TreeDigestError as exc:
            raise TreeDigestError(f"line {number}: {exc}") from None
    try:
        return Manifest(tuple(entries))
    except TreeDigestError as exc:
        raise TreeDigestError(f"invalid manifest: {exc}") from None


def diff_manifests(old: Manifest, new: Manifest) -> ManifestDiff:
    """Report paths added, removed, or whose size or digest changed."""
    if not isinstance(old, Manifest) or not isinstance(new, Manifest):
        raise TreeDigestError("diff_manifests expects two Manifest instances")
    old_by_path = {entry.path: entry for entry in old.entries}
    new_by_path = {entry.path: entry for entry in new.entries}
    return ManifestDiff(
        added=tuple(sorted(new_by_path.keys() - old_by_path.keys())),
        removed=tuple(sorted(old_by_path.keys() - new_by_path.keys())),
        changed=tuple(
            sorted(
                path
                for path in old_by_path.keys() & new_by_path.keys()
                if old_by_path[path] != new_by_path[path]
            )
        ),
    )


def _validate_path(path: object) -> None:
    if not isinstance(path, str) or not path:
        raise TreeDigestError("path must be a non-empty str")
    if "\n" in path or "\r" in path or "\x00" in path:
        raise TreeDigestError(f"path contains a forbidden control character: {path!r}")
    if path.startswith("/") or path.endswith("/") or "\\" in path:
        raise TreeDigestError(f"path must be a relative POSIX path: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise TreeDigestError(f"path must be normalized: {path!r}")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError:
        raise TreeDigestError(f"path is not valid UTF-8: {path!r}") from None


def _validate_patterns(exclude: Iterable[str]) -> tuple[str, ...]:
    if isinstance(exclude, str):
        raise TreeDigestError("exclude must be an iterable of patterns, not a single str")
    patterns = tuple(exclude)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern:
            raise TreeDigestError("exclude patterns must be non-empty str")
    return patterns


def _is_excluded(rel_path: str, name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatchcase(rel_path, p) or fnmatchcase(name, p) for p in patterns)


def _walk(directory: Path, prefix: str, patterns: tuple[str, ...], out: list[FileEntry]) -> None:
    with os.scandir(directory) as iterator:
        children = sorted(iterator, key=lambda child: child.name)
    for child in children:
        rel_path = f"{prefix}{child.name}"
        if _is_excluded(rel_path, child.name, patterns):
            continue
        mode = child.stat(follow_symlinks=False).st_mode
        if stat.S_ISLNK(mode):
            raise TreeDigestError(f"symlinks are not supported: {rel_path!r}")
        if stat.S_ISDIR(mode):
            _walk(Path(child.path), f"{rel_path}/", patterns, out)
        elif stat.S_ISREG(mode):
            out.append(_hash_file(Path(child.path), rel_path))
        else:
            raise TreeDigestError(f"unsupported file type: {rel_path!r}")


def _hash_file(path: Path, rel_path: str) -> FileEntry:
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            hasher.update(chunk)
            size += len(chunk)
    return FileEntry(path=rel_path, size=size, sha256=hasher.hexdigest())
