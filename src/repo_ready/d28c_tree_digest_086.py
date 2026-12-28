"""Canonical SHA-256 manifests of directory trees (variant d28c-086).

:func:`build_manifest` walks a directory and records one
:class:`ManifestEntry` per regular file: its POSIX-style path relative to the
root, its size in bytes and the SHA-256 of its contents.  Entries are always
sorted by path, so the canonical text form (:meth:`TreeManifest.to_text`) and
the tree digest (:attr:`TreeManifest.digest`) depend only on file names and
contents, never on filesystem enumeration order or metadata such as mtimes.

Symbolic links and special files (sockets, FIFOs, devices) are rejected with
:class:`TreeDigestError` rather than followed or skipped, because their meaning
is not captured by a content hash.  Glob exclusions are matched with
:func:`fnmatch.fnmatchcase` against the relative path; a pattern without a
``/`` also matches any single path component, so ``__pycache__`` or ``*.pyc``
exclude matches at every depth.  An excluded directory is not descended into.

:func:`diff_manifests` compares two manifests and reports added, removed and
changed paths, each sorted by path.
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

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CHUNK_SIZE = 1 << 16


class TreeDigestError(ValueError):
    """Raised for invalid input, malformed manifests or unsupported files."""


@dataclass(frozen=True)
class ManifestEntry:
    """A single regular file in a manifest."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if isinstance(self.size, bool) or not isinstance(self.size, int):
            raise TreeDigestError(f"size must be an int, got {type(self.size).__name__}")
        if self.size < 0:
            raise TreeDigestError(f"size must be non-negative, got {self.size}")
        if not isinstance(self.sha256, str) or not _SHA256_RE.match(self.sha256):
            raise TreeDigestError(f"sha256 must be 64 lower-case hex digits: {self.sha256!r}")

    def to_line(self) -> str:
        """Return the canonical manifest line (without a trailing newline)."""
        return f"{self.sha256}  {self.size}  {self.path}"


@dataclass(frozen=True)
class TreeManifest:
    """An ordered, duplicate-free collection of manifest entries.

    Entries are sorted by path on construction, so two manifests describing
    the same files compare equal regardless of the order they were given in.
    """

    entries: tuple[ManifestEntry, ...]

    def __post_init__(self) -> None:
        entries = tuple(self.entries)
        for entry in entries:
            if not isinstance(entry, ManifestEntry):
                raise TreeDigestError(
                    f"entries must be ManifestEntry instances, got {type(entry).__name__}"
                )
        ordered = tuple(sorted(entries, key=lambda entry: entry.path))
        for previous, current in zip(ordered, ordered[1:]):
            if previous.path == current.path:
                raise TreeDigestError(f"duplicate manifest path: {current.path!r}")
        object.__setattr__(self, "entries", ordered)

    def to_text(self) -> str:
        """Return the canonical text form: one newline-terminated line per entry."""
        return "".join(entry.to_line() + "\n" for entry in self.entries)

    @property
    def digest(self) -> str:
        """SHA-256 hex digest of the canonical text form."""
        return hashlib.sha256(self.to_text().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ManifestDiff:
    """Differences between two manifests, each tuple sorted by path.

    ``changed`` holds ``(before, after)`` pairs for paths present in both
    manifests whose size or digest differs.
    """

    added: tuple[ManifestEntry, ...]
    removed: tuple[ManifestEntry, ...]
    changed: tuple[tuple[ManifestEntry, ManifestEntry], ...]

    @property
    def is_empty(self) -> bool:
        """True when the two manifests describe identical trees."""
        return not (self.added or self.removed or self.changed)


def build_manifest(root: str | os.PathLike[str], exclude: Iterable[str] = ()) -> TreeManifest:
    """Hash every regular file under ``root`` that no ``exclude`` glob matches.

    Raises :class:`TreeDigestError` if ``root`` is not a directory (or is a
    symlink), if any pattern is not a non-empty string, or if a non-excluded
    entry in the tree is a symlink or special file.
    """
    patterns = _validate_patterns(exclude)
    if not isinstance(root, (str, os.PathLike)):
        raise TreeDigestError(f"root must be a path, got {type(root).__name__}")
    root_path = Path(root)
    if root_path.is_symlink():
        raise TreeDigestError(f"root must not be a symlink: {root_path}")
    if not root_path.is_dir():
        raise TreeDigestError(f"root is not a directory: {root_path}")

    entries: list[ManifestEntry] = []
    _walk(root_path, "", patterns, entries)
    return TreeManifest(tuple(entries))


def parse_manifest(text: str) -> TreeManifest:
    """Parse the canonical text form produced by :meth:`TreeManifest.to_text`.

    Every line must be newline-terminated and of the form
    ``<sha256>  <size>  <path>``; any deviation raises :class:`TreeDigestError`
    naming the offending line number.
    """
    if not isinstance(text, str):
        raise TreeDigestError(f"manifest text must be a str, got {type(text).__name__}")
    if text and not text.endswith("\n"):
        raise TreeDigestError("manifest text must end with a newline")
    lines = text[:-1].split("\n") if text else []
    entries: list[ManifestEntry] = []
    for number, line in enumerate(lines, start=1):
        parts = line.split("  ", 2)
        if len(parts) != 3 or not parts[1].isascii() or not parts[1].isdigit():
            raise TreeDigestError(f"line {number}: malformed manifest record {line!r}")
        sha256, size, path = parts
        if size != str(int(size)):
            raise TreeDigestError(f"line {number}: non-canonical size {size!r}")
        try:
            entries.append(ManifestEntry(path=path, size=int(size), sha256=sha256))
        except TreeDigestError as exc:
            raise TreeDigestError(f"line {number}: {exc}") from None
    return TreeManifest(tuple(entries))


def diff_manifests(before: TreeManifest, after: TreeManifest) -> ManifestDiff:
    """Compare two manifests by path."""
    for name, value in (("before", before), ("after", after)):
        if not isinstance(value, TreeManifest):
            raise TreeDigestError(f"{name} must be a TreeManifest, got {type(value).__name__}")
    old = {entry.path: entry for entry in before.entries}
    new = {entry.path: entry for entry in after.entries}
    added = tuple(new[path] for path in sorted(new.keys() - old.keys()))
    removed = tuple(old[path] for path in sorted(old.keys() - new.keys()))
    changed = tuple(
        (old[path], new[path])
        for path in sorted(old.keys() & new.keys())
        if old[path] != new[path]
    )
    return ManifestDiff(added=added, removed=removed, changed=changed)


def _walk(directory: Path, prefix: str, patterns: tuple[str, ...], out: list[ManifestEntry]) -> None:
    with os.scandir(directory) as iterator:
        children = sorted(iterator, key=lambda child: child.name)
    for child in children:
        relative = prefix + child.name
        if _is_excluded(relative, patterns):
            continue
        mode = child.stat(follow_symlinks=False).st_mode
        if stat.S_ISLNK(mode):
            raise TreeDigestError(f"symlinks are not supported: {relative}")
        if stat.S_ISDIR(mode):
            _walk(Path(child.path), relative + "/", patterns, out)
        elif stat.S_ISREG(mode):
            size, digest = _hash_file(Path(child.path))
            out.append(ManifestEntry(path=relative, size=size, sha256=digest))
        else:
            raise TreeDigestError(f"unsupported file type: {relative}")


def _hash_file(path: Path) -> tuple[int, str]:
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            hasher.update(chunk)
            size += len(chunk)
    return size, hasher.hexdigest()


def _is_excluded(relative: str, patterns: tuple[str, ...]) -> bool:
    name = relative.rsplit("/", 1)[-1]
    for pattern in patterns:
        if fnmatchcase(relative, pattern):
            return True
        if "/" not in pattern and fnmatchcase(name, pattern):
            return True
    return False


def _validate_patterns(exclude: Iterable[str]) -> tuple[str, ...]:
    if isinstance(exclude, str):
        raise TreeDigestError("exclude must be an iterable of patterns, not a single str")
    patterns = tuple(exclude)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern:
            raise TreeDigestError(f"exclude patterns must be non-empty strings: {pattern!r}")
    return patterns


def _validate_path(path: object) -> None:
    if not isinstance(path, str) or not path:
        raise TreeDigestError(f"path must be a non-empty str: {path!r}")
    if any(char in path for char in ("\n", "\r", "\0", "\\")):
        raise TreeDigestError(f"path contains a forbidden character: {path!r}")
    if path.startswith("/"):
        raise TreeDigestError(f"path must be relative: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise TreeDigestError(f"path is not normalised: {path!r}")
