"""Canonical SHA-256 manifests of directory trees (variant d28c-116).

``build_manifest`` walks a directory and records every regular file as a
``FileEntry`` holding its POSIX-style relative path, size in bytes and the
SHA-256 digest of its contents.  Entries are always sorted by path, so the same
tree yields an identical ``TreeManifest`` and ``TreeManifest.digest`` on every
platform and run.

Exclusion patterns are ``fnmatch`` globs matched case-sensitively against the
relative POSIX path (``*`` also matches ``/``, so ``*.pyc`` excludes nested
files).  A directory whose path matches is pruned with everything below it.
Symbolic links and other non-regular files that are not excluded are rejected
with ``TreeDigestError`` rather than silently followed or skipped.

The canonical text form has one ``<sha256> <size> <path>`` line per entry, each
terminated by ``\\n``; ``parse_manifest`` reads it back strictly and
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
    """Raised for invalid arguments, unsupported tree contents or malformed manifests."""


def _validate_path(path: object) -> str:
    if not isinstance(path, str) or not path:
        raise TreeDigestError("entry path must be a non-empty string")
    if "\\" in path or "\n" in path or "\r" in path or "\x00" in path:
        raise TreeDigestError(f"entry path contains a forbidden character: {path!r}")
    if path.startswith("/"):
        raise TreeDigestError(f"entry path must be relative: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise TreeDigestError(f"entry path is not normalized: {path!r}")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError:
        raise TreeDigestError(f"entry path is not valid UTF-8: {path!r}") from None
    return path


@dataclass(frozen=True)
class FileEntry:
    """One regular file: normalized relative POSIX path, byte size and SHA-256 hex digest."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0:
            raise TreeDigestError(f"size must be a non-negative integer for {self.path!r}")
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise TreeDigestError(f"sha256 must be 64 lowercase hex characters for {self.path!r}")

    def to_line(self) -> str:
        """Return the canonical manifest line for this entry, without a newline."""
        return f"{self.sha256} {self.size} {self.path}"


@dataclass(frozen=True)
class TreeManifest:
    """Entries of a tree, sorted by path.

    Entries may be given in any order; they are stored sorted.  Duplicate
    paths, or a path that is also used as a parent directory of another entry,
    raise ``TreeDigestError``.
    """

    entries: tuple[FileEntry, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.entries, (str, bytes)) or not isinstance(self.entries, Iterable):
            raise TreeDigestError("entries must be an iterable of FileEntry")
        entries = tuple(self.entries)
        for entry in entries:
            if not isinstance(entry, FileEntry):
                raise TreeDigestError(f"entries must be FileEntry instances, got {type(entry).__name__}")
        ordered = tuple(sorted(entries, key=lambda entry: entry.path))
        paths = {entry.path for entry in ordered}
        if len(paths) != len(ordered):
            raise TreeDigestError("duplicate entry path in manifest")
        for path in paths:
            parent, _, _ = path.rpartition("/")
            while parent:
                if parent in paths:
                    raise TreeDigestError(f"entry path {parent!r} is also a directory of {path!r}")
                parent, _, _ = parent.rpartition("/")
        object.__setattr__(self, "entries", ordered)

    def to_text(self) -> str:
        """Return the canonical text form: one newline-terminated line per entry."""
        return "".join(entry.to_line() + "\n" for entry in self.entries)

    @property
    def digest(self) -> str:
        """SHA-256 hex digest of the UTF-8 encoded canonical text form."""
        return hashlib.sha256(self.to_text().encode("utf-8")).hexdigest()

    @property
    def total_size(self) -> int:
        """Sum of all entry sizes in bytes."""
        return sum(entry.size for entry in self.entries)


@dataclass(frozen=True)
class ManifestDiff:
    """Differences between manifests ``a`` and ``b``; every tuple is sorted by path."""

    added: tuple[FileEntry, ...]
    removed: tuple[FileEntry, ...]
    changed: tuple[tuple[FileEntry, FileEntry], ...]

    @property
    def is_empty(self) -> bool:
        """True when both manifests describe identical trees."""
        return not (self.added or self.removed or self.changed)


def _validate_excludes(exclude: Iterable[str]) -> tuple[str, ...]:
    if isinstance(exclude, (str, bytes)) or not isinstance(exclude, Iterable):
        raise TreeDigestError("exclude must be an iterable of glob strings, not a single string")
    patterns = tuple(exclude)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern:
            raise TreeDigestError("exclude patterns must be non-empty strings")
    return patterns


def _hash_file(path: Path) -> tuple[int, str]:
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            hasher.update(chunk)
            size += len(chunk)
    return size, hasher.hexdigest()


def build_manifest(root: str | os.PathLike[str], exclude: Iterable[str] = ()) -> TreeManifest:
    """Hash every regular file below ``root`` that no ``exclude`` glob matches.

    Raises ``TreeDigestError`` if ``root`` is not a real directory, if an
    argument is invalid, or if a non-excluded symlink or special file is found.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TreeDigestError("root must be a path")
    patterns = _validate_excludes(exclude)
    root_path = Path(root)
    if root_path.is_symlink():
        raise TreeDigestError("root must not be a symbolic link")
    if not root_path.is_dir():
        raise TreeDigestError("root must be an existing directory")

    entries: list[FileEntry] = []
    pending: list[tuple[Path, str]] = [(root_path, "")]
    while pending:
        directory, prefix = pending.pop()
        try:
            children = sorted(os.scandir(directory), key=lambda child: child.name)
        except OSError as exc:
            raise TreeDigestError(f"cannot list directory {prefix or '.'!r}: {exc.strerror}") from None
        for child in children:
            relative = prefix + child.name
            if any(fnmatchcase(relative, pattern) for pattern in patterns):
                continue
            mode = child.stat(follow_symlinks=False).st_mode
            if stat.S_ISLNK(mode):
                raise TreeDigestError(f"symbolic links are not supported: {relative!r}")
            if stat.S_ISDIR(mode):
                pending.append((Path(child.path), relative + "/"))
            elif stat.S_ISREG(mode):
                size, digest = _hash_file(Path(child.path))
                entries.append(FileEntry(relative, size, digest))
            else:
                raise TreeDigestError(f"unsupported file type: {relative!r}")
    return TreeManifest(tuple(entries))


def parse_manifest(text: str) -> TreeManifest:
    """Parse the canonical text form produced by ``TreeManifest.to_text``.

    Every line must be ``<sha256> <size> <path>`` and end with ``\\n``; blank
    lines, non-canonical sizes and invalid paths raise ``TreeDigestError``
    naming the offending line number.
    """
    if not isinstance(text, str):
        raise TreeDigestError("manifest text must be a string")
    if not text:
        return TreeManifest()
    if not text.endswith("\n"):
        raise TreeDigestError("manifest text must end with a newline")
    entries: list[FileEntry] = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        fields = line.split(" ", 2)
        if len(fields) != 3:
            raise TreeDigestError(f"line {number}: expected '<sha256> <size> <path>'")
        sha256, size, path = fields
        if not _SIZE_RE.fullmatch(size):
            raise TreeDigestError(f"line {number}: size must be a canonical non-negative integer")
        try:
            entries.append(FileEntry(path, int(size), sha256))
        except TreeDigestError as exc:
            raise TreeDigestError(f"line {number}: {exc}") from None
    return TreeManifest(tuple(entries))


def diff_manifests(a: TreeManifest, b: TreeManifest) -> ManifestDiff:
    """Report entries only in ``b`` (added), only in ``a`` (removed) and with differing content."""
    if not isinstance(a, TreeManifest) or not isinstance(b, TreeManifest):
        raise TreeDigestError("diff_manifests expects two TreeManifest instances")
    by_path_a = {entry.path: entry for entry in a.entries}
    by_path_b = {entry.path: entry for entry in b.entries}
    added = tuple(entry for entry in b.entries if entry.path not in by_path_a)
    removed = tuple(entry for entry in a.entries if entry.path not in by_path_b)
    changed = tuple(
        (entry, by_path_b[entry.path])
        for entry in a.entries
        if entry.path in by_path_b and entry != by_path_b[entry.path]
    )
    return ManifestDiff(added=added, removed=removed, changed=changed)
