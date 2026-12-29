"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

``build_index`` walks a directory tree and records, for every regular file,
its POSIX relative path, SHA-256 digest, permission bits (``mode``) and size.
Symbolic links and other non-regular files are skipped.  Paths matching any
ignore glob are left out; a glob matches either the full relative path or the
final path component, and matching directories are pruned from the walk.

``render_index`` and ``parse_index`` convert an index to and from a canonical
text form (one record per line, sorted by path), rejecting malformed records.

``diff_indexes`` compares two indexes.  Files whose content digest disappears
from one path and reappears at another path are reported as renames.  Every
result is sorted, so identical inputs always produce identical output.

All invalid inputs raise ``DigestIndexError`` (a ``ValueError``).
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

_CHUNK_SIZE = 1 << 16
_MAX_MODE = 0o7777
_HEX_RE = re.compile(r"[0-9a-f]{64}")
_RECORD_RE = re.compile(r"([0-9a-f]{64}) ([0-7]{4}) (0|[1-9][0-9]*) (.+)")
_FORBIDDEN_PATH_CHARS = ("\0", "\n", "\r")


class DigestIndexError(ValueError):
    """Raised for invalid index inputs, unreadable trees, or malformed records."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class FileDigest:
    """One regular file: POSIX relative path, SHA-256 hex digest, mode bits and size."""

    path: str
    sha256: str
    mode: int
    size: int

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path:
            raise DigestIndexError("path must be a non-empty string")
        if any(ch in self.path for ch in _FORBIDDEN_PATH_CHARS) or "\\" in self.path:
            raise DigestIndexError(f"invalid characters in path: {self.path!r}")
        if self.path.startswith("/") or PurePosixPath(self.path).is_absolute():
            raise DigestIndexError(f"path must be relative: {self.path!r}")
        if any(part in ("", ".", "..") for part in self.path.split("/")):
            raise DigestIndexError(f"path must be normalised: {self.path!r}")
        if not isinstance(self.sha256, str) or not _HEX_RE.fullmatch(self.sha256):
            raise DigestIndexError(f"sha256 must be 64 lowercase hex digits: {self.sha256!r}")
        if not _is_int(self.mode) or not 0 <= self.mode <= _MAX_MODE:
            raise DigestIndexError(f"mode must be an int in 0..0o7777: {self.mode!r}")
        if not _is_int(self.size) or self.size < 0:
            raise DigestIndexError(f"size must be a non-negative int: {self.size!r}")


@dataclass(frozen=True)
class DigestIndex:
    """A set of ``FileDigest`` records, stored sorted by path with unique paths."""

    entries: tuple[FileDigest, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, (list, tuple)):
            raise DigestIndexError("entries must be a list or tuple")
        for entry in self.entries:
            if not isinstance(entry, FileDigest):
                raise DigestIndexError(f"entry is not a FileDigest: {entry!r}")
        ordered = tuple(sorted(self.entries, key=lambda e: e.path))
        paths = [e.path for e in ordered]
        if len(set(paths)) != len(paths):
            raise DigestIndexError("duplicate path in index")
        object.__setattr__(self, "entries", ordered)

    def by_path(self) -> dict[str, FileDigest]:
        return {e.path: e for e in self.entries}


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes.

    ``added``/``removed``: paths only in the new/old index (not part of a rename).
    ``modified``: paths in both whose content digest differs.
    ``mode_changed``: paths in both with identical content but different mode.
    ``renamed``: ``(old_path, new_path)`` pairs with identical content digests.
    """

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[str, ...]
    renamed: tuple[tuple[str, str], ...]

    @property
    def is_clean(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def _validate_patterns(ignore: Sequence[str]) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Sequence):
        raise DigestIndexError("ignore must be a sequence of glob strings")
    for pattern in ignore:
        if not isinstance(pattern, str) or not pattern:
            raise DigestIndexError(f"ignore patterns must be non-empty strings: {pattern!r}")
    return tuple(ignore)


def _is_ignored(rel: str, patterns: tuple[str, ...]) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return any(
        fnmatch.fnmatchcase(rel, pattern) or fnmatch.fnmatchcase(name, pattern)
        for pattern in patterns
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: str | os.PathLike[str], ignore: Sequence[str] = ()) -> DigestIndex:
    """Hash every regular file under ``root`` that is not matched by ``ignore``."""
    if not isinstance(root, (str, os.PathLike)):
        raise DigestIndexError("root must be a path")
    patterns = _validate_patterns(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not a directory: {os.fspath(root)!r}")

    entries: list[FileDigest] = []
    try:
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            rel_dir = Path(dirpath).relative_to(base).as_posix()
            prefix = "" if rel_dir == "." else rel_dir + "/"
            dirnames[:] = sorted(
                d for d in dirnames if not _is_ignored(prefix + d, patterns)
            )
            for name in sorted(filenames):
                rel = prefix + name
                if _is_ignored(rel, patterns):
                    continue
                full = Path(dirpath) / name
                st = os.lstat(full)
                if not stat.S_ISREG(st.st_mode):
                    continue
                entries.append(
                    FileDigest(rel, _sha256_file(full), stat.S_IMODE(st.st_mode), st.st_size)
                )
    except OSError as exc:
        raise DigestIndexError(f"cannot read tree {os.fspath(root)!r}: {exc.strerror}") from exc
    return DigestIndex(tuple(entries))


def render_index(index: DigestIndex) -> str:
    """Return the canonical text form: ``<sha256> <mode:04o> <size> <path>`` per line."""
    if not isinstance(index, DigestIndex):
        raise DigestIndexError("index must be a DigestIndex")
    return "".join(
        f"{e.sha256} {e.mode:04o} {e.size} {e.path}\n" for e in index.entries
    )


def parse_index(text: str) -> DigestIndex:
    """Parse the canonical text form produced by ``render_index``."""
    if not isinstance(text, str):
        raise DigestIndexError("text must be a string")
    if text and not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    entries: list[FileDigest] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        match = _RECORD_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"malformed record on line {lineno}")
        sha, mode, size, path = match.groups()
        entries.append(FileDigest(path, sha, int(mode, 8), int(size)))
    return DigestIndex(tuple(entries))


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes, pairing removed and added files by identical digest."""
    for name, index in (("old", old), ("new", new)):
        if not isinstance(index, DigestIndex):
            raise DigestIndexError(f"{name} must be a DigestIndex")
    a = old.by_path()
    b = new.by_path()
    only_a = sorted(set(a) - set(b))
    only_b = sorted(set(b) - set(a))

    modified: list[str] = []
    mode_changed: list[str] = []
    for path in sorted(set(a) & set(b)):
        if a[path].sha256 != b[path].sha256:
            modified.append(path)
        elif a[path].mode != b[path].mode:
            mode_changed.append(path)

    added_by_digest: dict[str, list[str]] = {}
    for path in only_b:
        added_by_digest.setdefault(b[path].sha256, []).append(path)

    removed: list[str] = []
    renamed: list[tuple[str, str]] = []
    for path in only_a:
        candidates = added_by_digest.get(a[path].sha256)
        if candidates:
            renamed.append((path, candidates.pop(0)))
        else:
            removed.append(path)

    added = sorted(p for paths in added_by_digest.values() for p in paths)
    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
