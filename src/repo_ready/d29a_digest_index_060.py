"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

Variant d29a-060 of the digest index utility.  The module is stdlib-only and
has three layers:

- :class:`FileDigest` / :class:`DigestIndex` describe one file (repository
  relative POSIX path, SHA-256 hex digest, size in bytes, permission bits) and
  an index of such files sorted by path.
- :func:`build_index_from_directory` and :func:`build_index_from_bytes` create
  indexes from a directory tree or an in-memory mapping.  Ignore globs are
  applied before hashing; symbolic links are skipped and never followed.
- :func:`diff_indexes` compares two indexes and reports added, removed,
  modified and mode-changed files, plus renames.  A rename is a removed path
  and an added path with the same digest; pairs are formed in sorted order.

:func:`render_index` and :func:`parse_index` convert an index to and from a
canonical text manifest with one line per file::

    <sha256>  <mode in octal, 4 digits>  <size>  <path>

Every public function validates its arguments before using them and raises
:class:`DigestIndexError` (a :class:`ValueError`) for wrong types or values.
All outputs are deterministic.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike

__all__ = [
    "ALGORITHM",
    "CHUNK_SIZE",
    "MAX_MODE",
    "DigestIndexError",
    "FileDigest",
    "DigestIndex",
    "FilePair",
    "IndexDiff",
    "RenamePair",
    "build_index_from_bytes",
    "build_index_from_directory",
    "digest_bytes",
    "diff_indexes",
    "parse_index",
    "render_index",
]

ALGORITHM = "sha256"
CHUNK_SIZE = 64 * 1024
MAX_MODE = 0o7777
DIGEST_HEX_LENGTH = 64

_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_CONTROL_CHARS = frozenset(chr(c) for c in range(0x20)) | {chr(0x7F)}
_MANIFEST_RE = re.compile(r"^(?P<digest>[0-9a-f]{64})  (?P<mode>[0-7]{4})  (?P<size>0|[1-9][0-9]*)  (?P<path>.+)$")


class DigestIndexError(ValueError):
    """Raised when an argument, record or manifest line is invalid."""


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _check_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise DigestIndexError(f"{name} must be a bool, not {type(value).__name__}")
    return value


def _check_int(name: str, value: object, *, minimum: int = 0, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DigestIndexError(f"{name} must be an int, not {type(value).__name__}")
    if value < minimum:
        raise DigestIndexError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise DigestIndexError(f"{name} must be <= {maximum}, got {value}")
    return value


def _check_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise DigestIndexError(f"{name} must be a str, not {type(value).__name__}")
    return value


def _check_relative_path(name: str, value: object) -> str:
    """Return ``value`` if it is a safe repository-relative POSIX path."""
    path = _check_str(name, value)
    if not path:
        raise DigestIndexError(f"{name} must not be empty")
    if any(ch in _CONTROL_CHARS for ch in path):
        raise DigestIndexError(f"{name} must not contain control characters")
    if "\\" in path:
        raise DigestIndexError(f"{name} must use '/' separators: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"{name} must be relative: {path!r}")
    for part in path.split("/"):
        if part in ("", ".", ".."):
            raise DigestIndexError(f"{name} has an empty, '.' or '..' segment: {path!r}")
    return path


def _check_digest(name: str, value: object) -> str:
    digest = _check_str(name, value)
    if len(digest) != DIGEST_HEX_LENGTH or _HEX_RE.match(digest) is None:
        raise DigestIndexError(f"{name} must be {DIGEST_HEX_LENGTH} lowercase hex characters")
    return digest


def _check_mode(name: str, value: object) -> int:
    return _check_int(name, value, minimum=0, maximum=MAX_MODE)


def _check_glob(value: object) -> str:
    pattern = _check_str("ignore pattern", value)
    if not pattern:
        raise DigestIndexError("ignore pattern must not be empty")
    if any(ch in _CONTROL_CHARS for ch in pattern):
        raise DigestIndexError("ignore pattern must not contain control characters")
    return pattern


def _check_globs(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise DigestIndexError("ignore must be a list or tuple of glob strings")
    return tuple(_check_glob(item) for item in value)


def _is_ignored(path: str, globs: tuple[str, ...]) -> bool:
    """Return True if ``path`` matches any glob.

    A glob without ``/`` is matched against the basename as well as the full
    relative path, so ``"*.pyc"`` ignores ``pkg/mod.pyc``.  Globs containing
    ``/`` are matched against the full relative path only.
    """
    basename = path.rsplit("/", 1)[-1]
    for pattern in globs:
        if fnmatch.fnmatchcase(path, pattern):
            return True
        if "/" not in pattern and fnmatch.fnmatchcase(basename, pattern):
            return True
    return False


def _check_index(name: str, value: object) -> DigestIndex:
    if not isinstance(value, DigestIndex):
        raise DigestIndexError(f"{name} must be a DigestIndex, not {type(value).__name__}")
    return value


# ---------------------------------------------------------------------------
# Public data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FileDigest:
    """One indexed file: its relative POSIX path, SHA-256 digest, size and mode."""

    path: str
    digest: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _check_relative_path("path", self.path)
        _check_digest("digest", self.digest)
        _check_int("size", self.size)
        _check_mode("mode", self.mode)


@dataclass(frozen=True, slots=True)
class DigestIndex:
    """An immutable set of :class:`FileDigest` records sorted by path.

    ``entries`` may be given in any order (list or tuple); it is stored as a
    tuple sorted by path.  Duplicate paths are rejected.
    """

    entries: tuple[FileDigest, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.entries, (list, tuple)):
            raise DigestIndexError(f"entries must be a list or tuple, not {type(self.entries).__name__}")
        for item in self.entries:
            if not isinstance(item, FileDigest):
                raise DigestIndexError(f"entries must hold FileDigest records, not {type(item).__name__}")
        ordered = tuple(sorted(self.entries, key=lambda e: e.path))
        seen: set[str] = set()
        for item in ordered:
            if item.path in seen:
                raise DigestIndexError(f"duplicate path in index: {item.path!r}")
            seen.add(item.path)
        object.__setattr__(self, "entries", ordered)

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, path: str) -> FileDigest | None:
        """Return the record for ``path`` or None if it is not indexed."""
        _check_relative_path("path", path)
        for item in self.entries:
            if item.path == path:
                return item
        return None

    def paths(self) -> tuple[str, ...]:
        """Return all indexed paths in sorted order."""
        return tuple(item.path for item in self.entries)


@dataclass(frozen=True, slots=True)
class FilePair:
    """The old and new record for a path present on both sides."""

    old: FileDigest
    new: FileDigest


@dataclass(frozen=True, slots=True)
class RenamePair:
    """A file whose content (digest) appears under a different path."""

    old_path: str
    new_path: str
    digest: str

    def __post_init__(self) -> None:
        _check_relative_path("old_path", self.old_path)
        _check_relative_path("new_path", self.new_path)
        _check_digest("digest", self.digest)


@dataclass(frozen=True, slots=True)
class IndexDiff:
    """Result of comparing an old index with a new one.

    - ``added`` / ``removed``: records only in the new / old index (renames excluded).
    - ``modified``: same path, different digest (mode may also differ).
    - ``mode_changed``: same path and digest, different permission bits.
    - ``renamed``: removed path and added path with the same digest.
    - ``unchanged``: count of paths identical in digest and mode.
    """

    added: tuple[FileDigest, ...]
    removed: tuple[FileDigest, ...]
    modified: tuple[FilePair, ...]
    mode_changed: tuple[FilePair, ...]
    renamed: tuple[RenamePair, ...]
    unchanged: int

    @property
    def is_clean(self) -> bool:
        """True when the two indexes are identical."""
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


# ---------------------------------------------------------------------------
# Hashing and index construction
# ---------------------------------------------------------------------------


def digest_bytes(data: bytes) -> str:
    """Return the lowercase SHA-256 hex digest of ``data``."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise DigestIndexError(f"data must be bytes, not {type(data).__name__}")
    return hashlib.sha256(bytes(data)).hexdigest()


def build_index_from_bytes(
    files: Mapping[str, bytes],
    *,
    modes: Mapping[str, int] | None = None,
    ignore: Sequence[str] | None = None,
) -> DigestIndex:
    """Build an index from an in-memory mapping of path to file contents.

    ``modes`` optionally maps paths to permission bits (default ``0o644``).
    Paths matching an ignore glob are left out; ``modes`` entries for unknown
    paths are rejected so that a typo cannot silently change the result.
    """
    if not isinstance(files, Mapping):
        raise DigestIndexError(f"files must be a mapping, not {type(files).__name__}")
    globs = _check_globs(ignore)
    mode_map: dict[str, int] = {}
    if modes is not None:
        if not isinstance(modes, Mapping):
            raise DigestIndexError(f"modes must be a mapping, not {type(modes).__name__}")
        for key, value in modes.items():
            mode_map[_check_relative_path("modes key", key)] = _check_mode(f"mode for {key!r}", value)
    records: list[FileDigest] = []
    seen: set[str] = set()
    for key, data in files.items():
        path = _check_relative_path("path", key)
        if path in seen:
            raise DigestIndexError(f"duplicate path: {path!r}")
        seen.add(path)
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise DigestIndexError(f"contents of {path!r} must be bytes, not {type(data).__name__}")
        if _is_ignored(path, globs):
            continue
        raw = bytes(data)
        records.append(
            FileDigest(
                path=path,
                digest=digest_bytes(raw),
                size=len(raw),
                mode=mode_map.get(path, 0o644),
            )
        )
    unknown = sorted(p for p in mode_map if p not in seen)
    if unknown:
        raise DigestIndexError(f"modes given for unknown paths: {unknown!r}")
    return DigestIndex(tuple(records))


def build_index_from_directory(
    root: str | PathLike[str],
    *,
    ignore: Sequence[str] | None = None,
) -> DigestIndex:
    """Walk ``root`` and index every regular file not matched by ``ignore``.

    Symbolic links (to files or directories) are skipped and never followed.
    Directories whose relative path matches an ignore glob are pruned.
    """
    if not isinstance(root, (str, PathLike)):
        raise DigestIndexError(f"root must be a path, not {type(root).__name__}")
    base = os.fspath(root)
    if not isinstance(base, str) or not base or any(ch == "\x00" for ch in base):
        raise DigestIndexError("root must be a non-empty path without NUL bytes")
    if not os.path.isdir(base) or os.path.islink(base):
        raise DigestIndexError(f"root is not a directory: {base!r}")
    globs = _check_globs(ignore)

    records: list[FileDigest] = []
    for current, dirnames, filenames in os.walk(base, followlinks=False):
        rel_dir = os.path.relpath(current, base)
        rel_dir = "" if rel_dir == os.curdir else rel_dir.replace(os.sep, "/")
        kept_dirs = []
        for name in sorted(dirnames):
            rel = f"{rel_dir}/{name}" if rel_dir else name
            full = os.path.join(current, name)
            if os.path.islink(full) or _is_ignored(rel, globs):
                continue
            kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            rel = f"{rel_dir}/{name}" if rel_dir else name
            full = os.path.join(current, name)
            if os.path.islink(full) or _is_ignored(rel, globs):
                continue
            st = os.lstat(full)
            if not stat.S_ISREG(st.st_mode):
                continue
            records.append(
                FileDigest(
                    path=_check_relative_path("path", rel),
                    digest=_hash_file(full),
                    size=st.st_size,
                    mode=stat.S_IMODE(st.st_mode),
                )
            )
    return DigestIndex(tuple(records))


def _hash_file(path: str) -> str:
    sha = hashlib.new(ALGORITHM)
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            sha.update(chunk)
    return sha.hexdigest()


# ---------------------------------------------------------------------------
# Diff
# ---------------------------------------------------------------------------


def diff_indexes(old: DigestIndex, new: DigestIndex, *, detect_renames: bool = True) -> IndexDiff:
    """Compare two indexes and classify every path.

    Renames are paired per digest: the i-th removed path with a given digest is
    paired with the i-th added path with the same digest, both in sorted order.
    Unpaired leftovers stay in ``added`` / ``removed``.
    """
    _check_index("old", old)
    _check_index("new", new)
    _check_bool("detect_renames", detect_renames)

    old_map = {item.path: item for item in old.entries}
    new_map = {item.path: item for item in new.entries}

    modified: list[FilePair] = []
    mode_changed: list[FilePair] = []
    unchanged = 0
    removed_candidates: list[FileDigest] = []
    for path in sorted(old_map.keys() | new_map.keys()):
        before = old_map.get(path)
        after = new_map.get(path)
        if before is None:
            # Present only in the new index: reported through added_candidates.
            continue
        if after is None:
            removed_candidates.append(before)
            continue
        if before.digest != after.digest:
            modified.append(FilePair(before, after))
        elif before.mode != after.mode:
            mode_changed.append(FilePair(before, after))
        else:
            unchanged += 1

    added_candidates = [new_map[p] for p in sorted(new_map.keys() - old_map.keys())]
    removed_candidates = sorted(removed_candidates, key=lambda e: e.path)

    renamed: list[RenamePair] = []
    if detect_renames:
        removed_by_digest: dict[str, list[FileDigest]] = {}
        for item in removed_candidates:
            removed_by_digest.setdefault(item.digest, []).append(item)
        added_by_digest: dict[str, list[FileDigest]] = {}
        for item in added_candidates:
            added_by_digest.setdefault(item.digest, []).append(item)
        paired_old: set[str] = set()
        paired_new: set[str] = set()
        for digest in sorted(removed_by_digest.keys() & added_by_digest.keys()):
            for src, dst in zip(removed_by_digest[digest], added_by_digest[digest]):
                renamed.append(RenamePair(old_path=src.path, new_path=dst.path, digest=digest))
                paired_old.add(src.path)
                paired_new.add(dst.path)
        removed_candidates = [item for item in removed_candidates if item.path not in paired_old]
        added_candidates = [item for item in added_candidates if item.path not in paired_new]
        renamed.sort(key=lambda r: (r.old_path, r.new_path))

    return IndexDiff(
        added=tuple(added_candidates),
        removed=tuple(removed_candidates),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
        unchanged=unchanged,
    )


# ---------------------------------------------------------------------------
# Manifest rendering and parsing
# ---------------------------------------------------------------------------


def render_index(index: DigestIndex) -> str:
    """Render ``index`` as a canonical manifest (one sorted line per file)."""
    _check_index("index", index)
    lines = [f"{item.digest}  {item.mode:04o}  {item.size}  {item.path}\n" for item in index.entries]
    return "".join(lines)


def parse_index(text: str) -> DigestIndex:
    """Parse a manifest produced by :func:`render_index`.

    Blank lines are not allowed.  Every line must match the canonical format
    exactly; any malformed line raises :class:`DigestIndexError` naming its
    1-based line number.
    """
    body = _check_str("text", text)
    if body and not body.endswith("\n"):
        raise DigestIndexError("manifest must end with a newline")
    records: list[FileDigest] = []
    for number, line in enumerate(body.splitlines(), start=1):
        match = _MANIFEST_RE.match(line)
        if match is None:
            raise DigestIndexError(f"malformed manifest line {number}")
        try:
            records.append(
                FileDigest(
                    path=match.group("path"),
                    digest=match.group("digest"),
                    size=int(match.group("size")),
                    mode=int(match.group("mode"), 8),
                )
            )
        except DigestIndexError as exc:
            raise DigestIndexError(f"invalid record on manifest line {number}: {exc}") from exc
    return DigestIndex(tuple(records))
