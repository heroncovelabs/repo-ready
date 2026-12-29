"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

An index maps repository-relative POSIX paths to the SHA-256 digest of their
contents and a permission mode. Indexes are built from in-memory file contents
(never from the host file system), so results are deterministic: entries are
always sorted by path and the canonical serialisation is stable.

Diffing two indexes reports added, removed, content-modified and mode-changed
paths. A removed path and an added path with the same digest are reported as a
rename; pairing is deterministic (sorted order, one-to-one).

Only the standard library is used. Invalid input raises :class:`DigestIndexError`
(a ``ValueError`` subclass).
"""

from __future__ import annotations

import fnmatch
import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

VARIANT = "d29a-240"
ALGORITHM = "sha256"
DEFAULT_MODE = 0o644
MAX_MODE = 0o7777
DIGEST_HEX_LENGTH = 64
SCHEMA_VERSION = 1

_HEX = frozenset("0123456789abcdef")


class DigestIndexError(ValueError):
    """Raised when an index, path, digest, mode, or glob is invalid."""


def _check_str(value: Any, what: str) -> str:
    if type(value) is not str:
        raise DigestIndexError(f"{what} must be str, got {type(value).__name__}")
    return value


def validate_path(path: Any) -> str:
    """Return ``path`` if it is a safe, normalised, repository-relative POSIX path."""
    text = _check_str(path, "path")
    if not text:
        raise DigestIndexError("path must not be empty")
    if "\x00" in text:
        raise DigestIndexError(f"path contains NUL: {text!r}")
    if "\\" in text:
        raise DigestIndexError(f"path must use '/' separators: {text!r}")
    if text.startswith("/"):
        raise DigestIndexError(f"path must be relative: {text!r}")
    parts = text.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise DigestIndexError(f"path must be normalised (no empty, '.', or '..' parts): {text!r}")
    return text


def validate_digest(digest: Any) -> str:
    """Return ``digest`` if it is a lowercase 64-character SHA-256 hex string."""
    text = _check_str(digest, "digest")
    if len(text) != DIGEST_HEX_LENGTH or not set(text) <= _HEX:
        raise DigestIndexError(f"digest must be {DIGEST_HEX_LENGTH} lowercase hex characters")
    return text


def validate_mode(mode: Any) -> int:
    """Return ``mode`` if it is an int (not bool) within ``0..0o7777``."""
    if type(mode) is not int:
        raise DigestIndexError(f"mode must be int, got {type(mode).__name__}")
    if not 0 <= mode <= MAX_MODE:
        raise DigestIndexError(f"mode out of range 0..0o7777: {mode!r}")
    return mode


def validate_glob(pattern: Any) -> str:
    """Return ``pattern`` if it is a non-empty str without NUL or backslash."""
    text = _check_str(pattern, "ignore glob")
    if not text:
        raise DigestIndexError("ignore glob must not be empty")
    if "\x00" in text or "\\" in text:
        raise DigestIndexError(f"ignore glob must not contain NUL or backslash: {text!r}")
    return text


@dataclass(frozen=True, order=True)
class FileDigest:
    """One indexed file: path, SHA-256 hex digest and permission mode."""

    path: str
    digest: str
    mode: int = DEFAULT_MODE

    def __post_init__(self) -> None:
        validate_path(self.path)
        validate_digest(self.digest)
        validate_mode(self.mode)

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "digest": self.digest, "mode": f"{self.mode:04o}"}


@dataclass(frozen=True)
class DigestIndex:
    """An immutable, path-sorted collection of :class:`FileDigest` entries."""

    entries: tuple[FileDigest, ...] = field(default=())

    def __post_init__(self) -> None:
        if type(self.entries) is not tuple:
            raise DigestIndexError("entries must be a tuple of FileDigest")
        for entry in self.entries:
            if type(entry) is not FileDigest:
                raise DigestIndexError(f"entry must be FileDigest, got {type(entry).__name__}")
        paths = [entry.path for entry in self.entries]
        if len(set(paths)) != len(paths):
            duplicates = sorted({p for p in paths if paths.count(p) > 1})
            raise DigestIndexError(f"duplicate paths in index: {duplicates}")
        ordered = tuple(sorted(self.entries, key=lambda e: e.path))
        object.__setattr__(self, "entries", ordered)

    def __len__(self) -> int:
        return len(self.entries)

    def paths(self) -> tuple[str, ...]:
        return tuple(entry.path for entry in self.entries)

    def get(self, path: str) -> FileDigest | None:
        validate_path(path)
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None

    def to_dict(self) -> dict[str, Any]:
        """Canonical, JSON-serialisable form (sorted, versioned)."""
        return {
            "variant": VARIANT,
            "algorithm": ALGORITHM,
            "schema_version": SCHEMA_VERSION,
            "files": [entry.to_dict() for entry in self.entries],
        }


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path carrying identical content."""

    old_path: str
    new_path: str
    digest: str


@dataclass(frozen=True)
class IndexDiff:
    """Result of comparing two indexes; every tuple is sorted."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[str, ...] = ()
    renamed: tuple[RenamePair, ...] = ()

    @property
    def is_clean(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed)


def sha256_hex(content: Any) -> str:
    """Return the SHA-256 hex digest of ``bytes`` or ``bytearray`` content."""
    if type(content) not in (bytes, bytearray):
        raise DigestIndexError(f"content must be bytes, got {type(content).__name__}")
    return hashlib.sha256(bytes(content)).hexdigest()


def is_ignored(path: str, ignore: Iterable[str]) -> bool:
    """True if ``path`` matches any glob in ``ignore`` (fnmatch-style, case-sensitive)."""
    validate_path(path)
    return any(fnmatch.fnmatchcase(path, validate_glob(p)) for p in _as_iterable(ignore, "ignore"))


def _as_iterable(value: Any, what: str) -> Iterable[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Iterable):
        raise DigestIndexError(f"{what} must be a collection of globs, not {type(value).__name__}")
    return value


def build_index(
    files: Mapping[str, bytes],
    *,
    modes: Mapping[str, int] | None = None,
    ignore: Iterable[str] = (),
) -> DigestIndex:
    """Build a canonical index from ``{path: content}``.

    ``modes`` optionally maps paths to permission modes (default ``0o644``);
    entries for paths not present in ``files`` are rejected. Paths matching any
    ``ignore`` glob are excluded.
    """
    if not isinstance(files, Mapping):
        raise DigestIndexError(f"files must be a mapping, got {type(files).__name__}")
    if modes is not None and not isinstance(modes, Mapping):
        raise DigestIndexError(f"modes must be a mapping or None, got {type(modes).__name__}")
    globs = tuple(validate_glob(g) for g in _as_iterable(ignore, "ignore"))

    checked_modes: dict[str, int] = {}
    if modes is not None:
        for path, mode in modes.items():
            checked_modes[validate_path(path)] = validate_mode(mode)

    entries: list[FileDigest] = []
    seen: set[str] = set()
    for path, content in files.items():
        clean = validate_path(path)
        if clean in seen:
            raise DigestIndexError(f"duplicate path: {clean!r}")
        seen.add(clean)
        if any(fnmatch.fnmatchcase(clean, g) for g in globs):
            continue
        entries.append(
            FileDigest(
                path=clean,
                digest=sha256_hex(content),
                mode=checked_modes.get(clean, DEFAULT_MODE),
            )
        )
    unknown = sorted(set(checked_modes) - seen)
    if unknown:
        raise DigestIndexError(f"modes given for unknown paths: {unknown}")
    return DigestIndex(tuple(entries))


def _require_index(value: Any, what: str) -> DigestIndex:
    if type(value) is not DigestIndex:
        raise DigestIndexError(f"{what} must be DigestIndex, got {type(value).__name__}")
    return value


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes and report changes with deterministic ordering."""
    old = _require_index(old, "old")
    new = _require_index(new, "new")
    old_map = {e.path: e for e in old.entries}
    new_map = {e.path: e for e in new.entries}

    common = sorted(old_map.keys() & new_map.keys())
    modified = tuple(p for p in common if old_map[p].digest != new_map[p].digest)
    mode_changed = tuple(p for p in common if old_map[p].mode != new_map[p].mode)
    removed_all = sorted(old_map.keys() - new_map.keys())
    added_all = sorted(new_map.keys() - old_map.keys())

    # Pair removals with additions by identical content, one-to-one, in sorted order.
    added_by_digest: dict[str, list[str]] = {}
    for path in added_all:
        added_by_digest.setdefault(new_map[path].digest, []).append(path)
    renamed: list[RenamePair] = []
    paired_old: set[str] = set()
    paired_new: set[str] = set()
    for old_path in removed_all:
        candidates = added_by_digest.get(old_map[old_path].digest)
        if candidates:
            new_path = candidates.pop(0)
            paired_old.add(old_path)
            paired_new.add(new_path)
            renamed.append(RenamePair(old_path, new_path, old_map[old_path].digest))

    return IndexDiff(
        added=tuple(p for p in added_all if p not in paired_new),
        removed=tuple(p for p in removed_all if p not in paired_old),
        modified=modified,
        mode_changed=mode_changed,
        renamed=tuple(sorted(renamed, key=lambda r: (r.old_path, r.new_path))),
    )


__all__ = [
    "ALGORITHM",
    "DEFAULT_MODE",
    "DIGEST_HEX_LENGTH",
    "DigestIndex",
    "DigestIndexError",
    "FileDigest",
    "IndexDiff",
    "MAX_MODE",
    "RenamePair",
    "SCHEMA_VERSION",
    "VARIANT",
    "build_index",
    "diff_indexes",
    "is_ignored",
    "sha256_hex",
    "validate_digest",
    "validate_glob",
    "validate_mode",
    "validate_path",
]
