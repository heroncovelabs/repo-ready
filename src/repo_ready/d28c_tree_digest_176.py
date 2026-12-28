"""Canonical SHA-256 manifests for directory trees (tree_digest, variant d28c-176).

The module walks a directory, hashes every regular file and produces an
immutable :class:`DirectoryManifest` whose ``digest`` is a SHA-256 over a
canonical, sorted serialisation of the entries.  Two trees with identical
relative paths, file contents and sizes always produce the same digest,
regardless of directory enumeration order.

Rules:

* Paths are relative POSIX paths (``/`` separated).  Entries are sorted by
  path (code point order, identical to UTF-8 byte order).
* Exclusion patterns are :mod:`fnmatch` patterns matched case-sensitively
  against the relative POSIX path of each file or directory.  An excluded
  directory is pruned, so nothing beneath it is inspected.  Excluded paths are
  removed before inspection; they are neither hashed nor checked for symlinks.
* Symbolic links (to files or directories) anywhere in the inspected tree are
  rejected with :class:`SymlinkError`.  Special files (FIFOs, sockets, devices)
  are rejected with :class:`TreeDigestError`.
* Malformed input raises :class:`TreeDigestError` (a :class:`ValueError`) or
  :class:`TypeError` for wrong argument types.

The module uses only the standard library.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final

__all__ = [
    "DirectoryManifest",
    "ManifestDiff",
    "ManifestEntry",
    "SymlinkError",
    "TreeDigestError",
    "build_manifest",
    "diff_manifests",
]

_HEX64_RE: Final = re.compile(r"[0-9a-f]{64}")
_CHUNK_SIZE: Final = 1 << 16


class TreeDigestError(ValueError):
    """Raised for malformed input, unreadable trees or unsupported file types."""


class SymlinkError(TreeDigestError):
    """Raised when a symbolic link is found inside the inspected tree."""


def _check_path_text(value: object, what: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{what} must be str, not {type(value).__name__}")
    if not value:
        raise TreeDigestError(f"{what} must not be empty")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise TreeDigestError(f"{what} must not contain control characters: {value!r}")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise TreeDigestError(f"{what} is not valid UTF-8 text: {value!r}") from exc
    return value


def _check_relpath(value: object) -> str:
    text = _check_path_text(value, "entry path")
    if text.startswith("/") or "\\" in text or re.match(r"^[A-Za-z]:", text):
        raise TreeDigestError(f"entry path must be a relative POSIX path: {text!r}")
    parts = text.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise TreeDigestError(f"entry path has empty, '.' or '..' components: {text!r}")
    return text


@dataclass(frozen=True)
class ManifestEntry:
    """One regular file in a manifest."""

    path: str
    sha256: str
    size: int

    def __post_init__(self) -> None:
        _check_relpath(self.path)
        if type(self.sha256) is not str:
            raise TypeError(f"sha256 must be str, not {type(self.sha256).__name__}")
        if _HEX64_RE.fullmatch(self.sha256) is None:
            raise TreeDigestError(f"sha256 must be 64 lowercase hex digits: {self.sha256!r}")
        if type(self.size) is not int:
            raise TypeError(f"size must be int, not {type(self.size).__name__}")
        if self.size < 0:
            raise TreeDigestError(f"size must be non-negative: {self.size}")


@dataclass(frozen=True)
class DirectoryManifest:
    """Immutable, canonically ordered set of file entries with a SHA-256 digest."""

    entries: tuple[ManifestEntry, ...] = ()
    _digest: str = field(init=False, repr=False, compare=False, default="")

    def __post_init__(self) -> None:
        if type(self.entries) is not tuple:
            raise TypeError(
                f"entries must be a tuple of ManifestEntry, not {type(self.entries).__name__}"
            )
        for entry in self.entries:
            if type(entry) is not ManifestEntry:
                raise TypeError(
                    f"every entry must be a ManifestEntry, not {type(entry).__name__}"
                )
        paths = [entry.path for entry in self.entries]
        if paths != sorted(paths):
            raise TreeDigestError("entries must be sorted by path")
        if len(set(paths)) != len(paths):
            raise TreeDigestError("entries must have unique paths")
        hasher = hashlib.sha256()
        for entry in self.entries:
            hasher.update(f"{entry.path}\x00{entry.sha256}\x00{entry.size}\n".encode("utf-8"))
        object.__setattr__(self, "_digest", hasher.hexdigest())

    @property
    def digest(self) -> str:
        """Canonical SHA-256 hex digest of the manifest (empty tree included)."""
        return self._digest

    def paths(self) -> tuple[str, ...]:
        """Return the sorted relative paths of all entries."""
        return tuple(entry.path for entry in self.entries)


@dataclass(frozen=True)
class ManifestDiff:
    """Differences between an old and a new manifest, each a sorted tuple of paths."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    changed: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        """True when the two manifests are equivalent."""
        return not (self.added or self.removed or self.changed)


def _normalise_exclude(exclude: object) -> tuple[str, ...]:
    if exclude is None:
        return ()
    if type(exclude) not in (list, tuple):
        raise TypeError(f"exclude must be a list or tuple of str, not {type(exclude).__name__}")
    patterns: list[str] = []
    for pattern in exclude:
        patterns.append(_check_path_text(pattern, "exclude pattern"))
    return tuple(patterns)


def _is_excluded(relpath: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(relpath, pattern) for pattern in patterns)


def _hash_file(path: str) -> tuple[str, int]:
    hasher = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
            size += len(chunk)
    return hasher.hexdigest(), size


def _walk(
    base: str,
    rel_dir: str,
    patterns: tuple[str, ...],
    out: dict[str, ManifestEntry],
) -> None:
    current = os.path.join(base, rel_dir) if rel_dir else base
    with os.scandir(current) as iterator:
        children = sorted(iterator, key=lambda item: item.name)
    for child in children:
        rel = f"{rel_dir}/{child.name}" if rel_dir else child.name
        try:
            _check_relpath(rel)
        except TreeDigestError as exc:
            raise TreeDigestError(f"unsupported file name in tree: {rel!r} ({exc})") from exc
        if _is_excluded(rel, patterns):
            continue
        if child.is_symlink():
            raise SymlinkError(f"symbolic links are not allowed: {rel}")
        if child.is_dir(follow_symlinks=False):
            _walk(base, rel, patterns, out)
        elif child.is_file(follow_symlinks=False):
            sha, size = _hash_file(child.path)
            out[rel] = ManifestEntry(path=rel, sha256=sha, size=size)
        else:
            raise TreeDigestError(f"special files are not supported: {rel}")


def build_manifest(root: object, exclude: object = None) -> DirectoryManifest:
    """Hash every regular file under ``root`` and return its manifest.

    ``root`` must be a ``str`` or path-like object naming an existing directory
    that is not itself a symbolic link.  ``exclude`` is ``None`` or a list/tuple
    of non-empty ``fnmatch`` patterns matched against relative POSIX paths.
    """
    if isinstance(root, os.PathLike):
        root = os.fspath(root)
    if type(root) is not str:
        raise TypeError(f"root must be str or os.PathLike, not {type(root).__name__}")
    if not root:
        raise TreeDigestError("root must not be empty")
    patterns = _normalise_exclude(exclude)
    if os.path.islink(root):
        raise SymlinkError(f"root must not be a symbolic link: {root}")
    if not os.path.isdir(root):
        raise TreeDigestError(f"root is not an existing directory: {root}")
    found: dict[str, ManifestEntry] = {}
    _walk(root, "", patterns, found)
    return DirectoryManifest(entries=tuple(found[key] for key in sorted(found)))


def diff_manifests(old: object, new: object) -> ManifestDiff:
    """Compare two manifests by relative path.

    A path present only in ``new`` is *added*, only in ``old`` is *removed*, and
    in both with a different SHA-256 or size is *changed*.
    """
    if type(old) is not DirectoryManifest:
        raise TypeError(f"old must be a DirectoryManifest, not {type(old).__name__}")
    if type(new) is not DirectoryManifest:
        raise TypeError(f"new must be a DirectoryManifest, not {type(new).__name__}")
    old_map: Mapping[str, ManifestEntry] = {entry.path: entry for entry in old.entries}
    new_map: Mapping[str, ManifestEntry] = {entry.path: entry for entry in new.entries}
    added = sorted(path for path in new_map if path not in old_map)
    removed = sorted(path for path in old_map if path not in new_map)
    changed = sorted(
        path
        for path in new_map
        if path in old_map
        and (old_map[path].sha256 != new_map[path].sha256 or old_map[path].size != new_map[path].size)
    )
    return ManifestDiff(added=tuple(added), removed=tuple(removed), changed=tuple(changed))
