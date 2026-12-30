"""Build, serialise, parse and diff canonical SHA-256 file indexes (variant d30b-100).

A :class:`DigestIndex` maps repository-relative POSIX paths to a
:class:`FileDigest` (SHA-256 of the content, byte size and a file mode).  The
canonical text form is one line per file, sorted by path::

    <sha256>  <mode as 4 octal digits>  <size>  <path>\\n

:func:`build_index` creates an index from ``{path: bytes}`` with optional
ignore globs and mode overrides, :func:`parse_index` reads the canonical text
back, and :func:`diff_indexes` compares two indexes, pairing removed and added
files that have identical content and mode as renames.

Only the Python standard library is used.  Every argument is validated before
use; invalid input raises :class:`DigestIndexError` (a ``ValueError``).
Output is deterministic: entries, ignore results and diff tuples are always
sorted by path.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any

__all__ = [
    "ALLOWED_MODES",
    "DEFAULT_MODE",
    "DigestIndex",
    "DigestIndexError",
    "FileDigest",
    "IndexDiff",
    "RenamePair",
    "build_index",
    "diff_indexes",
    "parse_index",
]

DEFAULT_MODE = 0o644
ALLOWED_MODES: frozenset[int] = frozenset({0o644, 0o755})

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_LINE_RE = re.compile(r"([0-9a-f]{64})  ([0-7]{4})  (0|[1-9][0-9]*)  (.+)")
_CONTROL_CHARS = frozenset(chr(c) for c in range(0x20)) | {chr(0x7F)}


class DigestIndexError(ValueError):
    """Raised for any invalid argument or malformed index record."""


def _check_str(value: Any, what: str) -> str:
    if not isinstance(value, str):
        raise DigestIndexError(f"{what} must be a str, not {type(value).__name__}")
    return value


def _check_int(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DigestIndexError(f"{what} must be an int, not {type(value).__name__}")
    return value


def _validate_path(value: Any, what: str = "path") -> str:
    """Return ``value`` if it is a canonical relative POSIX path, else raise."""
    path = _check_str(value, what)
    if not path:
        raise DigestIndexError(f"{what} must not be empty")
    if any(ch in _CONTROL_CHARS for ch in path):
        raise DigestIndexError(f"{what} must not contain control characters: {path!r}")
    if "\\" in path:
        raise DigestIndexError(f"{what} must use '/' separators: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"{what} must be relative: {path!r}")
    if any(seg in ("", ".", "..") for seg in path.split("/")):
        raise DigestIndexError(f"{what} has an empty, '.' or '..' segment: {path!r}")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DigestIndexError(f"{what} is not valid UTF-8: {path!r}") from exc
    return path


def _validate_mode(value: Any, what: str = "mode") -> int:
    mode = _check_int(value, what)
    if mode not in ALLOWED_MODES:
        allowed = ", ".join(f"{m:04o}" for m in sorted(ALLOWED_MODES))
        raise DigestIndexError(f"{what} {mode!r} is not allowed (allowed: {allowed})")
    return mode


def _validate_glob(value: Any) -> str:
    pattern = _check_str(value, "ignore pattern")
    if not pattern:
        raise DigestIndexError("ignore pattern must not be empty")
    if any(ch in _CONTROL_CHARS for ch in pattern):
        raise DigestIndexError(f"ignore pattern must not contain control characters: {pattern!r}")
    if "\\" in pattern or pattern.startswith("/"):
        raise DigestIndexError(f"ignore pattern must be a relative '/' glob: {pattern!r}")
    if any(seg == "" for seg in pattern.split("/")):
        raise DigestIndexError(f"ignore pattern has an empty segment: {pattern!r}")
    return pattern


def _glob_match(pattern: tuple[str, ...], segments: tuple[str, ...]) -> bool:
    """Match path segments against glob segments; ``**`` spans zero or more segments."""
    if not pattern:
        return not segments
    head = pattern[0]
    if head == "**":
        return any(_glob_match(pattern[1:], segments[i:]) for i in range(len(segments) + 1))
    if not segments:
        return False
    return fnmatchcase(segments[0], head) and _glob_match(pattern[1:], segments[1:])


def _is_ignored(path: str, patterns: tuple[tuple[str, ...], ...]) -> bool:
    segments = tuple(path.split("/"))
    return any(_glob_match(pattern, segments) for pattern in patterns)


@dataclass(frozen=True)
class FileDigest:
    """Digest record for one file: content SHA-256, byte size and mode."""

    path: str
    sha256: str
    size: int
    mode: int = DEFAULT_MODE

    def __post_init__(self) -> None:
        _validate_path(self.path)
        sha = _check_str(self.sha256, "sha256")
        if not _SHA256_RE.fullmatch(sha):
            raise DigestIndexError(f"sha256 must be 64 lowercase hex digits: {sha!r}")
        size = _check_int(self.size, "size")
        if size < 0:
            raise DigestIndexError(f"size must be >= 0: {size}")
        _validate_mode(self.mode)


@dataclass(frozen=True)
class DigestIndex:
    """Immutable, path-sorted collection of :class:`FileDigest` records."""

    entries: tuple[FileDigest, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise DigestIndexError(f"entries must be a tuple, not {type(self.entries).__name__}")
        for entry in self.entries:
            if not isinstance(entry, FileDigest):
                raise DigestIndexError(f"entry must be a FileDigest, not {type(entry).__name__}")
        paths = [entry.path for entry in self.entries]
        if paths != sorted(paths):
            raise DigestIndexError("entries must be sorted by path")
        if len(set(paths)) != len(paths):
            raise DigestIndexError("entries must have unique paths")

    def __len__(self) -> int:
        return len(self.entries)

    def to_text(self) -> str:
        """Return the canonical text form (empty string for an empty index)."""
        return "".join(
            f"{e.sha256}  {e.mode:04o}  {e.size}  {e.path}\n" for e in self.entries
        )

    def digest(self) -> str:
        """SHA-256 hex digest of the canonical text: a single fingerprint of the index."""
        return hashlib.sha256(self.to_text().encode("utf-8")).hexdigest()

    def as_dict(self) -> dict[str, FileDigest]:
        """Return a new ``{path: FileDigest}`` dict."""
        return {e.path: e for e in self.entries}


@dataclass(frozen=True)
class RenamePair:
    """A file removed at ``old_path`` and added at ``new_path`` with identical content and mode."""

    old_path: str
    new_path: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences from an old index to a new index; all tuples are sorted."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[str, ...] = ()
    renamed: tuple[RenamePair, ...] = ()
    unchanged: tuple[str, ...] = ()

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def build_index(
    files: Mapping[str, bytes | bytearray],
    *,
    ignore: Iterable[str] = (),
    modes: Mapping[str, int] | None = None,
) -> DigestIndex:
    """Hash ``files`` ({path: content}) into a :class:`DigestIndex`.

    ``ignore`` holds glob patterns (``*``, ``?``, ``[...]`` within a segment and
    ``**`` for any number of segments) matched against full relative paths.
    ``modes`` overrides the mode of listed files (default ``0o644``).  Every
    argument and every record is validated, including ignored ones.
    """
    if not isinstance(files, Mapping):
        raise DigestIndexError(f"files must be a mapping, not {type(files).__name__}")
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise DigestIndexError("ignore must be an iterable of glob strings")
    patterns = tuple(tuple(_validate_glob(p).split("/")) for p in ignore)

    if modes is None:
        modes = {}
    elif not isinstance(modes, Mapping):
        raise DigestIndexError(f"modes must be a mapping, not {type(modes).__name__}")

    checked: dict[str, bytes | bytearray] = {}
    for path, content in files.items():
        _validate_path(path)
        if not isinstance(content, (bytes, bytearray)):
            raise DigestIndexError(
                f"content for {path!r} must be bytes, not {type(content).__name__}"
            )
        checked[path] = content

    checked_modes: dict[str, int] = {}
    for path, mode in modes.items():
        _validate_path(path)
        checked_modes[path] = _validate_mode(mode)
        if path not in checked:
            raise DigestIndexError(f"mode given for unknown file: {path!r}")

    entries = []
    for path in sorted(checked):
        if _is_ignored(path, patterns):
            continue
        content = checked[path]
        entries.append(
            FileDigest(
                path=path,
                sha256=hashlib.sha256(content).hexdigest(),
                size=len(content),
                mode=checked_modes.get(path, DEFAULT_MODE),
            )
        )
    return DigestIndex(entries=tuple(entries))


def parse_index(text: str) -> DigestIndex:
    """Parse canonical index text produced by :meth:`DigestIndex.to_text`.

    Raises :class:`DigestIndexError` for non-str input, lines that are not
    canonical records, lines not terminated by ``\\n``, disallowed modes,
    or records that are unsorted or duplicated.
    """
    _check_str(text, "text")
    if text == "":
        return DigestIndex()
    if not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    entries = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"malformed index record on line {number}: {line!r}")
        sha, mode_text, size_text, path = match.groups()
        _validate_path(path, f"path on line {number}")
        entries.append(
            FileDigest(
                path=path,
                sha256=sha,
                size=int(size_text),
                mode=_validate_mode(int(mode_text, 8), f"mode on line {number}"),
            )
        )
    return DigestIndex(entries=tuple(entries))


def _check_index(value: Any, what: str) -> DigestIndex:
    if not isinstance(value, DigestIndex):
        raise DigestIndexError(f"{what} must be a DigestIndex, not {type(value).__name__}")
    return value


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes.

    A path only in ``old`` is removed and one only in ``new`` is added.  A
    removed and an added file with the same SHA-256 and mode form a
    :class:`RenamePair`; pairs are matched in path order, one-to-one.  Paths in
    both indexes are ``modified`` when content differs and ``mode_changed``
    when the mode differs.
    """
    old = _check_index(old, "old")
    new = _check_index(new, "new")
    old_map = old.as_dict()
    new_map = new.as_dict()

    removed_paths = sorted(p for p in old_map if p not in new_map)
    added_paths = sorted(p for p in new_map if p not in old_map)

    renamed: list[RenamePair] = []
    unpaired_removed: list[str] = []
    added_by_key: dict[tuple[str, int], list[str]] = {}
    for path in added_paths:
        added_by_key.setdefault((new_map[path].sha256, new_map[path].mode), []).append(path)
    used_added: set[str] = set()
    for path in removed_paths:
        key = (old_map[path].sha256, old_map[path].mode)
        candidates = added_by_key.get(key, [])
        if candidates:
            new_path = candidates.pop(0)
            used_added.add(new_path)
            renamed.append(RenamePair(old_path=path, new_path=new_path))
        else:
            unpaired_removed.append(path)
    remaining_added = [p for p in added_paths if p not in used_added]

    modified: list[str] = []
    mode_changed: list[str] = []
    unchanged: list[str] = []
    for path in sorted(p for p in old_map if p in new_map):
        before, after = old_map[path], new_map[path]
        if before.sha256 != after.sha256:
            modified.append(path)
        if before.mode != after.mode:
            mode_changed.append(path)
        if before.sha256 == after.sha256 and before.mode == after.mode:
            unchanged.append(path)

    return IndexDiff(
        added=tuple(remaining_added),
        removed=tuple(unpaired_removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
        unchanged=tuple(unchanged),
    )
