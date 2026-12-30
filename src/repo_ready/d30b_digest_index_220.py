"""Canonical SHA-256 file indexes and deterministic index diffs (variant d30b-220).

An index maps relative POSIX paths to a lower-case SHA-256 hex digest and a
permission mode (``0o000``-``0o777``).  Indexes are built from in-memory records
(:func:`build_index`) or from a directory tree (:func:`scan_directory`), with
optional ignore globs, and always hold their entries sorted by path.

The canonical text form has one line per entry, ``<sha256> <mode> <path>``,
where ``mode`` is exactly three octal digits; every line ends with ``\\n`` and
the empty index is the empty string.  :func:`parse_index` accepts only that
exact form, so ``parse_index(index.to_text()) == index`` and any other spelling
is refused.

:func:`diff_indexes` reports added, removed, modified, mode-only and renamed
entries.  A removed path and an added path with the same digest are paired as
a rename; when several candidates share a digest they are paired in sorted path
order so the result never depends on input order.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

ChangeKind = Literal["added", "removed", "modified", "mode", "renamed"]

MAX_MODE = 0o777
DEFAULT_ALLOWED_MODES = frozenset({0o644, 0o755})

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_LINE_RE = re.compile(r"(?P<sha256>[0-9a-f]{64}) (?P<mode>[0-7]{3}) (?P<path>[^\n]+)")
_RECORD_KEYS = frozenset({"path", "mode", "sha256", "content"})
_KIND_ORDER = {"removed": 0, "added": 1, "modified": 2, "mode": 3, "renamed": 4}


class DigestIndexError(ValueError):
    """Raised for malformed records, paths, digests, modes, globs or index text."""


def _has_control_chars(text: str) -> bool:
    return any(ord(char) < 0x20 or ord(char) == 0x7F for char in text)


def _validate_path(path: object) -> str:
    if not isinstance(path, str):
        raise DigestIndexError(f"path must be a string, got {type(path).__name__}")
    if not path:
        raise DigestIndexError("path must not be empty")
    if _has_control_chars(path) or "\\" in path:
        raise DigestIndexError(f"path contains control characters or backslashes: {path!r}")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError:
        raise DigestIndexError(f"path is not valid UTF-8 text: {path!r}") from None
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    for segment in path.split("/"):
        if segment in ("", ".", ".."):
            raise DigestIndexError(f"path has an empty, '.' or '..' segment: {path!r}")
    return path


def _validate_sha256(digest: object) -> str:
    if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
        raise DigestIndexError(f"sha256 must be 64 lower-case hex characters, got {digest!r}")
    return digest


def _validate_mode(mode: object) -> int:
    if isinstance(mode, bool) or not isinstance(mode, int):
        raise DigestIndexError(f"mode must be an integer, got {type(mode).__name__}")
    if not 0 <= mode <= MAX_MODE:
        raise DigestIndexError(f"mode must be between 0o000 and 0o777, got {mode:#o}")
    return mode


def _validate_globs(ignore: Sequence[str]) -> tuple[str, ...]:
    if isinstance(ignore, str) or not isinstance(ignore, Sequence):
        raise DigestIndexError("ignore must be a sequence of glob strings")
    for pattern in ignore:
        if not isinstance(pattern, str) or not pattern.strip():
            raise DigestIndexError(f"ignore glob must be a non-empty string, got {pattern!r}")
        if _has_control_chars(pattern) or pattern.startswith("/"):
            raise DigestIndexError(f"ignore glob must be a relative single-line pattern: {pattern!r}")
    return tuple(ignore)


def is_ignored(path: str, ignore: Sequence[str]) -> bool:
    """Return whether ``path`` matches any glob in ``ignore``.

    A glob containing ``/`` is matched against the whole path; a glob without
    ``/`` is matched against each path segment, so ``"*.pyc"`` and
    ``"__pycache__"`` apply at any depth.  Matching is case-sensitive.
    """
    _validate_path(path)
    segments = path.split("/")
    for pattern in _validate_globs(ignore):
        if "/" in pattern:
            if fnmatch.fnmatchcase(path, pattern):
                return True
        elif any(fnmatch.fnmatchcase(segment, pattern) for segment in segments):
            return True
    return False


@dataclass(frozen=True)
class FileRecord:
    """One indexed file: relative POSIX ``path``, ``sha256`` hex digest and ``mode``."""

    path: str
    sha256: str
    mode: int

    def __post_init__(self) -> None:
        _validate_path(self.path)
        _validate_sha256(self.sha256)
        _validate_mode(self.mode)

    def to_line(self) -> str:
        """Return the canonical index line for this record, without a newline."""
        return f"{self.sha256} {self.mode:03o} {self.path}"


@dataclass(frozen=True)
class DigestIndex:
    """An immutable index whose entries are unique by path and sorted by path."""

    entries: tuple[FileRecord, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise DigestIndexError("entries must be a tuple of FileRecord")
        previous: str | None = None
        for entry in self.entries:
            if not isinstance(entry, FileRecord):
                raise DigestIndexError(f"entries must be FileRecord, got {type(entry).__name__}")
            if previous is not None and entry.path <= previous:
                raise DigestIndexError(f"entries must be sorted with unique paths: {entry.path!r}")
            previous = entry.path

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, path: str) -> FileRecord | None:
        """Return the record for ``path``, or ``None`` when it is not indexed."""
        return next((entry for entry in self.entries if entry.path == path), None)

    def to_text(self) -> str:
        """Return the canonical text form (empty string for an empty index)."""
        return "".join(entry.to_line() + "\n" for entry in self.entries)

    def digest(self) -> str:
        """Return the SHA-256 hex digest of the canonical text form."""
        return hashlib.sha256(self.to_text().encode("utf-8")).hexdigest()


def _record_from(item: FileRecord | Mapping[str, object]) -> FileRecord:
    if isinstance(item, FileRecord):
        return item
    if not isinstance(item, Mapping):
        raise DigestIndexError(f"record must be a mapping or FileRecord, got {type(item).__name__}")
    keys = set(item)
    unknown = keys - _RECORD_KEYS
    if unknown:
        raise DigestIndexError(f"record has unknown keys: {sorted(map(str, unknown))}")
    missing = {"path", "mode"} - keys
    if missing:
        raise DigestIndexError(f"record is missing keys: {sorted(missing)}")
    if ("sha256" in keys) == ("content" in keys):
        raise DigestIndexError("record needs exactly one of 'sha256' or 'content'")
    if "content" in keys:
        content = item["content"]
        if not isinstance(content, bytes):
            raise DigestIndexError(f"content must be bytes, got {type(content).__name__}")
        digest: object = hashlib.sha256(content).hexdigest()
    else:
        digest = item["sha256"]
    return FileRecord(path=item["path"], sha256=digest, mode=item["mode"])  # type: ignore[arg-type]


def build_index(
    records: Iterable[FileRecord | Mapping[str, object]],
    ignore: Sequence[str] = (),
) -> DigestIndex:
    """Build a canonical index from records, dropping paths matched by ``ignore``.

    Each record is a :class:`FileRecord` or a mapping with ``path``, ``mode``
    and exactly one of ``sha256`` (hex digest) or ``content`` (bytes to hash).
    Every record is validated, including ignored ones; duplicate paths are
    refused.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise DigestIndexError("records must be an iterable of records")
    globs = _validate_globs(ignore)
    by_path: dict[str, FileRecord] = {}
    for item in records:
        record = _record_from(item)
        if record.path in by_path:
            raise DigestIndexError(f"duplicate path: {record.path!r}")
        by_path[record.path] = record
    kept = (record for path, record in sorted(by_path.items()) if not is_ignored(path, globs))
    return DigestIndex(tuple(kept))


def scan_directory(root: str | os.PathLike[str], ignore: Sequence[str] = ()) -> DigestIndex:
    """Index the regular files below ``root``, skipping symlinks and ignored paths.

    Modes are the file's permission bits (``stat.S_IMODE`` limited to 0o777).
    """
    globs = _validate_globs(ignore)
    if not isinstance(root, (str, os.PathLike)):
        raise DigestIndexError(f"root must be a path, got {type(root).__name__}")
    if not os.path.isdir(root):
        raise DigestIndexError(f"not a directory: {os.fspath(root)!r}")
    records: list[FileRecord] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            info = os.lstat(full)
            if not stat.S_ISREG(info.st_mode):
                continue
            path = os.path.relpath(full, root).replace(os.sep, "/")
            if is_ignored(path, globs):
                continue
            with open(full, "rb") as handle:
                digest = hashlib.sha256(handle.read()).hexdigest()
            records.append(FileRecord(path, digest, stat.S_IMODE(info.st_mode) & MAX_MODE))
    return build_index(records)


def parse_index(text: str) -> DigestIndex:
    """Parse canonical index text, refusing any non-canonical form.

    Every line must match ``<sha256> <mode> <path>`` and end with ``\\n``;
    blank lines, unsorted or duplicate paths and invalid paths are refused.
    """
    if not isinstance(text, str):
        raise DigestIndexError(f"index text must be a string, got {type(text).__name__}")
    if not text:
        return DigestIndex()
    if not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    records: list[FileRecord] = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"line {number} is malformed: {line!r}")
        records.append(FileRecord(match["path"], match["sha256"], int(match["mode"], 8)))
    try:
        return DigestIndex(tuple(records))
    except DigestIndexError as error:
        raise DigestIndexError(f"index text is not canonical: {error}") from None


def mode_violations(
    index: DigestIndex,
    allowed: Iterable[int] = DEFAULT_ALLOWED_MODES,
) -> tuple[FileRecord, ...]:
    """Return the entries of ``index`` whose mode is not in ``allowed``, in path order."""
    if not isinstance(index, DigestIndex):
        raise DigestIndexError("index must be a DigestIndex")
    if isinstance(allowed, (str, bytes)) or not isinstance(allowed, Iterable):
        raise DigestIndexError("allowed must be an iterable of integer modes")
    allowed_modes = frozenset(_validate_mode(mode) for mode in allowed)
    if not allowed_modes:
        raise DigestIndexError("allowed modes must not be empty")
    return tuple(entry for entry in index.entries if entry.mode not in allowed_modes)


@dataclass(frozen=True)
class Change:
    """One difference between two indexes.

    ``old`` is ``None`` for ``added`` and ``new`` is ``None`` for ``removed``.
    ``modified`` means the digest changed (the mode may also have changed);
    ``mode`` means only the mode changed; ``renamed`` pairs a removed and an
    added path with the same digest, and ``path`` is the new path.
    """

    kind: ChangeKind
    path: str
    old: FileRecord | None
    new: FileRecord | None

    @property
    def old_path(self) -> str | None:
        return None if self.old is None else self.old.path


@dataclass(frozen=True)
class IndexDiff:
    """All changes from one index to another, sorted by path then kind."""

    changes: tuple[Change, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not self.changes

    def of_kind(self, kind: ChangeKind) -> tuple[Change, ...]:
        """Return the changes of ``kind``, preserving order."""
        return tuple(change for change in self.changes if change.kind == kind)


def diff_indexes(old: DigestIndex, new: DigestIndex, *, detect_renames: bool = True) -> IndexDiff:
    """Diff ``old`` against ``new``, pairing same-digest removals and additions as renames."""
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise DigestIndexError("old and new must be DigestIndex instances")
    old_by_path = {entry.path: entry for entry in old.entries}
    new_by_path = {entry.path: entry for entry in new.entries}
    changes: list[Change] = []
    removed: list[FileRecord] = []
    added: list[FileRecord] = []

    for path in sorted(old_by_path.keys() | new_by_path.keys()):
        before, after = old_by_path.get(path), new_by_path.get(path)
        if after is None:
            removed.append(before)  # type: ignore[arg-type]
        elif before is None:
            added.append(after)
        elif before.sha256 != after.sha256:
            changes.append(Change("modified", path, before, after))
        elif before.mode != after.mode:
            changes.append(Change("mode", path, before, after))

    if detect_renames:
        added_by_digest: dict[str, list[FileRecord]] = {}
        for record in added:
            added_by_digest.setdefault(record.sha256, []).append(record)
        unpaired_removed: list[FileRecord] = []
        for record in removed:
            candidates = added_by_digest.get(record.sha256)
            if candidates:
                target = candidates.pop(0)
                changes.append(Change("renamed", target.path, record, target))
            else:
                unpaired_removed.append(record)
        removed = unpaired_removed
        added = [record for group in added_by_digest.values() for record in group]

    changes.extend(Change("removed", record.path, record, None) for record in removed)
    changes.extend(Change("added", record.path, None, record) for record in added)
    changes.sort(key=lambda change: (change.path, _KIND_ORDER[change.kind]))
    return IndexDiff(tuple(changes))
