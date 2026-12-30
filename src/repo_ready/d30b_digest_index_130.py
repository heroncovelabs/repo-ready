"""Canonical SHA-256 file indexes, with ignore globs, mode checks and rename pairing.

Variant d30b-130 of the digest index utility.  Standard library only.

- ``build_index`` walks a directory tree and records, for every regular file
  not matched by an ignore glob, its relative POSIX path, SHA-256 digest,
  permission bits (``st_mode & 0o7777``) and size in bytes.
- ``make_index`` builds the same canonical ``DigestIndex`` from already known
  ``FileRecord`` values.  Records are always stored sorted by path.
- ``render_index`` / ``parse_index`` convert an index to and from a canonical
  text form, one line per file: ``<sha256>  <mode:04o>  <size>  <path>``.
- ``diff_indexes`` compares two indexes and reports added, removed, modified
  (content changed), and mode-changed paths.  A removed path and an added path
  with the same digest and mode are reported as a rename instead.

Invalid arguments and malformed records raise ``DigestIndexError`` (a
``ValueError``).  Only ``None`` means "not given"; any other wrong value is
rejected.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

MODE_MASK = 0o7777
_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_PATH_FORBIDDEN_RE = re.compile(r"[\x00-\x1f\x7f\\]")
_LINE_RE = re.compile(r"([0-9a-f]{64})  ([0-7]{4})  (0|[1-9][0-9]*)  (.+)")


class DigestIndexError(ValueError):
    """Raised for invalid arguments, malformed records, or unreadable trees."""


def _check_path(path: object, what: str = "path") -> str:
    if not isinstance(path, str):
        raise DigestIndexError(f"{what} must be a str, not {type(path).__name__}")
    if not path:
        raise DigestIndexError(f"{what} must not be empty")
    if _PATH_FORBIDDEN_RE.search(path):
        raise DigestIndexError(f"{what} contains a control character or backslash: {path!r}")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DigestIndexError(f"{what} is not valid UTF-8: {path!r}") from exc
    if path.startswith("/"):
        raise DigestIndexError(f"{what} must be relative: {path!r}")
    if any(segment in ("", ".", "..") for segment in path.split("/")):
        raise DigestIndexError(f"{what} has an empty, '.' or '..' segment: {path!r}")
    return path


def _check_int(value: object, what: str, low: int, high: int | None) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise DigestIndexError(f"{what} must be an int, not {type(value).__name__}")
    if value < low or (high is not None and value > high):
        bound = f">= {low}" if high is None else f"in [{low}, {high}]"
        raise DigestIndexError(f"{what} must be {bound}, got {value}")
    return value


def _check_patterns(ignore: object) -> tuple[str, ...]:
    if ignore is None:
        return ()
    if not isinstance(ignore, (list, tuple)):
        raise DigestIndexError(f"ignore must be a list or tuple of str, not {type(ignore).__name__}")
    for pattern in ignore:
        if not isinstance(pattern, str):
            raise DigestIndexError(f"ignore pattern must be a str, not {type(pattern).__name__}")
        if not pattern or _PATH_FORBIDDEN_RE.search(pattern):
            raise DigestIndexError(f"invalid ignore pattern: {pattern!r}")
    return tuple(ignore)


def _is_ignored(path: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)


@dataclass(frozen=True)
class FileRecord:
    """One indexed file: relative POSIX path, lowercase hex SHA-256, mode bits, size."""

    path: str
    sha256: str
    mode: int
    size: int

    def __post_init__(self) -> None:
        _check_path(self.path)
        if not isinstance(self.sha256, str) or _SHA256_RE.fullmatch(self.sha256) is None:
            raise DigestIndexError(f"sha256 must be 64 lowercase hex digits: {self.sha256!r}")
        _check_int(self.mode, "mode", 0, MODE_MASK)
        _check_int(self.size, "size", 0, None)


@dataclass(frozen=True)
class DigestIndex:
    """Canonical index: ``FileRecord`` values sorted by path, with unique paths."""

    records: tuple[FileRecord, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.records, tuple):
            raise DigestIndexError(
                f"records must be a tuple, not {type(self.records).__name__}"
            )
        previous: str | None = None
        for record in self.records:
            if not isinstance(record, FileRecord):
                raise DigestIndexError(
                    f"records must hold FileRecord values, not {type(record).__name__}"
                )
            if previous is not None and record.path <= previous:
                raise DigestIndexError(
                    f"records must be sorted by unique path; got {record.path!r} after {previous!r}"
                )
            previous = record.path

    def paths(self) -> tuple[str, ...]:
        return tuple(record.path for record in self.records)


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted.

    ``renamed`` holds ``(old_path, new_path)`` pairs.  A path appears in at most
    one of ``added``, ``removed`` or as the new side of ``renamed``.
    ``modified`` lists paths present on both sides with different digests;
    ``mode_changed`` lists paths present on both sides with different mode bits.
    """

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[str, ...] = ()
    renamed: tuple[tuple[str, str], ...] = ()

    @property
    def identical(self) -> bool:
        return not (
            self.added or self.removed or self.modified or self.mode_changed or self.renamed
        )


def make_index(records: list[FileRecord] | tuple[FileRecord, ...]) -> DigestIndex:
    """Build a canonical ``DigestIndex``; records are sorted, duplicate paths are rejected."""
    if not isinstance(records, (list, tuple)):
        raise DigestIndexError(f"records must be a list or tuple, not {type(records).__name__}")
    for record in records:
        if not isinstance(record, FileRecord):
            raise DigestIndexError(
                f"records must hold FileRecord values, not {type(record).__name__}"
            )
    ordered = tuple(sorted(records, key=lambda record: record.path))
    return DigestIndex(ordered)


def _hash_file(full: str) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with open(full, "rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _raise_walk_error(error: OSError) -> None:
    raise DigestIndexError(f"cannot read directory: {error.filename!r}") from error


def build_index(
    root: str | os.PathLike[str],
    ignore: list[str] | tuple[str, ...] | None = None,
) -> DigestIndex:
    """Index every regular file below ``root`` that no ignore glob matches.

    Ignore globs are ``fnmatch`` patterns matched against the relative POSIX
    path (``*`` also matches ``/``).  Ignored files are not opened.  Symbolic
    links and other non-regular files raise ``DigestIndexError``.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise DigestIndexError(f"root must be a str or path, not {type(root).__name__}")
    root_text = os.fspath(root)
    if not isinstance(root_text, str) or not root_text:
        raise DigestIndexError("root must be a non-empty str path")
    patterns = _check_patterns(ignore)
    root_path = Path(root_text)
    if not root_path.is_dir():
        raise DigestIndexError(f"root is not a directory: {root_text!r}")

    records: list[FileRecord] = []
    try:
        for dirpath, dirnames, filenames in os.walk(root_path, onerror=_raise_walk_error):
            dirnames.sort()
            for name in sorted(filenames):
                full = os.path.join(dirpath, name)
                relative = Path(full).relative_to(root_path).as_posix()
                if _is_ignored(relative, patterns):
                    continue
                info = os.lstat(full)
                if not stat.S_ISREG(info.st_mode):
                    raise DigestIndexError(f"not a regular file: {relative!r}")
                sha256, size = _hash_file(full)
                records.append(
                    FileRecord(
                        path=relative,
                        sha256=sha256,
                        mode=info.st_mode & MODE_MASK,
                        size=size,
                    )
                )
    except OSError as exc:
        raise DigestIndexError(f"cannot read file under root: {exc.filename!r}") from exc
    return make_index(records)


def render_index(index: DigestIndex) -> str:
    """Return the canonical text form: one ``sha256  mode  size  path`` line per record."""
    if not isinstance(index, DigestIndex):
        raise DigestIndexError(f"index must be a DigestIndex, not {type(index).__name__}")
    return "".join(
        f"{record.sha256}  {record.mode:04o}  {record.size}  {record.path}\n"
        for record in index.records
    )


def parse_index(text: str) -> DigestIndex:
    """Parse the text form produced by ``render_index``.

    Every non-empty input must end with a newline.  Lines are validated one by
    one, and duplicate paths are rejected.  The result is canonically sorted.
    """
    if not isinstance(text, str):
        raise DigestIndexError(f"text must be a str, not {type(text).__name__}")
    if text and not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    records: list[FileRecord] = []
    if text:
        for number, line in enumerate(text[:-1].split("\n"), start=1):
            match = _LINE_RE.fullmatch(line)
            if match is None:
                raise DigestIndexError(f"malformed index line {number}")
            sha256, mode_text, size_text, path = match.groups()
            records.append(
                FileRecord(
                    path=path,
                    sha256=sha256,
                    mode=int(mode_text, 8),
                    size=int(size_text),
                )
            )
    return make_index(records)


def diff_indexes(
    old: DigestIndex,
    new: DigestIndex,
    ignore: list[str] | tuple[str, ...] | None = None,
) -> IndexDiff:
    """Compare two indexes, leaving out paths that an ignore glob matches on either side."""
    if not isinstance(old, DigestIndex):
        raise DigestIndexError(f"old must be a DigestIndex, not {type(old).__name__}")
    if not isinstance(new, DigestIndex):
        raise DigestIndexError(f"new must be a DigestIndex, not {type(new).__name__}")
    patterns = _check_patterns(ignore)

    before = {r.path: r for r in old.records if not _is_ignored(r.path, patterns)}
    after = {r.path: r for r in new.records if not _is_ignored(r.path, patterns)}

    removed_paths = sorted(p for p in before if p not in after)
    added_paths = sorted(p for p in after if p not in before)

    available: dict[tuple[str, int], list[str]] = {}
    for path in added_paths:
        key = (after[path].sha256, after[path].mode)
        available.setdefault(key, []).append(path)

    renamed: list[tuple[str, str]] = []
    renamed_old: set[str] = set()
    renamed_new: set[str] = set()
    for path in removed_paths:
        key = (before[path].sha256, before[path].mode)
        candidates = available.get(key)
        if candidates:
            target = candidates.pop(0)
            renamed.append((path, target))
            renamed_old.add(path)
            renamed_new.add(target)

    common = sorted(p for p in before if p in after)
    modified = [p for p in common if before[p].sha256 != after[p].sha256]
    mode_changed = [p for p in common if before[p].mode != after[p].mode]

    return IndexDiff(
        added=tuple(p for p in added_paths if p not in renamed_new),
        removed=tuple(p for p in removed_paths if p not in renamed_old),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(sorted(renamed)),
    )
