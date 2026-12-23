"""Parse git unified diffs into per-file change records with exact hunk ranges.

:func:`parse_unified_diff` reads the output of ``git diff`` (``diff --git``
sections, ``---``/``+++`` headers, ``rename from``/``rename to``, ``new file``
and ``deleted file`` markers, binary notices and ``@@`` hunks) and returns one
:class:`FileChange` per file, sorted by path.

Each :class:`Hunk` keeps the exact old and new line ranges from its header
(``@@ -old_start,old_count +new_start,new_count @@``; a missing count means 1).

Status rules: a rename is ``renamed`` (``path`` is the destination and
``old_path`` the source); a file with ``/dev/null`` as its old side or a
``new file mode`` header is ``added``; one with ``/dev/null`` as its new side or
a ``deleted file mode`` header is ``deleted``; anything else is ``modified``.

Every path is checked by :func:`validate_repo_path`.  Absolute paths and paths
with ``..`` segments raise :class:`PathTraversalError` and the whole diff is
rejected (fail-closed).  Malformed hunk headers raise ``ValueError``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ADDED",
    "DELETED",
    "MODIFIED",
    "RENAMED",
    "FileChange",
    "Hunk",
    "PathTraversalError",
    "parse_unified_diff",
    "validate_repo_path",
]

ADDED = "added"
MODIFIED = "modified"
DELETED = "deleted"
RENAMED = "renamed"

_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class PathTraversalError(ValueError):
    """Raised for repository paths that are absolute or contain ``..`` segments."""

    def __init__(self, path: str) -> None:
        self.path = path
        super().__init__(f"unsafe repository path rejected: {path!r}")


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk: the old and new line ranges from its header."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int


@dataclass(frozen=True)
class FileChange:
    """One changed file. ``path`` is the new-side path (the removed path for deletions)."""

    path: str
    status: str
    old_path: str | None = None
    hunks: tuple[Hunk, ...] = ()
    binary: bool = False

    def touched_paths(self) -> tuple[str, ...]:
        """Return every repository path this change touches, sorted."""
        paths = {self.path}
        if self.old_path is not None:
            paths.add(self.old_path)
        return tuple(sorted(paths))


def validate_repo_path(path: str) -> str:
    """Return ``path`` as a clean POSIX repository-relative path.

    Backslashes are treated as separators, ``.`` and empty segments are
    dropped.  Absolute paths, drive-letter paths and any ``..`` segment raise
    :class:`PathTraversalError`.  Empty or blank paths raise ``ValueError``.
    """
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    if not path.strip():
        raise ValueError("path must be non-empty")
    normalized = path.replace("\\", "/")
    if normalized.startswith("/") or _DRIVE_RE.match(normalized):
        raise PathTraversalError(path)
    segments = normalized.split("/")
    if ".." in segments:
        raise PathTraversalError(path)
    cleaned = "/".join(segment for segment in segments if segment not in ("", "."))
    if not cleaned:
        raise ValueError(f"path {path!r} does not name a file")
    return cleaned


@dataclass
class _Record:
    """Mutable state collected for one ``diff --git`` section."""

    header_old: str | None = None
    header_new: str | None = None
    old: str | None = None
    new: str | None = None
    old_seen: bool = False
    new_seen: bool = False
    old_left: int = 0
    new_left: int = 0
    rename_from: str | None = None
    rename_to: str | None = None
    is_new: bool = False
    is_deleted: bool = False
    binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)


def _unquote(token: str) -> str:
    """Strip C-style quotes, decoding the common backslash escapes."""
    if len(token) >= 2 and token.startswith('"') and token.endswith('"'):
        inner = token[1:-1]
        return inner.replace('\\"', '"').replace("\\\\", "\\")
    return token


def _header_token(raw: str) -> str:
    """Return the path token of a ---/+++ line (timestamps after a tab are dropped)."""
    return _unquote(raw.split("\t", 1)[0].rstrip())


def _strip_side(token: str) -> str:
    """Drop the ``a/`` or ``b/`` side prefix from a header path."""
    return token[2:] if token.startswith(("a/", "b/")) else token


def _split_git_header(rest: str) -> tuple[str, str]:
    """Split the text after ``diff --git`` into the (a-side, b-side) path tokens."""
    rest = rest.rstrip()
    if rest.startswith('"'):
        end = rest.find('"', 1)
        while end != -1 and rest[end - 1] == "\\":
            end = rest.find('"', end + 1)
        if end != -1 and rest[end + 1 : end + 2] == " ":
            return _unquote(rest[: end + 1]), _unquote(rest[end + 2 :])
    length = len(rest)
    if length % 2 == 1 and rest[length // 2] == " ":
        half = length // 2
        if rest[:half] == rest[half + 1 :]:
            return rest[:half], rest[half + 1 :]
    position = rest.rfind(" b/")
    if position != -1:
        return rest[:position], rest[position + 1 :]
    parts = rest.split(" ")
    if len(parts) == 2:
        return parts[0], parts[1]
    raise ValueError(f"malformed diff --git header: {rest!r}")


def _side_path(token: str) -> str | None:
    """Return the repo path for a ---/+++ side token, or None for /dev/null."""
    if token == _DEV_NULL:
        return None
    return validate_repo_path(_strip_side(token))


def _parse_hunk(line: str) -> Hunk:
    match = _HUNK_RE.match(line)
    if match is None:
        raise ValueError(f"malformed hunk header: {line!r}")
    old_start, old_count, new_start, new_count = match.groups()
    return Hunk(
        old_start=int(old_start),
        old_count=1 if old_count is None else int(old_count),
        new_start=int(new_start),
        new_count=1 if new_count is None else int(new_count),
    )


def _finish(record: _Record) -> FileChange:
    old = record.old if record.old_seen else record.header_old
    new = record.new if record.new_seen else record.header_new
    if record.rename_from is not None and record.rename_to is not None:
        return FileChange(
            path=validate_repo_path(record.rename_to),
            status=RENAMED,
            old_path=validate_repo_path(record.rename_from),
            hunks=tuple(record.hunks),
            binary=record.binary,
        )
    if record.is_deleted or (new is None and old is not None):
        if old is None:
            raise ValueError("deleted file has no path")
        return FileChange(
            path=old, status=DELETED, hunks=tuple(record.hunks), binary=record.binary
        )
    if record.is_new or old is None:
        if new is None:
            raise ValueError("file change has no path")
        return FileChange(
            path=new, status=ADDED, hunks=tuple(record.hunks), binary=record.binary
        )
    return FileChange(
        path=new, status=MODIFIED, hunks=tuple(record.hunks), binary=record.binary
    )


def parse_unified_diff(diff_text: str) -> tuple[FileChange, ...]:
    """Parse git unified diff text into file changes sorted by path.

    An empty string yields an empty tuple.  Raises :class:`PathTraversalError`
    for unsafe paths and ``ValueError`` for malformed headers or hunks.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    records: list[_Record] = []
    current: _Record | None = None
    lines = diff_text.splitlines()
    for line in lines:
        if line.startswith("diff --git "):
            a_token, b_token = _split_git_header(line[len("diff --git ") :])
            current = _Record(
                header_old=_side_path(a_token) if a_token != _DEV_NULL else None,
                header_new=_side_path(b_token) if b_token != _DEV_NULL else None,
            )
            records.append(current)
            continue
        if current is None:
            continue
        if current.old_left > 0 or current.new_left > 0:
            # Inside a hunk body: lines are content, never headers.
            if line.startswith("\\"):
                continue
            if line.startswith("+"):
                current.new_left -= 1
                continue
            if line.startswith("-"):
                current.old_left -= 1
                continue
            if line.startswith(" ") or line == "":
                current.old_left -= 1
                current.new_left -= 1
                continue
            # Not hunk content: the declared counts were wrong; fall through.
            current.old_left = current.new_left = 0
        if line.startswith("@@"):
            hunk = _parse_hunk(line)
            current.hunks.append(hunk)
            current.old_left = hunk.old_count
            current.new_left = hunk.new_count
        elif line.startswith("--- "):
            current.old_seen = True
            current.old = _side_path(_header_token(line[4:]))
            if current.old is None:
                current.is_new = True
        elif line.startswith("+++ "):
            current.new_seen = True
            current.new = _side_path(_header_token(line[4:]))
            if current.new is None:
                current.is_deleted = True
        elif line.startswith("rename from "):
            current.rename_from = _unquote(line[len("rename from ") :].rstrip())
        elif line.startswith("rename to "):
            current.rename_to = _unquote(line[len("rename to ") :].rstrip())
        elif line.startswith("new file mode"):
            current.is_new = True
        elif line.startswith("deleted file mode"):
            current.is_deleted = True
        elif line.startswith("Binary files ") or line.startswith("GIT binary patch"):
            current.binary = True

    changes = [_finish(record) for record in records]
    for change in changes:
        for path in change.touched_paths():
            validate_repo_path(path)
    return tuple(sorted(changes, key=lambda change: (change.path, change.status)))
