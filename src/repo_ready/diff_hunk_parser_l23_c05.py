"""Parse unified diffs into per-file changes with exact hunk line ranges.

:func:`parse_diff` understands the unified-diff output produced by Git:

* ``diff --git a/<old> b/<new>`` headers, optionally followed by
  ``new file mode`` / ``deleted file mode`` / ``rename from`` / ``rename to``
  metadata;
* ``---`` / ``+++`` file headers (``/dev/null`` marks an added or deleted side);
* ``@@ -old_start[,old_count] +new_start[,new_count] @@`` hunk headers whose
  bodies are consumed by their declared line counts, so content that looks like
  a header inside a hunk is never misread;
* ``Binary files ... differ`` and ``GIT binary patch`` sections, which are
  reported as binary with no hunks.

Each returned :class:`FileChange` has a status of ``added``, ``modified``,
``deleted`` or ``renamed``.  ``path`` is the repository-relative POSIX path on
the new side (the old side for deletions), and ``old_path`` is set only for
renames.

Any path that is absolute or contains a ``..`` segment raises
:class:`PathTraversalError`; the parser fails closed rather than skipping the
file.  Malformed diffs raise :class:`DiffParseError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ADDED",
    "DELETED",
    "DiffParseError",
    "FileChange",
    "Hunk",
    "MODIFIED",
    "PathTraversalError",
    "RENAMED",
    "parse_diff",
    "validate_repo_path",
]

ADDED = "added"
MODIFIED = "modified"
DELETED = "deleted"
RENAMED = "renamed"

_DEV_NULL = "/dev/null"
_DIFF_GIT_RE = re.compile(r"^diff --git a/(?P<a>.+) b/(?P<b>.+)$")
_HUNK_RE = re.compile(
    r"^@@ -(?P<os>\d+)(?:,(?P<oc>\d+))? \+(?P<ns>\d+)(?:,(?P<nc>\d+))? @@"
)
_BINARY_RE = re.compile(r"^Binary files .* differ$")


class DiffParseError(ValueError):
    """Raised when diff text is structurally malformed."""


class PathTraversalError(ValueError):
    """Raised when a path is absolute or contains a ``..`` segment."""


@dataclass(frozen=True)
class Hunk:
    """One hunk with its old and new line ranges (1-based start, line count)."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int

    @property
    def new_end(self) -> int:
        """Last new-side line touched, or ``new_start - 1`` for an empty range."""
        return self.new_start + self.new_count - 1

    @property
    def old_end(self) -> int:
        """Last old-side line touched, or ``old_start - 1`` for an empty range."""
        return self.old_start + self.old_count - 1


@dataclass(frozen=True)
class FileChange:
    """The change made to one file by a diff."""

    path: str
    status: str
    old_path: str | None = None
    is_binary: bool = False
    hunks: tuple[Hunk, ...] = field(default=())

    @property
    def touched_paths(self) -> tuple[str, ...]:
        """Every repository path this change affects (both sides of a rename)."""
        if self.old_path is not None and self.old_path != self.path:
            return (self.old_path, self.path)
        return (self.path,)


def validate_repo_path(raw: str) -> str:
    """Return ``raw`` as a normalized repo-relative POSIX path, or raise.

    Rejects empty paths, absolute paths (leading ``/``, ``\\`` or a drive
    letter) and any ``..`` segment.  ``.`` and empty segments are dropped.
    """
    if not isinstance(raw, str):
        raise TypeError("path must be a string")
    if raw == "":
        raise DiffParseError("empty path in diff")
    if raw.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", raw):
        raise PathTraversalError(f"absolute path rejected: {raw!r}")
    parts = raw.replace("\\", "/").split("/")
    if ".." in parts:
        raise PathTraversalError(f"path traversal rejected: {raw!r}")
    kept = [part for part in parts if part not in ("", ".")]
    if not kept:
        raise DiffParseError(f"path has no components: {raw!r}")
    return "/".join(kept)


@dataclass
class _Section:
    """Mutable state for one file while its diff lines are read."""

    a_path: str | None = None
    b_path: str | None = None
    minus_path: str | None = None
    plus_path: str | None = None
    saw_minus: bool = False
    saw_plus: bool = False
    is_new: bool = False
    is_deleted: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)


def parse_diff(diff_text: str) -> tuple[FileChange, ...]:
    """Parse ``diff_text`` into :class:`FileChange` records sorted by path.

    An empty diff yields ``()``.  Raises :class:`PathTraversalError` for any
    unsafe path and :class:`DiffParseError` for malformed structure, such as a
    hunk body shorter than its declared counts or a header without a file.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    sections: list[_Section] = []
    current: _Section | None = None
    lines = diff_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]

        if line.startswith("diff --git "):
            match = _DIFF_GIT_RE.match(line)
            if match is None:
                raise DiffParseError(f"unsupported diff header: {line!r}")
            current = _Section(
                a_path=_strip_prefix(match.group("a")),
                b_path=_strip_prefix(match.group("b")),
            )
            sections.append(current)
            index += 1
            continue

        if line.startswith("@@"):
            if current is None:
                raise DiffParseError("hunk header before any file header")
            hunk_match = _HUNK_RE.match(line)
            if hunk_match is None:
                raise DiffParseError(f"malformed hunk header: {line!r}")
            hunk, index = _read_hunk(lines, index, hunk_match)
            current.hunks.append(hunk)
            continue

        if current is not None and line.startswith("--- "):
            current.minus_path = _header_side(line[4:])
            current.saw_minus = True
        elif current is not None and line.startswith("+++ "):
            current.plus_path = _header_side(line[4:])
            current.saw_plus = True
        elif current is not None and line.startswith("new file mode"):
            current.is_new = True
        elif current is not None and line.startswith("deleted file mode"):
            current.is_deleted = True
        elif current is not None and line.startswith("rename from "):
            current.rename_from = validate_repo_path(line[len("rename from ") :].rstrip())
        elif current is not None and line.startswith("rename to "):
            current.rename_to = validate_repo_path(line[len("rename to ") :].rstrip())
        elif current is not None and (
            _BINARY_RE.match(line) or line.startswith("GIT binary patch")
        ):
            current.binary = True
        index += 1

    changes: dict[str, FileChange] = {}
    for section in sections:
        change = _build_change(section)
        if change.path in changes:
            raise DiffParseError(f"duplicate file entry for {change.path!r}")
        changes[change.path] = change
    return tuple(changes[path] for path in sorted(changes))


def _strip_prefix(raw: str) -> str:
    """Drop a leading ``a/`` or ``b/`` and validate the remaining path."""
    if raw.startswith(("a/", "b/")):
        raw = raw[2:]
    return validate_repo_path(raw)


def _header_side(raw: str) -> str | None:
    """Return the path of a ``---``/``+++`` side, or ``None`` for /dev/null."""
    token = raw.split("\t", 1)[0].rstrip()
    if token == _DEV_NULL:
        return None
    if not token:
        raise DiffParseError("empty file header")
    return _strip_prefix(token)


def _read_hunk(lines: list[str], index: int, match: re.Match[str]) -> tuple[Hunk, int]:
    """Consume a hunk body using its declared counts; return the hunk and next index."""
    old_count = int(match.group("oc")) if match.group("oc") is not None else 1
    new_count = int(match.group("nc")) if match.group("nc") is not None else 1
    hunk = Hunk(
        old_start=int(match.group("os")),
        old_count=old_count,
        new_start=int(match.group("ns")),
        new_count=new_count,
    )
    old_left, new_left = old_count, new_count
    index += 1
    while old_left > 0 or new_left > 0:
        if index >= len(lines):
            raise DiffParseError("truncated hunk body")
        body = lines[index]
        if body.startswith("\\"):
            pass  # "\ No newline at end of file"
        elif body.startswith("+"):
            new_left -= 1
        elif body.startswith("-"):
            old_left -= 1
        elif body.startswith(" ") or body == "":
            old_left -= 1
            new_left -= 1
        else:
            raise DiffParseError(f"unexpected line in hunk body: {body!r}")
        if old_left < 0 or new_left < 0:
            raise DiffParseError("hunk body longer than declared counts")
        index += 1
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    return hunk, index


def _build_change(section: _Section) -> FileChange:
    """Turn one parsed section into a :class:`FileChange`."""
    if section.rename_from is not None or section.rename_to is not None:
        if section.rename_from is None or section.rename_to is None:
            raise DiffParseError("rename requires both 'rename from' and 'rename to'")
        return FileChange(
            path=section.rename_to,
            status=RENAMED,
            old_path=section.rename_from,
            is_binary=section.binary,
            hunks=tuple(section.hunks),
        )

    if section.saw_minus and section.saw_plus:
        is_added = section.minus_path is None
        is_deleted = section.plus_path is None
    else:
        is_added = section.is_new
        is_deleted = section.is_deleted
    if section.is_new:
        is_added = True
    if section.is_deleted:
        is_deleted = True

    if is_added and is_deleted:
        raise DiffParseError("file cannot be both added and deleted")
    if is_added:
        path = section.plus_path if section.saw_plus else section.b_path
        status = ADDED
    elif is_deleted:
        path = section.minus_path if section.saw_minus else section.a_path
        status = DELETED
    else:
        path = section.plus_path if section.saw_plus else section.b_path
        status = MODIFIED
    if path is None:
        raise DiffParseError("file section has no usable path")
    return FileChange(
        path=path,
        status=status,
        is_binary=section.binary,
        hunks=tuple(section.hunks),
    )
