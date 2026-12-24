"""Parse unified git diffs into per-file change records with hunk line ranges.

:func:`parse_diff` returns one :class:`FileChange` per file section in the diff.
Each record carries the change ``kind`` (``added``, ``modified``, ``deleted``
or ``renamed``), the repository-relative ``path`` (the destination for renames),
the ``old_path`` for renames, a ``binary`` flag and the hunks as
:class:`LineRange` values on the new side (``new_start``/``new_count``) and the
old side (``old_start``/``old_count``).

Paths containing ``..`` segments, absolute paths, or drive-letter paths raise
:class:`UnsafePathError` (fail-closed).  Malformed hunk headers raise
``ValueError``.  Results are sorted by path so output is deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ADDED",
    "DELETED",
    "FileChange",
    "LineRange",
    "MODIFIED",
    "RENAMED",
    "UnsafePathError",
    "parse_diff",
    "validate_repo_path",
]

ADDED = "added"
MODIFIED = "modified"
DELETED = "deleted"
RENAMED = "renamed"

_DIFF_GIT_RE = re.compile(r"^diff --git (?P<a>\S+) (?P<b>\S+)$")
_HUNK_RE = re.compile(
    r"^@@ -(?P<os>\d+)(?:,(?P<oc>\d+))? \+(?P<ns>\d+)(?:,(?P<nc>\d+))? @@"
)
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class UnsafePathError(ValueError):
    """Raised when a diff path is absolute or contains a ``..`` segment."""

    def __init__(self, path: str) -> None:
        self.path = path
        super().__init__(f"unsafe path rejected: {path!r}")


@dataclass(frozen=True)
class LineRange:
    """A hunk's span on one side of the diff, starting at line ``start``."""

    start: int
    count: int

    @property
    def end(self) -> int:
        """Last line of the span (inclusive); ``start - 1`` when empty."""
        return self.start + self.count - 1


@dataclass(frozen=True)
class FileChange:
    """One file's change: kind, paths, binary flag and hunk ranges."""

    kind: str
    path: str
    old_path: str | None = None
    binary: bool = False
    old_ranges: tuple[LineRange, ...] = field(default=())
    new_ranges: tuple[LineRange, ...] = field(default=())


def validate_repo_path(raw: str) -> str:
    """Return ``raw`` normalised to a POSIX repo-relative path.

    Raises :class:`UnsafePathError` for empty paths, absolute paths (leading
    ``/`` or ``\\``), drive-letter paths and any ``..`` segment.
    """
    if not isinstance(raw, str):
        raise TypeError("path must be a string")
    path = raw.replace("\\", "/")
    if not path or path.startswith("/") or _DRIVE_RE.match(path):
        raise UnsafePathError(raw)
    parts = [part for part in path.split("/") if part not in ("", ".")]
    if not parts or ".." in parts:
        raise UnsafePathError(raw)
    return "/".join(parts)


def _strip_prefix(token: str) -> str | None:
    """Return the path from an ``a/``/``b/`` header token, or None for /dev/null."""
    if token == "/dev/null":
        return None
    if token.startswith(('"', "'")):
        token = token[1:-1] if len(token) >= 2 and token[-1] == token[0] else token[1:]
    if token[:2] in ("a/", "b/"):
        token = token[2:]
    return token


def _unsafe_check(raw: str) -> None:
    """Raise UnsafePathError if ``raw`` is unsafe; no-op for /dev/null."""
    if raw == "/dev/null":
        return
    validate_repo_path(raw)


class _Builder:
    """Mutable accumulator for one file section while parsing."""

    def __init__(self, a_token: str, b_token: str) -> None:
        self.a_path = _strip_prefix(a_token)
        self.b_path = _strip_prefix(b_token)
        self.kind: str | None = None
        self.old_path: str | None = None
        self.rename_to: str | None = None
        self.binary = False
        self.old_ranges: list[LineRange] = []
        self.new_ranges: list[LineRange] = []
        self.minus_path: str | None = None
        self.plus_path: str | None = None
        self.saw_dev_null_old = False
        self.saw_dev_null_new = False

    def build(self) -> FileChange:
        kind = self.kind or MODIFIED
        if self.rename_to is not None:
            kind = RENAMED
        if kind == RENAMED:
            path = self.rename_to
            old_path = self.old_path
        elif kind == DELETED:
            path = self.minus_path or self.a_path
            old_path = None
        else:
            path = self.plus_path or self.b_path or self.a_path
            old_path = None
        if path is None:
            raise ValueError("diff section has no destination path")
        if kind == ADDED and path is None:
            raise ValueError("added file has no destination path")
        return FileChange(
            kind=kind,
            path=validate_repo_path(path),
            old_path=validate_repo_path(old_path) if old_path else None,
            binary=self.binary,
            old_ranges=tuple(self.old_ranges),
            new_ranges=tuple(self.new_ranges),
        )


def _parse_hunk_header(line: str) -> tuple[LineRange, LineRange]:
    match = _HUNK_RE.match(line)
    if match is None:
        raise ValueError(f"malformed hunk header: {line!r}")
    old = LineRange(
        int(match.group("os")),
        int(match.group("oc")) if match.group("oc") is not None else 1,
    )
    new = LineRange(
        int(match.group("ns")),
        int(match.group("nc")) if match.group("nc") is not None else 1,
    )
    return old, new


def _split_git_header(rest: str) -> tuple[str, str]:
    """Split the text after ``diff --git`` into its two path tokens."""
    parts = rest.split()
    if len(parts) != 2:
        raise ValueError(f"malformed diff --git header: {rest!r}")
    return parts[0], parts[1]


def _skip_hunk_body(lines: list[str], index: int, old: LineRange, new: LineRange) -> int:
    """Advance past the body of a hunk whose counts are ``old`` and ``new``."""
    old_left, new_left = old.count, new.count
    while index < len(lines) and (old_left > 0 or new_left > 0):
        line = lines[index]
        if line.startswith("\\"):
            index += 1
            continue
        if line.startswith("+"):
            new_left -= 1
        elif line.startswith("-"):
            old_left -= 1
        elif line.startswith(" ") or line == "":
            old_left -= 1
            new_left -= 1
        else:
            break
        index += 1
    return index


def parse_diff(diff_text: str) -> tuple[FileChange, ...]:
    """Parse a unified diff into :class:`FileChange` records sorted by path.

    Supports ``diff --git`` sections, plain ``---``/``+++`` sections, rename
    metadata, new/deleted file markers, binary notices and hunk headers with
    or without counts.  Raises :class:`UnsafePathError` for unsafe paths and
    ``ValueError`` for malformed headers.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    builders: list[_Builder] = []
    current: _Builder | None = None
    lines = diff_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]

        if line.startswith("diff --git "):
            a_token, b_token = _split_git_header(line[len("diff --git ") :])
            current = _Builder(a_token, b_token)
            _check_token(a_token)
            _check_token(b_token)
            builders.append(current)
            index += 1
            continue

        if line.startswith("@@"):
            if current is None:
                raise ValueError("hunk header before any file header")
            old, new = _parse_hunk_header(line)
            current.old_ranges.append(old)
            current.new_ranges.append(new)
            index = _skip_hunk_body(lines, index + 1, old, new)
            continue

        if line.startswith("--- "):
            token = line[4:].split("\t", 1)[0].strip()
            _check_token(token)
            if current is None or current.minus_path is not None or current.plus_path is not None:
                current = _Builder("a/" + token, "b/" + token)
                builders.append(current)
            current.minus_path = _strip_prefix(token)
            if token == "/dev/null":
                current.kind = ADDED
            index += 1
            continue

        if line.startswith("+++ "):
            token = line[4:].split("\t", 1)[0].strip()
            _check_token(token)
            if current is None:
                current = _Builder("a/" + token, "b/" + token)
                builders.append(current)
            current.plus_path = _strip_prefix(token)
            if token == "/dev/null":
                current.kind = DELETED
            index += 1
            continue

        if current is not None:
            if line.startswith("rename from "):
                current.old_path = line[len("rename from ") :].strip()
                _check_token(current.old_path)
            elif line.startswith("rename to "):
                current.rename_to = line[len("rename to ") :].strip()
                _check_token(current.rename_to)
            elif line.startswith("new file mode"):
                current.kind = ADDED
            elif line.startswith("deleted file mode"):
                current.kind = DELETED
            elif line.startswith("Binary files ") or line.startswith("GIT binary patch"):
                current.binary = True

        index += 1

    changes = [builder.build() for builder in builders]
    return tuple(sorted(changes, key=lambda change: (change.path, change.kind)))


def _check_token(token: str) -> None:
    """Fail closed on unsafe header tokens (``/dev/null`` is always allowed)."""
    if token == "/dev/null":
        return
    stripped = _strip_prefix(token) or ""
    if stripped == "" or stripped == "/dev/null":
        return
    validate_repo_path(stripped)
