"""Unified-diff parser producing per-file change records with line ranges.

:func:`parse_diff` reads Git-style unified diff text and returns a tuple of
:class:`FileChange` records sorted by path.  Each record carries a change
``kind`` (``added``, ``modified``, ``deleted`` or ``renamed``), the old and new
paths, whether the file is binary, and the hunks it contains.  Each
:class:`Hunk` stores its exact new-side and old-side line ranges as
``(start, count)`` pairs taken from the ``@@`` header.

Paths are validated: absolute paths and paths containing ``..`` segments raise
:class:`UnsafePathError` (fail-closed).  Malformed hunk headers and diff text
that is not a string raise ``ValueError`` / ``TypeError``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ADDED",
    "DELETED",
    "FileChange",
    "Hunk",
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

_DEV_NULL = "/dev/null"
_DIFF_GIT = "diff --git "
_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)


class UnsafePathError(ValueError):
    """Raised when a diff path is absolute or escapes the repository."""

    def __init__(self, path: str) -> None:
        self.path = path
        super().__init__(f"unsafe path rejected: {path!r}")


@dataclass(frozen=True)
class Hunk:
    """One hunk: ``(start, count)`` ranges on the old and new side."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int

    @property
    def new_range(self) -> tuple[int, int]:
        return (self.new_start, self.new_count)

    @property
    def old_range(self) -> tuple[int, int]:
        return (self.old_start, self.old_count)


@dataclass
class FileChange:
    """Change record for one file in the diff."""

    kind: str
    old_path: str | None
    new_path: str | None
    binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)

    @property
    def path(self) -> str:
        """The current path: the new side, or the old side for deletions."""
        return self.new_path if self.new_path is not None else (self.old_path or "")


def validate_repo_path(raw: str) -> str:
    """Return a normalized repo-relative POSIX path or raise.

    Rejects empty paths, absolute paths (leading ``/``, drive letters) and any
    ``..`` segment.  ``.`` and empty segments are dropped.
    """
    if not isinstance(raw, str):
        raise TypeError("path must be a string")
    text = raw.replace("\\", "/")
    if not text.strip():
        raise ValueError("path must be non-empty")
    if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise UnsafePathError(raw)
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise UnsafePathError(raw)
    if not parts:
        raise ValueError("path must be non-empty")
    return "/".join(parts)


def _strip_prefix(token: str) -> str:
    if token.startswith(("a/", "b/")):
        return token[2:]
    return token


def _unquote(token: str) -> str:
    """Decode a C-style quoted Git path (only the common escapes)."""
    if len(token) >= 2 and token.startswith('"') and token.endswith('"'):
        body = token[1:-1]
        out = []
        index = 0
        while index < len(body):
            char = body[index]
            if char == "\\" and index + 1 < len(body):
                nxt = body[index + 1]
                out.append({"t": "\t", "n": "\n", '"': '"', "\\": "\\"}.get(nxt, nxt))
                index += 2
            else:
                out.append(char)
                index += 1
        return "".join(out)
    return token


def _header_path(raw: str) -> str | None:
    """Return the path from a ``---``/``+++`` header, or ``None`` for /dev/null."""
    token = raw.split("\t", 1)[0].rstrip()
    token = _unquote(token)
    if token == _DEV_NULL:
        return None
    return validate_repo_path(_strip_prefix(token))


def _split_git_header(rest: str) -> tuple[str, str]:
    """Split the text after ``diff --git`` into raw a/ and b/ tokens."""
    rest = rest.rstrip()
    if rest.startswith('"'):
        end = rest.find('"', 1)
        while end != -1 and rest[end - 1] == "\\":
            end = rest.find('"', end + 1)
        if end == -1:
            raise ValueError("unterminated quoted path in diff --git header")
        old = rest[: end + 1]
        new = rest[end + 1 :].strip()
        return _unquote(old), _unquote(new)
    # Unquoted paths may contain spaces, so prefer a split where the b/ side
    # matches the a/ side after stripping the prefix; otherwise split on the
    # last space that starts a b/ token.
    candidates = [i for i in range(len(rest)) if rest.startswith(" b/", i)]
    for position in candidates:
        raw_a, raw_b = rest[:position], rest[position + 1 :]
        if _strip_prefix(raw_a) == _strip_prefix(raw_b):
            return raw_a, raw_b
    if candidates:
        position = candidates[-1]
        return rest[:position], rest[position + 1 :]
    raise ValueError(f"malformed diff --git header: {rest!r}")


def _parse_hunk_header(line: str) -> Hunk:
    match = _HUNK_RE.match(line)
    if match is None:
        raise ValueError(f"malformed hunk header: {line!r}")
    old_count = match.group("old_count")
    new_count = match.group("new_count")
    return Hunk(
        old_start=int(match.group("old_start")),
        old_count=int(old_count) if old_count is not None else 1,
        new_start=int(match.group("new_start")),
        new_count=int(new_count) if new_count is not None else 1,
    )


@dataclass
class _Pending:
    """Mutable state while reading one ``diff --git`` section."""

    change: FileChange
    header_old: str | None = None
    header_new: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False


def _finish(pending: _Pending) -> FileChange:
    """Resolve the kind and paths of a section once all headers are read."""
    change = pending.change
    old_path = pending.header_old
    new_path = pending.header_new
    if pending.rename_from is not None:
        old_path = validate_repo_path(pending.rename_from)
    if pending.rename_to is not None:
        new_path = validate_repo_path(pending.rename_to)
    if pending.new_file:
        old_path = None
    if pending.deleted_file:
        new_path = None
    if old_path is None and new_path is None and not pending.deleted_file:
        raise ValueError("diff section has no resolvable path")

    if pending.new_file or (old_path is None and new_path is not None):
        kind = ADDED
    elif pending.deleted_file or new_path is None:
        kind = DELETED
    elif pending.rename_from is not None and old_path != new_path:
        kind = RENAMED
    else:
        kind = MODIFIED
    change.kind = kind
    change.old_path = old_path
    change.new_path = new_path
    return change


def parse_diff(diff_text: str) -> tuple[FileChange, ...]:
    """Parse unified diff text into per-file :class:`FileChange` records.

    Returns records sorted by :attr:`FileChange.path`.  Binary sections have
    ``binary=True`` and no hunks.  Raises ``TypeError`` for non-string input,
    ``ValueError`` for malformed headers or hunks, and :class:`UnsafePathError`
    for paths that are absolute or contain ``..`` segments.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    sections: list[_Pending] = []
    current: _Pending | None = None
    lines = diff_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith(_DIFF_GIT):
            raw_a, raw_b = _split_git_header(line[len(_DIFF_GIT) :])
            change = FileChange(kind=MODIFIED, old_path=None, new_path=None)
            current = _Pending(change=change)
            current.header_old = _strip_prefix_safe(raw_a)
            current.header_new = _strip_prefix_safe(raw_b)
            sections.append(current)
            index += 1
            continue

        if current is None:
            # Plain unified diff without a git header: start a section at ---.
            if line.startswith("--- "):
                current = _Pending(change=FileChange(MODIFIED, None, None))
                sections.append(current)
            else:
                index += 1
                continue

        if line.startswith("@@"):
            hunk = _parse_hunk_header(line)
            current.change.hunks.append(hunk)
            index += 1
            # Skip the body, counting lines so that header-looking lines inside
            # a hunk are not mistaken for file headers.
            old_left, new_left = hunk.old_count, hunk.new_count
            while index < len(lines) and (old_left > 0 or new_left > 0):
                body = lines[index]
                if body.startswith("\\"):
                    index += 1
                    continue
                if body.startswith("+"):
                    new_left -= 1
                elif body.startswith("-"):
                    old_left -= 1
                elif body.startswith(" ") or body == "":
                    old_left -= 1
                    new_left -= 1
                else:
                    break
                index += 1
            continue

        if line.startswith("--- ") or line.startswith("+++ "):
            if current.change.hunks:
                # A header after hunks starts the next file of a plain diff.
                current = _Pending(change=FileChange(MODIFIED, None, None))
                sections.append(current)
            if line.startswith("--- "):
                current.header_old = _header_path(line[4:])
            else:
                current.header_new = _header_path(line[4:])
            index += 1
            continue

        if line.startswith("new file mode"):
            current.new_file = True
        elif line.startswith("deleted file mode"):
            current.deleted_file = True
        elif line.startswith("rename from "):
            current.rename_from = _unquote(line[len("rename from ") :].rstrip())
        elif line.startswith("rename to "):
            current.rename_to = _unquote(line[len("rename to ") :].rstrip())
        elif line.startswith("Binary files ") or line.startswith("GIT binary patch"):
            current.change.binary = True
        index += 1

    records = [_finish(pending) for pending in sections]
    return tuple(sorted(records, key=lambda rec: (rec.path, rec.kind)))


def _strip_prefix_safe(raw: str) -> str | None:
    """Turn a diff --git token into a path, or ``None`` for /dev/null."""
    token = _unquote(raw)
    if token == _DEV_NULL:
        return None
    return validate_repo_path(_strip_prefix(token))

