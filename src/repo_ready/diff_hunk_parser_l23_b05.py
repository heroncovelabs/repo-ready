"""Parse git unified diffs into per-file change records with exact line ranges.

:func:`parse_diff` returns one :class:`FileChange` per file touched by the diff.
Each record has a ``status`` of ``added``, ``modified``, ``deleted`` or
``renamed``; ``path`` is the destination (new) path, ``old_path`` is set for
renames, and ``hunks`` lists :class:`LineRange` values for the *new* side of
every hunk.  Binary files are flagged with ``binary=True`` and carry no hunks.

Paths containing ``..`` segments or absolute paths raise :class:`UnsafePathError`
(fail-closed).  Malformed hunk headers raise :class:`DiffParseError`.
Results are sorted by ``path`` so output is deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "DiffParseError",
    "FileChange",
    "LineRange",
    "UnsafePathError",
    "parse_diff",
    "validate_repo_path",
]

_STATUSES = ("added", "modified", "deleted", "renamed")
_ESCAPES = {"t": "\t", "n": "\n", "r": "\r", '"': '"', "\\": "\\"}
_DIFF_GIT = "diff --git "
_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)


class DiffParseError(ValueError):
    """Raised when a unified diff is structurally malformed."""


class UnsafePathError(ValueError):
    """Raised when a diff path is absolute or contains ``..`` segments."""


@dataclass(frozen=True)
class LineRange:
    """A 1-based inclusive range of lines on the new side of a file.

    ``start`` and ``end`` are equal for single-line hunks; ``count`` is 0 for
    pure deletions (``end`` is then ``start - 1``).
    """

    start: int
    count: int

    @property
    def end(self) -> int:
        return self.start + self.count - 1


@dataclass
class FileChange:
    """One file's change record extracted from a diff."""

    path: str
    status: str
    old_path: str | None = None
    binary: bool = False
    hunks: list[LineRange] = field(default_factory=list)


def validate_repo_path(path: str) -> str:
    """Return ``path`` normalised to a POSIX repo-relative path, or raise.

    Backslashes are converted to ``/``; ``.`` and empty segments are dropped.
    Absolute paths (leading ``/`` or a drive letter) and any ``..`` segment
    raise :class:`UnsafePathError`.
    """
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    if not path.strip():
        raise UnsafePathError("empty path")
    raw = path.replace("\\", "/")
    if raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        raise UnsafePathError(f"absolute path not allowed: {path!r}")
    parts = [part for part in raw.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise UnsafePathError(f"path traversal not allowed: {path!r}")
    if not parts:
        raise UnsafePathError(f"path resolves to nothing: {path!r}")
    return "/".join(parts)


def _strip_side(token: str) -> str:
    """Remove a leading ``a/`` or ``b/`` git prefix from a header token."""
    return token[2:] if token[:2] in ("a/", "b/") else token


def _unquote(token: str) -> str:
    """Decode a simple C-quoted git path (only the common escapes)."""
    if len(token) >= 2 and token[0] == '"' and token[-1] == '"':
        inner = token[1:-1]
        return re.sub(r"\\(.)", lambda m: _ESCAPES.get(m.group(1), m.group(1)), inner)
    return token


def _header_path(raw: str) -> str | None:
    """Return the path in a ``---``/``+++`` header, or ``None`` for /dev/null."""
    token = raw.split("\t", 1)[0].rstrip()
    if token == "/dev/null":
        return None
    return _strip_side(_unquote(token))


def _diff_git_paths(rest: str) -> tuple[str, str]:
    """Split the text after ``diff --git`` into (old, new) raw tokens."""
    rest = rest.rstrip()
    if rest.startswith('"'):
        end = rest.find('" "', 1)
        if end == -1:
            raise DiffParseError(f"malformed diff --git line: {rest!r}")
        return _unquote(rest[: end + 1]), _unquote(rest[end + 2 :])
    parts = rest.split(" ")
    if len(parts) < 2:
        raise DiffParseError(f"malformed diff --git line: {rest!r}")
    half = len(parts) // 2
    if len(parts) % 2 == 0 and parts[:half] == parts[half:]:
        raw = " ".join(parts[:half])
        return raw, raw
    # Unquoted paths with spaces: the split point is the ' b/' separator.
    for index in range(1, len(parts)):
        old = " ".join(parts[:index])
        new = " ".join(parts[index:])
        if new.startswith("b/") and old.startswith("a/"):
            return old, new
    return parts[0], parts[-1]


def _check_path(path: str) -> str:
    return validate_repo_path(path)


def parse_diff(diff_text: str) -> tuple[FileChange, ...]:
    """Parse ``diff_text`` into sorted :class:`FileChange` records.

    Raises :class:`TypeError` for non-string input, :class:`DiffParseError`
    for malformed hunk headers or diff lines, and :class:`UnsafePathError`
    for unsafe paths.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")
    lines = diff_text.splitlines()
    sections: list[dict] = []
    current: dict | None = None
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith(_DIFF_GIT):
            old_tok, new_tok = _diff_git_paths(line[len(_DIFF_GIT) :])
            current = {
                "old": _strip_side(_unquote(old_tok)),
                "new": _strip_side(_unquote(new_tok)),
                "status": None,
                "binary": False,
                "hunks": [],
                "rename_from": None,
                "rename_to": None,
                "minus": _MISSING,
                "plus": _MISSING,
            }
            sections.append(current)
            index += 1
            continue
        # Header lines must still be seen when no ``diff --git`` precedes them,
        # so that plain unified diffs have their paths validated.
        if current is None and not line.startswith(("--- ", "+++ ")):
            index += 1
            continue
        if line.startswith("new file mode"):
            current["status"] = "added"
        elif line.startswith("deleted file mode"):
            current["status"] = "deleted"
        elif line.startswith("rename from "):
            current["rename_from"] = _unquote(line[len("rename from ") :].rstrip())
            current["status"] = "renamed"
        elif line.startswith("rename to "):
            current["rename_to"] = _unquote(line[len("rename to ") :].rstrip())
            current["status"] = "renamed"
        elif line.startswith("Binary files ") or line.startswith("GIT binary patch"):
            current["binary"] = True
        elif line.startswith("--- "):
            # A plain unified diff has no ``diff --git`` line, so a header
            # that is not expected inside the current section starts a new one.
            if current is None or current["minus"] is not _MISSING:
                current = _plain_section()
                sections.append(current)
            current["minus"] = _header_path(line[4:])
            if isinstance(current["minus"], str):
                current["old"] = current["minus"]
        elif line.startswith("+++ "):
            if current is None or current["plus"] is not _MISSING:
                current = _plain_section()
                sections.append(current)
            current["plus"] = _header_path(line[4:])
            if isinstance(current["plus"], str):
                current["new"] = current["plus"]
        elif _HUNK_RE.match(line):
            index = _consume_hunk(lines, index, current)
            continue
        index += 1

    changes = [_finish_change(section) for section in sections]
    changes.sort(key=lambda change: (change.path, change.old_path or ""))
    return tuple(changes)


_MISSING = object()


def _plain_section() -> dict:
    """Return an empty section for a diff without a ``diff --git`` header."""
    return {
        "old": "",
        "new": "",
        "status": None,
        "binary": False,
        "hunks": [],
        "rename_from": None,
        "rename_to": None,
        "minus": _MISSING,
        "plus": _MISSING,
    }


def _consume_hunk(lines: list[str], index: int, section: dict) -> int:
    """Record the new-side range of the hunk at ``index``; return next index."""
    match = _HUNK_RE.match(lines[index])
    assert match is not None
    old_left = int(match.group("old_count") or 1) if match.group("old_count") is not None else 1
    new_start = int(match.group("new_start"))
    new_left = int(match.group("new_count")) if match.group("new_count") is not None else 1
    new_count = new_left
    # Header-looking lines inside a hunk body are content, so count lines
    # until both sides of the hunk are exhausted.
    index += 1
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
            raise DiffParseError(f"unexpected line inside hunk: {body!r}")
        index += 1
    if old_left != 0 or new_left != 0:
        raise DiffParseError(f"truncated hunk: {lines[index - 1]!r}")
    # Pure deletions have count 0 on the new side; they are kept as
    # zero-width ranges so callers still see where the removal happened.
    section["hunks"].append(LineRange(start=new_start, count=new_count))
    return index


def _finish_change(section: dict) -> FileChange:
    """Turn one collected section into a validated :class:`FileChange`.

    Precedence: rename metadata, then ``+++ /dev/null`` (deletion), then the
    ``diff --git`` new path.  ``--- /dev/null`` marks an addition when no
    explicit mode line was seen.
    """
    minus = section["minus"]
    plus = section["plus"]
    status = section["status"]
    old_path: str | None = None
    if section["rename_to"] is not None:
        status = "renamed"
        path = _check_path(section["rename_to"])
        old_path = _check_path(section["rename_from"] or section["old"])
    elif status == "deleted" or (plus is None and minus not in (None, _MISSING)):
        status = "deleted"
        path = _check_path(section["old"])
    else:
        path = _check_path(section["new"])
        if status is None:
            status = "added" if minus is None else "modified"
    return FileChange(
        path=path,
        status=status,
        old_path=old_path,
        binary=section["binary"],
        hunks=list(section["hunks"]),
    )
