"""Deterministic per-file line statistics for unified Git diffs.

``count_diff_line_stats`` parses the output of ``git diff`` (sections that
start with ``diff --git``) and reports, for every file, how many lines were
added and deleted together with its status: ``added``, ``deleted``,
``modified``, ``renamed`` or ``copied``.  Binary files are reported with zero
line counts and ``binary=True``.

Files are returned sorted by their new path (old path for deletions), so the
result does not depend on the order of sections in the input.  Malformed input
- truncated hunks, hunk bodies outside a file section, unparseable headers or
duplicate file sections - raises :class:`DiffParseError` instead of producing
silently wrong numbers.
"""

from __future__ import annotations

import codecs
import re
from dataclasses import dataclass

ADDED = "added"
DELETED = "deleted"
MODIFIED = "modified"
RENAMED = "renamed"
COPIED = "copied"

_DIFF_GIT_PREFIX = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(
    r"^@@ -\d+(?:,(?P<old_count>\d+))? \+\d+(?:,(?P<new_count>\d+))? @@"
)


class DiffParseError(ValueError):
    """Raised when diff text is not a well-formed unified Git diff."""


@dataclass(frozen=True)
class FileDiffStats:
    """Line statistics for a single file section of a diff."""

    path: str
    old_path: str | None
    status: str
    added_lines: int
    deleted_lines: int
    binary: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "old_path": self.old_path,
            "status": self.status,
            "added_lines": self.added_lines,
            "deleted_lines": self.deleted_lines,
            "binary": self.binary,
        }


@dataclass(frozen=True)
class DiffLineStats:
    """Aggregated statistics for a whole diff."""

    files: tuple[FileDiffStats, ...]

    @property
    def total_added(self) -> int:
        return sum(item.added_lines for item in self.files)

    @property
    def total_deleted(self) -> int:
        return sum(item.deleted_lines for item in self.files)

    @property
    def status_counts(self) -> dict[str, int]:
        counts = {status: 0 for status in (ADDED, COPIED, DELETED, MODIFIED, RENAMED)}
        for item in self.files:
            counts[item.status] += 1
        return counts

    def to_dict(self) -> dict[str, object]:
        return {
            "files": [item.to_dict() for item in self.files],
            "total_added": self.total_added,
            "total_deleted": self.total_deleted,
            "status_counts": self.status_counts,
        }


@dataclass
class _Section:
    """Mutable parse state for one ``diff --git`` section."""

    line_number: int
    header_old: str
    header_new: str
    minus_path: str | None = None
    plus_path: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    binary: bool = False
    added: int = 0
    deleted: int = 0


def count_diff_line_stats(diff_text: str) -> DiffLineStats:
    """Parse ``diff_text`` and return per-file added/deleted line counts."""
    if not isinstance(diff_text, str):
        raise TypeError(f"diff_text must be a str, not {type(diff_text).__name__}")

    lines = diff_text.splitlines()
    sections: list[_Section] = []
    current: _Section | None = None
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith(_DIFF_GIT_PREFIX):
            old, new = _parse_diff_git_header(line, index + 1)
            current = _Section(line_number=index + 1, header_old=old, header_new=new)
            sections.append(current)
            index += 1
        elif line.startswith(("diff --cc ", "diff --combined ")):
            raise DiffParseError(f"line {index + 1}: combined diffs are not supported")
        elif line.startswith("@@"):
            if current is None:
                raise DiffParseError(f"line {index + 1}: hunk outside a file section")
            index = _consume_hunk(lines, index, current)
        elif current is not None:
            _apply_metadata(line, index + 1, current)
            index += 1
        else:
            # Preamble such as commit messages or email headers is ignored.
            index += 1

    files = [_finalize(section) for section in sections]
    _reject_duplicates(files)
    return DiffLineStats(files=tuple(sorted(files, key=lambda item: item.path)))


def _apply_metadata(line: str, line_number: int, section: _Section) -> None:
    if line.startswith("--- "):
        section.minus_path = _parse_file_header(line[4:], line_number)
    elif line.startswith("+++ "):
        section.plus_path = _parse_file_header(line[4:], line_number)
    elif line.startswith("rename from "):
        section.rename_from = _unquote(line[len("rename from ") :], line_number)
    elif line.startswith("rename to "):
        section.rename_to = _unquote(line[len("rename to ") :], line_number)
    elif line.startswith("copy from "):
        section.copy_from = _unquote(line[len("copy from ") :], line_number)
    elif line.startswith("copy to "):
        section.copy_to = _unquote(line[len("copy to ") :], line_number)
    elif line.startswith("new file mode"):
        section.new_file = True
    elif line.startswith("deleted file mode"):
        section.deleted_file = True
    elif line.startswith("Binary files ") or line == "GIT binary patch":
        section.binary = True


def _consume_hunk(lines: list[str], index: int, section: _Section) -> int:
    """Count the hunk starting at ``index`` and return the index after it."""
    header_line = index + 1
    match = _HUNK_RE.match(lines[index])
    if match is None:
        raise DiffParseError(f"line {header_line}: malformed hunk header")
    old_remaining = int(match.group("old_count") or 1)
    new_remaining = int(match.group("new_count") or 1)
    index += 1
    while old_remaining > 0 or new_remaining > 0:
        if index >= len(lines):
            raise DiffParseError(f"line {header_line}: hunk is truncated")
        line = lines[index]
        if line.startswith("\\"):
            index += 1
            continue
        if line.startswith("+"):
            new_remaining -= 1
            section.added += 1
        elif line.startswith("-"):
            old_remaining -= 1
            section.deleted += 1
        elif line.startswith(" ") or line == "":
            old_remaining -= 1
            new_remaining -= 1
        else:
            raise DiffParseError(f"line {index + 1}: hunk is truncated")
        if old_remaining < 0 or new_remaining < 0:
            raise DiffParseError(
                f"line {header_line}: hunk body does not match its header counts"
            )
        index += 1
    # Trailing "\ No newline at end of file" markers belong to this hunk.
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    return index


def _finalize(section: _Section) -> FileDiffStats:
    old_path = section.rename_from or section.copy_from or section.minus_path
    new_path = section.rename_to or section.copy_to or section.plus_path
    if old_path is None:
        old_path = section.header_old
    if new_path is None:
        new_path = section.header_new

    if section.deleted_file or new_path == _DEV_NULL:
        status, path, previous = DELETED, old_path, None
    elif section.new_file or old_path == _DEV_NULL:
        status, path, previous = ADDED, new_path, None
    elif section.rename_from is not None or section.rename_to is not None:
        status, path, previous = RENAMED, new_path, old_path
    elif section.copy_from is not None or section.copy_to is not None:
        status, path, previous = COPIED, new_path, old_path
    else:
        status, path, previous = MODIFIED, new_path, None

    if path == _DEV_NULL:
        raise DiffParseError(
            f"line {section.line_number}: file section has no usable path"
        )
    return FileDiffStats(
        path=path,
        old_path=previous,
        status=status,
        added_lines=section.added,
        deleted_lines=section.deleted,
        binary=section.binary,
    )


def _reject_duplicates(files: list[FileDiffStats]) -> None:
    seen: set[str] = set()
    for item in files:
        if item.path in seen:
            raise DiffParseError(f"duplicate file section for {item.path!r}")
        seen.add(item.path)


def _parse_diff_git_header(line: str, line_number: int) -> tuple[str, str]:
    """Return the old and new paths named by a ``diff --git`` header."""
    rest = line[len(_DIFF_GIT_PREFIX) :].rstrip()
    if rest.startswith('"'):
        old_token, remainder = _split_quoted(rest, line_number)
        new_token = remainder.strip()
    else:
        # Unquoted paths may contain spaces; prefer the split where both
        # sides name the same file, which is the common non-rename case.
        splits = [match.start() for match in re.finditer(r" (?=\"?b/)", rest)]
        if not splits:
            raise DiffParseError(f"line {line_number}: malformed diff --git header")
        position = next(
            (
                pos
                for pos in splits
                if _strip_prefix(rest[:pos]) == _strip_prefix(rest[pos + 1 :])
            ),
            splits[-1],
        )
        old_token, new_token = rest[:position], rest[position + 1 :]
    old = _strip_prefix(_unquote(old_token, line_number))
    new = _strip_prefix(_unquote(new_token, line_number))
    if not old or not new:
        raise DiffParseError(f"line {line_number}: malformed diff --git header")
    return old, new


def _parse_file_header(raw: str, line_number: int) -> str:
    """Parse the path of a ``---``/``+++`` header, dropping any timestamp."""
    raw = raw.rstrip()
    if raw.startswith('"'):
        token, _ = _split_quoted(raw, line_number)
        path = _unquote(token, line_number)
    else:
        path = raw.split("\t", 1)[0].rstrip()
    if not path:
        raise DiffParseError(f"line {line_number}: file header has no path")
    return path if path == _DEV_NULL else _strip_prefix(path)


def _split_quoted(text: str, line_number: int) -> tuple[str, str]:
    """Split a leading C-style quoted token (quotes kept) from the rest."""
    index = 1
    while index < len(text):
        if text[index] == "\\":
            index += 2
            continue
        if text[index] == '"':
            return text[: index + 1], text[index + 1 :]
        index += 1
    raise DiffParseError(f"line {line_number}: unterminated quoted path")


def _unquote(token: str, line_number: int) -> str:
    """Decode a Git C-style quoted path; plain tokens are returned as-is."""
    token = token.strip()
    if not (len(token) >= 2 and token.startswith('"') and token.endswith('"')):
        return token
    try:
        raw = codecs.escape_decode(token[1:-1].encode("utf-8"))[0]
        return raw.decode("utf-8")
    except (ValueError, UnicodeDecodeError) as exc:
        raise DiffParseError(f"line {line_number}: invalid quoted path") from exc


def _strip_prefix(path: str) -> str:
    return path[2:] if path.startswith(("a/", "b/")) else path
