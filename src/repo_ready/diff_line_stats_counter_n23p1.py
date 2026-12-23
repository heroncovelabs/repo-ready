"""Deterministic per-file added/deleted/renamed statistics for unified diffs.

The parser understands the unified-diff syntax emitted by Git: ``diff --git``
headers, ``---``/``+++`` file headers, ``rename from``/``rename to`` metadata,
``new file mode``/``deleted file mode`` markers, C-style quoted paths and
``/dev/null`` markers.  Line counts are taken from the hunk bodies, guided by
the ``@@ -a,b +c,d @@`` headers, so content that merely looks like a header
(for example a removed line beginning with ``--``) is counted as content.

``parse_diff_line_stats`` returns one :class:`FileDiffStats` per file, sorted by
repository-relative POSIX path, so identical input always yields identical
output.  Malformed input raises :class:`ValueError`; non-string input raises
:class:`TypeError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

FileStatus = Literal["added", "deleted", "modified", "renamed"]

_DIFF_GIT_PREFIX = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_C_ESCAPES = {
    "a": 0x07,
    "b": 0x08,
    "t": 0x09,
    "n": 0x0A,
    "v": 0x0B,
    "f": 0x0C,
    "r": 0x0D,
    '"': 0x22,
    "\\": 0x5C,
}


@dataclass(frozen=True)
class FileDiffStats:
    """Line and rename statistics for one file in a unified diff.

    ``path`` is the post-change path (the pre-change path for deleted files).
    ``old_path`` is the pre-change path, or ``None`` for added files.
    """

    path: str
    old_path: str | None
    added: int
    deleted: int
    status: FileStatus

    @property
    def renamed(self) -> bool:
        """Return True when the file was renamed by the diff."""
        return self.status == "renamed"


@dataclass
class _Entry:
    """Mutable accumulator for one file section while parsing."""

    header_old: str | None = None
    header_new: str | None = None
    minus_path: str | None = None
    plus_path: str | None = None
    saw_minus: bool = False
    saw_plus: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    is_new: bool = False
    is_deleted: bool = False
    added: int = 0
    deleted: int = 0

    def finish(self) -> FileDiffStats:
        old = self.minus_path if self.saw_minus else self.header_old
        new = self.plus_path if self.saw_plus else self.header_new
        if self.rename_from is not None:
            old = self.rename_from
        if self.rename_to is not None:
            new = self.rename_to

        if self.rename_from is not None or self.rename_to is not None:
            status: FileStatus = "renamed"
        elif self.is_new or (self.saw_minus and self.minus_path is None):
            status = "added"
        elif self.is_deleted or (self.saw_plus and self.plus_path is None):
            status = "deleted"
        else:
            status = "modified"

        if status == "added":
            path, old_path = new, None
        elif status == "deleted":
            path, old_path = old, old
        else:
            path, old_path = new, old

        if path is None:
            raise ValueError("diff section has no file path")
        return FileDiffStats(
            path=path,
            old_path=old_path,
            added=self.added,
            deleted=self.deleted,
            status=status,
        )


def parse_diff_line_stats(diff_text: str) -> tuple[FileDiffStats, ...]:
    """Return per-file added, deleted and renamed statistics for ``diff_text``.

    Results are sorted by ``path`` then ``old_path`` for deterministic output.
    Binary sections and mode-only changes are reported with zero line counts.

    Raises:
        TypeError: if ``diff_text`` is not a string.
        ValueError: if the diff is malformed, for example a hunk header that
            cannot be parsed, hunk body lines that do not match the header
            counts, a truncated hunk, or a hunk outside any file section.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    entries: list[_Entry] = []
    current: _Entry | None = None
    old_left = 0
    new_left = 0

    for number, line in enumerate(diff_text.split("\n"), start=1):
        if old_left or new_left:
            # A hunk header always sets ``current`` first, so it is never None here.
            assert current is not None
            marker = line[:1]
            if marker == "\\":
                # "\ No newline at end of file" does not consume hunk counts.
                continue
            if marker == "+" and new_left > 0:
                current.added += 1
                new_left -= 1
            elif marker == "-" and old_left > 0:
                current.deleted += 1
                old_left -= 1
            elif marker in (" ", "") and old_left > 0 and new_left > 0:
                old_left -= 1
                new_left -= 1
            else:
                raise ValueError(
                    f"line {number}: hunk body does not match hunk header counts"
                )
            continue

        if line.startswith(_DIFF_GIT_PREFIX):
            old_side, new_side = _parse_git_header(line[len(_DIFF_GIT_PREFIX) :], number)
            current = _Entry(header_old=old_side, header_new=new_side)
            entries.append(current)
            continue

        if line.startswith("@@"):
            match = _HUNK_RE.match(line)
            if match is None:
                raise ValueError(f"line {number}: malformed hunk header")
            if current is None:
                raise ValueError(f"line {number}: hunk outside any file section")
            old_left = int(match.group(2)) if match.group(2) is not None else 1
            new_left = int(match.group(4)) if match.group(4) is not None else 1
            continue

        if line.startswith("--- "):
            if current is None or current.saw_minus:
                current = _Entry()
                entries.append(current)
            current.saw_minus = True
            current.minus_path = _parse_file_header(line[4:], number, "a/")
            continue

        if line.startswith("+++ "):
            if current is None or current.saw_plus:
                current = _Entry()
                entries.append(current)
            current.saw_plus = True
            current.plus_path = _parse_file_header(line[4:], number, "b/")
            continue

        if current is None:
            continue
        if line[:1] in ("+", "-", " "):
            raise ValueError(f"line {number}: content line outside a hunk")
        if line.startswith("rename from "):
            current.rename_from = _parse_path_token(line[len("rename from ") :], number)
        elif line.startswith("rename to "):
            current.rename_to = _parse_path_token(line[len("rename to ") :], number)
        elif line.startswith("new file mode"):
            current.is_new = True
        elif line.startswith("deleted file mode"):
            current.is_deleted = True

    if old_left or new_left:
        raise ValueError("diff ends inside an incomplete hunk")

    stats = [entry.finish() for entry in entries]
    return tuple(sorted(stats, key=lambda item: (item.path, item.old_path or "")))


def _parse_git_header(rest: str, number: int) -> tuple[str | None, str | None]:
    """Return ``(old, new)`` paths from the remainder of a ``diff --git`` line."""
    if rest.startswith('"'):
        old_raw, end = _read_quoted(rest, 0, number)
        if rest[end : end + 1] != " ":
            raise ValueError(f"line {number}: malformed diff --git header")
        new_raw = rest[end + 1 :]
        new_side = (
            _read_quoted(new_raw, 0, number)[0]
            if new_raw.startswith('"')
            else new_raw
        )
    else:
        separator = rest.find(" b/")
        if separator == -1:
            raise ValueError(f"line {number}: malformed diff --git header")
        old_raw, new_side = rest[:separator], rest[separator + 1 :]

    old_path = _strip_prefix(old_raw, "a/")
    new_path = _strip_prefix(new_side, "b/")
    return _require_path(old_path, number), _require_path(new_path, number)


def _parse_file_header(raw: str, number: int, prefix: str) -> str | None:
    """Return the path from a ``---``/``+++`` line, or ``None`` for /dev/null."""
    token = _parse_path_token(raw, number)
    if token == _DEV_NULL:
        return None
    return _require_path(_strip_prefix(token, prefix), number)


def _parse_path_token(raw: str, number: int) -> str:
    """Extract one path from a header or metadata line, handling quoting."""
    raw = raw.rstrip("\r")
    if raw.startswith('"'):
        return _read_quoted(raw, 0, number)[0]
    # A literal tab separates the optional traditional timestamp.
    return raw.split("\t", 1)[0]


def _strip_prefix(path: str, prefix: str) -> str:
    return path[len(prefix) :] if path.startswith(prefix) else path


def _require_path(path: str, number: int) -> str:
    if not path:
        raise ValueError(f"line {number}: empty file path")
    if "\x00" in path:
        raise ValueError(f"line {number}: file path contains NUL")
    return path


def _read_quoted(text: str, start: int, number: int) -> tuple[str, int]:
    """Decode a C-style quoted path beginning at ``text[start]``.

    Returns the decoded path and the index just past the closing quote.
    """
    if text[start : start + 1] != '"':
        raise ValueError(f"line {number}: expected quoted path")
    decoded = bytearray()
    index = start + 1
    while index < len(text):
        char = text[index]
        if char == '"':
            try:
                return decoded.decode("utf-8"), index + 1
            except UnicodeDecodeError as exc:
                raise ValueError(f"line {number}: quoted path is not UTF-8") from exc
        if char == "\\":
            escape = text[index + 1 : index + 2]
            octal = text[index + 1 : index + 4]
            if len(octal) == 3 and all(c in "01234567" for c in octal):
                decoded.append(int(octal, 8) & 0xFF)
                index += 4
                continue
            if escape in _C_ESCAPES:
                decoded.append(_C_ESCAPES[escape])
                index += 2
                continue
            raise ValueError(f"line {number}: invalid escape in quoted path")
        decoded.extend(char.encode("utf-8"))
        index += 1
    raise ValueError(f"line {number}: unterminated quoted path")
