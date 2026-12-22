"""Parse unified diffs and ``@@`` hunk headers with line-count validation.

``parse_hunk_header`` turns one header line into a ``HunkHeader``.
``parse_unified_diff`` walks a whole diff, checks that every hunk body has
exactly the number of old/new lines its header declares, and returns the files
and hunks in input order.  Invalid input raises ``DiffHunkError``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_HEADER_RE = re.compile(
    r"^@@ -(?P<os>\d+)(?:,(?P<oc>\d+))? \+(?P<ns>\d+)(?:,(?P<nc>\d+))? @@"
    r"(?: (?P<section>.*))?$"
)


class DiffHunkError(ValueError):
    """Raised when a hunk header or unified diff is malformed or inconsistent."""


@dataclass(frozen=True)
class HunkHeader:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    section: str = ""

    @property
    def old_end(self) -> int:
        """Last old line covered (``old_start`` when the range is empty)."""
        return self.old_start + max(self.old_count - 1, 0)

    @property
    def new_end(self) -> int:
        """Last new line covered (``new_start`` when the range is empty)."""
        return self.new_start + max(self.new_count - 1, 0)


@dataclass(frozen=True)
class Hunk:
    header: HunkHeader
    lines: tuple[str, ...]


@dataclass(frozen=True)
class FileDiff:
    old_path: str
    new_path: str
    hunks: tuple[Hunk, ...]


def parse_hunk_header(line: str) -> HunkHeader:
    """Parse a single ``@@ -a,b +c,d @@ section`` line."""
    if not isinstance(line, str):
        raise DiffHunkError("hunk header must be a string")
    match = _HEADER_RE.match(line.rstrip("\r\n"))
    if match is None:
        raise DiffHunkError(f"malformed hunk header: {line!r}")
    old_count = 1 if match["oc"] is None else int(match["oc"])
    new_count = 1 if match["nc"] is None else int(match["nc"])
    old_start = int(match["os"])
    new_start = int(match["ns"])
    if old_start == 0 and old_count != 0:
        raise DiffHunkError(f"old start 0 requires count 0: {line!r}")
    if new_start == 0 and new_count != 0:
        raise DiffHunkError(f"new start 0 requires count 0: {line!r}")
    return HunkHeader(old_start, old_count, new_start, new_count, match["section"] or "")


def _clean_path(raw: str) -> str:
    path = raw.split("\t", 1)[0].rstrip()
    if not path:
        raise DiffHunkError("empty file path in diff header")
    return path


def parse_unified_diff(text: str) -> tuple[FileDiff, ...]:
    """Parse a unified diff, validating each hunk's line counts."""
    if not isinstance(text, str):
        raise DiffHunkError("diff must be a string")
    lines = text.splitlines()
    files: list[FileDiff] = []
    old_path: str | None = None
    cur_old = cur_new = ""
    cur_hunks: list[Hunk] | None = None

    def flush() -> None:
        if cur_hunks is not None:
            files.append(FileDiff(cur_old, cur_new, tuple(cur_hunks)))

    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("diff "):
            flush()
            cur_hunks = None
            old_path = None
        elif (
            line.startswith("--- ")
            and i + 1 < len(lines)
            and lines[i + 1].startswith("+++ ")
        ):
            old_path = _clean_path(line[4:])
        elif line.startswith("+++ ") and old_path is not None:
            flush()
            cur_old, cur_new = old_path, _clean_path(line[4:])
            cur_hunks = []
            old_path = None
        elif line.startswith("@@"):
            header = parse_hunk_header(line)
            if cur_hunks is None:
                raise DiffHunkError(f"line {i + 1}: hunk before file header")
            old_seen = new_seen = 0
            body: list[str] = []
            i += 1
            while old_seen < header.old_count or new_seen < header.new_count:
                if i >= len(lines):
                    raise DiffHunkError(
                        f"hunk at old line {header.old_start} ends early: "
                        f"expected -{header.old_count} +{header.new_count}, "
                        f"got -{old_seen} +{new_seen}"
                    )
                b = lines[i]
                tag = b[:1]
                if tag == "\\":
                    body.append(b)
                    i += 1
                    continue
                if tag == " " or b == "":
                    old_seen += 1
                    new_seen += 1
                elif tag == "-":
                    old_seen += 1
                elif tag == "+":
                    new_seen += 1
                else:
                    raise DiffHunkError(
                        f"line {i + 1}: hunk body inconsistent with header "
                        f"(expected -{header.old_count} +{header.new_count}, "
                        f"got -{old_seen} +{new_seen}): {b!r}"
                    )
                if old_seen > header.old_count or new_seen > header.new_count:
                    raise DiffHunkError(
                        f"line {i + 1}: hunk has more lines than header declares"
                    )
                body.append(b)
                i += 1
            while i < len(lines) and lines[i].startswith("\\"):
                body.append(lines[i])
                i += 1
            if i < len(lines) and lines[i][:1] in (" ", "+", "-"):
                is_file_header = (
                    lines[i].startswith("--- ")
                    and i + 1 < len(lines)
                    and lines[i + 1].startswith("+++ ")
                )
                if not is_file_header:
                    raise DiffHunkError(
                        f"line {i + 1}: hunk has more lines than header declares"
                    )
            cur_hunks.append(Hunk(header, tuple(body)))
            continue
        i += 1
    flush()
    return tuple(files)
