"""Parse unified diffs and ``@@`` hunk headers, validating line counts."""

from __future__ import annotations

import re
from dataclasses import dataclass

_HEADER_RE = re.compile(
    r"^@@ -(?P<os>\d+)(?:,(?P<oc>\d+))? \+(?P<ns>\d+)(?:,(?P<nc>\d+))? @@(?P<sec>.*)$"
)


class DiffParseError(ValueError):
    """Raised for malformed hunk headers or inconsistent hunk bodies."""


@dataclass(frozen=True)
class HunkHeader:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    section: str = ""

    @property
    def old_end(self) -> int:
        """Last old line covered (start - 1 for empty ranges)."""
        return self.old_start + self.old_count - 1

    @property
    def new_end(self) -> int:
        return self.new_start + self.new_count - 1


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
    """Parse one ``@@ -a,b +c,d @@ section`` line; omitted counts default to 1."""
    if not isinstance(line, str):
        raise DiffParseError("hunk header must be a string")
    match = _HEADER_RE.match(line.rstrip("\r\n"))
    if match is None:
        raise DiffParseError(f"malformed hunk header: {line!r}")
    sec = match.group("sec")
    if sec and not sec.startswith(" "):
        raise DiffParseError(f"malformed hunk header: {line!r}")
    oc = 1 if match.group("oc") is None else int(match.group("oc"))
    nc = 1 if match.group("nc") is None else int(match.group("nc"))
    os_, ns = int(match.group("os")), int(match.group("ns"))
    if os_ == 0 and oc != 0:
        raise DiffParseError(f"old start 0 requires count 0: {line!r}")
    if ns == 0 and nc != 0:
        raise DiffParseError(f"new start 0 requires count 0: {line!r}")
    return HunkHeader(os_, oc, ns, nc, sec.strip())


def validate_hunk_lines(header: HunkHeader, lines: list[str] | tuple[str, ...]) -> None:
    """Check body lines match the header's old/new counts."""
    old = new = 0
    for line in lines:
        tag = line[:1]
        if tag == " " or line == "":
            old += 1
            new += 1
        elif tag == "-":
            old += 1
        elif tag == "+":
            new += 1
        elif tag == "\\":
            continue
        else:
            raise DiffParseError(f"invalid hunk line: {line!r}")
    if old != header.old_count or new != header.new_count:
        raise DiffParseError(
            f"line count mismatch: header -{header.old_count} +{header.new_count}, "
            f"body -{old} +{new}"
        )


def _strip_path(raw: str) -> str:
    return raw.split("\t", 1)[0].strip()


def parse_diff(text: str) -> tuple[FileDiff, ...]:
    """Parse a unified diff into files and validated hunks."""
    if not isinstance(text, str):
        raise DiffParseError("diff must be a string")
    lines = text.splitlines()
    files: list[FileDiff] = []
    old_path: str | None = None
    new_path: str | None = None
    hunks: list[Hunk] = []

    def flush() -> None:
        nonlocal old_path, new_path, hunks
        if old_path is not None and new_path is not None:
            files.append(FileDiff(old_path, new_path, tuple(hunks)))
        elif hunks:
            raise DiffParseError("hunk without file header")
        old_path = new_path = None
        hunks = []

    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("diff "):
            flush()
        elif line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            if old_path is not None:
                flush()
            old_path = _strip_path(line[4:])
            new_path = _strip_path(lines[i + 1][4:])
            i += 1
        elif line.startswith("@@"):
            if old_path is None:
                raise DiffParseError("hunk without file header")
            header = parse_hunk_header(line)
            body: list[str] = []
            old = new = 0
            i += 1
            while i < len(lines) and (
                old < header.old_count or new < header.new_count
                or lines[i].startswith("\\")
            ):
                cur = lines[i]
                tag = cur[:1]
                if tag in (" ", "") :
                    old += 1
                    new += 1
                elif tag == "-":
                    old += 1
                elif tag == "+":
                    new += 1
                elif tag != "\\":
                    break
                body.append(cur)
                i += 1
            validate_hunk_lines(header, body)
            hunks.append(Hunk(header, tuple(body)))
            continue
        i += 1
    flush()
    return tuple(files)
