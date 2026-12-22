"""Deterministic per-file line statistics for unified git diffs.

``count_diff_line_stats`` parses ``git diff`` output and returns one
:class:`FileLineStats` per changed file, sorted by path, with added/deleted
line counts and rename information.  Malformed input raises
:class:`DiffParseError`; unrecognised lines are never silently skipped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_DIFF_GIT_PREFIX = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -\d+(?:,(?P<old>\d+))? \+\d+(?:,(?P<new>\d+))? @@(?: .*)?$")
_META_PREFIXES = (
    "index ",
    "old mode ",
    "new mode ",
    "deleted file mode ",
    "new file mode ",
    "similarity index ",
    "dissimilarity index ",
    "Binary files ",
)
_ESCAPES = {
    "a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, "\\": 92, '"': 34,
}


class DiffParseError(ValueError):
    """Raised when the diff text is malformed."""


@dataclass(frozen=True)
class FileLineStats:
    """Line statistics for one file."""

    path: str
    added: int
    deleted: int
    renamed: bool = False
    old_path: str | None = None


@dataclass(frozen=True)
class DiffLineStats:
    """Aggregate statistics: sorted per-file entries and totals."""

    files: tuple[FileLineStats, ...]
    added: int
    deleted: int
    renamed: int


@dataclass
class _Section:
    header: str
    old: str | None = None
    new: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    added: int = 0
    deleted: int = 0
    binary_patch: bool = False


def _unquote(raw: str) -> str:
    if not raw.startswith('"'):
        return raw
    if len(raw) < 2 or not raw.endswith('"'):
        raise DiffParseError(f"unterminated quoted path: {raw}")
    body = raw[1:-1]
    out = bytearray()
    i = 0
    while i < len(body):
        ch = body[i]
        if ch == '"':
            raise DiffParseError(f"unescaped quote in path: {raw}")
        if ch != "\\":
            out += ch.encode("utf-8")
            i += 1
            continue
        i += 1
        if i >= len(body):
            raise DiffParseError(f"dangling escape in path: {raw}")
        nxt = body[i]
        if nxt in _ESCAPES:
            out.append(_ESCAPES[nxt])
            i += 1
        elif nxt in "01234567":
            digits = body[i : i + 3]
            if not re.fullmatch(r"[0-7]{3}", digits) or int(digits, 8) > 255:
                raise DiffParseError(f"bad octal escape in path: {raw}")
            out.append(int(digits, 8))
            i += 3
        else:
            raise DiffParseError(f"unknown escape in path: {raw}")
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DiffParseError(f"path is not valid UTF-8: {raw}") from exc


def _strip_prefix(path: str) -> str:
    if path[:2] in ("a/", "b/"):
        path = path[2:]
    if not path:
        raise DiffParseError("empty path")
    return path


def _file_marker(rest: str) -> str | None:
    """Parse the value of a ``---``/``+++`` line; None for /dev/null."""
    rest = rest.split("\t", 1)[0] if not rest.startswith('"') else rest
    if not rest:
        raise DiffParseError("empty file path in header")
    path = _unquote(rest)
    if path == _DEV_NULL:
        return None
    return _strip_prefix(path)


def _header_path(rest: str) -> str:
    """Best-effort path from a ``diff --git`` header (used when no markers)."""
    if rest.startswith('"') or '" ' in rest:
        # Quoted forms: split into two tokens.
        tokens: list[str] = []
        i = 0
        while i < len(rest):
            if rest[i] == '"':
                j = i + 1
                while j < len(rest) and rest[j] != '"':
                    j += 2 if rest[j] == "\\" else 1
                if j >= len(rest):
                    raise DiffParseError(f"malformed diff header: {rest}")
                tokens.append(_unquote(rest[i : j + 1]))
                i = j + 1
            elif rest[i] == " ":
                i += 1
            else:
                j = rest.find(" ", i)
                j = len(rest) if j < 0 else j
                tokens.append(rest[i:j])
                i = j
        if len(tokens) != 2:
            raise DiffParseError(f"malformed diff header: {rest}")
        return _strip_prefix(tokens[1])
    if not rest.startswith("a/"):
        raise DiffParseError(f"malformed diff header: {rest}")
    half = (len(rest) - 5) // 2
    if half < 1 or len(rest) != 2 * half + 5 or rest[2 + half : 5 + half] != " b/":
        raise DiffParseError(f"malformed diff header: {rest}")
    if rest[2 : 2 + half] != rest[5 + half :]:
        raise DiffParseError(f"cannot determine path from header: {rest}")
    return rest[5 + half :]


def _finish(section: _Section) -> FileLineStats:
    if section.rename_from is not None or section.rename_to is not None:
        if section.rename_from is None or section.rename_to is None:
            raise DiffParseError(f"incomplete rename metadata: {section.header}")
        return FileLineStats(
            section.rename_to, section.added, section.deleted, True, section.rename_from
        )
    if section.new is not None:
        path = section.new
    elif section.old is not None:
        path = section.old
    else:
        path = _header_path(section.header)
    return FileLineStats(path, section.added, section.deleted)


def count_diff_line_stats(diff_text: str) -> DiffLineStats:
    """Parse ``diff_text`` and return deterministic per-file statistics.

    Files are sorted by path (then old path).  Repeated sections for the same
    path are reported separately.  Raises :class:`TypeError` for non-string
    input and :class:`DiffParseError` for malformed diffs.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    results: list[FileLineStats] = []
    section: _Section | None = None
    old_left = new_left = 0

    def close() -> None:
        if old_left or new_left:
            raise DiffParseError("truncated hunk")
        if section is not None:
            results.append(_finish(section))

    for number, line in enumerate(diff_text.splitlines(), start=1):
        if old_left or new_left:
            if line.startswith("\\"):
                continue
            if section is None:
                raise DiffParseError(f"line {number}: hunk outside file")
            if line.startswith("+"):
                if new_left == 0:
                    raise DiffParseError(f"line {number}: hunk overflow")
                new_left -= 1
                section.added += 1
            elif line.startswith("-"):
                if old_left == 0:
                    raise DiffParseError(f"line {number}: hunk overflow")
                old_left -= 1
                section.deleted += 1
            elif line == "" or line.startswith(" "):
                if old_left == 0 or new_left == 0:
                    raise DiffParseError(f"line {number}: hunk overflow")
                old_left -= 1
                new_left -= 1
            else:
                raise DiffParseError(f"line {number}: unexpected line in hunk")
            continue

        if line.startswith(_DIFF_GIT_PREFIX):
            close()
            section = _Section(header=line[len(_DIFF_GIT_PREFIX) :])
            if not section.header:
                raise DiffParseError(f"line {number}: empty diff header")
            continue
        if section is None:
            if line.strip() == "":
                continue
            raise DiffParseError(f"line {number}: content before first diff header")
        if line.startswith("\\"):
            continue
        if section.binary_patch:
            continue
        if line == "GIT binary patch":
            section.binary_patch = True
        elif line.startswith("--- "):
            section.old = _file_marker(line[4:])
        elif line.startswith("+++ "):
            section.new = _file_marker(line[4:])
        elif line.startswith("rename from "):
            section.rename_from = _strip_rename(line[12:])
        elif line.startswith("rename to "):
            section.rename_to = _strip_rename(line[10:])
        elif line.startswith(_META_PREFIXES):
            pass
        elif line.startswith("@@"):
            match = _HUNK_RE.match(line)
            if match is None:
                raise DiffParseError(f"line {number}: malformed hunk header")
            old_left = int(match.group("old") or 1)
            new_left = int(match.group("new") or 1)
        elif line.strip() == "":
            continue
        else:
            raise DiffParseError(f"line {number}: unrecognised line: {line}")
    close()

    if diff_text.strip() and not results:
        raise DiffParseError("no file sections found")

    results.sort(key=lambda s: (s.path, s.old_path or ""))
    files = tuple(results)
    return DiffLineStats(
        files=files,
        added=sum(f.added for f in files),
        deleted=sum(f.deleted for f in files),
        renamed=sum(1 for f in files if f.renamed),
    )


def _strip_rename(raw: str) -> str:
    if not raw:
        raise DiffParseError("empty rename path")
    return _unquote(raw)


def format_diff_line_stats(stats: DiffLineStats) -> str:
    """Render ``stats`` as stable text, one line per file plus a total."""
    lines = []
    for f in stats.files:
        name = f"{f.old_path} -> {f.path}" if f.renamed else f.path
        lines.append(f"+{f.added} -{f.deleted} {name}")
    lines.append(
        f"total: {len(stats.files)} files, +{stats.added} -{stats.deleted}, "
        f"{stats.renamed} renamed"
    )
    return "\n".join(lines) + "\n"
