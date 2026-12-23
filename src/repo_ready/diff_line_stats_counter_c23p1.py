"""Deterministic per-file line statistics for unified git diffs.

``count_diff_line_stats`` parses a unified diff and returns one
:class:`FileStats` per file, sorted by path, with added/deleted line counts and
rename information.  Malformed input raises :class:`DiffStatsError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(
    r"^@@ -\d+(?:,(?P<old>\d+))? \+\d+(?:,(?P<new>\d+))? @@"
)
_GIT = "diff --git "
_SIMPLE_ESCAPES = {
    "a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13,
    "\\": 92, '"': 34,
}


class DiffStatsError(ValueError):
    """Raised when the diff text is not a well-formed unified diff."""


@dataclass(frozen=True)
class FileStats:
    """Line statistics for one file in a diff."""

    path: str
    added: int
    deleted: int
    renamed: bool = False
    old_path: str | None = None
    status: str = "modified"
    binary: bool = False


@dataclass(frozen=True)
class DiffTotals:
    files: int
    added: int
    deleted: int
    renamed: int


@dataclass
class _Section:
    header: str | None = None
    old: str | None = None
    new: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    copy_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    binary: bool = False
    has_old_hdr: bool = False
    has_new_hdr: bool = False
    hunks: int = 0
    added: int = 0
    deleted: int = 0


def _unquote(raw: str) -> str:
    raw = raw.strip("\r")
    if not raw.startswith('"'):
        return raw
    if len(raw) < 2 or not raw.endswith('"'):
        raise DiffStatsError(f"unterminated quoted path: {raw!r}")
    body = raw[1:-1]
    out = bytearray()
    i = 0
    while i < len(body):
        ch = body[i]
        if ch != "\\":
            out.extend(ch.encode("utf-8"))
            i += 1
            continue
        i += 1
        if i >= len(body):
            raise DiffStatsError(f"bad escape in path: {raw!r}")
        c = body[i]
        if c in _SIMPLE_ESCAPES:
            out.append(_SIMPLE_ESCAPES[c])
            i += 1
        elif c in "01234567":
            digits = body[i:i + 3]
            m = re.match(r"[0-7]{1,3}", digits)
            assert m is not None
            value = int(m.group(0), 8)
            if value > 255:
                raise DiffStatsError(f"bad escape in path: {raw!r}")
            out.append(value)
            i += len(m.group(0))
        else:
            raise DiffStatsError(f"bad escape in path: {raw!r}")
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DiffStatsError(f"path is not valid UTF-8: {raw!r}") from exc


def _strip_prefix(path: str) -> str:
    if path[:2] in ("a/", "b/"):
        return path[2:]
    return path


def _file_header_path(rest: str) -> str | None:
    """Path from a ``---``/``+++`` line; None for /dev/null."""
    rest = rest.rstrip("\r")
    if not rest.startswith('"'):
        rest = rest.split("\t", 1)[0]
    path = _unquote(rest)
    if path == _DEV_NULL:
        return None
    path = _strip_prefix(path)
    if not path:
        raise DiffStatsError("empty path in file header")
    return path


def _git_header_paths(rest: str) -> tuple[str | None, str | None]:
    """Best-effort (old, new) from a ``diff --git`` line."""
    rest = rest.rstrip("\r")
    if rest.startswith('"'):
        end = 1
        while end < len(rest):
            if rest[end] == "\\":
                end += 2
                continue
            if rest[end] == '"':
                break
            end += 1
        if end >= len(rest):
            raise DiffStatsError(f"malformed diff header: {rest!r}")
        left = _unquote(rest[: end + 1])
        right = _unquote(rest[end + 1:].lstrip(" "))
        return _strip_prefix(left), _strip_prefix(right)
    if len(rest) % 2 == 1:
        mid = len(rest) // 2
        if rest[mid] == " " and rest[:mid][2:] == rest[mid + 1:][2:]:
            return _strip_prefix(rest[:mid]), _strip_prefix(rest[mid + 1:])
    idx = rest.rfind(" b/")
    if idx > 0 and rest.startswith("a/"):
        return rest[2:idx], rest[idx + 3:]
    parts = rest.split(" ")
    if len(parts) == 2 and all(parts):
        return _strip_prefix(parts[0]), _strip_prefix(parts[1])
    return None, None


def _finish(sec: _Section) -> FileStats:
    old: str | None
    new: str | None
    if sec.rename_from is not None or sec.rename_to is not None:
        if sec.rename_from is None or sec.rename_to is None:
            raise DiffStatsError("incomplete rename metadata")
        old, new = sec.rename_from, sec.rename_to
    elif sec.copy_to is not None:
        old, new = sec.old, sec.copy_to
    else:
        h_old, h_new = (None, None)
        if sec.header is not None:
            h_old, h_new = _git_header_paths(sec.header)
        old = sec.old if sec.has_old_hdr else h_old
        new = sec.new if sec.has_new_hdr else h_new
        if sec.new_file:
            old = None
        if sec.deleted_file:
            new = None
        if old is None and new is None and not (
            sec.new_file or sec.deleted_file
        ):
            raise DiffStatsError("cannot determine file path")
    renamed = sec.rename_from is not None
    if renamed:
        status = "renamed"
    elif sec.copy_to is not None:
        status = "copied"
    elif sec.new_file or (old is None and new is not None):
        status = "added"
    elif sec.deleted_file or (new is None and old is not None):
        status = "deleted"
    else:
        status = "modified"
    path = new if new is not None else old
    if path is None:
        raise DiffStatsError("cannot determine file path")
    if status == "added":
        old = None
    return FileStats(
        path=path,
        added=sec.added,
        deleted=sec.deleted,
        renamed=renamed,
        old_path=old if (renamed or status == "copied") else None,
        status=status,
        binary=sec.binary,
    )


def count_diff_line_stats(diff_text: str) -> tuple[FileStats, ...]:
    """Parse a unified git diff into per-file stats sorted by path."""
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a str")
    lines = diff_text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    sections: list[_Section] = []
    cur: _Section | None = None
    old_left = new_left = 0
    in_binary_patch = False

    for lineno, line in enumerate(lines, 1):
        if old_left > 0 or new_left > 0:
            body = line.rstrip("\r") if line == "\r" else line
            tag = body[:1]
            assert cur is not None
            if tag == "+" and new_left > 0:
                cur.added += 1
                new_left -= 1
            elif tag == "-" and old_left > 0:
                cur.deleted += 1
                old_left -= 1
            elif (tag == " " or body in ("", "\r")) and old_left > 0 \
                    and new_left > 0:
                old_left -= 1
                new_left -= 1
            elif tag == "\\":
                pass
            else:
                raise DiffStatsError(
                    f"line {lineno}: hunk body shorter than declared"
                )
            continue
        if line.startswith("\\"):
            continue
        if line.startswith(_GIT):
            cur = _Section(header=line[len(_GIT):])
            sections.append(cur)
            in_binary_patch = False
            continue
        if in_binary_patch:
            continue
        if line.startswith("--- ") and (
            cur is None or cur.has_old_hdr or cur.hunks
        ):
            cur = _Section()
            sections.append(cur)
        if line.startswith("--- ") and cur is not None \
                and not cur.has_old_hdr and not cur.hunks:
            cur.old = _file_header_path(line[4:])
            cur.has_old_hdr = True
            continue
        if line.startswith("+++ ") and cur is not None \
                and cur.has_old_hdr and not cur.has_new_hdr:
            cur.new = _file_header_path(line[4:])
            cur.has_new_hdr = True
            continue
        if line.startswith("@@"):
            m = _HUNK_RE.match(line)
            if m is None:
                raise DiffStatsError(f"line {lineno}: malformed hunk header")
            if cur is None or not (cur.has_new_hdr or cur.header):
                raise DiffStatsError(f"line {lineno}: hunk without file")
            cur.hunks += 1
            old_left = int(m.group("old")) if m.group("old") else 1
            new_left = int(m.group("new")) if m.group("new") else 1
            continue
        if cur is None:
            if line.strip() == "":
                continue
            raise DiffStatsError(f"line {lineno}: unexpected content")
        if line.startswith("rename from "):
            cur.rename_from = _unquote(line[12:])
        elif line.startswith("rename to "):
            cur.rename_to = _unquote(line[10:])
        elif line.startswith("copy to "):
            cur.copy_to = _unquote(line[8:])
        elif line.startswith("copy from "):
            cur.old = _unquote(line[10:])
        elif line.startswith("new file mode"):
            cur.new_file = True
        elif line.startswith("deleted file mode"):
            cur.deleted_file = True
        elif line.startswith("Binary files ") and line.endswith(" differ"):
            cur.binary = True
        elif line.startswith("GIT binary patch"):
            cur.binary = True
            in_binary_patch = True

    if old_left > 0 or new_left > 0:
        raise DiffStatsError("diff ends inside a hunk")
    stats = [_finish(s) for s in sections]
    stats.sort(key=lambda s: (s.path, s.old_path or "", s.status))
    return tuple(stats)


def summarize_diff_line_stats(stats: tuple[FileStats, ...]) -> DiffTotals:
    """Aggregate totals across files."""
    return DiffTotals(
        files=len(stats),
        added=sum(s.added for s in stats),
        deleted=sum(s.deleted for s in stats),
        renamed=sum(1 for s in stats if s.renamed),
    )
