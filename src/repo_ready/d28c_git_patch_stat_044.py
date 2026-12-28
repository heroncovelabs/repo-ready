"""Per-file statistics for unified git diffs (variant d28c-044).

Stdlib-only.  ``parse_patch_stats`` reads the unified diff emitted by
``git diff`` and returns one :class:`FileStat` per file, sorted by
``(path, old_path)``.  Each entry carries the number of added and deleted
lines counted from the hunk bodies (hunk header counts are verified against
the body), the change status (``added``, ``deleted``, ``modified``,
``renamed`` or ``copied``) and, for renames and copies, the old path.

``check_allowlist`` reports which changed paths fall outside a set of
fnmatch-style allowlist patterns.

Malformed input raises :class:`PatchParseError` (a ``ValueError``).  Wrong
argument types raise ``TypeError``; empty or otherwise unusable pattern
values raise ``ValueError``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Literal

__all__ = [
    "FileStat",
    "PatchParseError",
    "Status",
    "check_allowlist",
    "parse_patch_stats",
]

Status = Literal["added", "deleted", "modified", "renamed", "copied"]
_STATUSES: tuple[str, ...] = ("added", "deleted", "modified", "renamed", "copied")

_DEV_NULL = "/dev/null"
_DIFF_PREFIX = "diff --git "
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


class PatchParseError(ValueError):
    """Raised when a diff is malformed or contains an unusable path."""


@dataclass(frozen=True)
class FileStat:
    """Change statistics for one file in a diff.

    ``path`` is the post-change path (the pre-change path for deletions).
    ``old_path`` is set only for renames and copies.  ``binary`` is true when
    git reported no textual hunks for the file.
    """

    path: str
    status: Status
    additions: int
    deletions: int
    old_path: str | None = None
    binary: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path:
            raise TypeError("FileStat.path must be a non-empty str")
        if self.status not in _STATUSES:
            raise ValueError(f"FileStat.status must be one of {_STATUSES}, not {self.status!r}")
        for name in ("additions", "deletions"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"FileStat.{name} must be int, not {type(value).__name__}")
            if value < 0:
                raise ValueError(f"FileStat.{name} must be >= 0")
        if self.old_path is not None and not isinstance(self.old_path, str):
            raise TypeError("FileStat.old_path must be str or None")
        if type(self.binary) is not bool:
            raise TypeError("FileStat.binary must be bool")


@dataclass
class _Section:
    """Accumulator for one ``diff --git`` section."""

    header_a: str
    header_b: str
    status: Literal["added", "deleted"] | None = None
    old_path: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    minus: str | None = None
    plus: str | None = None
    minus_null: bool = False
    plus_null: bool = False
    additions: int = 0
    deletions: int = 0
    binary: bool = False
    hunks: int = 0


def _check_text(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def _safe_path(raw: str, where: str) -> str:
    """Validate a repository-relative path taken from a diff."""
    if not raw or "\x00" in raw or "\n" in raw:
        raise PatchParseError(f"{where}: invalid path {raw!r}")
    normalized = raw.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        raise PatchParseError(f"{where}: path must be repository-relative: {raw!r}")
    parts = normalized.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise PatchParseError(f"{where}: unsafe path segment in {raw!r}")
    return normalized


def _unquote_c(token: str, where: str) -> tuple[str, str]:
    """Parse a C-quoted token at the start of ``token``.

    Returns ``(value, rest)``.  Octal escapes are decoded as UTF-8 bytes, as
    git emits them for non-ASCII names.
    """
    if not token.startswith('"'):
        raise PatchParseError(f"{where}: expected quoted path")
    out = bytearray()
    i = 1
    while i < len(token):
        ch = token[i]
        if ch == '"':
            try:
                return out.decode("utf-8"), token[i + 1 :]
            except UnicodeDecodeError as exc:
                raise PatchParseError(f"{where}: quoted path is not UTF-8") from exc
        if ch == "\\":
            i += 1
            if i >= len(token):
                break
            esc = token[i]
            if esc in _C_ESCAPES:
                out.append(_C_ESCAPES[esc])
            elif esc in "01234567" and i + 2 < len(token) and all(c in "01234567" for c in token[i : i + 3]):
                out.append(int(token[i : i + 3], 8) & 0xFF)
                i += 2
            else:
                raise PatchParseError(f"{where}: bad escape in quoted path")
        else:
            out.extend(ch.encode("utf-8"))
        i += 1
    raise PatchParseError(f"{where}: unterminated quoted path")


def _split_header(rest: str, where: str) -> tuple[str, str]:
    """Split the text after ``diff --git `` into the two raw path tokens."""
    if rest.startswith('"'):
        a, tail = _unquote_c(rest, where)
        if not tail.startswith(" "):
            raise PatchParseError(f"{where}: malformed diff header")
        b_token = tail[1:]
        b = _unquote_c(b_token, where)[0] if b_token.startswith('"') else b_token
        return a, b
    candidates = []
    start = 0
    while True:
        idx = rest.find(" b/", start)
        if idx < 0:
            break
        candidates.append(idx)
        start = idx + 1
    if not rest.startswith("a/") or not candidates:
        raise PatchParseError(f"{where}: malformed diff header")
    for idx in candidates:
        if rest[2:idx] == rest[idx + 3 :]:
            return rest[2:idx], rest[idx + 3 :]
    idx = candidates[0]
    return rest[2:idx], rest[idx + 3 :]


def _strip_side(token: str, prefix: str, where: str) -> str | None:
    """Return the path for a ``---``/``+++`` token, or ``None`` for /dev/null."""
    token = token.split("\t", 1)[0]
    if token.startswith('"'):
        value, tail = _unquote_c(token, where)
        if tail:
            raise PatchParseError(f"{where}: trailing data after quoted path")
        token = value
    if token == _DEV_NULL:
        return None
    if not token.startswith(prefix):
        raise PatchParseError(f"{where}: expected {prefix!r} prefix")
    return token[len(prefix) :]


def _split_lines(text: str) -> list[str]:
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [line[:-1] if line.endswith("\r") else line for line in lines]


def _finish(section: _Section, where: str) -> FileStat:
    """Turn an accumulated section into a FileStat, validating its paths."""
    a = _safe_path(section.header_a, where)
    b = _safe_path(section.header_b, where)
    if section.rename_from is not None or section.rename_to is not None:
        if section.rename_from is None or section.rename_to is None:
            raise PatchParseError(f"{where}: incomplete rename metadata")
        old = _safe_path(section.rename_from, where)
        new = _safe_path(section.rename_to, where)
        status: Status = "renamed"
    elif section.copy_from is not None or section.copy_to is not None:
        if section.copy_from is None or section.copy_to is None:
            raise PatchParseError(f"{where}: incomplete copy metadata")
        old = _safe_path(section.copy_from, where)
        new = _safe_path(section.copy_to, where)
        status = "copied"
    else:
        old = a
        new = b
        status = "modified"
    if section.minus is not None:
        old = _safe_path(section.minus, where)
    if section.plus is not None:
        new = _safe_path(section.plus, where)
    if section.minus_null or section.status == "added":
        status = "added"
    if section.plus_null or section.status == "deleted":
        status = "deleted"
    if status in ("added", "deleted") and section.minus_null and section.plus_null:
        raise PatchParseError(f"{where}: both sides are /dev/null")
    if status == "added":
        old_path = None
        path = new
    elif status == "deleted":
        old_path = None
        path = old
    else:
        path = new
        old_path = old if old != new else None
    if status in ("renamed", "copied") and old_path is None:
        raise PatchParseError(f"{where}: rename or copy with identical paths")
    return FileStat(
        path=path,
        status=status,
        additions=section.additions,
        deletions=section.deletions,
        old_path=old_path,
        binary=section.binary,
    )


def parse_patch_stats(diff: str) -> list[FileStat]:
    """Parse a unified git diff into sorted per-file statistics.

    Returns an empty list for an empty or whitespace-only diff.  Raises
    :class:`PatchParseError` for malformed headers, hunks whose line counts do
    not match their ``@@`` header, unexpected lines, unsafe paths, or two
    sections that produce the same ``(path, old_path)`` pair.
    """
    text = _check_text("diff", diff)
    if not text.strip():
        return []
    lines = _split_lines(text)
    stats: list[FileStat] = []
    seen: set[tuple[str, str | None]] = set()
    section: _Section | None = None
    section_no = 0

    def close() -> None:
        nonlocal section
        if section is None:
            return
        stat = _finish(section, f"section {section_no}")
        key = (stat.path, stat.old_path)
        if key in seen:
            raise PatchParseError(f"duplicate file entry for {stat.path!r}")
        seen.add(key)
        stats.append(stat)
        section = None

    i = 0
    while i < len(lines):
        line = lines[i]
        where = f"line {i + 1}"
        if line.startswith(_DIFF_PREFIX):
            close()
            section_no += 1
            a, b = _split_header(line[len(_DIFF_PREFIX) :], where)
            section = _Section(header_a=a, header_b=b)
            i += 1
            continue
        if not line.strip():
            i += 1
            continue
        if section is None:
            raise PatchParseError(f"{where}: content before first diff header")
        if line.startswith("\\") and section.hunks:
            # "\ No newline at end of file" after the last hunk line.
            i += 1
            continue
        if line.startswith("@@"):
            m = _HUNK_RE.match(line)
            if m is None:
                raise PatchParseError(f"{where}: malformed hunk header")
            old_left = int(m.group(2)) if m.group(2) is not None else 1
            new_left = int(m.group(4)) if m.group(4) is not None else 1
            section.hunks += 1
            i += 1
            while old_left > 0 or new_left > 0:
                if i >= len(lines):
                    raise PatchParseError(f"{where}: hunk ends before its header counts")
                body = lines[i]
                tag = body[:1]
                if body.startswith("\\"):
                    i += 1
                    continue
                if tag == " " or body == "":
                    old_left -= 1
                    new_left -= 1
                elif tag == "-":
                    old_left -= 1
                    section.deletions += 1
                elif tag == "+":
                    new_left -= 1
                    section.additions += 1
                else:
                    raise PatchParseError(f"line {i + 1}: unexpected hunk line {body[:20]!r}")
                if old_left < 0 or new_left < 0:
                    raise PatchParseError(f"line {i + 1}: hunk has more lines than its header")
                i += 1
            continue
        if line.startswith("--- "):
            if section.hunks or section.minus is not None or section.minus_null:
                raise PatchParseError(f"{where}: unexpected '---' line")
            value = _strip_side(line[4:], "a/", where)
            if value is None:
                section.minus_null = True
            else:
                section.minus = value
            i += 1
            continue
        if line.startswith("+++ "):
            if section.hunks or section.plus is not None or section.plus_null:
                raise PatchParseError(f"{where}: unexpected '+++' line")
            value = _strip_side(line[4:], "b/", where)
            if value is None:
                section.plus_null = True
            else:
                section.plus = value
            i += 1
            continue
        if line.startswith("new file mode"):
            section.status = "added"
        elif line.startswith("deleted file mode"):
            section.status = "deleted"
        elif line.startswith("rename from "):
            section.rename_from = _unquote_path(line[len("rename from ") :], where)
        elif line.startswith("rename to "):
            section.rename_to = _unquote_path(line[len("rename to ") :], where)
        elif line.startswith("copy from "):
            section.copy_from = _unquote_path(line[len("copy from ") :], where)
        elif line.startswith("copy to "):
            section.copy_to = _unquote_path(line[len("copy to ") :], where)
        elif line.startswith("Binary files ") or line == "GIT binary patch":
            section.binary = True
            if line == "GIT binary patch":
                # Skip the encoded payload up to the next section header.
                i += 1
                while i < len(lines) and not lines[i].startswith(_DIFF_PREFIX):
                    i += 1
                continue
        elif not _is_known_metadata(line):
            raise PatchParseError(f"{where}: unexpected line {line[:40]!r}")
        i += 1
    close()
    stats.sort(key=lambda s: (s.path, s.old_path or ""))
    return stats


def _unquote_path(value: str, where: str) -> str:
    if value.startswith('"'):
        decoded, tail = _unquote_c(value, where)
        if tail:
            raise PatchParseError(f"{where}: trailing data after quoted path")
        return decoded
    return value


_METADATA_PREFIXES: tuple[str, ...] = (
    "old mode ",
    "new mode ",
    "similarity index ",
    "dissimilarity index ",
    "index ",
)


def _is_known_metadata(line: str) -> bool:
    return line.startswith(_METADATA_PREFIXES)


def check_allowlist(stats: object, patterns: object) -> list[str]:
    """Return the changed paths that match none of ``patterns``.

    ``stats`` is a sequence of :class:`FileStat`.  For renames and copies both
    the old and the new path are checked.  ``patterns`` is a sequence of
    non-empty fnmatch-style strings (``*`` also matches ``/``).  Results are
    sorted and de-duplicated.
    """
    if not isinstance(stats, (list, tuple)):
        raise TypeError(f"stats must be a list or tuple, not {type(stats).__name__}")
    if not isinstance(patterns, (list, tuple)):
        raise TypeError(f"patterns must be a list or tuple, not {type(patterns).__name__}")
    compiled: list[str] = []
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise TypeError(f"pattern must be str, not {type(pattern).__name__}")
        if not pattern.strip() or "\x00" in pattern:
            raise ValueError(f"invalid allowlist pattern: {pattern!r}")
        compiled.append(pattern.replace("\\", "/"))
    disallowed: set[str] = set()
    for stat in stats:
        if not isinstance(stat, FileStat):
            raise TypeError(f"stats entries must be FileStat, not {type(stat).__name__}")
        candidates = [stat.path] + ([stat.old_path] if stat.old_path is not None else [])
        for candidate in candidates:
            if not any(fnmatchcase(candidate, pattern) for pattern in compiled):
                disallowed.add(candidate)
    return sorted(disallowed)
