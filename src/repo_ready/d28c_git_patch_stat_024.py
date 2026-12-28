"""Git patch statistics: per-file additions, deletions, renames and allowlists.

Parses the unified diff emitted by ``git diff`` (``diff --git`` headers,
``---``/``+++`` file headers, ``rename``/``copy`` metadata, C-style quoted
paths, ``/dev/null`` markers and ``@@`` hunks) using only the standard library.

Results are deterministic: files are sorted by ``(path, old_path)``.  Malformed
input raises :class:`PatchError` (a ``ValueError``); wrong argument types raise
``TypeError``.

Allowlist entries are POSIX paths.  An entry ending in ``/`` allows every path
below that directory; any other entry is an :mod:`fnmatch` pattern matched
case-sensitively against the whole path (``*`` may cross ``/``).
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "PatchError",
    "FileStat",
    "PatchStat",
    "parse_patch",
    "check_allowlist",
    "disallowed_paths",
]

STATUSES = frozenset({"added", "deleted", "modified", "renamed", "copied", "mode"})

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?$")
_QUOTE_ESCAPES = {
    "a": 0x07,
    "b": 0x08,
    "t": 0x09,
    "n": 0x0A,
    "v": 0x0B,
    "f": 0x0C,
    "r": 0x0D,
    "\\": 0x5C,
    '"': 0x22,
}
_DEV_NULL = "/dev/null"
_DIFF_PREFIX = "diff --git "


class PatchError(ValueError):
    """Raised when patch text or a record is malformed."""


def _check_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def _check_path(name: str, value: object) -> str:
    """Validate a repository-relative POSIX path (no absolute or escaping paths)."""
    _check_str(name, value)
    if not value:
        raise PatchError(f"{name} must not be empty")
    if "\x00" in value or "\n" in value:
        raise PatchError(f"{name} contains a control character: {value!r}")
    if value.startswith("/") or "\\" in value:
        raise PatchError(f"{name} must be a relative POSIX path: {value!r}")
    if any(part in ("", ".", "..") for part in value.split("/")):
        raise PatchError(f"{name} has an empty, '.' or '..' segment: {value!r}")
    return value


def _check_count(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, not {type(value).__name__}")
    if value < 0:
        raise PatchError(f"{name} must be >= 0, got {value}")
    return value


@dataclass(frozen=True)
class FileStat:
    """Change statistics for one file in a patch.

    ``path`` is the new-side path (the old side for deletions).  ``old_path``
    is set only for renames and copies.
    """

    path: str
    status: str = "modified"
    old_path: str | None = None
    additions: int = 0
    deletions: int = 0
    binary: bool = False

    def __post_init__(self) -> None:
        _check_path("path", self.path)
        if self.status not in STATUSES:
            raise PatchError(f"status must be one of {sorted(STATUSES)}, got {self.status!r}")
        if self.status in ("renamed", "copied"):
            if self.old_path is None:
                raise PatchError(f"{self.status} file requires old_path")
            _check_path("old_path", self.old_path)
        elif self.old_path is not None:
            raise PatchError(f"old_path is only valid for renamed or copied files, not {self.status}")
        _check_count("additions", self.additions)
        _check_count("deletions", self.deletions)
        if not isinstance(self.binary, bool):
            raise TypeError(f"binary must be bool, not {type(self.binary).__name__}")

    @property
    def is_rename(self) -> bool:
        return self.status == "renamed"

    @property
    def sort_key(self) -> tuple[str, str]:
        return (self.path, self.old_path or "")


@dataclass(frozen=True)
class PatchStat:
    """Statistics for a whole patch, with files in deterministic order."""

    files: tuple[FileStat, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.files, tuple):
            raise TypeError("files must be a tuple of FileStat")
        for item in self.files:
            if not isinstance(item, FileStat):
                raise TypeError(f"files must contain FileStat, not {type(item).__name__}")
        ordered = tuple(sorted(self.files, key=lambda f: f.sort_key))
        if ordered != self.files:
            object.__setattr__(self, "files", ordered)

    @property
    def additions(self) -> int:
        return sum(f.additions for f in self.files)

    @property
    def deletions(self) -> int:
        return sum(f.deletions for f in self.files)

    @property
    def paths(self) -> tuple[str, ...]:
        return tuple(f.path for f in self.files)


@dataclass
class _Record:
    """Mutable accumulator for one ``diff --git`` section."""

    a_path: str
    b_path: str
    status: str = "modified"
    old_path: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    minus_path: str | None = None  # from '--- ' (None = /dev/null or absent)
    minus_seen: bool = False
    plus_path: str | None = None  # from '+++ ' (None = /dev/null or absent)
    plus_seen: bool = False
    deleted_marker: bool = False
    added_marker: bool = False
    mode_change: bool = False
    binary: bool = False
    additions: int = 0
    deletions: int = 0
    hunks: int = 0
    old_left: int = 0
    new_left: int = 0


def _unquote(value: str) -> tuple[str, str]:
    """Decode a leading C-style quoted path; return (path, remainder)."""
    out = bytearray()
    i = 1
    while i < len(value):
        ch = value[i]
        if ch == '"':
            return out.decode("utf-8", errors="strict"), value[i + 1 :]
        if ch == "\\":
            i += 1
            if i >= len(value):
                break
            esc = value[i]
            if esc in _QUOTE_ESCAPES:
                out.append(_QUOTE_ESCAPES[esc])
            elif esc in "01234567":
                digits = value[i : i + 3]
                if len(digits) != 3 or any(d not in "01234567" for d in digits):
                    raise PatchError(f"bad octal escape in quoted path: {value!r}")
                code = int(digits, 8)
                if code > 0xFF:
                    raise PatchError(f"octal escape out of range in quoted path: {value!r}")
                out.append(code)
                i += 2
            else:
                raise PatchError(f"unknown escape in quoted path: {value!r}")
        else:
            out.extend(ch.encode("utf-8"))
        i += 1
    raise PatchError(f"unterminated quoted path: {value!r}")


def _split_header_paths(rest: str) -> tuple[str, str]:
    """Split the operand text of a ``diff --git`` line into (a-side, b-side)."""
    if rest.startswith('"'):
        a_raw, after = _unquote(rest)
        if not after.startswith(" "):
            raise PatchError(f"malformed diff header: {rest!r}")
        after = after[1:]
        if after.startswith('"'):
            b_raw, tail = _unquote(after)
        else:
            b_raw, tail = after, ""
        if tail:
            raise PatchError(f"malformed diff header: {rest!r}")
        return a_raw, b_raw
    if not rest.startswith("a/"):
        raise PatchError(f"diff header must start with a/ path: {rest!r}")
    positions = [m.start() for m in re.finditer(" b/", rest)]
    if not positions:
        raise PatchError(f"diff header lacks a b/ path: {rest!r}")
    for pos in positions:
        a_side, b_side = rest[:pos], rest[pos + 1 :]
        if a_side[2:] == b_side[2:]:
            return a_side, b_side
    pos = positions[0]
    return rest[:pos], rest[pos + 1 :]


def _strip_side(text: str, prefix: str) -> str:
    """Strip the a/ or b/ prefix from a header operand, rejecting unprefixed paths."""
    if not text.startswith(prefix):
        raise PatchError(f"expected {prefix!r} prefix in header path: {text!r}")
    return text[len(prefix) :]


def _file_path(raw: str, prefix: str) -> str | None:
    """Parse the operand of a ``---``/``+++`` line; None for /dev/null."""
    if raw.startswith('"'):
        value, tail = _unquote(raw)
        if tail not in ("", "\t"):
            raise PatchError(f"trailing text after quoted path: {raw!r}")
    else:
        value = raw[:-1] if raw.endswith("\t") else raw
    if value == _DEV_NULL:
        return None
    return _check_path("path", _strip_side(value, prefix))


def _plain_path(raw: str) -> str:
    """Parse an unprefixed path from rename/copy metadata lines."""
    if raw.startswith('"'):
        value, tail = _unquote(raw)
        if tail:
            raise PatchError(f"trailing text after quoted path: {raw!r}")
        return _check_path("path", value)
    return _check_path("path", raw)


def _finish(rec: _Record) -> "FileStat":
    if rec.old_left or rec.new_left:
        raise PatchError(f"hunk for {rec.b_path!r} is truncated")
    if rec.minus_seen != rec.plus_seen:
        raise PatchError(f"incomplete ---/+++ header for {rec.b_path!r}")
    if rec.rename_from is not None or rec.rename_to is not None:
        if rec.rename_from is None or rec.rename_to is None:
            raise PatchError("rename metadata must include both 'from' and 'to'")
    if rec.status in ("renamed", "copied"):
        path = rec.rename_to
        old = rec.rename_from
        assert path is not None and old is not None
        return FileStat(path, rec.status, old, rec.additions, rec.deletions, rec.binary)
    if rec.deleted_marker:
        path = rec.a_path if rec.minus_path is None else rec.minus_path
        return FileStat(path, "deleted", None, rec.additions, rec.deletions, rec.binary)
    if rec.added_marker:
        path = rec.plus_path if rec.plus_path is not None else rec.b_path
        return FileStat(path, "added", None, rec.additions, rec.deletions, rec.binary)
    if rec.hunks == 0 and not rec.plus_seen and rec.mode_change:
        return FileStat(rec.b_path, "mode", None, 0, 0, rec.binary)
    if rec.minus_seen and rec.plus_seen:
        path = rec.plus_path if rec.plus_path is not None else rec.b_path
        return FileStat(path, "modified", None, rec.additions, rec.deletions, rec.binary)
    return FileStat(rec.b_path, "modified", None, rec.additions, rec.deletions, rec.binary)


def parse_patch(text: str) -> PatchStat:
    """Parse ``git diff`` output into a :class:`PatchStat`.

    Empty text yields an empty ``PatchStat``.  Raises :class:`PatchError` on
    malformed input and :class:`TypeError` when ``text`` is not a ``str``.
    """
    _check_str("text", text)
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    files: list[FileStat] = []
    rec: _Record | None = None

    def close() -> None:
        nonlocal rec
        if rec is not None:
            files.append(_finish(rec))
            rec = None

    for line in lines:
        if rec is not None and (rec.old_left or rec.new_left):
            if line.startswith("\\"):
                continue
            if line.startswith("-") and rec.old_left > 0:
                rec.old_left -= 1
                rec.deletions += 1
            elif line.startswith("+") and rec.new_left > 0:
                rec.new_left -= 1
                rec.additions += 1
            elif (line.startswith(" ") or line == "") and rec.old_left > 0 and rec.new_left > 0:
                rec.old_left -= 1
                rec.new_left -= 1
            else:
                raise PatchError(f"unexpected hunk line for {rec.b_path!r}: {line!r}")
            continue

        if rec is not None and line.startswith("\\"):
            continue  # "\ No newline at end of file" after a finished hunk
        if line == "":
            continue  # tolerated separator between sections

        if line.startswith(_DIFF_PREFIX):
            close()
            a_raw, b_raw = _split_header_paths(line[len(_DIFF_PREFIX) :])
            rec = _Record(
                a_path=_check_path("path", _strip_side(a_raw, "a/")),
                b_path=_check_path("path", _strip_side(b_raw, "b/")),
            )
            continue

        if rec is None:
            raise PatchError(f"content before any 'diff --git' header: {line!r}")

        if line.startswith("@@"):
            if not rec.minus_seen and not rec.plus_seen and rec.hunks == 0 and not rec.binary:
                # Hunks without ---/+++ headers are not produced by git.
                raise PatchError(f"hunk before ---/+++ headers for {rec.b_path!r}")
            m = _HUNK_RE.match(line)
            if m is None:
                raise PatchError(f"malformed hunk header: {line!r}")
            rec.old_left = int(m.group(2)) if m.group(2) is not None else 1
            rec.new_left = int(m.group(4)) if m.group(4) is not None else 1
            rec.hunks += 1
            continue
        if line.startswith("--- "):
            if rec.hunks or rec.minus_seen:
                raise PatchError(f"unexpected '---' line for {rec.b_path!r}")
            rec.minus_seen = True
            rec.minus_path = _file_path(line[4:], "a/")
            if rec.minus_path is None:
                rec.deleted_marker = False
                rec.added_marker = True
            continue
        if line.startswith("+++ "):
            if rec.plus_seen or not rec.minus_seen:
                raise PatchError(f"unexpected '+++' line for {rec.b_path!r}")
            rec.plus_seen = True
            rec.plus_path = _file_path(line[4:], "b/")
            if rec.plus_path is None:
                rec.deleted_marker = True
            continue
        if line.startswith("rename from "):
            rec.status = "renamed"
            rec.rename_from = _plain_path(line[len("rename from ") :])
            continue
        if line.startswith("rename to "):
            rec.status = "renamed"
            rec.rename_to = _plain_path(line[len("rename to ") :])
            continue
        if line.startswith("copy from "):
            rec.status = "copied"
            rec.rename_from = _plain_path(line[len("copy from ") :])
            continue
        if line.startswith("copy to "):
            rec.status = "copied"
            rec.rename_to = _plain_path(line[len("copy to ") :])
            continue
        if line.startswith("new file mode "):
            rec.added_marker = True
            continue
        if line.startswith("deleted file mode "):
            rec.deleted_marker = True
            continue
        if line.startswith(("old mode ", "new mode ")):
            rec.mode_change = True
            continue
        if line.startswith(("index ", "similarity index ", "dissimilarity index ")):
            continue
        if line.startswith("Binary files ") or line.startswith("GIT binary patch"):
            rec.binary = True
            continue
        if line.startswith("-") or line.startswith("+") or line.startswith(" "):
            raise PatchError(f"hunk content outside a hunk for {rec.b_path!r}: {line!r}")
        raise PatchError(f"unrecognised patch line: {line!r}")

    close()
    return PatchStat(tuple(files))


def _normalise_allowlist(allowlist: object) -> tuple[str, ...]:
    if isinstance(allowlist, (str, bytes)) or not isinstance(allowlist, (list, tuple, set, frozenset)):
        raise TypeError("allowlist must be a list, tuple, set or frozenset of str")
    entries: list[str] = []
    for entry in allowlist:
        _check_str("allowlist entry", entry)
        if not entry or "\x00" in entry or "\n" in entry:
            raise PatchError(f"invalid allowlist entry: {entry!r}")
        entries.append(entry)
    return tuple(sorted(set(entries)))


def _allowed(path: str, entries: tuple[str, ...]) -> bool:
    for entry in entries:
        if entry.endswith("/"):
            if path.startswith(entry):
                return True
        elif fnmatch.fnmatchcase(path, entry):
            return True
    return False


def disallowed_paths(stat: PatchStat, allowlist: Iterable[str]) -> tuple[str, ...]:
    """Return sorted paths touched by ``stat`` that match no allowlist entry.

    For renames and copies both the old and the new path must be allowed.  An
    empty allowlist denies everything.
    """
    if not isinstance(stat, PatchStat):
        raise TypeError(f"stat must be PatchStat, not {type(stat).__name__}")
    entries = _normalise_allowlist(allowlist)
    bad: set[str] = set()
    for item in stat.files:
        for path in (item.path, item.old_path):
            if path is not None and not _allowed(path, entries):
                bad.add(path)
    return tuple(sorted(bad))


def check_allowlist(stat: PatchStat, allowlist: Iterable[str]) -> bool:
    """Return True when every path touched by ``stat`` is allowed."""
    return not disallowed_paths(stat, allowlist)
