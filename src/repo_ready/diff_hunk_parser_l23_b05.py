"""Fail-closed parser for git and plain unified diffs.

:func:`parse_diff` returns one :class:`FileChange` per file section, in diff
order.  It reads ``diff --git`` sections (mode changes, additions, deletions,
renames, copies, ``Binary files`` notices and ``GIT binary patch`` data,
C-style quoted paths) and plain ``---``/``+++`` unified diffs.  A copy is
reported as ``added`` with ``old_path`` naming its source.  A plain diff whose
two names differ is reported as ``renamed``.

Paths that are absolute or contain a ``..`` segment (with ``/`` or ``\\`` as
separator) raise :class:`PathTraversalError`.  Every other malformed input
raises :class:`DiffParseError`.

Deliberate limits:

* The input must be the diff alone.  Commit messages, mail signatures,
  ``diff -r`` command lines and ``Only in`` notices are rejected.
* Combined (merge) diffs, ``diff --cc`` and ``@@@`` hunks, are rejected.
* The only path prefixes removed are git's default ``a/`` and ``b/``.  Custom
  and mnemonic prefixes are kept as part of the path.
* Paths with empty or ``.`` segments are rejected as malformed.
* Non-UTF-8 bytes in quoted paths are kept with ``surrogateescape``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "DiffParseError",
    "FileChange",
    "Hunk",
    "LineRange",
    "PathTraversalError",
    "STATUSES",
    "parse_diff",
    "validate_path",
]

STATUSES = ("added", "modified", "deleted", "renamed")

_DEV_NULL = "/dev/null"
_GIT = "diff --git "
_HUNK_RE = re.compile(
    r"@@ -([0-9]{1,10})(?:,([0-9]{1,10}))? \+([0-9]{1,10})(?:,([0-9]{1,10}))? @@(?: .*)?",
    re.DOTALL,
)
_MODE_RE = re.compile(r"[0-7]{6}")
_MODE_LINE_RE = re.compile(r"(old mode|new mode|new file mode|deleted file mode) ([0-7]{6})")
_INDEX_RE = re.compile(r"index [0-9a-f]+\.\.[0-9a-f]+(?: [0-7]{6})?")
_SIMILARITY_RE = re.compile(r"(?:dis)?similarity index (?:100|[1-9]?[0-9])%")
_BINARY_BLOCK_RE = re.compile(r"(?:literal|delta) [0-9]+")
_BINARY_DATA_RE = re.compile(r"[A-Za-z][0-9A-Za-z!#$%&()*+\-;<=>?@^_`{|}~]+")
_ESCAPES = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, "\\": 92, '"': 34}


class DiffParseError(ValueError):
    """Raised when diff text or a diff record is malformed."""


class PathTraversalError(ValueError):
    """Raised for an absolute path or a path with a ``..`` segment."""


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a safe repository-relative file path.

    Raises ``TypeError`` for a non-string, :class:`PathTraversalError` for an
    absolute or ``..`` path and :class:`DiffParseError` for an empty path, a
    NUL byte, or an empty or ``.`` segment.
    """
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    if not path:
        raise DiffParseError("path must be non-empty")
    if path.startswith(("/", "\\")) or re.match(r"[A-Za-z]:[\\/]", path):
        raise PathTraversalError(f"absolute path is not allowed: {path!r}")
    if ".." in re.split(r"[\\/]", path):
        raise PathTraversalError(f"'..' segment is not allowed: {path!r}")
    if "\0" in path or any(part in ("", ".") for part in path.split("/")):
        raise DiffParseError(f"malformed path: {path!r}")
    return path


def _check_int(value: object, name: str, minimum: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int")
    if value < minimum:
        raise DiffParseError(f"{name} must be at least {minimum}")


@dataclass(frozen=True)
class LineRange:
    """An inclusive range of 1-based line numbers."""

    start: int
    end: int

    def __post_init__(self) -> None:
        _check_int(self.start, "start", 1)
        _check_int(self.end, "end", self.start)


@dataclass(frozen=True)
class Hunk:
    """One hunk: its header numbers and the exact changed line ranges.

    ``removed`` uses old-file line numbers and ``added`` new-file numbers.
    Both may be empty.
    """

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    removed: tuple[LineRange, ...] = ()
    added: tuple[LineRange, ...] = ()

    def __post_init__(self) -> None:
        for name in ("old_start", "old_count", "new_start", "new_count"):
            _check_int(getattr(self, name), name, 0)
        if self.old_count == 0 and self.new_count == 0:
            raise DiffParseError("hunk covers no lines")
        for start, count, ranges in (
            (self.old_start, self.old_count, self.removed),
            (self.new_start, self.new_count, self.added),
        ):
            if count and not start:
                raise DiffParseError("a non-empty hunk side must start at line 1 or later")
            if not isinstance(ranges, tuple) or not all(isinstance(r, LineRange) for r in ranges):
                raise TypeError("hunk ranges must be a tuple of LineRange")
            next_free = start
            for line_range in ranges:
                if line_range.start < next_free or line_range.end >= start + count:
                    raise DiffParseError("line range is unordered or outside its hunk")
                next_free = line_range.end + 1


@dataclass(frozen=True)
class FileChange:
    """One changed file.

    ``path`` is the new path, or the removed path for a deletion.  ``old_path``
    is the source of a rename or copy and ``None`` otherwise.  ``hunks`` is
    empty for binary, mode-only and content-free changes.
    """

    status: str
    path: str
    old_path: str | None = None
    hunks: tuple[Hunk, ...] = ()
    binary: bool = False
    old_mode: str | None = None
    new_mode: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.status, str):
            raise TypeError("status must be a string")
        if self.status not in STATUSES:
            raise DiffParseError(f"unknown status {self.status!r}")
        validate_path(self.path)
        if self.old_path is not None:
            validate_path(self.old_path)
            if self.status not in ("added", "renamed") or self.old_path == self.path:
                raise DiffParseError("old_path is only valid for a rename or copy to a new path")
        elif self.status == "renamed":
            raise DiffParseError("a rename requires old_path")
        if not isinstance(self.hunks, tuple) or not all(isinstance(h, Hunk) for h in self.hunks):
            raise TypeError("hunks must be a tuple of Hunk")
        if not isinstance(self.binary, bool):
            raise TypeError("binary must be a bool")
        if self.binary and self.hunks:
            raise DiffParseError("a binary change cannot have text hunks")
        for mode in (self.old_mode, self.new_mode):
            if mode is not None and not isinstance(mode, str):
                raise TypeError("mode must be a string or None")
            if mode is not None and not _MODE_RE.fullmatch(mode):
                raise DiffParseError(f"malformed file mode {mode!r}")

    @property
    def added_ranges(self) -> tuple[LineRange, ...]:
        """New-file line ranges added by all hunks."""
        return tuple(r for hunk in self.hunks for r in hunk.added)

    @property
    def removed_ranges(self) -> tuple[LineRange, ...]:
        """Old-file line ranges removed by all hunks."""
        return tuple(r for hunk in self.hunks for r in hunk.removed)


def parse_diff(diff_text: str) -> tuple[FileChange, ...]:
    """Parse ``diff_text`` into file changes, in diff order.

    Empty text is accepted and yields ``()``, because an unchanged tree gives an
    empty diff.  Raises ``TypeError`` for a non-string,
    :class:`PathTraversalError` for an unsafe path and :class:`DiffParseError`
    for any other malformed input.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")
    lines = diff_text.split("\n")
    if lines[-1] == "":
        lines.pop()
    changes: list[FileChange] = []
    index = 0
    while index < len(lines):
        line = _line(lines, index)
        if line.startswith(_GIT):
            change, index = _parse_git_section(lines, index)
        elif line.startswith(("--- ", "Binary files ")):
            change, index = _parse_plain_section(lines, index)
        else:
            raise DiffParseError(f"unexpected line {index + 1}: {line!r}")
        changes.append(change)
    return tuple(changes)


def _line(lines: list[str], index: int) -> str:
    """Return header line ``index`` without a CRLF remainder, or ``""`` past the end."""
    return lines[index].removesuffix("\r") if index < len(lines) else ""


def _unquote(text: str) -> tuple[str, str]:
    """Decode the C-style quoted string opening ``text``; return it and the rest."""
    out = bytearray()
    index = 1
    try:
        while index < len(text):
            char = text[index]
            if char == '"':
                return out.decode("utf-8", "surrogateescape"), text[index + 1 :]
            if char != "\\":
                out += char.encode("utf-8", "surrogateescape")
                index += 1
                continue
            escape = text[index + 1 : index + 2]
            octal = text[index + 1 : index + 4]
            if escape in _ESCAPES:
                out.append(_ESCAPES[escape])
                index += 2
            elif re.fullmatch(r"[0-3][0-7]{2}", octal):
                out.append(int(octal, 8))
                index += 4
            else:
                raise DiffParseError(f"invalid escape in quoted path: {text!r}")
    except UnicodeEncodeError as error:
        raise DiffParseError(f"unencodable quoted path: {text!r}") from error
    raise DiffParseError(f"unterminated quoted path: {text!r}")


def _token(text: str) -> str:
    """Decode a path that fills ``text``, quoted or bare."""
    if not text.startswith('"'):
        return text
    value, rest = _unquote(text)
    if rest:
        raise DiffParseError(f"unexpected text after quoted path: {text!r}")
    return value


def _is_prefixed(old: str | None, new: str | None) -> bool:
    return (old is None or old.startswith("a/")) and (new is None or new.startswith("b/"))


def _clean(raw: str, prefixed: bool) -> str:
    return validate_path(raw[2:] if prefixed else raw)


def _marker_path(line: str, marker: str) -> str | None:
    """Return the raw path of a ``---``/``+++`` line; ``None`` for ``/dev/null``."""
    if not line.startswith(marker):
        raise DiffParseError(f"expected {marker!r} line, got {line!r}")
    text = line[len(marker) :]
    if text.startswith('"'):
        path, rest = _unquote(text)
        if rest and not rest.startswith("\t"):
            raise DiffParseError(f"unexpected text after quoted path: {line!r}")
    else:
        path = text.split("\t", 1)[0]
    return None if path == _DEV_NULL else path


def _split_git_header(rest: str) -> tuple[str, str] | None:
    """Split the two names of a ``diff --git`` line; ``None`` if ambiguous."""
    if rest.startswith('"'):
        first, tail = _unquote(rest)
        if not tail.startswith(" "):
            raise DiffParseError(f"malformed diff --git header: {rest!r}")
        return first, _token(tail[1:])
    if rest.endswith('"') and ' "' in rest:
        first, _, tail = rest.partition(' "')
        return first, _token('"' + tail)
    pairs = [(rest[:i], rest[i + 1 :]) for i, char in enumerate(rest) if char == " "]
    pairs = [(a, b) for a, b in pairs if a and b]
    if not pairs:
        raise DiffParseError(f"malformed diff --git header: {rest!r}")
    same = [(a, b) for a, b in pairs if a == b or (_is_prefixed(a, b) and a[2:] == b[2:])]
    for candidates in (same, [p for p in pairs if _is_prefixed(*p)], pairs):
        if len(candidates) == 1:
            return candidates[0]
    return None


def _binary_names(line: str, header: tuple[str, str] | None) -> tuple[str | None, str | None]:
    """Return the raw names in a ``Binary files X and Y differ`` line."""
    if not line.endswith(" differ"):
        raise DiffParseError(f"malformed binary notice: {line!r}")
    body = line[len("Binary files ") : -len(" differ")]
    pairs = [
        (body[: m.start()], body[m.end() :]) for m in re.finditer(r"(?= and ) and ", body)
    ]
    if len(pairs) > 1 and header is not None:
        pairs = [
            (a, b)
            for a, b in pairs
            if _token(a) in (header[0], _DEV_NULL) and _token(b) in (header[1], _DEV_NULL)
        ]
    if len(pairs) != 1:
        raise DiffParseError(f"ambiguous or malformed binary notice: {line!r}")
    old, new = (_token(side) for side in pairs[0])
    return (None if old == _DEV_NULL else old), (None if new == _DEV_NULL else new)


def _skip_binary_patch(lines: list[str], index: int) -> int:
    """Return the index past the one or two data blocks of a git binary patch."""
    blocks = 0
    while blocks < 2 and _BINARY_BLOCK_RE.fullmatch(_line(lines, index)):
        index += 1
        start = index
        while _BINARY_DATA_RE.fullmatch(_line(lines, index)):
            index += 1
        if index == start or _line(lines, index):
            raise DiffParseError(f"malformed binary patch data at line {index + 1}")
        index += 1
        blocks += 1
    if not blocks:
        raise DiffParseError("GIT binary patch has no data")
    return index


def _to_ranges(numbers: list[int]) -> tuple[LineRange, ...]:
    spans: list[list[int]] = []
    for number in numbers:
        if spans and number == spans[-1][1] + 1:
            spans[-1][1] = number
        else:
            spans.append([number, number])
    return tuple(LineRange(start, end) for start, end in spans)


def _parse_hunks(lines: list[str], index: int) -> tuple[tuple[Hunk, ...], int]:
    """Parse consecutive hunks, checking their line counts and order."""
    hunks: list[Hunk] = []
    old_end = new_end = 1
    while _line(lines, index).startswith("@@"):
        match = _HUNK_RE.fullmatch(_line(lines, index))
        if match is None:
            raise DiffParseError(f"malformed or unsupported hunk header at line {index + 1}")
        old_start, old_count, new_start, new_count = (
            int(group) if group is not None else 1 for group in match.groups()
        )
        # An empty side names the line *before* the change.
        old_first = old_start if old_count else old_start + 1
        new_first = new_start if new_count else new_start + 1
        if old_first < old_end or new_first < new_end:
            raise DiffParseError(f"hunks overlap or are out of order at line {index + 1}")
        old_end, new_end = old_first + old_count, new_first + new_count
        index += 1
        old, new = old_start, new_start
        removed: list[int] = []
        added: list[int] = []
        previous = ""
        while old < old_start + old_count or new < new_start + new_count:
            if index >= len(lines):
                raise DiffParseError("diff ends inside a hunk")
            # A bare empty line is a context line whose trailing space was stripped.
            kind = _line(lines, index)[:1] or " "
            if kind == "-":
                removed.append(old)
                old += 1
            elif kind == "+":
                added.append(new)
                new += 1
            elif kind == " ":
                old += 1
                new += 1
            elif kind != "\\" or previous in ("", "\\"):
                raise DiffParseError(f"unexpected line inside hunk at line {index + 1}")
            if old > old_start + old_count or new > new_start + new_count:
                raise DiffParseError(f"hunk is longer than its header at line {index + 1}")
            previous = kind
            index += 1
        if _line(lines, index).startswith("\\") and previous != "\\":
            index += 1
        hunks.append(
            Hunk(old_start, old_count, new_start, new_count, _to_ranges(removed), _to_ranges(added))
        )
    return tuple(hunks), index


def _check_sides(old: str | None, new: str | None, hunks: tuple[Hunk, ...]) -> None:
    if old is None and new is None:
        raise DiffParseError("both sides of a file are /dev/null")
    if (old is None and any(h.old_count for h in hunks)) or (
        new is None and any(h.new_count for h in hunks)
    ):
        raise DiffParseError("hunk has lines on a side that does not exist")


def _parse_git_section(lines: list[str], index: int) -> tuple[FileChange, int]:
    header = _split_git_header(_line(lines, index)[len(_GIT) :])
    prefixed = header is not None and _is_prefixed(*header)
    if header is not None:
        for raw in header:
            _clean(raw, prefixed)
    index += 1
    meta: dict[str, str] = {}
    while True:
        line = _line(lines, index)
        mode = _MODE_LINE_RE.fullmatch(line)
        move = re.match(r"(rename from|rename to|copy from|copy to) ", line)
        if mode:
            key, value = mode.group(1), mode.group(2)
        elif move:
            key = move.group(1)
            value = validate_path(_token(line[move.end() :]))
        elif _INDEX_RE.fullmatch(line) or _SIMILARITY_RE.fullmatch(line):
            index += 1
            continue
        else:
            break
        if key in meta:
            raise DiffParseError(f"repeated {key!r} line")
        meta[key] = value
        index += 1

    names: tuple[str | None, str | None] | None = None
    hunks: tuple[Hunk, ...] = ()
    binary = False
    if line.startswith("--- "):
        raw_old = _marker_path(line, "--- ")
        raw_new = _marker_path(_line(lines, index + 1), "+++ ")
        hunks, index = _parse_hunks(lines, index + 2)
        if not hunks:
            raise DiffParseError("file headers are not followed by a hunk")
        names = (raw_old, raw_new)
    elif line.startswith("Binary files "):
        names = _binary_names(line, header)
        binary, index = True, index + 1
    elif line == "GIT binary patch":
        binary, index = True, _skip_binary_patch(lines, index + 1)

    renamed = "rename from" in meta or "rename to" in meta
    copied = "copy from" in meta or "copy to" in meta
    added = "new file mode" in meta
    deleted = "deleted file mode" in meta
    if renamed + copied + added + deleted > 1:
        raise DiffParseError("conflicting extended headers")
    if ("old mode" in meta) != ("new mode" in meta):
        raise DiffParseError("old mode and new mode must appear together")

    if names is not None:
        strip = prefixed if header is not None else _is_prefixed(*names)
        old, new = (None if raw is None else _clean(raw, strip) for raw in names)
        _check_sides(old, new, hunks)
        added, deleted = added or old is None, deleted or new is None
        if (added and old is not None) or (deleted and new is not None):
            raise DiffParseError("/dev/null markers contradict the extended headers")
    else:
        old = new = None

    old_path = None
    if renamed or copied:
        verb = "rename" if renamed else "copy"
        source, target = meta.get(f"{verb} from"), meta.get(f"{verb} to")
        if source is None or target is None:
            raise DiffParseError(f"incomplete {verb} headers")
        if names is not None and (old, new) != (source, target):
            raise DiffParseError(f"file headers contradict the {verb} headers")
        status = "renamed" if renamed else "added"
        path, old_path = target, source
    else:
        if not (binary or hunks or added or deleted or "old mode" in meta):
            raise DiffParseError("diff --git section describes no change")
        if names is None:
            if header is None:
                raise DiffParseError("cannot determine the path from the diff --git header")
            old, new = (_clean(raw, prefixed) for raw in header)
        if old is not None and new is not None and old != new:
            raise DiffParseError("paths differ without rename or copy headers")
        status = "added" if added else "deleted" if deleted else "modified"
        path = old if deleted else new

    # The header must agree with the names taken from the rest of the section.
    if header is not None:
        for raw, name in zip(header, (old_path or path, path)):
            if name not in (raw, raw[2:] if prefixed else raw):
                raise DiffParseError(f"diff --git header contradicts path {name!r}")

    change = FileChange(
        status,
        path,
        old_path,
        hunks,
        binary,
        meta.get("old mode") or meta.get("deleted file mode"),
        meta.get("new mode") or meta.get("new file mode"),
    )
    return change, index


def _parse_plain_section(lines: list[str], index: int) -> tuple[FileChange, int]:
    line = _line(lines, index)
    hunks: tuple[Hunk, ...] = ()
    binary = line.startswith("Binary files ")
    if binary:
        names = _binary_names(line, None)
        index += 1
    else:
        names = (_marker_path(line, "--- "), _marker_path(_line(lines, index + 1), "+++ "))
        hunks, index = _parse_hunks(lines, index + 2)
        if not hunks:
            raise DiffParseError("file headers are not followed by a hunk")
    strip = _is_prefixed(*names)
    old, new = (None if raw is None else _clean(raw, strip) for raw in names)
    _check_sides(old, new, hunks)
    if old is None:
        return FileChange("added", new, None, hunks, binary), index
    if new is None:
        return FileChange("deleted", old, None, hunks, binary), index
    if old != new:
        return FileChange("renamed", new, old, hunks, binary), index
    return FileChange("modified", new, None, hunks, binary), index
