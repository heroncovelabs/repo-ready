"""Per-file statistics for unified git diffs (variant d28c-034).

``parse_patch`` reads the text emitted by ``git diff`` and returns a
:class:`PatchStat` holding one :class:`FileStat` per file section, sorted by
``(path, old_path)``.  Each file reports its additions and deletions (counted
from the hunk bodies, which are validated against the hunk headers), its
status (``added``, ``deleted``, ``modified``, ``renamed``, ``copied``), and its
rename/copy source.

``is_path_allowed`` / ``disallowed_paths`` / ``check_allowlist`` test the
affected paths against an allowlist.  An allowlist entry is either a glob
pattern matched with :func:`fnmatch.fnmatchcase` against the whole POSIX path
(``*`` also matches ``/``), or a directory prefix ending in ``/``.  An empty
allowlist allows nothing.

The module is standard-library only.  Malformed input raises
:class:`PatchParseError`; wrong argument types raise :class:`TypeError`.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

__all__ = [
    "DisallowedPathError",
    "FileStat",
    "PatchError",
    "PatchParseError",
    "PatchStat",
    "check_allowlist",
    "disallowed_paths",
    "is_path_allowed",
    "parse_patch",
]

STATUSES = ("added", "deleted", "modified", "renamed", "copied")

_DEV_NULL = "/dev/null"
_UNSET = object()
_HUNK_RE = re.compile(
    r"^@@ -(?P<os>\d{1,18})(?:,(?P<oc>\d{1,18}))? "
    r"\+(?P<ns>\d{1,18})(?:,(?P<nc>\d{1,18}))? @@(?: .*)?$"
)
_SIMILARITY_RE = re.compile(r"^(?:dis)?similarity index (?P<pct>\d{1,3})%$")
_ESCAPES = {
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
_IGNORED_EXTENDED = (
    "index ",
    "old mode ",
    "new mode ",
    "dissimilarity index ",
)


class PatchError(ValueError):
    """Base class for errors raised by this module."""


class PatchParseError(PatchError):
    """The patch text is malformed or internally inconsistent."""


class DisallowedPathError(PatchError):
    """One or more paths are outside the allowlist."""

    def __init__(self, paths: tuple[str, ...]) -> None:
        self.paths = paths
        super().__init__("paths outside allowlist: " + ", ".join(paths))


@dataclass(frozen=True, slots=True)
class FileStat:
    """Statistics for one file touched by a patch.

    ``path`` is the post-image path (the pre-image path for deletions).
    ``old_path`` is the pre-image path, ``None`` for added files.
    """

    path: str
    old_path: str | None
    status: str
    additions: int
    deletions: int
    binary: bool = False
    similarity: int | None = None

    def __post_init__(self) -> None:
        if type(self.path) is not str or not self.path:
            raise PatchError("path must be a non-empty str")
        if self.old_path is not None and (
            type(self.old_path) is not str or not self.old_path
        ):
            raise PatchError("old_path must be None or a non-empty str")
        if type(self.status) is not str or self.status not in STATUSES:
            raise PatchError(f"unknown status: {self.status!r}")
        if (self.old_path is None) != (self.status == "added"):
            raise PatchError("old_path must be None exactly for added files")
        for name in ("additions", "deletions"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise PatchError(f"{name} must be a non-negative int")
        if type(self.binary) is not bool:
            raise PatchError("binary must be a bool")
        if self.similarity is not None and (
            type(self.similarity) is not int or not 0 <= self.similarity <= 100
        ):
            raise PatchError("similarity must be None or an int in 0..100")

    @property
    def is_rename(self) -> bool:
        return self.status == "renamed"

    @property
    def paths(self) -> tuple[str, ...]:
        """Every path this entry touches (old and new, without duplicates)."""
        if self.old_path is None or self.old_path == self.path:
            return (self.path,)
        return (self.old_path, self.path)


@dataclass(frozen=True, slots=True)
class PatchStat:
    """Parsed patch: files sorted by ``(path, old_path)``."""

    files: tuple[FileStat, ...] = field(default=())

    def __post_init__(self) -> None:
        if type(self.files) is not tuple or not all(
            type(f) is FileStat for f in self.files
        ):
            raise PatchError("files must be a tuple of FileStat")

    @property
    def file_count(self) -> int:
        return len(self.files)

    @property
    def total_additions(self) -> int:
        return sum(f.additions for f in self.files)

    @property
    def total_deletions(self) -> int:
        return sum(f.deletions for f in self.files)


@dataclass(slots=True)
class _Section:
    header_a: str | None = None
    header_b: str | None = None
    minus: object = _UNSET  # _UNSET, None for /dev/null, or the path
    plus: object = _UNSET
    has_file_lines: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    binary: bool = False
    similarity: int | None = None
    additions: int = 0
    deletions: int = 0
    hunks: int = 0


def _fail(message: str, line_no: int) -> PatchParseError:
    return PatchParseError(f"line {line_no}: {message}")


def _check_path(path: str) -> str:
    """Return ``path`` if it is a safe repository-relative POSIX path."""
    if not path or "\x00" in path:
        raise PatchParseError(f"invalid path: {path!r}")
    if path.startswith("/"):
        raise PatchParseError(f"absolute path not allowed: {path!r}")
    for segment in path.split("/"):
        if segment in ("", ".", ".."):
            raise PatchParseError(f"unsafe path segment in {path!r}")
    return path


def _unquote(value: str, line_no: int) -> tuple[str, str]:
    """Decode a C-style quoted path at the start of ``value``.

    Returns ``(decoded, remainder)``.
    """
    out = bytearray()
    i = 1
    while i < len(value):
        ch = value[i]
        if ch == '"':
            try:
                return out.decode("utf-8"), value[i + 1 :]
            except UnicodeDecodeError as exc:
                raise _fail("quoted path is not valid UTF-8", line_no) from exc
        if ch == "\\":
            i += 1
            if i >= len(value):
                break
            esc = value[i]
            if esc in _ESCAPES:
                out.append(_ESCAPES[esc])
            elif esc in "01234567":
                digits = value[i : i + 3]
                if len(digits) != 3 or any(d not in "01234567" for d in digits):
                    raise _fail("invalid octal escape in quoted path", line_no)
                code = int(digits, 8)
                if code > 0xFF:
                    raise _fail("octal escape out of range", line_no)
                out.append(code)
                i += 2
            else:
                raise _fail(f"unknown escape \\{esc} in quoted path", line_no)
        else:
            out.extend(ch.encode("utf-8"))
        i += 1
    raise _fail("unterminated quoted path", line_no)


def _header_paths(rest: str, line_no: int) -> tuple[str, str]:
    """Parse the ``a/<old> b/<new>`` part of a ``diff --git`` line."""
    if rest.startswith('"'):
        first, remainder = _unquote(rest, line_no)
        if not remainder.startswith(" "):
            raise _fail("malformed diff --git header", line_no)
        rest_b = remainder[1:]
        if rest_b.startswith('"'):
            second, tail = _unquote(rest_b, line_no)
            if tail:
                raise _fail("malformed diff --git header", line_no)
        else:
            second = rest_b
        if not first.startswith("a/") or not second.startswith("b/"):
            raise _fail("malformed diff --git header", line_no)
        return first[2:], second[2:]
    if not rest.startswith("a/"):
        raise _fail("malformed diff --git header", line_no)
    # Unquoted paths may contain spaces; prefer the split where both sides match.
    splits = [m.start() for m in re.finditer(" b/", rest)]
    if not splits:
        raise _fail("malformed diff --git header", line_no)
    chosen = splits[0]
    for pos in splits:
        if rest[2:pos] == rest[pos + 3 :]:
            chosen = pos
            break
    return rest[2:chosen], rest[chosen + 3 :]


def _file_marker_path(value: str, prefix: str, line_no: int) -> str | None:
    """Parse the path of a ``---``/``+++`` line; ``None`` for /dev/null."""
    if value.startswith('"'):
        value, tail = _unquote(value, line_no)
        if tail.strip():
            raise _fail("unexpected text after quoted path", line_no)
    else:
        value = value.split("\t", 1)[0]
    if value == _DEV_NULL:
        return None
    if not value.startswith(prefix):
        raise _fail(f"expected {prefix!r} prefix on file header", line_no)
    try:
        return _check_path(value[len(prefix) :])
    except PatchParseError as exc:
        raise _fail(str(exc), line_no) from exc


def _plain_path(value: str, line_no: int) -> str:
    """Parse a ``rename from``/``copy to`` style path (no a/ or b/ prefix)."""
    if value.startswith('"'):
        path, tail = _unquote(value, line_no)
        if tail:
            raise _fail("unexpected text after quoted path", line_no)
    else:
        path = value
    try:
        return _check_path(path)
    except PatchParseError as exc:
        raise _fail(str(exc), line_no) from exc


def _to_int(text: str | None, default: int = 1) -> int:
    return default if text is None else int(text)


def _finish(section: _Section, line_no: int) -> FileStat:
    """Turn a completed section into a :class:`FileStat`."""
    if section.header_a is None or section.header_b is None:
        raise _fail("file section has no diff --git header", line_no)
    if section.binary and section.hunks:
        raise _fail("binary file section contains hunks", line_no)

    if section.has_file_lines:
        if section.minus is _UNSET or section.plus is _UNSET:
            raise _fail("file section has only one ---/+++ line", line_no)
        old, new = section.minus, section.plus
        if old is None and new is None:
            raise _fail("file section has no path", line_no)
    else:
        old = section.header_a
        new = section.header_b
        if section.new_file:
            old = None
        if section.deleted_file:
            new = None

    if section.rename_from is not None or section.rename_to is not None:
        if section.rename_from is None or section.rename_to is None:
            raise _fail("rename needs both 'from' and 'to' lines", line_no)
        old, new = section.rename_from, section.rename_to
        status = "renamed"
    elif section.copy_from is not None or section.copy_to is not None:
        if section.copy_from is None or section.copy_to is None:
            raise _fail("copy needs both 'from' and 'to' lines", line_no)
        old, new = section.copy_from, section.copy_to
        status = "copied"
    elif old is None:
        status = "added"
    elif new is None:
        status = "deleted"
    else:
        if old != new:
            raise _fail("modified file has differing old and new paths", line_no)
        status = "modified"

    if status == "added" and section.deleted_file:
        raise _fail("file marked both new and deleted", line_no)
    if status == "deleted" and section.new_file:
        raise _fail("file marked both new and deleted", line_no)

    path = new if new is not None else old
    if path is None:
        raise _fail("file section has no path", line_no)
    return FileStat(
        path=path,
        old_path=old if status != "added" else None,
        status=status,
        additions=section.additions,
        deletions=section.deletions,
        binary=section.binary,
        similarity=section.similarity,
    )


def _parse_hunk(
    header: re.Match[str], lines: list[str], index: int, section: _Section
) -> int:
    """Consume one hunk body starting at ``lines[index]``; return next index."""
    old_left = _to_int(header.group("oc"))
    new_left = _to_int(header.group("nc"))
    start = index
    while old_left > 0 or new_left > 0:
        if index >= len(lines):
            raise _fail("hunk ends before its header counts are satisfied", start)
        line = lines[index]
        marker = line[:1]
        if marker == "+":
            if new_left == 0:
                raise _fail("more added lines than hunk header allows", index + 1)
            new_left -= 1
            section.additions += 1
        elif marker == "-":
            if old_left == 0:
                raise _fail("more deleted lines than hunk header allows", index + 1)
            old_left -= 1
            section.deletions += 1
        elif marker in (" ", ""):
            if old_left == 0 or new_left == 0:
                raise _fail("more context lines than hunk header allows", index + 1)
            old_left -= 1
            new_left -= 1
        elif marker == "\\":
            index += 1
            continue
        else:
            raise _fail("unexpected line inside hunk", index + 1)
        index += 1
    section.hunks += 1
    # Skip "\ No newline at end of file" markers that follow the body.
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    return index


def parse_patch(text: str) -> PatchStat:
    """Parse unified ``git diff`` text into per-file statistics.

    Raises :class:`TypeError` if ``text`` is not a ``str`` and
    :class:`PatchParseError` if the text is malformed.
    """
    if type(text) is not str:
        raise TypeError(f"patch must be str, not {type(text).__name__}")

    lines = text.split("\n")
    files: list[FileStat] = []
    seen: set[tuple[str, str | None]] = set()
    section: _Section | None = None
    binary_payload = False

    def close(line_no: int) -> None:
        nonlocal section
        if section is None:
            return
        stat = _finish(section, line_no)
        key = (stat.path, stat.old_path)
        if key in seen:
            raise _fail(f"duplicate file entry for {stat.path!r}", line_no)
        seen.add(key)
        files.append(stat)
        section = None

    index = 0
    while index < len(lines):
        line = lines[index]
        line_no = index + 1
        index += 1

        if line.startswith("diff --git "):
            close(line_no)
            binary_payload = False
            section = _Section()
            section.header_a, section.header_b = _header_paths(
                line[len("diff --git ") :], line_no
            )
            continue

        if section is None:
            if line.strip() == "":
                continue
            raise _fail("content outside a diff --git section", line_no)

        if binary_payload:
            continue

        if line.startswith("@@"):
            match = _HUNK_RE.match(line)
            if match is None:
                raise _fail("malformed hunk header", line_no)
            if section.binary:
                raise _fail("binary file section contains hunks", line_no)
            index = _parse_hunk(match, lines, index, section)
            continue

        if line.startswith("--- "):
            if section.hunks:
                raise _fail("file header after hunks", line_no)
            section.minus = _file_marker_path(line[4:], "a/", line_no)
            section.has_file_lines = True
            continue
        if line.startswith("+++ "):
            if section.hunks:
                raise _fail("file header after hunks", line_no)
            section.plus = _file_marker_path(line[4:], "b/", line_no)
            section.has_file_lines = True
            continue
        if line.startswith("new file mode "):
            section.new_file = True
            continue
        if line.startswith("deleted file mode "):
            section.deleted_file = True
            continue
        if line.startswith("rename from "):
            section.rename_from = _plain_path(line[len("rename from ") :], line_no)
            continue
        if line.startswith("rename to "):
            section.rename_to = _plain_path(line[len("rename to ") :], line_no)
            continue
        if line.startswith("copy from "):
            section.copy_from = _plain_path(line[len("copy from ") :], line_no)
            continue
        if line.startswith("copy to "):
            section.copy_to = _plain_path(line[len("copy to ") :], line_no)
            continue
        match = _SIMILARITY_RE.match(line)
        if match is not None:
            pct = int(match.group("pct"))
            if pct > 100:
                raise _fail("similarity index above 100", line_no)
            if line.startswith("similarity"):
                section.similarity = pct
            continue
        if line.startswith(_IGNORED_EXTENDED):
            continue
        if line.startswith("Binary files ") and line.endswith(" differ"):
            section.binary = True
            continue
        if line == "GIT binary patch":
            section.binary = True
            binary_payload = True
            continue
        if line.startswith("\\") or line == "":
            continue
        raise _fail(f"unrecognised line in diff section: {line[:40]!r}", line_no)

    close(len(lines))
    files.sort(key=lambda f: (f.path, f.old_path or ""))
    return PatchStat(files=tuple(files))


def _validate_path_arg(path: object) -> str:
    if type(path) is not str:
        raise TypeError(f"path must be str, not {type(path).__name__}")
    try:
        return _check_path(path)
    except PatchParseError as exc:
        raise PatchError(str(exc)) from exc


def _validate_allowlist(allowlist: object) -> tuple[str, ...]:
    if isinstance(allowlist, (str, bytes)) or not isinstance(allowlist, Iterable):
        raise TypeError("allowlist must be a sequence of str patterns")
    patterns: list[str] = []
    for entry in allowlist:
        if type(entry) is not str:
            raise TypeError(f"allowlist entry must be str, not {type(entry).__name__}")
        if not entry or "\x00" in entry or entry.startswith("/"):
            raise PatchError(f"invalid allowlist entry: {entry!r}")
        patterns.append(entry)
    return tuple(patterns)


def _matches(path: str, pattern: str) -> bool:
    if pattern.endswith("/"):
        return path.startswith(pattern)
    return fnmatch.fnmatchcase(path, pattern)


def is_path_allowed(path: str, allowlist: Sequence[str]) -> bool:
    """Return whether ``path`` matches any entry of ``allowlist``."""
    safe = _validate_path_arg(path)
    patterns = _validate_allowlist(allowlist)
    return any(_matches(safe, pattern) for pattern in patterns)


def disallowed_paths(patch: PatchStat, allowlist: Sequence[str]) -> tuple[str, ...]:
    """Return the sorted, unique paths of ``patch`` outside ``allowlist``.

    Both the old and new side of renames and copies are checked.
    """
    if type(patch) is not PatchStat:
        raise TypeError(f"patch must be PatchStat, not {type(patch).__name__}")
    patterns = _validate_allowlist(allowlist)
    bad: set[str] = set()
    for stat in patch.files:
        for path in stat.paths:
            if not any(_matches(path, pattern) for pattern in patterns):
                bad.add(path)
    return tuple(sorted(bad))


def check_allowlist(patch: PatchStat, allowlist: Sequence[str]) -> PatchStat:
    """Return ``patch`` unchanged if every path is allowed, else raise."""
    bad = disallowed_paths(patch, allowlist)
    if bad:
        raise DisallowedPathError(bad)
    return patch
