"""Per-file statistics for unified git diffs (variant d28c-194).

``git_patch_stat`` parses a unified diff as emitted by ``git diff`` /
``git format-patch`` and reports, for every file section:

- its status: ``added``, ``deleted``, ``modified``, ``renamed`` or ``copied``;
- the old and new repository-relative POSIX paths (renames and copies carry
  both; the ``path`` field is always the destination, or the old path for a
  deletion);
- the number of added and deleted lines, counted from the hunk bodies using
  the hunk-header line counts (so ``+++``/``---`` look-alikes inside a hunk
  are never miscounted);
- whether the file is binary.

``disallowed_paths`` checks every path a patch touches (both sides of a rename
or copy) against an allowlist of exact file paths and ``dir/`` prefixes.

Malformed input raises ``ValueError`` (or ``TypeError`` for wrong argument
types).  Results are deterministic: files are sorted by ``(path, old_path,
status)`` and every collection is a tuple.  Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "FileStat",
    "PatchStat",
    "STATUSES",
    "disallowed_paths",
    "git_patch_stat",
]

STATUSES = ("added", "deleted", "modified", "renamed", "copied")

_DIFF_GIT = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(
    r"^@@ -(?P<os>\d+)(?:,(?P<oc>\d+))? \+(?P<ns>\d+)(?:,(?P<nc>\d+))? @@(?: .*)?$"
)
_BINARY_RE = re.compile(r"^Binary files .* and .* differ$")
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
# Metadata lines that may appear between a "diff --git" header and its hunks.
_META_PREFIXES = (
    "index ",
    "old mode ",
    "new mode ",
    "similarity index ",
    "dissimilarity index ",
)


@dataclass(frozen=True)
class FileStat:
    """Statistics for one file section of a diff."""

    path: str
    old_path: str | None
    status: str
    additions: int
    deletions: int
    hunks: int
    binary: bool

    def touched_paths(self) -> tuple[str, ...]:
        """Every repository path this section reads or writes."""
        if self.old_path is None or self.old_path == self.path:
            return (self.path,)
        return (self.path, self.old_path)


@dataclass(frozen=True)
class PatchStat:
    """Aggregate statistics for a whole diff."""

    files: tuple[FileStat, ...]
    additions: int
    deletions: int

    @property
    def paths(self) -> tuple[str, ...]:
        """Sorted destination paths of all files."""
        return tuple(file.path for file in self.files)


@dataclass
class _Section:
    header_old: str | None = None
    header_new: str | None = None
    old_path: str | None = None
    new_path: str | None = None
    old_seen: bool = False
    new_seen: bool = False
    old_devnull: bool = False
    new_devnull: bool = False
    new_file: bool = False
    deleted_file: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    binary: bool = False
    additions: int = 0
    deletions: int = 0
    hunks: int = 0


def git_patch_stat(diff_text: str) -> PatchStat:
    """Parse a unified git diff and return per-file statistics.

    Raises ``TypeError`` if ``diff_text`` is not a string and ``ValueError``
    for malformed diffs: unknown lines outside hunks, hunks that do not match
    their header counts, unsupported combined-diff hunks, unsafe paths
    (absolute, empty, or containing ``.``/``..`` components), or two sections
    with the same destination path.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a str")

    sections: list[_Section] = []
    current: _Section | None = None
    lines = diff_text.split("\n")
    index = 0
    while index < len(lines):
        line = lines[index]
        lineno = index + 1

        if line.startswith(_DIFF_GIT):
            header_old, header_new = _parse_git_header(line[len(_DIFF_GIT) :], lineno)
            current = _Section(header_old=header_old, header_new=header_new)
            sections.append(current)
            index += 1
            continue

        if line.startswith("@@"):
            if current is None:
                raise ValueError(f"line {lineno}: hunk before any file header")
            match = _HUNK_RE.match(line)
            if match is None:
                raise ValueError(f"line {lineno}: unsupported or malformed hunk header")
            index = _consume_hunk(lines, index, match, current)
            continue

        if line.startswith("--- "):
            if current is None or current.old_seen:
                current = _Section()
                sections.append(current)
            current.old_seen = True
            current.old_devnull, current.old_path = _parse_side(line[4:], "a/", lineno)
            index += 1
            continue

        if line.startswith("+++ "):
            if current is None or not current.old_seen or current.new_seen:
                raise ValueError(f"line {lineno}: '+++' without preceding '---'")
            current.new_seen = True
            current.new_devnull, current.new_path = _parse_side(line[4:], "b/", lineno)
            index += 1
            continue

        if current is None:
            if line.strip() == "":
                index += 1
                continue
            raise ValueError(f"line {lineno}: content before any file header")

        if line == "":
            index += 1
            continue
        if line.startswith("new file mode "):
            current.new_file = True
        elif line.startswith("deleted file mode "):
            current.deleted_file = True
        elif line.startswith("rename from "):
            current.rename_from = _parse_path_value(line[len("rename from ") :], lineno)
        elif line.startswith("rename to "):
            current.rename_to = _parse_path_value(line[len("rename to ") :], lineno)
        elif line.startswith("copy from "):
            current.copy_from = _parse_path_value(line[len("copy from ") :], lineno)
        elif line.startswith("copy to "):
            current.copy_to = _parse_path_value(line[len("copy to ") :], lineno)
        elif _BINARY_RE.match(line):
            current.binary = True
        elif line.startswith("GIT binary patch"):
            current.binary = True
            index = _skip_binary_body(lines, index + 1)
            continue
        elif line.startswith(_META_PREFIXES):
            pass
        else:
            raise ValueError(f"line {lineno}: unrecognized diff line")
        index += 1

    files = [_finalize(section) for section in sections]
    _check_unique_paths(files)
    files.sort(key=lambda f: (f.path, f.old_path or "", f.status))
    return PatchStat(
        files=tuple(files),
        additions=sum(f.additions for f in files),
        deletions=sum(f.deletions for f in files),
    )


def disallowed_paths(patch: PatchStat, allowlist: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted paths touched by ``patch`` that ``allowlist`` rejects.

    Each allowlist entry is either an exact repository-relative file path or a
    directory prefix ending in ``/`` that admits everything beneath it.  Both
    sides of renames and copies are checked.  An empty allowlist rejects every
    touched path.
    """
    if not isinstance(patch, PatchStat):
        raise TypeError("patch must be a PatchStat")
    if isinstance(allowlist, (str, bytes)) or not isinstance(allowlist, Iterable):
        raise TypeError("allowlist must be an iterable of path strings")

    exact: set[str] = set()
    prefixes: list[str] = []
    for entry in allowlist:
        if not isinstance(entry, str):
            raise TypeError("allowlist entries must be str")
        if entry.endswith("/"):
            _validate_relpath(entry[:-1], "allowlist entry")
            prefixes.append(entry)
        else:
            _validate_relpath(entry, "allowlist entry")
            exact.add(entry)

    rejected: set[str] = set()
    for file in patch.files:
        for path in file.touched_paths():
            if path in exact or any(path.startswith(prefix) for prefix in prefixes):
                continue
            rejected.add(path)
    return tuple(sorted(rejected))


# ---------------------------------------------------------------------------
# helpers


def _consume_hunk(lines: list[str], index: int, match: re.Match[str], section: _Section) -> int:
    old_left = int(match.group("oc")) if match.group("oc") is not None else 1
    new_left = int(match.group("nc")) if match.group("nc") is not None else 1
    lineno = index + 1
    index += 1
    adds = dels = 0
    while old_left > 0 or new_left > 0:
        if index >= len(lines):
            raise ValueError(f"line {lineno}: hunk truncated before its header counts were met")
        line = lines[index]
        if line.startswith("\\"):
            index += 1
            continue
        if line.startswith("+"):
            if new_left == 0:
                raise ValueError(f"line {index + 1}: more added lines than hunk header allows")
            adds += 1
            new_left -= 1
        elif line.startswith("-"):
            if old_left == 0:
                raise ValueError(f"line {index + 1}: more removed lines than hunk header allows")
            dels += 1
            old_left -= 1
        elif line.startswith(" ") or line == "":
            if old_left == 0 or new_left == 0:
                raise ValueError(f"line {index + 1}: more context lines than hunk header allows")
            old_left -= 1
            new_left -= 1
        else:
            raise ValueError(f"line {index + 1}: unexpected line inside hunk")
        index += 1
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    section.additions += adds
    section.deletions += dels
    section.hunks += 1
    return index


def _skip_binary_body(lines: list[str], index: int) -> int:
    while index < len(lines) and not lines[index].startswith(_DIFF_GIT):
        index += 1
    return index


def _finalize(section: _Section) -> FileStat:
    if section.deleted_file or section.new_devnull:
        status = "deleted"
        old = section.old_path or section.header_old
        new = None
        if old is None:
            raise ValueError("deleted file section has no path")
        path, old_path = old, None
    elif section.new_file or section.old_devnull:
        status = "added"
        new = section.new_path or section.header_new
        if new is None:
            raise ValueError("added file section has no path")
        path, old_path = new, None
    elif section.rename_from is not None or section.rename_to is not None:
        status = "renamed"
        path, old_path = _pair(section.rename_to, section.rename_from, section, "rename")
    elif section.copy_from is not None or section.copy_to is not None:
        status = "copied"
        path, old_path = _pair(section.copy_to, section.copy_from, section, "copy")
    else:
        status = "modified"
        old = section.old_path or section.header_old
        new = section.new_path or section.header_new
        if old is None or new is None:
            raise ValueError("modified file section has no path")
        if old != new:
            raise ValueError(f"modified file section changes path {old!r} -> {new!r}")
        path, old_path = new, None
    return FileStat(
        path=path,
        old_path=old_path,
        status=status,
        additions=section.additions,
        deletions=section.deletions,
        hunks=section.hunks,
        binary=section.binary,
    )


def _pair(new: str | None, old: str | None, section: _Section, kind: str) -> tuple[str, str]:
    if new is None or old is None:
        raise ValueError(f"{kind} section must name both source and destination")
    return new, old


def _check_unique_paths(files: list[FileStat]) -> None:
    seen: set[str] = set()
    for file in files:
        if file.path in seen:
            raise ValueError(f"duplicate file section for path {file.path!r}")
        seen.add(file.path)


def _parse_git_header(rest: str, lineno: int) -> tuple[str | None, str | None]:
    if rest.startswith('"'):
        a_raw, end = _unquote(rest, 0, lineno)
        if end >= len(rest) or rest[end] != " ":
            raise ValueError(f"line {lineno}: malformed 'diff --git' header")
        b_raw = _read_header_token(rest[end + 1 :], lineno)
    else:
        candidates = [
            i
            for i, ch in enumerate(rest)
            if ch == " " and rest[:i].startswith("a/") and rest[i + 1 :].startswith("b/")
        ]
        if not candidates:
            raise ValueError(f"line {lineno}: malformed 'diff --git' header")
        matching = [i for i in candidates if rest[:i][2:] == rest[i + 1 :][2:]]
        if len(matching) == 1:
            split = matching[0]
        elif len(candidates) == 1:
            split = candidates[0]
        else:
            raise ValueError(f"line {lineno}: ambiguous 'diff --git' header")
        a_raw, b_raw = rest[:split], rest[split + 1 :]
    if not a_raw.startswith("a/") or not b_raw.startswith("b/"):
        raise ValueError(f"line {lineno}: 'diff --git' paths must start with a/ and b/")
    old = _validate_relpath(a_raw[2:], "path", lineno)
    new = _validate_relpath(b_raw[2:], "path", lineno)
    return old, new


def _read_header_token(text: str, lineno: int) -> str:
    if text.startswith('"'):
        value, end = _unquote(text, 0, lineno)
        if end != len(text):
            raise ValueError(f"line {lineno}: trailing data after quoted path")
        return value
    return text


def _parse_side(value: str, prefix: str, lineno: int) -> tuple[bool, str | None]:
    if value.endswith("\t"):
        value = value[:-1]
    if value == _DEV_NULL:
        return True, None
    path = _parse_path_value(value, lineno)
    if not path.startswith(prefix):
        raise ValueError(f"line {lineno}: file header path must start with {prefix}")
    return False, _validate_relpath(path[len(prefix) :], "path", lineno)


def _parse_path_value(value: str, lineno: int) -> str:
    if value.startswith('"'):
        decoded, end = _unquote(value, 0, lineno)
        if end != len(value):
            raise ValueError(f"line {lineno}: trailing data after quoted path")
        value = decoded
    return _validate_relpath(value, "path", lineno)


def _unquote(text: str, start: int, lineno: int) -> tuple[str, int]:
    """Decode a C-style quoted path starting at ``text[start]``."""
    if text[start : start + 1] != '"':
        raise ValueError(f"line {lineno}: expected quoted path")
    out = bytearray()
    i = start + 1
    while i < len(text):
        ch = text[i]
        if ch == '"':
            try:
                return out.decode("utf-8"), i + 1
            except UnicodeDecodeError as exc:
                raise ValueError(f"line {lineno}: quoted path is not valid UTF-8") from exc
        if ch == "\\":
            nxt = text[i + 1 : i + 2]
            if nxt in _ESCAPES:
                out.append(_ESCAPES[nxt])
                i += 2
                continue
            octal = text[i + 1 : i + 4]
            if len(octal) == 3 and all(c in "01234567" for c in octal):
                value = int(octal, 8)
                if value > 0xFF:
                    raise ValueError(f"line {lineno}: invalid octal escape in quoted path")
                out.append(value)
                i += 4
                continue
            raise ValueError(f"line {lineno}: invalid escape in quoted path")
        out.extend(ch.encode("utf-8"))
        i += 1
    raise ValueError(f"line {lineno}: unterminated quoted path")


def _validate_relpath(path: str, label: str, lineno: int | None = None) -> str:
    where = f"line {lineno}: " if lineno is not None else ""
    if not isinstance(path, str):
        raise TypeError(f"{label} must be a str")
    if path == "" or "\x00" in path or "\n" in path:
        raise ValueError(f"{where}{label} is empty or contains control characters")
    if path.startswith("/"):
        raise ValueError(f"{where}{label} must be relative: {path!r}")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"{where}{label} has an empty, '.' or '..' component: {path!r}")
    return path
