"""Deterministic statistics and path allowlist checks for unified Git patches.

Use ``parse_git_patch(text)`` to get a ``PatchStat``. Allowlist entries are
literal repository-relative file paths or directory prefixes ending in '/'.
Both the source and destination of a rename must be allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

class PatchError(ValueError):
    """A malformed or unsupported patch record."""

def _validate_path(path: str) -> None:
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    if (
        not path
        or "\\" in path
        or re.match(r"[A-Za-z]:", path)
        or any(ord(c) < 32 or ord(c) == 127 for c in path)
        or any(part in ("", ".", "..") for part in path.split("/"))
    ):
        raise ValueError("expected a safe repository-relative path")

@dataclass(frozen=True)
class FileStat:
    """One file record. A missing side denotes creation or deletion."""

    old_path: str | None
    new_path: str | None
    additions: int = 0
    deletions: int = 0
    binary: bool = False

    def __post_init__(self) -> None:
        if self.old_path is None and self.new_path is None:
            raise ValueError("at least one file path is required")
        for path in (self.old_path, self.new_path):
            if path is not None:
                _validate_path(path)
        for count in (self.additions, self.deletions):
            if type(count) is not int:
                raise TypeError("line counts must be integers")
            if count < 0:
                raise ValueError("line counts cannot be negative")
        if type(self.binary) is not bool:
            raise TypeError("binary must be a bool")
        if self.binary and (self.additions or self.deletions):
            raise ValueError("binary files cannot have text line counts")

    @property
    def path(self) -> str:
        """Destination path, or the original path for a deletion."""
        if self.new_path is not None:
            return self.new_path
        assert self.old_path is not None
        return self.old_path

    @property
    def renamed(self) -> bool:
        return (
            self.old_path is not None
            and self.new_path is not None
            and self.old_path != self.new_path
        )

@dataclass(frozen=True)
class PatchStat:
    """File records sorted by effective path, then original path."""

    files: tuple[FileStat, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.files, tuple) or not all(
            isinstance(item, FileStat) for item in self.files
        ):
            raise TypeError("files must be a tuple of FileStat instances")
        ordered = tuple(sorted(self.files, key=lambda item: (item.path, item.old_path or "")))
        if len({item.path for item in ordered}) != len(ordered):
            raise ValueError("duplicate file path")
        object.__setattr__(self, "files", ordered)

    @property
    def additions(self) -> int:
        return sum(item.additions for item in self.files)

    @property
    def deletions(self) -> int:
        return sum(item.deletions for item in self.files)

    @property
    def paths(self) -> tuple[str, ...]:
        """All affected paths, including rename sources, without duplicates."""
        return tuple(sorted({
            path
            for item in self.files
            for path in (item.old_path, item.new_path)
            if path is not None
        }))

    def disallowed_paths(self, allowlist: Iterable[str]) -> tuple[str, ...]:
        return check_allowlist(self, allowlist)

def check_allowlist(stat: PatchStat, allowlist: Iterable[str]) -> tuple[str, ...]:
    """Return sorted violations. An empty allowlist permits no paths."""
    if not isinstance(stat, PatchStat):
        raise TypeError("stat must be a PatchStat")
    if isinstance(allowlist, (str, bytes, bytearray)):
        raise TypeError("allowlist must be an iterable of path strings")
    exact: set[str] = set()
    directories: list[str] = []
    for entry in allowlist:
        if not isinstance(entry, str):
            raise TypeError("allowlist entries must be strings")
        if entry.endswith("/"):
            _validate_path(entry[:-1])
            directories.append(entry)
        else:
            _validate_path(entry)
            exact.add(entry)
    prefixes = tuple(directories)
    return tuple(path for path in stat.paths if path not in exact and not path.startswith(prefixes))

_ESCAPES = {
    '"': b'"', "\\": b"\\", "a": b"\a", "b": b"\b", "t": b"\t",
    "n": b"\n", "v": b"\v", "f": b"\f", "r": b"\r",
}

def _quoted(text: str) -> tuple[str, str]:
    """Decode one Git C-quoted filename, preserving the unconsumed suffix."""
    data = bytearray()
    i = 1
    while i < len(text):
        char = text[i]
        i += 1
        if char == '"':
            return data.decode("utf-8"), text[i:]
        if char != "\\":
            data.extend(char.encode("utf-8"))
        elif i < len(text) and text[i] in _ESCAPES:
            data.extend(_ESCAPES[text[i]])
            i += 1
        elif re.fullmatch(r"[0-3][0-7]{2}", text[i:i + 3]):
            data.append(int(text[i:i + 3], 8))
            i += 3
        else:
            raise ValueError("invalid quoted path escape")
    raise ValueError("unterminated quoted path")

def _path_field(text: str, *, timestamp: bool = False) -> str:
    if text.startswith('"'):
        path, suffix = _quoted(text)
        if suffix and not (timestamp and suffix.startswith("\t")):
            raise ValueError("unexpected text after quoted path")
    else:
        path = text.partition("\t")[0] if timestamp else text
    if not path:
        raise ValueError("missing path")
    return path

def _strip_prefix(path: str, prefix: str) -> str:
    if not path.startswith(prefix):
        raise ValueError(f"expected {prefix} path prefix")
    path = path[len(prefix):]
    _validate_path(path)
    return path

def _git_paths(text: str) -> tuple[str, str]:
    # Git does not necessarily quote spaces. Prefer the split that gives
    # matching names, and require explicit metadata for ambiguous renames.
    if text.startswith('"'):
        left, tail = _quoted(text)
        if not tail.startswith(" "):
            raise ValueError("missing second Git path")
        right = _path_field(tail[1:])
    else:
        splits = [m.start() for m in re.finditer(r' (?=b/|"b/)', text)]
        if not splits:
            raise ValueError("missing second Git path")
        matching = [i for i in splits if text[2:i] == text[i + 3:]]
        if len(splits) > 1 and not matching:
            raise ValueError("ambiguous Git paths")
        i = matching[0] if matching else splits[0]
        left, right = text[:i], _path_field(text[i + 1:])
    return _strip_prefix(left, "a/"), _strip_prefix(right, "b/")

def _header_paths(old: str, new: str, git: bool) -> tuple[str | None, str | None]:
    left = None if old == "/dev/null" else old
    right = None if new == "/dev/null" else new
    if left is None and right is None:
        raise ValueError("both file paths are /dev/null")
    prefixed = git or (
        (left is None or left.startswith("a/"))
        and (right is None or right.startswith("b/"))
    )
    if prefixed:
        if left is not None:
            left = _strip_prefix(left, "a/")
        if right is not None:
            right = _strip_prefix(right, "b/")
    else:
        for path in (left, right):
            if path is not None:
                _validate_path(path)
    return left, right

_HUNK = re.compile(
    r"@@ -([0-9]+)(?:,([0-9]+))? \+([0-9]+)(?:,([0-9]+))? @@(?: .*)?"
)
_MODE = re.compile(r"(old mode|new mode|new file mode|deleted file mode) [0-7]{6}")
_INDEX = re.compile(r"index [0-9a-fA-F]+\.\.[0-9a-fA-F]+(?: [0-7]{6})?")
_SIMILARITY = re.compile(r"(?:dis)?similarity index ([0-9]{1,3})%")
_NO_NEWLINE = r"\ No newline at end of file"

@dataclass
class _Record:
    git_paths: tuple[str, str] | None = None
    headers: tuple[str | None, str | None] | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    modes: set[str] = field(default_factory=set)
    binary: bool = False
    hunks: int = 0
    additions: int = 0
    deletions: int = 0

    def metadata(self, line: str) -> None:
        if self.git_paths is None or self.headers is not None or self.binary:
            raise ValueError("unexpected file metadata")
        mode = _MODE.fullmatch(line)
        similarity = _SIMILARITY.fullmatch(line)
        if mode:
            kind = mode[1]
            if kind in self.modes:
                raise ValueError("duplicate mode record")
            self.modes.add(kind)
        elif _INDEX.fullmatch(line):
            return
        elif similarity and int(similarity[1]) <= 100:
            return
        elif line.startswith(("rename from ", "rename to ")):
            source = line.startswith("rename from ")
            path = _path_field(line[12:] if source else line[10:])
            _validate_path(path)
            if source:
                if self.rename_from is not None:
                    raise ValueError("duplicate rename source")
                self.rename_from = path
            else:
                if self.rename_to is not None:
                    raise ValueError("duplicate rename destination")
                self.rename_to = path
        else:
            raise ValueError("unrecognized Git metadata")

    def finish(self) -> FileStat:
        if (self.rename_from is None) != (self.rename_to is None):
            raise ValueError("incomplete rename")
        rename = self.rename_from is not None
        if rename and self.rename_from == self.rename_to:
            raise ValueError("rename must change the path")
        if self.modes not in (
            set(), {"old mode", "new mode"}, {"new file mode"}, {"deleted file mode"}
        ):
            raise ValueError("incomplete or conflicting mode records")
        if not (self.hunks or self.binary or rename or self.modes):
            raise ValueError("file record has no changes")
        if self.headers is not None:
            old, new = self.headers
        elif self.git_paths is not None:
            old, new = self.git_paths
            if "new file mode" in self.modes:
                old = None
            if "deleted file mode" in self.modes:
                new = None
        else:
            raise ValueError("missing file headers")
        if self.git_paths is not None:
            left, right = self.git_paths
            if (old or new) != left or (new or old) != right:
                raise ValueError("file paths disagree with Git header")
        if rename and (old, new) != (self.rename_from, self.rename_to):
            raise ValueError("rename paths disagree with file headers")
        if ("new file mode" in self.modes and old is not None) or (
            "deleted file mode" in self.modes and new is not None
        ):
            raise ValueError("file mode disagrees with file headers")
        if (old is None and self.deletions) or (new is None and self.additions):
            raise ValueError("line counts disagree with missing file side")
        return FileStat(old, new, self.additions, self.deletions, self.binary)

def _read_hunk(lines: list[str], index: int, record: _Record) -> int:
    match = _HUNK.fullmatch(lines[index])
    if match is None or record.headers is None or record.binary:
        raise ValueError("invalid hunk header or missing file headers")
    old_start, old_count, new_start, new_count = (
        int(value) if value is not None else 1 for value in match.groups()
    )
    if (old_start == 0 and old_count) or (new_start == 0 and new_count):
        raise ValueError("nonempty hunk range cannot start at zero")
    if not old_count and not new_count:
        raise ValueError("empty hunk")
    if (record.headers[0] is None and old_count) or (
        record.headers[1] is None and new_count
    ):
        raise ValueError("nonempty range for missing file")
    record.hunks += 1
    index += 1
    while old_count or new_count:
        if index == len(lines):
            raise ValueError("truncated hunk")
        marker = lines[index][:1]
        if marker == "+":
            record.additions += 1
            new_count -= 1
        elif marker == "-":
            record.deletions += 1
            old_count -= 1
        elif marker == " ":
            old_count -= 1
            new_count -= 1
        else:
            raise ValueError(f"invalid hunk line {index + 1}")
        if old_count < 0 or new_count < 0:
            raise ValueError(f"hunk count exceeded at line {index + 1}")
        index += 1
        if index < len(lines) and lines[index] == _NO_NEWLINE:
            index += 1
    return index

def parse_git_patch(patch: str) -> PatchStat:
    """Parse unified text hunks, Git metadata and binary summary records.

    Blank input yields an empty result. Malformed records raise PatchError
    with a line number. Combined diffs and encoded Git binary payloads are
    not supported. Repeated effective file paths are rejected.
    """
    if not isinstance(patch, str):
        raise TypeError("patch must be a string")
    if "\x00" in patch:
        raise PatchError("patch contains a NUL byte")
    if not patch.strip():
        return PatchStat()
    lines = patch.replace("\r\n", "\n").split("\n")
    if lines[-1] == "":
        lines.pop()
    records: list[FileStat] = []
    current: _Record | None = None
    i = 0
    try:
        while i < len(lines):
            line = lines[i]
            if not line:
                i += 1
                continue
            if line.startswith("diff --git "):
                if current is not None:
                    records.append(current.finish())
                current = _Record(git_paths=_git_paths(line[11:]))
            elif line.startswith("--- "):
                if current is not None and (current.headers is not None or current.binary):
                    records.append(current.finish())
                    current = None
                if current is None:
                    current = _Record()
                if i + 1 >= len(lines) or not lines[i + 1].startswith("+++ "):
                    raise ValueError("missing +++ file header")
                old = _path_field(line[4:], timestamp=True)
                new = _path_field(lines[i + 1][4:], timestamp=True)
                current.headers = _header_paths(old, new, current.git_paths is not None)
                i += 1
            elif current is None:
                raise ValueError("expected a Git or unified file header")
            elif line.startswith("@@"):
                i = _read_hunk(lines, i, current)
                continue
            elif line.startswith("Binary files ") and line.endswith(" differ"):
                if current.git_paths is None or current.headers is not None or current.binary:
                    raise ValueError("unexpected binary summary")
                left, right = current.git_paths
                old = "/dev/null" if "new file mode" in current.modes else "a/" + left
                new = "/dev/null" if "deleted file mode" in current.modes else "b/" + right
                if line != f"Binary files {old} and {new} differ":
                    raise ValueError("binary summary disagrees with Git header")
                current.binary = True
            else:
                current.metadata(line)
            i += 1
        if current is not None:
            records.append(current.finish())
        return PatchStat(tuple(records))
    except ValueError as exc:
        raise PatchError(f"line {min(i + 1, len(lines))}: {exc}") from exc

def git_patch_stat(patch: str) -> PatchStat:
    """Compute file and aggregate statistics for a unified patch."""
    return parse_git_patch(patch)
