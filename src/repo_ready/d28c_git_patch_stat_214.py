"""Per-file statistics for unified git diffs (variant d28c-214).

``parse_unified_diff`` reads the text of a ``git diff`` (or ``git show -p``
style) unified patch and reports, for every file section:

- the file path and, for renames and copies, the previous path;
- the change status: ``added``, ``deleted``, ``modified``, ``renamed`` or
  ``copied``;
- the number of added and deleted lines, counted from the hunk bodies;
- whether git reported the file as binary.

``disallowed_paths`` checks every path mentioned by a patch (both the old and
the new name of renames) against a list of allowed path prefixes.

The module uses only the standard library.  Invalid input raises ``TypeError``
for wrong argument types and ``PatchFormatError`` (a ``ValueError``) for
malformed patch text or invalid records.  Results are deterministic: files are
sorted by path, then by previous path, and disallowed paths are sorted.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "STATUSES",
    "FileStat",
    "PatchFormatError",
    "PatchStat",
    "disallowed_paths",
    "parse_unified_diff",
]

STATUSES = ("added", "deleted", "modified", "renamed", "copied")

_HUNK_RE = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_QUOTED_ESCAPES = {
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
_UNSET = object()
_IGNORED_HEADERS = (
    "index ",
    "old mode ",
    "new mode ",
    "similarity index ",
    "dissimilarity index ",
)


class PatchFormatError(ValueError):
    """Raised for malformed patch text or an invalid record or path."""


def _check_path(value: object, what: str) -> str:
    """Return ``value`` if it is a safe relative POSIX path, else raise."""
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a str, not {type(value).__name__}")
    if not value:
        raise PatchFormatError(f"{what} must not be empty")
    if "\x00" in value or "\n" in value:
        raise PatchFormatError(f"{what} contains a control character")
    if value.startswith("/"):
        raise PatchFormatError(f"{what} must be a relative path: {value!r}")
    if any(part in ("", "..", ".") for part in value.split("/")):
        raise PatchFormatError(f"{what} must be a normalized path: {value!r}")
    return value


def _check_count(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{what} must be an int, not {type(value).__name__}")
    if value < 0:
        raise PatchFormatError(f"{what} must be >= 0, got {value}")
    return value


@dataclass(frozen=True)
class FileStat:
    """Statistics for one file section of a patch.

    ``path`` is the post-image name (the pre-image name for deletions).
    ``old_path`` is set only for renames and copies.
    """

    path: str
    old_path: str | None
    status: str
    additions: int
    deletions: int
    binary: bool

    def __post_init__(self) -> None:
        _check_path(self.path, "path")
        if self.old_path is not None:
            _check_path(self.old_path, "old_path")
        if not isinstance(self.status, str):
            raise TypeError("status must be a str")
        if self.status not in STATUSES:
            raise PatchFormatError(f"unknown status: {self.status!r}")
        _check_count(self.additions, "additions")
        _check_count(self.deletions, "deletions")
        if not isinstance(self.binary, bool):
            raise TypeError("binary must be a bool")
        if self.status in ("renamed", "copied"):
            if self.old_path is None:
                raise PatchFormatError(f"{self.status} file needs old_path")
        elif self.old_path is not None:
            raise PatchFormatError(f"{self.status} file must not have old_path")
        if self.binary and (self.additions or self.deletions):
            raise PatchFormatError("binary file cannot have line counts")

    @property
    def names(self) -> tuple[str, ...]:
        """Every path this file touches, sorted and without duplicates."""
        if self.old_path is None:
            return (self.path,)
        return tuple(sorted({self.path, self.old_path}))


@dataclass(frozen=True)
class PatchStat:
    """All file sections of one patch, sorted by ``(path, old_path)``."""

    files: tuple[FileStat, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.files, tuple):
            raise TypeError("files must be a tuple")
        for item in self.files:
            if not isinstance(item, FileStat):
                raise TypeError("files must contain only FileStat items")
        keys = [(f.path, f.old_path or "") for f in self.files]
        if keys != sorted(keys):
            raise PatchFormatError("files must be sorted by (path, old_path)")
        if len({f.path for f in self.files}) != len(self.files):
            raise PatchFormatError("duplicate path in files")

    @property
    def file_count(self) -> int:
        return len(self.files)

    @property
    def total_additions(self) -> int:
        return sum(f.additions for f in self.files)

    @property
    def total_deletions(self) -> int:
        return sum(f.deletions for f in self.files)


def _unquote(token: str, where: str) -> str:
    """Decode a git C-quoted path token (which starts with a double quote)."""
    if len(token) < 2 or not token.endswith('"'):
        raise PatchFormatError(f"{where}: unterminated quoted path")
    body = token[1:-1]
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
            raise PatchFormatError(f"{where}: dangling escape in quoted path")
        esc = body[i]
        if esc in _QUOTED_ESCAPES:
            out.append(_QUOTED_ESCAPES[esc])
            i += 1
        elif esc in "01234567" and body[i : i + 3].isdigit():
            octal = body[i : i + 3]
            if any(c not in "01234567" for c in octal) or int(octal, 8) > 255:
                raise PatchFormatError(f"{where}: bad octal escape in quoted path")
            out.append(int(octal, 8))
            i += 3
        else:
            raise PatchFormatError(f"{where}: bad escape in quoted path")
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PatchFormatError(f"{where}: quoted path is not UTF-8") from exc


def _side_name(raw: str, prefix: str, where: str) -> str | None:
    """Name from a ``---``/``+++`` line; ``None`` for ``/dev/null``."""
    if raw.startswith('"'):
        name = _unquote(raw, where)
    else:
        name = raw.split("\t", 1)[0]
    if name == "/dev/null":
        return None
    if not name.startswith(prefix):
        raise PatchFormatError(f"{where}: expected '{prefix}' prefix: {name!r}")
    return _check_path(name[len(prefix) :], where)


def _header_names(rest: str, where: str) -> tuple[str, str]:
    """Split the operands of ``diff --git`` into the old and new names."""
    if rest.startswith('"'):
        end = _quoted_end(rest, where)
        old_raw, remainder = rest[:end], rest[end:]
        if not remainder.startswith(" "):
            raise PatchFormatError(f"{where}: malformed diff header")
        new_raw = remainder[1:]
        old = _side_name(old_raw, "a/", where)
        new = _side_name(new_raw, "b/", where)
    else:
        # Unquoted names: equal names are the common case and are split by
        # length; otherwise the only separator is " b/".
        if not rest.startswith("a/"):
            raise PatchFormatError(f"{where}: expected 'a/' prefix in diff header")
        body = rest[2:]
        size = (len(body) - 3) // 2
        if size > 0 and body[size : size + 3] == " b/" and body[:size] == body[size + 3 :]:
            old = body[:size]
            new = old
        else:
            if body.count(" b/") != 1:
                raise PatchFormatError(f"{where}: ambiguous diff header")
            old, new = body.split(" b/", 1)
        old = _check_path(old, where)
        new = _check_path(new, where)
    if old is None or new is None:
        raise PatchFormatError(f"{where}: malformed diff header")
    return old, new


def _quoted_end(text: str, where: str) -> int:
    """Index just past the closing quote of a leading quoted token."""
    i = 1
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == '"':
            return i + 1
        i += 1
    raise PatchFormatError(f"{where}: unterminated quoted path")


def _plain_or_quoted(raw: str, where: str) -> str:
    if raw.startswith('"'):
        return _unquote(raw[: _quoted_end(raw, where)], where)
    return _check_path(raw, where)


@dataclass
class _Section:
    header_old: str
    header_new: str
    line: int
    new_file: bool = False
    deleted_file: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    minus_name: object = _UNSET
    plus_name: object = _UNSET
    binary: bool = False
    additions: int = 0
    deletions: int = 0

    def to_stat(self) -> FileStat:
        if self.rename_from is not None or self.copy_from is not None:
            status = "renamed" if self.rename_from is not None else "copied"
            old = self.rename_from if self.rename_from is not None else self.copy_from
            new = self.rename_to if self.rename_to is not None else self.copy_to
            if new is None:
                raise PatchFormatError(f"line {self.line}: {status} without target")
            return FileStat(new, old, status, self.additions, self.deletions, self.binary)
        old = self.header_old if self.minus_name is _UNSET else self.minus_name
        new = self.header_new if self.plus_name is _UNSET else self.plus_name
        if self.new_file or old is None:
            status, old = "added", None
        elif self.deleted_file or new is None:
            status, new = "deleted", None
        else:
            status = "modified"
        if status == "deleted":
            if old is None:
                raise PatchFormatError(f"line {self.line}: deleted file has no path")
            path = old
        else:
            if new is None:
                raise PatchFormatError(f"line {self.line}: file has no new path")
            path = new
        return FileStat(path, None, status, self.additions, self.deletions, self.binary)


def parse_unified_diff(text: str) -> PatchStat:
    """Parse unified diff ``text`` into a :class:`PatchStat`.

    Empty text (or text with only blank lines) yields no files.  Text before
    the first ``diff --git`` header, a hunk whose body does not match its
    header counts, or a truncated hunk raises :class:`PatchFormatError`.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    sections: list[_Section] = []
    current: _Section | None = None
    skipping_binary = False
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        where = f"line {i + 1}"
        if line.startswith("diff --git "):
            old, new = _header_names(line[len("diff --git ") :], where)
            current = _Section(old, new, i + 1)
            sections.append(current)
            skipping_binary = False
            i += 1
            continue
        if current is None:
            if line == "":
                i += 1
                continue
            raise PatchFormatError(f"{where}: content before first 'diff --git' header")
        if skipping_binary:
            # Base85 data of a "GIT binary patch" runs to the next section.
            i += 1
            continue
        if line.startswith("@@"):
            match = _HUNK_RE.match(line)
            if match is None:
                raise PatchFormatError(f"{where}: malformed hunk header")
            old_left = int(match.group(2)) if match.group(2) is not None else 1
            new_left = int(match.group(4)) if match.group(4) is not None else 1
            i += 1
            while old_left > 0 or new_left > 0:
                if i >= n:
                    raise PatchFormatError(f"{where}: hunk is truncated")
                body = lines[i]
                marker = body[:1]
                if body.startswith("\\"):
                    i += 1
                    continue
                if marker == " ":
                    old_left -= 1
                    new_left -= 1
                elif marker == "-":
                    old_left -= 1
                    current.deletions += 1
                elif marker == "+":
                    new_left -= 1
                    current.additions += 1
                else:
                    raise PatchFormatError(f"line {i + 1}: unexpected hunk line")
                if old_left < 0 or new_left < 0:
                    raise PatchFormatError(f"line {i + 1}: hunk has too many lines")
                i += 1
            while i < n and lines[i].startswith("\\"):
                i += 1
            continue
        if line.startswith("--- "):
            current.minus_name = _side_name(line[4:], "a/", where)
        elif line.startswith("+++ "):
            current.plus_name = _side_name(line[4:], "b/", where)
        elif line.startswith("new file mode"):
            current.new_file = True
        elif line.startswith("deleted file mode"):
            current.deleted_file = True
        elif line.startswith("rename from "):
            current.rename_from = _plain_or_quoted(line[len("rename from ") :], where)
        elif line.startswith("rename to "):
            current.rename_to = _plain_or_quoted(line[len("rename to ") :], where)
        elif line.startswith("copy from "):
            current.copy_from = _plain_or_quoted(line[len("copy from ") :], where)
        elif line.startswith("copy to "):
            current.copy_to = _plain_or_quoted(line[len("copy to ") :], where)
        elif line.startswith("Binary files "):
            current.binary = True
        elif line.startswith("GIT binary patch"):
            current.binary = True
            skipping_binary = True
        elif line == "" or line.startswith(_IGNORED_HEADERS):
            pass
        else:
            raise PatchFormatError(f"{where}: unrecognized header line")
        i += 1

    files = sorted(
        (s.to_stat() for s in sections),
        key=lambda f: (f.path, f.old_path or ""),
    )
    return PatchStat(tuple(files))


def disallowed_paths(patch: PatchStat, allowlist: Sequence[str]) -> tuple[str, ...]:
    """Return sorted paths in ``patch`` outside every allowlist entry.

    An entry allows itself and everything beneath it as a directory prefix
    (``"src"`` or ``"src/"`` allows ``src/a.py`` but not ``src2/a.py``).  Both
    names of a rename or copy are checked.  An empty allowlist allows nothing.
    """
    if not isinstance(patch, PatchStat):
        raise TypeError(f"patch must be a PatchStat, not {type(patch).__name__}")
    if isinstance(allowlist, (str, bytes)) or not isinstance(allowlist, Sequence):
        raise TypeError("allowlist must be a sequence of str")
    prefixes: list[str] = []
    for entry in allowlist:
        if not isinstance(entry, str):
            raise TypeError("allowlist entries must be str")
        stripped = entry[:-1] if entry.endswith("/") else entry
        prefixes.append(_check_path(stripped, "allowlist entry"))

    bad: set[str] = set()
    for file_stat in patch.files:
        for name in file_stat.names:
            if not any(name == p or name.startswith(p + "/") for p in prefixes):
                bad.add(name)
    return tuple(sorted(bad))
