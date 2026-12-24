"""Parse unified diffs (``git diff`` output or plain ``diff -u``) into file changes.

:func:`parse_unified_diff` turns diff text into a tuple of :class:`FileChange`
records, one per file section, in diff order.  Each record carries:

* ``status``: ``"added"``, ``"modified"``, ``"deleted"``, ``"renamed"`` or
  ``"copied"``;
* ``old_path`` / ``new_path``: repository-relative POSIX paths with the
  ``a/`` and ``b/`` prefixes removed (``None`` on the side that does not
  exist, so an added file has no ``old_path`` and a deleted one no
  ``new_path``);
* ``hunks``: every :class:`Hunk`, with the exact old-side and new-side line
  numbers that were removed and added;
* ``is_binary``: ``True`` for ``Binary files ... differ`` and
  ``GIT binary patch`` sections, which have no hunks;
* the file modes and rename similarity from the extended git headers.

Every path is validated with :func:`validate_repo_path` before it is stored:
an absolute path, a Windows drive path, a ``..`` segment or a NUL byte raises
:class:`PathTraversalError`, so a hostile diff can never name a file outside
the repository.  Malformed hunks (bad headers, line counts that do not match
the header, hunks outside a file section) raise :class:`DiffParseError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "DiffParseError",
    "FileChange",
    "Hunk",
    "PathTraversalError",
    "compress_line_ranges",
    "parse_unified_diff",
    "validate_repo_path",
]

DEV_NULL = "/dev/null"

_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")
_BINARY_FILES = re.compile(r"^Binary files (.+) and (.+) differ$")
_SIMILARITY = re.compile(r"^(?:similarity|dissimilarity) index (\d+)%$")
_DRIVE = re.compile(r"^[A-Za-z]:")
_OCTAL_ESCAPE = re.compile(r"\\([0-7]{1,3}|.)")
_SIMPLE_ESCAPES = {"n": "\n", "t": "\t", "\\": "\\", '"': '"', "a": "\a", "b": "\b", "f": "\f", "r": "\r", "v": "\v"}


class DiffParseError(ValueError):
    """Raised when diff text is structurally malformed."""


class PathTraversalError(ValueError):
    """Raised when a diff names a path that escapes the repository root."""

    def __init__(self, path: str, reason: str) -> None:
        self.path = path
        self.reason = reason
        super().__init__(f"unsafe path {path!r}: {reason}")


def validate_repo_path(path: str) -> str:
    """Return ``path`` normalized to a repository-relative POSIX path.

    Fail closed: absolute paths, drive-letter paths, ``..`` segments, NUL
    bytes and empty paths raise :class:`PathTraversalError`.
    """
    if not isinstance(path, str):
        raise PathTraversalError(repr(path), "path is not a string")
    if "\x00" in path:
        raise PathTraversalError(path, "path contains a NUL byte")
    unified = path.replace("\\", "/")
    if unified.startswith("/"):
        raise PathTraversalError(path, "absolute paths are not allowed")
    if _DRIVE.match(unified):
        raise PathTraversalError(path, "drive-qualified paths are not allowed")
    parts = unified.split("/")
    if any(part == ".." for part in parts):
        raise PathTraversalError(path, "'..' segments are not allowed")
    normalized = "/".join(part for part in parts if part not in ("", "."))
    if not normalized:
        raise PathTraversalError(path, "path is empty")
    return normalized


def compress_line_ranges(lines: tuple[int, ...] | list[int]) -> tuple[tuple[int, int], ...]:
    """Collapse line numbers into sorted inclusive ``(start, end)`` ranges."""
    ranges: list[tuple[int, int]] = []
    for line in sorted(set(lines)):
        if ranges and line == ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], line)
        else:
            ranges.append((line, line))
    return tuple(ranges)


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` hunk with the exact lines it removes and adds."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    section: str = ""
    removed_lines: tuple[int, ...] = ()
    added_lines: tuple[int, ...] = ()

    @property
    def removed_ranges(self) -> tuple[tuple[int, int], ...]:
        return compress_line_ranges(self.removed_lines)

    @property
    def added_ranges(self) -> tuple[tuple[int, int], ...]:
        return compress_line_ranges(self.added_lines)

    @property
    def new_range(self) -> tuple[int, int] | None:
        """Inclusive new-side span of the hunk, or ``None`` if it is empty."""
        if self.new_count == 0:
            return None
        return (self.new_start, self.new_start + self.new_count - 1)

    @property
    def old_range(self) -> tuple[int, int] | None:
        """Inclusive old-side span of the hunk, or ``None`` if it is empty."""
        if self.old_count == 0:
            return None
        return (self.old_start, self.old_start + self.old_count - 1)


@dataclass(frozen=True)
class FileChange:
    """One file section of a diff."""

    status: str
    old_path: str | None
    new_path: str | None
    hunks: tuple[Hunk, ...] = ()
    is_binary: bool = False
    old_mode: str | None = None
    new_mode: str | None = None
    similarity: int | None = None

    @property
    def path(self) -> str:
        """The path the file has after the change (its old path if deleted)."""
        return self.new_path if self.new_path is not None else self.old_path  # type: ignore[return-value]

    @property
    def paths(self) -> tuple[str, ...]:
        """Every distinct path the change touches, old side first."""
        seen: list[str] = []
        for candidate in (self.old_path, self.new_path):
            if candidate is not None and candidate not in seen:
                seen.append(candidate)
        return tuple(seen)

    @property
    def added_lines(self) -> tuple[int, ...]:
        return tuple(line for hunk in self.hunks for line in hunk.added_lines)

    @property
    def removed_lines(self) -> tuple[int, ...]:
        return tuple(line for hunk in self.hunks for line in hunk.removed_lines)

    @property
    def added_ranges(self) -> tuple[tuple[int, int], ...]:
        return compress_line_ranges(self.added_lines)

    @property
    def removed_ranges(self) -> tuple[tuple[int, int], ...]:
        return compress_line_ranges(self.removed_lines)


def _unquote(token: str) -> str:
    """Decode a git C-style quoted path (``"a/caf\\303\\251"``)."""
    if len(token) < 2 or not (token.startswith('"') and token.endswith('"')):
        return token
    body = token[1:-1]
    out = bytearray()
    index = 0
    while index < len(body):
        char = body[index]
        if char != "\\":
            out.extend(char.encode("utf-8"))
            index += 1
            continue
        match = _OCTAL_ESCAPE.match(body, index)
        if match is None:
            raise DiffParseError(f"bad escape in quoted path {token!r}")
        escape = match.group(1)
        if escape[0] in "01234567":
            out.append(int(escape, 8) & 0xFF)
        elif escape in _SIMPLE_ESCAPES:
            out.extend(_SIMPLE_ESCAPES[escape].encode("utf-8"))
        else:
            raise DiffParseError(f"bad escape in quoted path {token!r}")
        index = match.end()
    return out.decode("utf-8", errors="surrogateescape")


def _split_quoted(text: str) -> tuple[str, str]:
    """Split ``"a/x" "b/y"`` (either side may be unquoted)."""
    tokens: list[str] = []
    rest = text
    while rest and len(tokens) < 2:
        rest = rest.lstrip(" ")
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
                raise DiffParseError(f"unterminated quoted path in {text!r}")
            tokens.append(rest[: end + 1])
            rest = rest[end + 1 :]
        else:
            if len(tokens) == 0:
                space = rest.find(" ")
                if space < 0:
                    raise DiffParseError(f"cannot split diff header paths {text!r}")
                tokens.append(rest[:space])
                rest = rest[space:]
            else:
                tokens.append(rest)
                rest = ""
    if len(tokens) != 2 or rest.strip():
        raise DiffParseError(f"cannot split diff header paths {text!r}")
    return _unquote(tokens[0]), _unquote(tokens[1])


def _split_git_header(text: str) -> tuple[str, str]:
    """Split the two paths of a ``diff --git`` line."""
    if '"' in text:
        return _split_quoted(text)
    candidates = [match.start() for match in re.finditer(r" b/", text)]
    if text.startswith("a/") and candidates:
        for position in candidates:
            left, right = text[:position], text[position + 1 :]
            if left[2:] == right[2:]:
                return left, right
        position = candidates[0]
        return text[:position], text[position + 1 :]
    parts = text.split(" ")
    if len(parts) == 2:
        return parts[0], parts[1]
    raise DiffParseError(f"cannot split diff header paths {text!r}")


def _strip_prefix(path: str, prefix: str) -> str:
    return path[len(prefix) :] if path.startswith(prefix) else path


def _header_path(raw: str, prefix: str) -> str | None:
    """Turn a ``---``/``+++`` path into a validated path (``None`` for /dev/null)."""
    if "\t" in raw:  # plain diff -u puts a timestamp after a tab
        raw = raw.split("\t", 1)[0]
    raw = raw.rstrip("\r")
    raw = _unquote(raw)
    if raw == DEV_NULL:
        return None
    return validate_repo_path(_strip_prefix(raw, prefix))


class _Section:
    def __init__(self) -> None:
        self.old_path: str | None = None
        self.new_path: str | None = None
        self.old_known = False
        self.new_known = False
        self.created = False
        self.deleted = False
        self.renamed = False
        self.copied = False
        self.is_binary = False
        self.old_mode: str | None = None
        self.new_mode: str | None = None
        self.similarity: int | None = None
        self.hunks: list[Hunk] = []

    def set_old(self, path: str | None) -> None:
        self.old_path = path
        self.old_known = True
        if path is None:
            self.created = True

    def set_new(self, path: str | None) -> None:
        self.new_path = path
        self.new_known = True
        if path is None:
            self.deleted = True

    def finish(self) -> FileChange:
        if self.created and self.deleted:
            raise DiffParseError("file section is both created and deleted")
        if self.created:
            status, old_path, new_path = "added", None, self.new_path
        elif self.deleted:
            status, old_path, new_path = "deleted", self.old_path, None
        elif self.copied:
            status, old_path, new_path = "copied", self.old_path, self.new_path
        elif self.renamed or (self.old_path is not None and self.old_path != self.new_path):
            status, old_path, new_path = "renamed", self.old_path, self.new_path
        else:
            status, old_path, new_path = "modified", self.old_path, self.new_path
        if old_path is None and new_path is None:
            raise DiffParseError("file section names no path")
        if status == "modified" and new_path is None:
            new_path = old_path
        if status == "modified" and old_path is None:
            old_path = new_path
        return FileChange(
            status=status,
            old_path=old_path,
            new_path=new_path,
            hunks=tuple(self.hunks),
            is_binary=self.is_binary,
            old_mode=self.old_mode,
            new_mode=self.new_mode,
            similarity=self.similarity,
        )


def _parse_hunk(lines: list[str], index: int) -> tuple[Hunk, int]:
    header = lines[index].rstrip("\r")
    match = _HUNK_HEADER.match(header)
    if match is None:
        raise DiffParseError(f"line {index + 1}: malformed hunk header {header!r}")
    old_start = int(match.group(1))
    old_count = int(match.group(2)) if match.group(2) is not None else 1
    new_start = int(match.group(3))
    new_count = int(match.group(4)) if match.group(4) is not None else 1
    section = match.group(5).strip()
    # An empty side is reported at the line *before* the change.
    old_line = old_start if old_count else old_start + 1
    new_line = new_start if new_count else new_start + 1
    old_left, new_left = old_count, new_count
    removed: list[int] = []
    added: list[int] = []
    index += 1
    while old_left > 0 or new_left > 0:
        if index >= len(lines):
            raise DiffParseError(f"hunk @@ -{old_start},{old_count} +{new_start},{new_count} @@ ends early")
        line = lines[index]
        marker = line[:1]
        if marker == "\\":
            index += 1
            continue
        if marker == "+":
            if new_left == 0:
                raise DiffParseError(f"line {index + 1}: hunk has more added lines than its header says")
            added.append(new_line)
            new_line += 1
            new_left -= 1
        elif marker == "-":
            if old_left == 0:
                raise DiffParseError(f"line {index + 1}: hunk has more removed lines than its header says")
            removed.append(old_line)
            old_line += 1
            old_left -= 1
        elif marker == " " or line in ("", "\r"):
            if old_left == 0 or new_left == 0:
                raise DiffParseError(f"line {index + 1}: hunk context exceeds its header counts")
            old_line += 1
            new_line += 1
            old_left -= 1
            new_left -= 1
        else:
            raise DiffParseError(f"line {index + 1}: unexpected line in hunk {line!r}")
        index += 1
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    hunk = Hunk(
        old_start=old_start,
        old_count=old_count,
        new_start=new_start,
        new_count=new_count,
        section=section,
        removed_lines=tuple(removed),
        added_lines=tuple(added),
    )
    return hunk, index


def parse_unified_diff(text: str) -> tuple[FileChange, ...]:
    """Parse ``text`` into one :class:`FileChange` per file section."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    changes: list[FileChange] = []
    current: _Section | None = None
    in_hunks = False
    index = 0

    def close() -> None:
        nonlocal current
        if current is not None:
            changes.append(current.finish())
        current = None

    while index < len(lines):
        line = lines[index].rstrip("\r")
        if line.startswith("diff --git "):
            close()
            current = _Section()
            in_hunks = False
            left, right = _split_git_header(line[len("diff --git ") :])
            current.old_path = validate_repo_path(_strip_prefix(left, "a/"))
            current.new_path = validate_repo_path(_strip_prefix(right, "b/"))
            index += 1
            continue
        if line.startswith("--- ") and index + 1 < len(lines) and lines[index + 1].startswith("+++ "):
            if current is None or in_hunks or current.old_known:
                close()
                current = _Section()
                in_hunks = False
            current.set_old(_header_path(line[4:], "a/"))
            current.set_new(_header_path(lines[index + 1].rstrip("\r")[4:], "b/"))
            index += 2
            continue
        if line.startswith("@@"):
            if current is None or not (current.old_known or current.new_known or current.old_path):
                raise DiffParseError(f"line {index + 1}: hunk outside a file section")
            if current.is_binary:
                raise DiffParseError(f"line {index + 1}: text hunk in a binary file section")
            hunk, index = _parse_hunk(lines, index)
            current.hunks.append(hunk)
            in_hunks = True
            continue
        if current is not None and not in_hunks:
            if line.startswith("new file mode "):
                current.created = True
                current.new_mode = line[len("new file mode ") :].strip()
            elif line.startswith("deleted file mode "):
                current.deleted = True
                current.old_mode = line[len("deleted file mode ") :].strip()
            elif line.startswith("old mode "):
                current.old_mode = line[len("old mode ") :].strip()
            elif line.startswith("new mode "):
                current.new_mode = line[len("new mode ") :].strip()
            elif line.startswith("rename from "):
                current.renamed = True
                current.old_path = validate_repo_path(_unquote(line[len("rename from ") :]))
            elif line.startswith("rename to "):
                current.renamed = True
                current.new_path = validate_repo_path(_unquote(line[len("rename to ") :]))
            elif line.startswith("copy from "):
                current.copied = True
                current.old_path = validate_repo_path(_unquote(line[len("copy from ") :]))
            elif line.startswith("copy to "):
                current.copied = True
                current.new_path = validate_repo_path(_unquote(line[len("copy to ") :]))
            elif _SIMILARITY.match(line):
                current.similarity = int(_SIMILARITY.match(line).group(1))  # type: ignore[union-attr]
            elif line == "GIT binary patch":
                current.is_binary = True
                index += 1
                while index < len(lines) and not lines[index].startswith("diff --git "):
                    index += 1
                continue
            else:
                binary = _BINARY_FILES.match(line)
                if binary is not None:
                    current.is_binary = True
                    old_raw, new_raw = binary.group(1), binary.group(2)
                    if _unquote(old_raw) == DEV_NULL:
                        current.created = True
                    if _unquote(new_raw) == DEV_NULL:
                        current.deleted = True
                # ``index ...`` lines and unknown extended headers are ignored.
        # Anything else outside a section (commit messages, stats) is ignored.
        index += 1
    close()
    return tuple(changes)
