"""Deterministic per-file line statistics from unified git diffs.

``parse_diff_stats`` reads the unified-diff output produced by Git (or a plain
``---``/``+++`` diff) and reports, for every file section:

* the file path (new side; old side for deletions),
* the status: ``added``, ``deleted``, ``renamed``, ``copied`` or ``modified``,
* the number of added and deleted lines counted from the hunk bodies.

Hunk bodies are counted using the line counts in each ``@@`` header, so content
lines that look like ``+++``/``---`` headers are never mistaken for file
headers. Malformed input raises ``ValueError`` (or ``TypeError`` for a
non-string argument) instead of being silently skipped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

STATUS_ADDED = "added"
STATUS_DELETED = "deleted"
STATUS_RENAMED = "renamed"
STATUS_COPIED = "copied"
STATUS_MODIFIED = "modified"

_DIFF_GIT_PREFIX = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_QUOTED = r'"(?:[^"\\]|\\.)*"'
_GIT_HEADER_RE = re.compile(rf"^(?P<a>{_QUOTED}|\S+) (?P<b>{_QUOTED}|\S+)$")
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


@dataclass(frozen=True)
class FileStat:
    """Line statistics for one file section of a diff.

    ``old_path`` is ``None`` for added files; ``path`` is the old path for
    deleted files and the new path otherwise.
    """

    path: str
    old_path: str | None
    status: str
    added: int
    deleted: int

    @property
    def is_renamed(self) -> bool:
        return self.status == STATUS_RENAMED


@dataclass(frozen=True)
class DiffStats:
    """Aggregated statistics for a whole diff, files sorted by path."""

    files: tuple[FileStat, ...]

    @property
    def file_count(self) -> int:
        return len(self.files)

    @property
    def total_added(self) -> int:
        return sum(item.added for item in self.files)

    @property
    def total_deleted(self) -> int:
        return sum(item.deleted for item in self.files)

    @property
    def renamed_count(self) -> int:
        return sum(1 for item in self.files if item.status == STATUS_RENAMED)


@dataclass
class _Section:
    """Mutable accumulator for one file section while parsing."""

    header_a: str | None = None
    header_b: str | None = None
    old_header: str | None = None
    new_header: str | None = None
    seen_old: bool = False
    seen_new: bool = False
    old_is_null: bool = False
    new_is_null: bool = False
    new_file: bool = False
    deleted_file: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    added: int = 0
    deleted: int = 0
    old_remaining: int = 0
    new_remaining: int = 0


def parse_diff_stats(diff_text: str) -> DiffStats:
    """Parse ``diff_text`` and return per-file statistics sorted by path.

    An empty or whitespace-only diff yields an empty ``DiffStats``. Raises
    ``TypeError`` for non-string input and ``ValueError`` for malformed headers,
    hunks whose body disagrees with their counts, or unparseable paths.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    sections: list[_Section] = []
    current: _Section | None = None
    for lineno, line in enumerate(diff_text.splitlines(), start=1):
        if current is not None and (current.old_remaining or current.new_remaining):
            _count_hunk_line(current, line, lineno)
            continue

        if line.startswith(_DIFF_GIT_PREFIX):
            header_a, header_b = _split_git_header(line[len(_DIFF_GIT_PREFIX) :], lineno)
            current = _Section(header_a=header_a, header_b=header_b)
            sections.append(current)
        elif line.startswith("@@"):
            if current is None:
                raise ValueError(f"line {lineno}: hunk appears before any file header")
            _start_hunk(current, line, lineno)
        elif line.startswith("--- "):
            if current is None or current.seen_old:
                current = _Section()
                sections.append(current)
            current.seen_old = True
            path = _header_path(line[4:], lineno)
            if path is None:
                current.old_is_null = True
            else:
                current.old_header = path
        elif line.startswith("+++ "):
            if current is None or current.seen_new:
                current = _Section()
                sections.append(current)
            current.seen_new = True
            path = _header_path(line[4:], lineno)
            if path is None:
                current.new_is_null = True
            else:
                current.new_header = path
        elif current is not None:
            _apply_metadata(current, line, lineno)

    files = [_finalize(section, index) for index, section in enumerate(sections, start=1)]
    files.sort(key=lambda item: (item.path, item.old_path or "", item.status))
    return DiffStats(files=tuple(files))


def _start_hunk(section: _Section, line: str, lineno: int) -> None:
    match = _HUNK_RE.match(line)
    if match is None:
        raise ValueError(f"line {lineno}: malformed hunk header: {line!r}")
    old_count = match.group(2)
    new_count = match.group(4)
    section.old_remaining = int(old_count) if old_count is not None else 1
    section.new_remaining = int(new_count) if new_count is not None else 1


def _count_hunk_line(section: _Section, line: str, lineno: int) -> None:
    if line.startswith("\\"):
        return  # "\ No newline at end of file"
    if line.startswith("+"):
        section.new_remaining -= 1
        section.added += 1
    elif line.startswith("-"):
        section.old_remaining -= 1
        section.deleted += 1
    elif line.startswith(" ") or line == "":
        section.old_remaining -= 1
        section.new_remaining -= 1
    else:
        raise ValueError(f"line {lineno}: unexpected line inside hunk: {line!r}")
    if section.old_remaining < 0 or section.new_remaining < 0:
        raise ValueError(f"line {lineno}: hunk body exceeds its declared line counts")


def _apply_metadata(section: _Section, line: str, lineno: int) -> None:
    if line.startswith("new file mode"):
        section.new_file = True
    elif line.startswith("deleted file mode"):
        section.deleted_file = True
    elif line.startswith("rename from "):
        section.rename_from = _metadata_path(line[len("rename from ") :], lineno)
    elif line.startswith("rename to "):
        section.rename_to = _metadata_path(line[len("rename to ") :], lineno)
    elif line.startswith("copy from "):
        section.copy_from = _metadata_path(line[len("copy from ") :], lineno)
    elif line.startswith("copy to "):
        section.copy_to = _metadata_path(line[len("copy to ") :], lineno)


def _finalize(section: _Section, index: int) -> FileStat:
    if section.copy_from is not None or section.copy_to is not None:
        status = STATUS_COPIED
    elif section.rename_from is not None or section.rename_to is not None:
        status = STATUS_RENAMED
    elif section.new_file or section.old_is_null:
        status = STATUS_ADDED
    elif section.deleted_file or section.new_is_null:
        status = STATUS_DELETED
    else:
        status = STATUS_MODIFIED

    old_path = section.rename_from or section.copy_from
    new_path = section.rename_to or section.copy_to
    if old_path is None and status != STATUS_ADDED:
        old_path = section.old_header or _strip_side(section.header_a)
    if new_path is None and status != STATUS_DELETED:
        new_path = section.new_header or _strip_side(section.header_b)

    path = old_path if status == STATUS_DELETED else new_path
    if path is None:
        raise ValueError(f"file section {index}: cannot determine file path")
    if status == STATUS_ADDED:
        old_path = None
    return FileStat(
        path=path,
        old_path=old_path,
        status=status,
        added=section.added,
        deleted=section.deleted,
    )


def _strip_side(path: str | None) -> str | None:
    """Drop an ``a/`` or ``b/`` prefix from a ``diff --git`` header path."""
    if path is None:
        return None
    return path[2:] if path.startswith(("a/", "b/")) else path


def _split_git_header(rest: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``diff --git`` into its a/ and b/ paths."""
    rest = rest.rstrip()
    match = _GIT_HEADER_RE.match(rest)
    if match is not None:
        raw_a, raw_b = match.group("a"), match.group("b")
    else:
        # Unquoted paths containing spaces: prefer a split whose two sides agree.
        splits = [m.start() for m in re.finditer(r" b/", rest)]
        if not splits:
            raise ValueError(f"line {lineno}: malformed diff --git header")
        same = [
            pos
            for pos in splits
            if rest[:pos].startswith("a/") and rest[:pos][2:] == rest[pos + 1 :][2:]
        ]
        position = same[0] if same else splits[-1]
        raw_a, raw_b = rest[:position], rest[position + 1 :]
    path_a = _unquote_path(raw_a, lineno)
    path_b = _unquote_path(raw_b, lineno)
    if not path_a.startswith("a/") or not path_b.startswith("b/"):
        raise ValueError(f"line {lineno}: diff --git paths must start with a/ and b/")
    return path_a[2:], path_b[2:]


def _header_path(raw: str, lineno: int) -> str | None:
    """Return the path of a ``---``/``+++`` header, or ``None`` for /dev/null."""
    token = _strip_timestamp(raw)
    if token == _DEV_NULL:
        return None
    path = _unquote_path(token, lineno)
    if path.startswith(("a/", "b/")):
        path = path[2:]
    return _validated(path, lineno)


def _metadata_path(raw: str, lineno: int) -> str:
    return _validated(_unquote_path(_strip_timestamp(raw), lineno), lineno)


def _strip_timestamp(raw: str) -> str:
    """Remove a traditional tab-separated timestamp from a header."""
    return raw.split("\t", 1)[0].rstrip()


def _unquote_path(token: str, lineno: int) -> str:
    """Return ``token`` with C-style quoting removed when it is quoted."""
    if not token.startswith('"'):
        return token
    if len(token) < 2 or not token.endswith('"'):
        raise ValueError(f"line {lineno}: unterminated quoted path: {token!r}")
    body = token[1:-1]
    out = bytearray()
    index = 0
    while index < len(body):
        char = body[index]
        if char != "\\":
            out.extend(char.encode("utf-8"))
            index += 1
            continue
        octal = body[index + 1 : index + 4]
        if len(octal) == 3 and all(digit in "01234567" for digit in octal):
            out.append(int(octal, 8) & 0xFF)
            index += 4
            continue
        if index + 1 >= len(body) or body[index + 1] not in _C_ESCAPES:
            raise ValueError(f"line {lineno}: invalid escape in quoted path: {token!r}")
        out.append(_C_ESCAPES[body[index + 1]])
        index += 2
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"line {lineno}: quoted path is not valid UTF-8") from exc


def _validated(path: str, lineno: int) -> str:
    if not path:
        raise ValueError(f"line {lineno}: empty file path")
    if path.startswith("/") or path.startswith("\\") or re.match(r"^[A-Za-z]:", path):
        raise ValueError(f"line {lineno}: absolute file path not allowed: {path!r}")
    return path
