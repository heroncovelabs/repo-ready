"""Unified diff header parsing and added/removed line counting (variant d28b-105).

Stdlib-only.  The parser understands unified diffs as emitted by Git (and plain
``diff -u``): ``diff --git`` headers, ``---``/``+++`` file headers, ``rename to``
metadata, C-style quoted paths and hunk headers.  Hunk bodies are counted using
the line counts declared in each ``@@`` header, so content lines that happen to
start with ``---`` or ``+++`` are counted as changes, not as file headers.

Results are deterministic: files are sorted by path and extensions by name.
Malformed input raises :class:`ValueError`; wrong argument types raise
:class:`TypeError`.

Paths are reported without the ``a/`` / ``b/`` Git prefixes.  Deleted files are
reported under their old path; every other file is reported under its new path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

__all__ = [
    "DiffHeader",
    "ExtensionDiffSummary",
    "FileDiffSummary",
    "DiffSummary",
    "parse_diff_header",
    "diff_summary",
    "extension_of",
]

_DEV_NULL = "/dev/null"
_GIT_PREFIX = "diff --git "
_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@(?: .*)?$"
)
_ESCAPES = {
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


@dataclass(frozen=True)
class DiffHeader:
    """A parsed file header line.

    ``kind`` is ``"git"`` for ``diff --git``, ``"old"`` for ``---``, ``"new"``
    for ``+++`` and ``"rename"`` for ``rename to``/``copy to``.  ``path`` is
    ``None`` when the header names ``/dev/null``.
    """

    kind: str
    path: str | None


@dataclass(frozen=True)
class FileDiffSummary:
    """Added and removed line counts for one path."""

    path: str
    extension: str
    added: int
    removed: int

    def __post_init__(self) -> None:
        _check_path(self.path)
        _check_count(self.added, "added")
        _check_count(self.removed, "removed")
        if self.extension != extension_of(self.path):
            raise ValueError(
                f"extension {self.extension!r} does not match path {self.path!r}"
            )


@dataclass(frozen=True)
class ExtensionDiffSummary:
    """Added and removed line counts aggregated over one extension.

    The empty string names files without an extension.
    """

    extension: str
    files: int
    added: int
    removed: int

    def __post_init__(self) -> None:
        if not isinstance(self.extension, str):
            raise TypeError("extension must be a str")
        _check_count(self.files, "files")
        _check_count(self.added, "added")
        _check_count(self.removed, "removed")


@dataclass(frozen=True)
class DiffSummary:
    """Per-path and per-extension summary of one unified diff."""

    files: tuple[FileDiffSummary, ...] = field(default=())
    extensions: tuple[ExtensionDiffSummary, ...] = field(default=())

    @property
    def total_added(self) -> int:
        return sum(item.added for item in self.files)

    @property
    def total_removed(self) -> int:
        return sum(item.removed for item in self.files)


def extension_of(path: str) -> str:
    """Return the final suffix of the basename of ``path`` (``""`` if none)."""
    if not isinstance(path, str):
        raise TypeError("path must be a str")
    return PurePosixPath(path).suffix


def _check_count(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _check_path(path: object) -> None:
    if not isinstance(path, str):
        raise TypeError("path must be a str")
    if not path or "\x00" in path:
        raise ValueError(f"invalid path {path!r}")
    if path.startswith("/"):
        raise ValueError(f"absolute path not allowed: {path!r}")
    if any(part in ("", "..") for part in path.split("/")):
        raise ValueError(f"unsafe path: {path!r}")


def _unquote(token: str) -> str:
    """Decode a C-style quoted Git path (the token includes the quotes)."""
    if len(token) < 2 or not token.endswith('"'):
        raise ValueError(f"unterminated quoted path: {token!r}")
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
            raise ValueError(f"dangling escape in {token!r}")
        nxt = body[i]
        if nxt in "01234567":
            digits = body[i : i + 3]
            if len(digits) != 3 or any(d not in "01234567" for d in digits):
                raise ValueError(f"invalid octal escape in {token!r}")
            value = int(digits, 8)
            if value > 0xFF:
                raise ValueError(f"invalid octal escape in {token!r}")
            out.append(value)
            i += 3
        elif nxt in _ESCAPES:
            out.append(_ESCAPES[nxt])
            i += 1
        else:
            raise ValueError(f"invalid escape in {token!r}")
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"path is not valid UTF-8: {token!r}") from exc


def _split_token(text: str) -> tuple[str, str]:
    """Split the first path token off ``text``; return (token, rest)."""
    if text.startswith('"'):
        i = 1
        while i < len(text):
            if text[i] == "\\":
                i += 2
                continue
            if text[i] == '"':
                return text[: i + 1], text[i + 1 :]
            i += 1
        raise ValueError(f"unterminated quoted path: {text!r}")
    return text, ""


def _strip_prefix(path: str, prefix: str) -> str:
    if path.startswith(prefix):
        return path[len(prefix) :]
    return path


def _side_path(raw: str, prefix: str) -> str | None:
    """Turn the raw ``---``/``+++`` payload into a path (``None`` = /dev/null)."""
    raw = raw.split("\t", 1)[0].rstrip("\r")
    if raw.startswith('"'):
        if len(raw) < 2 or not raw.endswith('"'):
            raise ValueError(f"unterminated quoted path: {raw!r}")
        value = _unquote(raw)
    else:
        value = raw
    if value == _DEV_NULL:
        return None
    path = _strip_prefix(value, prefix)
    _check_path(path)
    return path


def _git_header_path(rest: str) -> str:
    """Return the new-side (``b/``) path of a ``diff --git`` header payload."""
    if rest.startswith('"'):
        old_token, after = _split_token(rest)
        if not after.startswith(" "):
            raise ValueError(f"malformed diff header: {rest!r}")
        new_token = after[1:]
        if not new_token.startswith('"'):
            if not new_token.startswith("b/"):
                raise ValueError(f"malformed diff header: {rest!r}")
            value = new_token
        else:
            value = _unquote(new_token)
        path = _strip_prefix(value, "b/")
        _check_path(path)
        return path
    if not rest.startswith("a/"):
        raise ValueError(f"malformed diff header: {rest!r}")
    idx = rest.find(" b/")
    if idx < 0:
        raise ValueError(f"malformed diff header: {rest!r}")
    path = rest[idx + 3 :]
    _check_path(path)
    return path


def parse_diff_header(line: str) -> DiffHeader:
    """Parse one file-header line of a unified diff.

    Accepts ``diff --git a/X b/Y``, ``--- <old>``, ``+++ <new>``,
    ``rename to X`` and ``copy to X``.  Raises :class:`ValueError` for any other
    input, including hunk headers.
    """
    if not isinstance(line, str):
        raise TypeError("line must be a str")
    line = line.rstrip("\r")
    if line.startswith(_GIT_PREFIX):
        return DiffHeader("git", _git_header_path(line[len(_GIT_PREFIX) :]))
    if line.startswith("--- "):
        return DiffHeader("old", _side_path(line[4:], "a/"))
    if line.startswith("+++ "):
        return DiffHeader("new", _side_path(line[4:], "b/"))
    for keyword in ("rename to ", "copy to "):
        if line.startswith(keyword):
            payload = line[len(keyword) :]
            if payload.startswith('"'):
                path = _unquote(payload)
            else:
                path = payload
            _check_path(path)
            return DiffHeader("rename", path)
    raise ValueError(f"not a file header: {line!r}")


@dataclass
class _Section:
    path: str | None = None
    added: int = 0
    removed: int = 0
    old_path: str | None = None
    old_seen: bool = False
    new_seen: bool = False
    git_path: str | None = None
    rename_path: str | None = None


def _finish(section: _Section, lineno: int) -> FileDiffSummary:
    # Preference: new side, rename target, old side (deleted file), git header.
    if section.new_seen and section.path is not None:
        path = section.path
    elif section.rename_path is not None:
        path = section.rename_path
    elif section.old_seen and section.old_path is not None:
        path = section.old_path
    else:
        path = section.git_path
    if path is None:
        raise ValueError(f"file section ending at line {lineno} has no path")
    return FileDiffSummary(
        path=path,
        extension=extension_of(path),
        added=section.added,
        removed=section.removed,
    )


def diff_summary(text: str) -> DiffSummary:
    """Count added and removed lines per path and per extension in ``text``.

    Empty input yields an empty summary.  Raises :class:`TypeError` if ``text``
    is not a str and :class:`ValueError` for malformed diffs (bad hunk headers,
    hunks whose body disagrees with their declared counts, unknown lines inside
    a hunk, or unsafe paths).
    """
    if not isinstance(text, str):
        raise TypeError("diff text must be a str")

    sections: list[_Section] = []
    current: _Section | None = None
    old_remaining = new_remaining = 0
    hunk_start = 0

    for lineno, raw in enumerate(text.split("\n"), start=1):
        line = raw[:-1] if raw.endswith("\r") else raw

        if old_remaining or new_remaining:
            if line.startswith("+"):
                new_remaining -= 1
                current.added += 1  # type: ignore[union-attr]
            elif line.startswith("-"):
                old_remaining -= 1
                current.removed += 1  # type: ignore[union-attr]
            elif line.startswith(" "):
                old_remaining -= 1
                new_remaining -= 1
            elif line.startswith("\\"):
                pass
            else:
                raise ValueError(f"unexpected line {lineno} inside hunk: {line!r}")
            if old_remaining < 0 or new_remaining < 0:
                raise ValueError(f"hunk starting at line {hunk_start} has extra lines")
            continue

        if line.startswith(_GIT_PREFIX):
            current = _Section(git_path=parse_diff_header(line).path)
            sections.append(current)
        elif line.startswith("--- "):
            if current is None or current.old_seen or current.new_seen:
                current = _Section()
                sections.append(current)
            header = parse_diff_header(line)
            current.old_seen = True
            current.old_path = header.path
        elif line.startswith("+++ "):
            if current is None or current.new_seen:
                current = _Section()
                sections.append(current)
            header = parse_diff_header(line)
            current.new_seen = True
            current.path = header.path
        elif line.startswith("rename to ") or line.startswith("copy to "):
            if current is None:
                raise ValueError(f"rename header without file at line {lineno}")
            current.rename_path = parse_diff_header(line).path
        elif line.startswith("@@"):
            match = _HUNK_RE.match(line)
            if match is None:
                raise ValueError(f"malformed hunk header at line {lineno}: {line!r}")
            if current is None:
                raise ValueError(f"hunk without file header at line {lineno}")
            old_remaining = int(match.group("old_count") or 1)
            new_remaining = int(match.group("new_count") or 1)
            hunk_start = lineno
        elif line.startswith("+") or line.startswith("-"):
            raise ValueError(f"change line outside a hunk at line {lineno}: {line!r}")
        # Other lines (index, mode, similarity, Binary files, etc.) are metadata.

    if old_remaining or new_remaining:
        raise ValueError(f"hunk starting at line {hunk_start} is truncated")

    files: dict[str, FileDiffSummary] = {}
    for section in sections:
        item = _finish(section, len(text))
        if item.path in files:
            prev = files[item.path]
            item = FileDiffSummary(
                path=item.path,
                extension=item.extension,
                added=prev.added + item.added,
                removed=prev.removed + item.removed,
            )
        files[item.path] = item

    ordered = tuple(files[path] for path in sorted(files))

    by_ext: dict[str, list[int]] = {}
    for item in ordered:
        slot = by_ext.setdefault(item.extension, [0, 0, 0])
        slot[0] += 1
        slot[1] += item.added
        slot[2] += item.removed
    extensions = tuple(
        ExtensionDiffSummary(extension=ext, files=v[0], added=v[1], removed=v[2])
        for ext, v in sorted(by_ext.items())
    )
    return DiffSummary(files=ordered, extensions=extensions)
