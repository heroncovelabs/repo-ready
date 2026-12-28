"""Per-file statistics for git unified diffs (variant d28c-114).

``parse_patch_stat`` reads the text of a git-style unified diff and reports,
for every file it touches:

- the old and new repository-relative POSIX paths;
- a status: ``added``, ``deleted``, ``modified``, ``renamed`` or ``copied``;
- the number of added and deleted lines, counted from the hunk headers so
  that content such as ``--- foo`` inside a hunk is not mistaken for a header;
- whether the file is binary (``Binary files ... differ`` or ``GIT binary patch``).

Renames and copies are detected from the ``rename from``/``rename to`` and
``copy from``/``copy to`` metadata that git writes when rename detection is on.
Files are returned sorted by their primary path (the new path, or the old path
for deletions), so the same input always yields the same ``PatchStat``.

``check_allowlist`` reports which paths fall outside a set of allowed entries.
Entries are exact paths, directory prefixes ending in ``/``, or ``fnmatch``
patterns containing ``*``, ``?`` or ``[``.

Malformed diffs raise ``PatchStatError`` (a ``ValueError``) naming the line
number and the problem; wrongly typed arguments (including ``None``) raise
``TypeError``.  Every argument is required; there are no silent defaults.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "FILE_STATUSES",
    "FileStat",
    "PatchStat",
    "PatchStatError",
    "check_allowlist",
    "parse_patch_stat",
]

FILE_STATUSES = ("added", "deleted", "modified", "renamed", "copied")

_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)
_SIMILARITY_RE = re.compile(r"^(?:dis)?similarity index \d{1,3}%$")
_MODE_RE = re.compile(r"^[0-7]{6}$")
_INDEX_RE = re.compile(r"^[0-9a-fA-F]+\.\.[0-9a-fA-F]+(?: \d+)?$")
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
_OCTAL_RE = re.compile(r"[0-7]{3}")
_DEV_NULL = "/dev/null"
_DIFF_GIT = "diff --git "
_BINARY_PREFIX = "Binary files "
_GIT_BINARY = "GIT binary patch"


class PatchStatError(ValueError):
    """Raised when a diff is malformed; the message names the line number."""


@dataclass(frozen=True)
class FileStat:
    """Statistics for one file touched by a diff.

    ``old_path`` is ``None`` for added files and ``new_path`` is ``None`` for
    deleted files.  ``path`` is the primary path used for ordering: the new
    path, or the old path for deletions.
    """

    path: str
    old_path: str | None
    new_path: str | None
    status: str
    additions: int
    deletions: int
    binary: bool

    def __post_init__(self) -> None:
        for name in ("path", "old_path", "new_path"):
            value = getattr(self, name)
            if value is not None and type(value) is not str:
                raise TypeError(f"{name} must be a str or None")
        if self.status not in FILE_STATUSES:
            raise ValueError(f"unknown file status: {self.status!r}")
        for name in ("additions", "deletions"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative int")
        if type(self.binary) is not bool:
            raise TypeError("binary must be a bool")


@dataclass(frozen=True)
class PatchStat:
    """All per-file statistics of one diff, sorted by ``FileStat.path``."""

    files: tuple[FileStat, ...]

    @property
    def paths(self) -> tuple[str, ...]:
        """Primary path of every file, in order."""
        return tuple(f.path for f in self.files)

    @property
    def files_changed(self) -> int:
        return len(self.files)

    @property
    def total_additions(self) -> int:
        return sum(f.additions for f in self.files)

    @property
    def total_deletions(self) -> int:
        return sum(f.deletions for f in self.files)


# ---------------------------------------------------------------- path helpers


def _check_path(path: str, where: str) -> str:
    """Validate a repository-relative POSIX path; ``where`` names its origin."""
    if not path:
        raise PatchStatError(f"{where}: empty path")
    if "\x00" in path or "\n" in path or "\r" in path:
        raise PatchStatError(f"{where}: path contains control characters")
    if path.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", path):
        raise PatchStatError(f"{where}: path must be repository-relative")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise PatchStatError(f"{where}: path has an empty or dot segment")
    return path


def _unquote(token: str, lineno: int) -> str:
    """Decode a git C-style quoted path (``"..."`` with escapes)."""
    body = token[1:-1]
    out = bytearray()
    i = 0
    while i < len(body):
        ch = body[i]
        if ch != "\\":
            out.extend(ch.encode("utf-8"))
            i += 1
            continue
        if i + 1 >= len(body):
            raise PatchStatError(f"line {lineno}: dangling escape in quoted path")
        nxt = body[i + 1]
        if nxt in _ESCAPES:
            out.append(_ESCAPES[nxt])
            i += 2
        elif _OCTAL_RE.fullmatch(body[i + 1 : i + 4]):
            out.append(int(body[i + 1 : i + 4], 8) & 0xFF)
            i += 4
        else:
            raise PatchStatError(f"line {lineno}: invalid escape in quoted path")
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PatchStatError(f"line {lineno}: quoted path is not UTF-8") from exc


def _read_token(text: str, lineno: int) -> tuple[str, str]:
    """Split a leading path token (quoted or bare) from ``text``.

    Returns ``(token_value, remainder)``; the remainder has the separating
    space removed.  Bare tokens end at the first space.
    """
    if text.startswith('"'):
        i = 1
        while i < len(text):
            if text[i] == "\\":
                i += 2
                continue
            if text[i] == '"':
                raw = text[: i + 1]
                rest = text[i + 1 :]
                if rest and not rest.startswith(" "):
                    raise PatchStatError(f"line {lineno}: garbage after quoted path")
                return _unquote(raw, lineno), rest[1:]
            i += 1
        raise PatchStatError(f"line {lineno}: unterminated quoted path")
    end = text.find(" ")
    if end < 0:
        return text, ""
    return text[:end], text[end + 1 :]


def _strip_side(value: str, side: str, lineno: int) -> str | None:
    """Turn the value of a ``---``/``+++`` line into a path (``None`` for /dev/null)."""
    if value.startswith('"'):
        raw, _ = _read_token(value, lineno)
    else:
        raw = value.split("\t", 1)[0]
    if raw == _DEV_NULL:
        return None
    prefix = side + "/"
    if not raw.startswith(prefix):
        raise PatchStatError(f"line {lineno}: expected {prefix!r} prefix")
    return _check_path(raw[len(prefix) :], f"line {lineno}")


def _split_git_header(rest: str, lineno: int) -> tuple[str, str]:
    """Split the ``a/X b/Y`` part of a ``diff --git`` line into two paths."""
    if rest.startswith('"'):
        first, after = _read_token(rest, lineno)
        second, tail = _read_token(after, lineno)
        if tail:
            raise PatchStatError(f"line {lineno}: garbage after diff header")
        old, new = first, second
    else:
        if not rest.startswith("a/"):
            raise PatchStatError(f"line {lineno}: diff header must start with a/")
        candidates = []
        pos = rest.find(" b/")
        while pos >= 0:
            candidates.append(pos)
            pos = rest.find(" b/", pos + 1)
        if not candidates:
            raise PatchStatError(f"line {lineno}: diff header lacks b/ path")
        # Prefer the split where both sides name the same file (the common case
        # for modifications); otherwise fall back to the first separator.
        same = [p for p in candidates if rest[2:p] == rest[p + 3 :]]
        split = same[0] if same else candidates[0]
        old, new = rest[:split], rest[split + 1 :]
        if not new:
            raise PatchStatError(f"line {lineno}: diff header lacks b/ path")
    if not old.startswith("a/") or not new.startswith("b/"):
        raise PatchStatError(f"line {lineno}: diff header must use a/ and b/ prefixes")
    return _check_path(old[2:], f"line {lineno}"), _check_path(new[2:], f"line {lineno}")


def _meta_path(value: str, lineno: int) -> str:
    """Path from a ``rename``/``copy`` metadata line (no prefix)."""
    if value.startswith('"'):
        raw, rest = _read_token(value, lineno)
        if rest:
            raise PatchStatError(f"line {lineno}: garbage after quoted path")
        return _check_path(raw, f"line {lineno}")
    return _check_path(value, f"line {lineno}")


# ------------------------------------------------------------------- parser


@dataclass
class _Section:
    """Metadata gathered for one file while scanning the diff."""

    lineno: int
    git_old: str | None = None
    git_new: str | None = None
    old_side: str | None = None
    new_side: str | None = None
    saw_old_side: bool = False
    saw_new_side: bool = False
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
    remaining_old: int = 0
    remaining_new: int = 0
    in_binary_patch: bool = False

    @property
    def in_hunk(self) -> bool:
        return self.remaining_old > 0 or self.remaining_new > 0

    def finish(self) -> FileStat:
        if self.in_hunk:
            raise PatchStatError(f"line {self.lineno}: hunk ends before its counts are met")
        if self.rename_from is not None or self.rename_to is not None:
            if self.rename_from is None or self.rename_to is None:
                raise PatchStatError(f"line {self.lineno}: incomplete rename metadata")
            if self.rename_from == self.rename_to:
                raise PatchStatError(f"line {self.lineno}: rename to the same path")
            return self._stat(self.rename_from, self.rename_to, "renamed")
        if self.copy_from is not None or self.copy_to is not None:
            if self.copy_from is None or self.copy_to is None:
                raise PatchStatError(f"line {self.lineno}: incomplete copy metadata")
            return self._stat(self.copy_from, self.copy_to, "copied")

        old = self.old_side if self.saw_old_side else self.git_old
        new = self.new_side if self.saw_new_side else self.git_new
        if self.saw_old_side and self.git_old is not None and old is not None:
            if old != self.git_old:
                raise PatchStatError(f"line {self.lineno}: header and --- paths disagree")
        if self.saw_new_side and self.git_new is not None and new is not None:
            if new != self.git_new:
                raise PatchStatError(f"line {self.lineno}: header and +++ paths disagree")
        if self.new_file:
            old = None
        if self.deleted_file:
            new = None
        if old is None and new is None:
            raise PatchStatError(f"line {self.lineno}: file section has no path")
        if old is not None and new is not None and old != new:
            raise PatchStatError(f"line {self.lineno}: paths differ without rename metadata")
        if old is None:
            status = "added"
        elif new is None:
            status = "deleted"
        else:
            status = "modified"
        return self._stat(old, new, status)

    def _stat(self, old: str | None, new: str | None, status: str) -> FileStat:
        primary = new if new is not None else old
        assert primary is not None
        return FileStat(
            path=primary,
            old_path=old,
            new_path=new,
            status=status,
            additions=self.additions,
            deletions=self.deletions,
            binary=self.binary,
        )


def _parse_hunk_header(line: str, lineno: int) -> tuple[int, int]:
    match = _HUNK_RE.match(line)
    if match is None:
        raise PatchStatError(f"line {lineno}: malformed hunk header")
    old_count = int(match["old_count"]) if match["old_count"] is not None else 1
    new_count = int(match["new_count"]) if match["new_count"] is not None else 1
    return old_count, new_count


def _parse_section_line(sec: _Section, line: str, lineno: int) -> None:
    """Handle one non-hunk line that belongs to the current file."""
    if line.startswith("--- "):
        if sec.saw_old_side or sec.hunks:
            raise PatchStatError(f"line {lineno}: unexpected --- line")
        sec.old_side = _strip_side(line[4:], "a", lineno)
        sec.saw_old_side = True
    elif line.startswith("+++ "):
        if not sec.saw_old_side or sec.saw_new_side or sec.hunks:
            raise PatchStatError(f"line {lineno}: unexpected +++ line")
        sec.new_side = _strip_side(line[4:], "b", lineno)
        sec.saw_new_side = True
    elif line.startswith("\\"):
        pass  # "\ No newline at end of file" after a completed hunk
    elif line.startswith("@@"):
        if not sec.saw_new_side and not sec.binary:
            raise PatchStatError(f"line {lineno}: hunk before +++ line")
        sec.remaining_old, sec.remaining_new = _parse_hunk_header(line, lineno)
        sec.hunks += 1
    elif line.startswith("rename from "):
        sec.rename_from = _meta_path(line[len("rename from ") :], lineno)
    elif line.startswith("rename to "):
        sec.rename_to = _meta_path(line[len("rename to ") :], lineno)
    elif line.startswith("copy from "):
        sec.copy_from = _meta_path(line[len("copy from ") :], lineno)
    elif line.startswith("copy to "):
        sec.copy_to = _meta_path(line[len("copy to ") :], lineno)
    elif line.startswith("new file mode "):
        _check_mode(line[len("new file mode ") :], lineno)
        sec.new_file = True
    elif line.startswith("deleted file mode "):
        _check_mode(line[len("deleted file mode ") :], lineno)
        sec.deleted_file = True
    elif line.startswith(("old mode ", "new mode ")):
        _check_mode(line.split(" ", 2)[2], lineno)
    elif line.startswith("index "):
        if not _INDEX_RE.match(line[len("index ") :]):
            raise PatchStatError(f"line {lineno}: malformed index line")
    elif _SIMILARITY_RE.match(line):
        pass
    elif line.startswith(_BINARY_PREFIX) and line.endswith(" differ"):
        sec.binary = True
    elif line == _GIT_BINARY:
        sec.binary = True
        sec.in_binary_patch = True
    else:
        raise PatchStatError(f"line {lineno}: unrecognized diff line")


def _check_mode(value: str, lineno: int) -> None:
    if not _MODE_RE.match(value):
        raise PatchStatError(f"line {lineno}: malformed file mode")


def _apply_hunk_line(sec: _Section, line: str, lineno: int) -> None:
    """Count one line inside a hunk, consuming the hunk's line budgets."""
    op = line[:1]
    if op == "\\":
        return  # "\ No newline at end of file"
    if op == "+":
        if sec.remaining_new <= 0:
            raise PatchStatError(f"line {lineno}: more + lines than hunk header allows")
        sec.remaining_new -= 1
        sec.additions += 1
    elif op == "-":
        if sec.remaining_old <= 0:
            raise PatchStatError(f"line {lineno}: more - lines than hunk header allows")
        sec.remaining_old -= 1
        sec.deletions += 1
    elif op in (" ", ""):
        # An empty line is a context line whose leading space was stripped.
        if sec.remaining_old <= 0 or sec.remaining_new <= 0:
            raise PatchStatError(f"line {lineno}: context line beyond hunk header counts")
        sec.remaining_old -= 1
        sec.remaining_new -= 1
    else:
        raise PatchStatError(f"line {lineno}: invalid hunk line")


def parse_patch_stat(text: str) -> PatchStat:
    """Parse a git unified diff into a ``PatchStat``.

    An empty (or whitespace-only) diff yields a ``PatchStat`` with no files.
    Raises ``TypeError`` if ``text`` is not a ``str`` and ``PatchStatError``
    for malformed content.
    """
    if type(text) is not str:
        raise TypeError("text must be a str")

    sections: list[_Section] = []
    current: _Section | None = None
    lines = text.split("\n")
    for index, line in enumerate(lines):
        lineno = index + 1
        if current is not None and current.in_binary_patch and not line.startswith(_DIFF_GIT):
            continue  # base85 payload of a GIT binary patch
        if current is not None and current.in_hunk:
            _apply_hunk_line(current, line, lineno)
            continue
        if line.startswith(_DIFF_GIT):
            if current is not None:
                sections.append(current)
            current = _Section(lineno=lineno)
            current.git_old, current.git_new = _split_git_header(
                line[len(_DIFF_GIT) :], lineno
            )
            continue
        if line.strip() == "":
            continue
        if current is None or (
            line.startswith("--- ") and (current.saw_old_side or current.hunks)
        ):
            if line.startswith("--- "):
                # Plain unified diff without a git header: start a new file.
                if current is not None:
                    sections.append(current)
                current = _Section(lineno=lineno)
            else:
                raise PatchStatError(f"line {lineno}: content before a file header")
        _parse_section_line(current, line, lineno)
    if current is not None:
        sections.append(current)

    files = sorted((sec.finish() for sec in sections), key=lambda f: f.path)
    seen: set[str] = set()
    for stat in files:
        if stat.path in seen:
            raise PatchStatError(f"duplicate file entry: {stat.path!r}")
        seen.add(stat.path)
    return PatchStat(files=tuple(files))


# ----------------------------------------------------------------- allowlist


def _check_entry(entry: str) -> str:
    if type(entry) is not str:
        raise TypeError("allowlist entries must be str")
    if not entry or entry.startswith("/") or "\x00" in entry:
        raise ValueError(f"invalid allowlist entry: {entry!r}")
    if any(part in ("", "..") for part in entry.rstrip("/").split("/")):
        raise ValueError(f"invalid allowlist entry: {entry!r}")
    return entry


def check_allowlist(paths: Iterable[str], allowlist: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths that match no allowlist entry.

    ``paths`` may be any iterable of repository-relative POSIX paths (for
    example ``PatchStat.paths``).  Every path and every entry is type-checked
    before matching, so a wrong value is reported even if it would not change
    the result.  An empty allowlist allows nothing.
    """
    if isinstance(paths, (str, bytes)) or isinstance(allowlist, (str, bytes)):
        raise TypeError("paths and allowlist must be iterables of str, not str")
    checked_paths = []
    for path in paths:
        if type(path) is not str:
            raise TypeError("paths must contain only str")
        checked_paths.append(_check_path(path, f"path {path!r}"))
    entries = [_check_entry(entry) for entry in allowlist]

    def allowed(path: str) -> bool:
        for entry in entries:
            if entry.endswith("/"):
                if path.startswith(entry):
                    return True
            elif any(ch in entry for ch in "*?["):
                if fnmatchcase(path, entry):
                    return True
            elif path == entry:
                return True
        return False

    return tuple(sorted({p for p in checked_paths if not allowed(p)}))
