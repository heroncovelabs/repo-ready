"""Deterministic per-file churn statistics for unified diffs.

``summarize_unified_diff`` reads Git-style or plain ``diff -u`` output and
reports, for every changed file, the number of added and deleted lines, the
number of hunks, whether the change is binary, and a coarse review risk tier.

Only counts and repository-relative POSIX paths are retained: the content of
changed lines is never stored, so secrets inside a diff cannot leak through
the summary.  Malformed input is tolerated: unrecognised lines are ignored,
truncated hunks are counted as far as they go, and files whose path is
missing, absolute, or escapes the repository are omitted.
"""

from __future__ import annotations

import codecs
import re
from dataclasses import dataclass

from .models import repo_path

RISK_LOW = "low"
RISK_MEDIUM = "medium"
RISK_HIGH = "high"
RISK_TIERS = (RISK_LOW, RISK_MEDIUM, RISK_HIGH)

# A file reaches a tier when it meets *any* of that tier's thresholds.
MEDIUM_CHURN = 100
HIGH_CHURN = 400
MEDIUM_HUNKS = 5
HIGH_HUNKS = 10

_DIFF_GIT_PREFIX = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -\d+(?:,(?P<old>\d+))? \+\d+(?:,(?P<new>\d+))? @@")
_BINARY_RE = re.compile(r"^Binary files (?P<old>.+) and (?P<new>.+) differ$")


@dataclass(frozen=True)
class FileChurn:
    """Change statistics for a single file in a diff."""

    path: str
    additions: int = 0
    deletions: int = 0
    hunks: int = 0
    binary: bool = False

    def __post_init__(self) -> None:
        for name in ("additions", "deletions", "hunks"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")

    @property
    def changes(self) -> int:
        """Total changed lines (additions plus deletions)."""
        return self.additions + self.deletions

    @property
    def risk(self) -> str:
        """Review risk tier: ``"low"``, ``"medium"``, or ``"high"``.

        High when churn reaches ``HIGH_CHURN`` lines or ``HIGH_HUNKS`` hunks;
        medium when churn reaches ``MEDIUM_CHURN``, hunks reach
        ``MEDIUM_HUNKS``, or the change is binary (opaque to line review);
        low otherwise.
        """
        if self.changes >= HIGH_CHURN or self.hunks >= HIGH_HUNKS:
            return RISK_HIGH
        if self.binary or self.changes >= MEDIUM_CHURN or self.hunks >= MEDIUM_HUNKS:
            return RISK_MEDIUM
        return RISK_LOW


@dataclass(frozen=True)
class DiffSummary:
    """Aggregate statistics for a diff; ``files`` is sorted by path."""

    files: tuple[FileChurn, ...] = ()

    @property
    def additions(self) -> int:
        """Total added lines across all files."""
        return sum(f.additions for f in self.files)

    @property
    def deletions(self) -> int:
        """Total deleted lines across all files."""
        return sum(f.deletions for f in self.files)

    @property
    def hunks(self) -> int:
        """Total hunks across all files."""
        return sum(f.hunks for f in self.files)

    @property
    def binary_files(self) -> tuple[str, ...]:
        """Paths of files with binary changes, sorted."""
        return tuple(f.path for f in self.files if f.binary)

    @property
    def risk(self) -> str:
        """Highest file risk tier, or ``"low"`` for an empty diff."""
        return max((f.risk for f in self.files), key=RISK_TIERS.index, default=RISK_LOW)


@dataclass
class _Section:
    """Raw metadata and counters for one file section of a diff."""

    git_a: str | None = None
    git_b: str | None = None
    minus: str | None = None
    plus: str | None = None
    rename_to: str | None = None
    copy_to: str | None = None
    additions: int = 0
    deletions: int = 0
    hunks: int = 0
    binary: bool = False


def summarize_unified_diff(diff_text: str) -> DiffSummary:
    """Summarize per-file churn in ``diff_text``.

    Sections that resolve to the same path are merged.  Files are sorted by
    path so identical input always yields an identical summary.  Raises
    ``TypeError`` if ``diff_text`` is not a string.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    sections: list[_Section] = []
    current: _Section | None = None

    def start() -> _Section:
        section = _Section()
        sections.append(section)
        return section

    # Split on "\n" only: str.splitlines() would also break on form feeds and
    # other separators that may legitimately appear inside changed lines.
    lines = [line.removesuffix("\r") for line in diff_text.split("\n")]
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1

        if line.startswith(_DIFF_GIT_PREFIX):
            current = start()
            current.git_a, current.git_b = _split_diff_git(line[len(_DIFF_GIT_PREFIX) :])
        elif (hunk := _HUNK_RE.match(line)) is not None:
            if current is None:
                current = start()
            current.hunks += 1
            index = _count_hunk(lines, index, hunk, current)
        elif line.startswith("--- "):
            if current is None or current.minus is not None or _has_body(current):
                current = start()
            current.minus = _header_path(line[4:])
        elif line.startswith("+++ "):
            if current is None or current.plus is not None or _has_body(current):
                current = start()
            current.plus = _header_path(line[4:])
        elif line.startswith("rename to ") and current is not None:
            current.rename_to = _header_path(line[len("rename to ") :])
        elif line.startswith("copy to ") and current is not None:
            current.copy_to = _header_path(line[len("copy to ") :])
        elif line.startswith("GIT binary patch") and current is not None:
            current.binary = True
        elif (binary := _BINARY_RE.match(line)) is not None:
            if current is None or _has_body(current):
                current = start()
                current.minus = _header_path(binary.group("old"))
                current.plus = _header_path(binary.group("new"))
            current.binary = True

    merged: dict[str, FileChurn] = {}
    for section in sections:
        path = _section_path(section)
        if path is None:
            continue
        previous = merged.get(path, FileChurn(path))
        merged[path] = FileChurn(
            path=path,
            additions=previous.additions + section.additions,
            deletions=previous.deletions + section.deletions,
            hunks=previous.hunks + section.hunks,
            binary=previous.binary or section.binary,
        )
    return DiffSummary(files=tuple(merged[path] for path in sorted(merged)))


def _count_hunk(lines: list[str], index: int, hunk: re.Match[str], section: _Section) -> int:
    """Count the body of ``hunk`` starting at ``index``; return the next index."""
    old_remaining = int(hunk.group("old") or 1)
    new_remaining = int(hunk.group("new") or 1)
    while index < len(lines) and (old_remaining > 0 or new_remaining > 0):
        line = lines[index]
        if _starts_file(lines, index):
            # Truncated hunk followed by the next file's headers.
            break
        if line.startswith("\\"):
            # "\ No newline at end of file" marker.
            index += 1
            continue
        if line.startswith("+") and new_remaining > 0:
            section.additions += 1
            new_remaining -= 1
        elif line.startswith("-") and old_remaining > 0:
            section.deletions += 1
            old_remaining -= 1
        elif (line.startswith(" ") or line == "") and old_remaining > 0 and new_remaining > 0:
            old_remaining -= 1
            new_remaining -= 1
        else:
            # Truncated or malformed hunk: stop and let the caller resume.
            break
        index += 1
    return index


def _starts_file(lines: list[str], index: int) -> bool:
    """Return whether ``lines[index]`` begins a new file section.

    A ``---``/``+++``/``@@`` triple cannot occur inside a well-formed hunk,
    because every hunk body line starts with ``+``, ``-``, space, or ``\\``.
    """
    if lines[index].startswith(_DIFF_GIT_PREFIX):
        return True
    return (
        index + 2 < len(lines)
        and lines[index].startswith("--- ")
        and lines[index + 1].startswith("+++ ")
        and _HUNK_RE.match(lines[index + 2]) is not None
    )


def _has_body(section: _Section) -> bool:
    """Return whether ``section`` already holds hunks or binary content."""
    return section.hunks > 0 or section.binary


def _section_path(section: _Section) -> str | None:
    """Pick the most specific safe path for a section, or ``None``."""
    if section.plus == _DEV_NULL:
        candidates = (section.minus, section.git_a)
    else:
        candidates = (
            section.plus,
            section.rename_to,
            section.copy_to,
            section.git_b,
            section.minus,
        )
    for candidate in candidates:
        if candidate is not None and candidate != _DEV_NULL:
            return candidate
    return None


def _header_path(raw: str) -> str | None:
    """Parse a path token from a header line into a safe repo-relative path."""
    raw = raw.strip()
    if raw.startswith('"'):
        token = _unquote(raw)
    else:
        # A literal tab separates the optional timestamp in ``diff -u`` output.
        token = raw.split("\t", 1)[0].rstrip()
    if not token:
        return None
    if token == _DEV_NULL:
        return _DEV_NULL
    if token.startswith(("a/", "b/")):
        token = token[2:]
    try:
        path = repo_path(token)
    except ValueError:
        return None
    return None if path in ("", ".") else path


def _split_diff_git(rest: str) -> tuple[str | None, str | None]:
    """Split the text after ``diff --git`` into its old and new paths."""
    rest = rest.strip()
    if rest.startswith('"'):
        end = _closing_quote(rest)
        if end is None:
            return None, None
        return _header_path(rest[: end + 1]), _header_path(rest[end + 1 :])
    # Unquoted paths may contain spaces; prefer the split where both sides agree.
    splits = [m.start() for m in re.finditer(r' (?=b/|"b/)', rest)]
    if not splits:
        return None, None
    for position in splits:
        old, new = _header_path(rest[:position]), _header_path(rest[position + 1 :])
        if old is not None and old == new:
            return old, new
    position = splits[-1]
    return _header_path(rest[:position]), _header_path(rest[position + 1 :])


def _closing_quote(text: str) -> int | None:
    """Return the index of the quote closing the C-style string at ``text[0]``."""
    index = 1
    while index < len(text):
        if text[index] == "\\":
            index += 2
            continue
        if text[index] == '"':
            return index
        index += 1
    return None


def _unquote(text: str) -> str | None:
    """Decode a Git C-style quoted path (octal escapes are UTF-8 bytes)."""
    end = _closing_quote(text)
    if end is None:
        return None
    try:
        raw = codecs.escape_decode(text[1:end].encode("utf-8"))[0]
    except ValueError:
        return None
    return raw.decode("utf-8", errors="replace")
