"""Scan repository text for stale ``TODO``/``FIXME``/``HACK`` markers.

``scan_stale_todo_markers(files)`` is a pure, offline, standard-library scan.
``files`` maps repository-relative paths to source text (``str``, or ``bytes``
decoded as UTF-8 with replacement).  Nothing is imported, executed, read from
disk or clocked, so the same input always yields the same report.  The scan
suits a public repo or a private repo alike, and its output is plain text a
Graded job can attach without naming any person, product or service.

Marker rules
------------
A marker is an upper-case ``TODO``, ``FIXME`` or ``HACK`` that stands as a
whole word in a *comment*: ``# TODO: split this`` and ``// FIXME(owner)``
count, while ``todo``, ``TODOS``, ``XXXL`` and a marker inside a quoted
string literal do not.  Matching is case-sensitive.

Comment syntax is chosen from the file suffix:

- ``.py`` / ``.pyi``: ``#`` comments, with single-line and triple-quoted
  string literals skipped so a ``#`` inside a literal is not a comment.
- ``.sh`` / ``.bash`` / ``.zsh``: ``#`` comments, with single-quoted and
  double-quoted strings skipped.  Heredoc bodies (``<<EOF`` ... ``EOF``) are
  skipped whole.
- ``.js`` / ``.jsx`` / ``.mjs`` / ``.cjs`` / ``.ts`` / ``.tsx`` / ``.mts`` /
  ``.cts`` / ``.go`` / ``.c`` / ``.h`` / ``.cc`` / ``.cpp`` / ``.hpp`` /
  ``.java`` / ``.kt`` / ``.swift`` / ``.rs``: ``//`` line comments and
  ``/* ... */`` block comments, with quoted strings, template literals and
  Go/Rust raw strings skipped.
- Any other file (``.md``, ``.txt``, ``.yml``, ``Makefile`` ...): every line
  is read as comment text, so every marker on every line counts.

Every occurrence counts, so one line may contribute several markers.  A
marker is reported at its 1-based line and 1-based column in the original
line.  Each hit carries the bounded, whitespace-collapsed comment text of
its line with the leading comment delimiter removed.

Directory grouping
------------------
Files with at least one marker become one :class:`DirectoryDebt` group per
directory (``"."`` for repository-root files), holding the sorted file
paths, the group's :class:`MarkerHit` entries and per-marker counts.  Groups
are ordered by marker total descending and then by directory, so the hottest
directory leads.

Task stubs
----------
:func:`build_task_stubs` turns the top ``max_tasks`` groups into bounded
:class:`TaskStub` entries: a stable ``TODO-001``-style id, a title capped at
:data:`MAX_TITLE_LENGTH` characters, at most ``max_paths_per_task`` sorted
``allowed_paths`` and a short ``acceptance`` tuple.  Stubs are plain data;
nothing is written to disk.

Errors
------
``TypeError`` for a non-mapping ``files``, a non-string path, content that
is neither ``str`` nor ``bytes``, or a non-integer limit.  ``ValueError``
for a blank or escaping path and for a negative limit.  These are checked
before any scanning happens.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "DEFAULT_MAX_PATHS_PER_TASK",
    "DEFAULT_MAX_TASKS",
    "MARKERS",
    "MAX_MARKER_TEXT_LENGTH",
    "MAX_TITLE_LENGTH",
    "ROOT_DIRECTORY",
    "DirectoryDebt",
    "MarkerHit",
    "StaleMarkerReport",
    "TaskStub",
    "build_task_stubs",
    "render_markdown",
    "scan_stale_todo_markers",
    "top_groups",
]

MARKERS: tuple[str, ...] = ("FIXME", "HACK", "TODO")
DEFAULT_MAX_TASKS = 5
DEFAULT_MAX_PATHS_PER_TASK = 10
MAX_TITLE_LENGTH = 80
MAX_MARKER_TEXT_LENGTH = 120
ROOT_DIRECTORY = "."

_MARKER_RE = re.compile(r"\b(FIXME|HACK|TODO)\b")
_HEREDOC_RE = re.compile(r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?")

_HASH_SUFFIXES = frozenset({".py", ".pyi", ".sh", ".bash", ".zsh"})
_SHELL_SUFFIXES = frozenset({".sh", ".bash", ".zsh"})
_SLASH_SUFFIXES = frozenset(
    {
        ".js",
        ".jsx",
        ".mjs",
        ".cjs",
        ".ts",
        ".tsx",
        ".mts",
        ".cts",
        ".go",
        ".c",
        ".h",
        ".cc",
        ".cpp",
        ".hpp",
        ".java",
        ".kt",
        ".swift",
        ".rs",
    }
)
_BACKTICK_STRING_SUFFIXES = frozenset(
    {".go", ".rs", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".mts", ".cts"}
)


@dataclass(frozen=True)
class MarkerHit:
    """One marker occurrence inside a file's comment text.

    ``line`` and ``column`` are 1-based and count from the start of the
    original line.  ``text`` is the bounded, whitespace-collapsed comment
    text of the line with the leading comment delimiter removed.
    """

    path: str
    line: int
    column: int
    marker: str
    text: str

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "line": self.line,
            "column": self.column,
            "marker": self.marker,
            "text": self.text,
        }


@dataclass(frozen=True)
class DirectoryDebt:
    """Marker debt grouped under one directory.

    ``directory`` is ``"."`` for repository-root files.  ``paths`` and
    ``findings`` are sorted by path, then position; ``counts`` holds an
    entry for every marker in :data:`MARKERS`, zeros included.
    """

    directory: str
    paths: tuple[str, ...]
    findings: tuple[MarkerHit, ...]
    counts: dict[str, int]

    @property
    def total(self) -> int:
        """Return the number of marker occurrences in the group."""
        return len(self.findings)

    def to_dict(self) -> dict[str, object]:
        return {
            "directory": self.directory,
            "paths": list(self.paths),
            "findings": [hit.to_dict() for hit in self.findings],
            "counts": dict(self.counts),
            "total": self.total,
        }


@dataclass(frozen=True)
class TaskStub:
    """A bounded task derived from one directory's marker debt.

    ``allowed_paths`` holds at most the requested number of sorted files from
    the group.  ``title`` is one line of at most :data:`MAX_TITLE_LENGTH`
    characters and ``acceptance`` is a short tuple of fixed criteria.
    """

    id: str
    directory: str
    title: str
    total: int
    allowed_paths: tuple[str, ...]
    acceptance: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "directory": self.directory,
            "title": self.title,
            "total": self.total,
            "allowed_paths": list(self.allowed_paths),
            "acceptance": list(self.acceptance),
        }


@dataclass(frozen=True)
class StaleMarkerReport:
    """Result of :func:`scan_stale_todo_markers`.

    ``files_scanned`` counts the files that were decoded and inspected and
    ``files_with_markers`` the ones holding at least one :class:`MarkerHit`.
    """

    files_scanned: int
    files_with_markers: int
    total_markers: int
    marker_totals: dict[str, int]
    groups: tuple[DirectoryDebt, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "files_scanned": self.files_scanned,
            "files_with_markers": self.files_with_markers,
            "total_markers": self.total_markers,
            "marker_totals": dict(self.marker_totals),
            "groups": [group.to_dict() for group in self.groups],
        }


def scan_stale_todo_markers(files: Mapping[str, str | bytes]) -> StaleMarkerReport:
    """Return the marker hits and directory groups for ``files``.

    See the module docstring for the input shape, comment rules and ordering.
    Input insertion order never affects the result.

    Raises:
        TypeError: ``files`` is not a mapping, a path is not a string, or a
            content value is neither ``str`` nor ``bytes``.
        ValueError: a path is blank, absolute or escapes the repository.
    """
    entries = _normalize_files(files)

    hits: list[MarkerHit] = []
    for path, text in entries:
        hits.extend(_scan_file(path, text))
    hits.sort(key=lambda hit: (hit.path, hit.line, hit.column, hit.marker))

    marker_totals = {marker: 0 for marker in MARKERS}
    for hit in hits:
        marker_totals[hit.marker] += 1

    grouped: dict[str, list[MarkerHit]] = {}
    for hit in hits:
        grouped.setdefault(_directory_of(hit.path), []).append(hit)

    groups: list[DirectoryDebt] = []
    for directory, group_hits in grouped.items():
        counts = {marker: 0 for marker in MARKERS}
        for hit in group_hits:
            counts[hit.marker] += 1
        groups.append(
            DirectoryDebt(
                directory=directory,
                paths=tuple(sorted({hit.path for hit in group_hits})),
                findings=tuple(group_hits),
                counts=counts,
            )
        )
    groups.sort(key=lambda group: (-group.total, group.directory))

    return StaleMarkerReport(
        files_scanned=len({path for path, _ in entries}),
        files_with_markers=len({hit.path for hit in hits}),
        total_markers=len(hits),
        marker_totals=marker_totals,
        groups=tuple(groups),
    )


def top_groups(
    report: StaleMarkerReport, limit: int = DEFAULT_MAX_TASKS
) -> tuple[DirectoryDebt, ...]:
    """Return the first ``limit`` groups of ``report.groups``.

    ``report.groups`` is already in descending-total, directory order, so the
    result is the hottest directories.  A ``limit`` of ``0`` yields ``()``
    and a ``limit`` larger than the group count yields every group.

    Raises:
        TypeError: ``report`` is not a :class:`StaleMarkerReport`, or
            ``limit`` is not an integer.
        ValueError: ``limit`` is negative.
    """
    if not isinstance(report, StaleMarkerReport):
        raise TypeError(f"report must be a StaleMarkerReport, got {type(report).__name__}")
    _require_non_negative_int("limit", limit)
    return report.groups[:limit]


def build_task_stubs(
    report: StaleMarkerReport,
    *,
    max_tasks: int = DEFAULT_MAX_TASKS,
    max_paths_per_task: int = DEFAULT_MAX_PATHS_PER_TASK,
) -> tuple[TaskStub, ...]:
    """Return bounded task stubs for the ``max_tasks`` hottest groups.

    Groups keep the descending-total, directory order of ``report.groups``.
    Each stub lists the first ``max_paths_per_task`` sorted files of its
    group so the stub stays actionable.

    Raises:
        TypeError: ``report`` is not a :class:`StaleMarkerReport`, or a limit
            is not an integer.
        ValueError: a limit is negative.
    """
    if not isinstance(report, StaleMarkerReport):
        raise TypeError(f"report must be a StaleMarkerReport, got {type(report).__name__}")
    _require_non_negative_int("max_tasks", max_tasks)
    _require_non_negative_int("max_paths_per_task", max_paths_per_task)

    stubs: list[TaskStub] = []
    for index, group in enumerate(report.groups[:max_tasks], start=1):
        stubs.append(
            TaskStub(
                id=f"TODO-{index:03d}",
                directory=group.directory,
                title=_bounded(
                    f"Resolve {group.total} stale marker(s) in {group.directory}",
                    MAX_TITLE_LENGTH,
                ),
                total=group.total,
                allowed_paths=group.paths[:max_paths_per_task],
                acceptance=(
                    "Every listed marker is resolved or justified",
                    "The listed paths stay in scope and tests still pass",
                ),
            )
        )
    return tuple(stubs)


def render_markdown(report: StaleMarkerReport) -> str:
    """Render ``report`` as a deterministic Markdown summary.

    The output has no timestamps and no absolute paths.  It lists the totals,
    one table row per directory group, and the files of each group in report
    order.
    """
    if not isinstance(report, StaleMarkerReport):
        raise TypeError(f"report must be a StaleMarkerReport, got {type(report).__name__}")

    lines = [
        "# Stale TODO marker report",
        "",
        f"- Files scanned: {report.files_scanned}",
        f"- Files with markers: {report.files_with_markers}",
        f"- Markers: {report.total_markers}",
        "- By marker: "
        + ", ".join(f"{marker} {report.marker_totals[marker]}" for marker in MARKERS),
    ]
    if not report.groups:
        lines += ["", "_No stale markers found._"]
        return "\n".join(lines) + "\n"

    lines += [
        "",
        "| Directory | Markers | FIXME | HACK | TODO |",
        "| --- | --- | --- | --- | --- |",
    ]
    for group in report.groups:
        row = [
            _markdown_cell(group.directory),
            str(group.total),
            str(group.counts["FIXME"]),
            str(group.counts["HACK"]),
            str(group.counts["TODO"]),
        ]
        lines.append("| " + " | ".join(row) + " |")
    for group in report.groups:
        lines += ["", f"## {group.directory}", ""]
        lines += [f"- `{path}`" for path in group.paths]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Input handling
# --------------------------------------------------------------------------- #


def _normalize_files(files: Mapping[str, str | bytes]) -> list[tuple[str, str]]:
    """Validate ``files`` and return sorted, normalized ``(path, text)`` pairs.

    Two keys that normalize to the same path (``./a.py`` and ``a.py``) are
    merged in sorted key order so the result never depends on insertion
    order.  The earlier text keeps its trailing newline; the merged text
    always ends with a newline so markers keep their original line numbers.
    """
    if not isinstance(files, Mapping):
        raise TypeError(f"files must be a mapping, got {type(files).__name__}")
    decoded: dict[str, list[tuple[str, str]]] = {}
    for raw_path, content in files.items():
        if not isinstance(raw_path, str):
            raise TypeError(f"file paths must be strings, got {type(raw_path).__name__}")
        path = _normalize_path(raw_path)
        if isinstance(content, bytes):
            text = content.decode("utf-8", "replace")
        elif isinstance(content, str):
            text = content
        else:
            raise TypeError(
                f"content for {path!r} must be str or bytes, got {type(content).__name__}"
            )
        decoded.setdefault(path, []).append((raw_path, text))
    entries: list[tuple[str, str]] = []
    for path in sorted(decoded):
        parts = [text for _, text in sorted(decoded[path])]
        merged_parts: list[str] = []
        for text in parts:
            if merged_parts and not merged_parts[-1].endswith("\n"):
                merged_parts.append("\n")
            merged_parts.append(text)
        entries.append((path, "".join(merged_parts)))
    return entries


def _normalize_path(raw: str) -> str:
    """Return ``raw`` as a clean repository-relative POSIX path.

    Backslashes become slashes, leading ``./`` segments are dropped,
    duplicate separators collapse and inner ``..`` segments are resolved.
    Blank, absolute and escaping paths raise ``ValueError``.
    """
    cleaned = raw.replace("\\", "/").strip()
    if not cleaned:
        raise ValueError(f"file path must not be blank: {raw!r}")
    if cleaned.startswith("/") or _has_windows_drive(cleaned):
        raise ValueError(f"file path must be repository-relative: {raw!r}")
    parts: list[str] = []
    for part in cleaned.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if not parts:
                raise ValueError(f"file path must stay inside the repository: {raw!r}")
            parts.pop()
            continue
        parts.append(part)
    if not parts:
        raise ValueError(f"file path must not be blank: {raw!r}")
    return "/".join(parts)


def _has_windows_drive(path: str) -> bool:
    return len(path) >= 2 and path[0].isalpha() and path[1] == ":"


# --------------------------------------------------------------------------- #
# Comment scanning
# --------------------------------------------------------------------------- #


def _scan_file(path: str, text: str) -> list[MarkerHit]:
    """Return every marker hit in ``text`` using ``path``'s comment syntax."""
    suffix = _suffix_of(path)
    lines = _clean_lines(text)
    if suffix in _HASH_SUFFIXES:
        return _scan_hash_lines(path, lines, shell=suffix in _SHELL_SUFFIXES)
    if suffix in _SLASH_SUFFIXES:
        return _scan_slash_lines(path, lines, suffix)
    return _scan_plain_lines(path, lines)


def _scan_plain_lines(path: str, lines: list[str]) -> list[MarkerHit]:
    hits: list[MarkerHit] = []
    for number, line in enumerate(lines, start=1):
        hits.extend(_marker_hits(path, number, line, 0, line))
    return hits


def _scan_hash_lines(path: str, lines: list[str], *, shell: bool) -> list[MarkerHit]:
    """Scan ``#``-comment languages, skipping strings and shell heredocs."""
    hits: list[MarkerHit] = []
    in_heredoc: str | None = None
    triple_quote: str | None = None
    for number, line in enumerate(lines, start=1):
        if in_heredoc is not None:
            if line.strip() == in_heredoc:
                in_heredoc = None
            continue
        remainder = line
        offset = 0
        if triple_quote is not None:
            closed = _triple_quote_end(line, triple_quote)
            if closed is None:
                continue
            remainder = line[closed:]
            offset = closed
            triple_quote = None
        if shell:
            terminator = _heredoc_terminator(remainder)
            if terminator is not None:
                in_heredoc = terminator
        comment_start, triple_quote = _hash_comment_start(
            remainder, allow_triple=not shell
        )
        if comment_start is None:
            continue
        comment = remainder[comment_start + 1 :]
        hits.extend(
            _marker_hits(path, number, comment, offset + comment_start + 1, line)
        )
    return hits


def _scan_slash_lines(path: str, lines: list[str], suffix: str) -> list[MarkerHit]:
    """Scan C-style comment languages, honouring strings and block comments."""
    hits: list[MarkerHit] = []
    in_block = False
    in_template = False
    backticks = suffix in _BACKTICK_STRING_SUFFIXES
    for number, line in enumerate(lines, start=1):
        segments, in_block, in_template = _slash_comment_segments(
            line,
            in_block,
            in_template,
            backtick_strings=backticks,
        )
        for start, comment in segments:
            hits.extend(_marker_hits(path, number, comment, start, line))
    return hits


def _marker_hits(
    path: str, line_number: int, comment: str, offset: int, line: str
) -> list[MarkerHit]:
    """Return one :class:`MarkerHit` per marker word in ``comment``.

    ``offset`` is the number of original-line characters that precede
    ``comment``, so a hit's ``column`` is a 1-based position in ``line``.
    """
    text = _bounded(" ".join(line.split()), MAX_MARKER_TEXT_LENGTH)
    return [
        MarkerHit(
            path=path,
            line=line_number,
            column=offset + match.start() + 1,
            marker=match.group(1),
            text=text,
        )
        for match in _MARKER_RE.finditer(comment)
    ]


def _slash_comment_segments(
    line: str, in_block: bool, in_template: bool, *, backtick_strings: bool
) -> tuple[list[tuple[int, str]], bool, bool]:
    """Return the comment segments of ``line`` and the parser state after it.

    Each segment is ``(offset, comment_text)`` where ``offset`` is the
    0-based position of the first comment character in ``line``.  Quoted
    strings and backtick literals are skipped, so ``"// TODO"`` is code text
    and never a hit.  The returned state says whether a ``/* ... */`` block
    or a backtick literal is still open past the end of ``line``; the
    template state is only ever set when ``backtick_strings`` is true.
    """
    segments: list[tuple[int, str]] = []
    index = 0
    length = len(line)
    while index < length:
        if in_block:
            end = line.find("*/", index)
            if end == -1:
                segments.append((index, line[index:]))
                return segments, True, in_template
            segments.append((index, line[index:end]))
            in_block = False
            index = end + 2
            continue
        if in_template:
            end = line.find("`", index)
            if end == -1:
                return segments, False, True
            in_template = False
            index = end + 1
            continue
        char = line[index]
        if char in ("'", '"'):
            index = _skip_quoted(line, index, char)
            continue
        if char == "`" and backtick_strings:
            in_template = True
            index += 1
            continue
        if line.startswith("/*", index):
            in_block = True
            index += 2
            continue
        if line.startswith("//", index):
            segments.append((index + 2, line[index + 2 :]))
            break
        index += 1
    return segments, in_block, in_template


def _skip_quoted(line: str, start: int, quote: str) -> int:
    """Return the index just past the string literal opening at ``start``."""
    index = start + 1
    while index < len(line):
        if line[index] == "\\":
            index += 2
            continue
        if line[index] == quote:
            return index + 1
        index += 1
    return len(line)


def _hash_comment_start(
    line: str, *, allow_triple: bool
) -> tuple[int | None, str | None]:
    """Return ``(comment_start, open_triple_quote)`` for a ``#``-comment line.

    ``comment_start`` is the index of the ``#`` that opens a comment, or
    ``None`` when the line has no comment.  ``open_triple_quote`` is the
    delimiter of a triple-quoted string left open at the end of the line.
    """
    quote: str | None = None
    index = 0
    length = len(line)
    while index < length:
        char = line[index]
        if quote is not None:
            if char == "\\":
                index += 2
                continue
            if line.startswith(quote, index):
                index += len(quote)
                quote = None
                continue
            index += 1
            continue
        if allow_triple and char in ("'", '"') and line.startswith(char * 3, index):
            quote = char * 3
            index += 3
            continue
        if char in ("'", '"'):
            index = _skip_quoted(line, index, char)
            continue
        if char == "#":
            return index, None
        index += 1
    return None, quote if quote is not None and len(quote) == 3 else None


def _triple_quote_end(line: str, delimiter: str) -> int | None:
    """Return the index just past ``delimiter`` closing a triple-quoted string.

    Returns ``None`` when the string opened on an earlier line is still open
    at the end of ``line``.
    """
    index = 0
    while index < len(line):
        if line[index] == "\\":
            index += 2
            continue
        if line.startswith(delimiter, index):
            return index + len(delimiter)
        index += 1
    return None


def _heredoc_terminator(line: str) -> str | None:
    """Return the heredoc terminator word on ``line``, or ``None``.

    A ``<<WORD`` or ``<<-WORD`` heredoc whose body is skipped on the
    following lines is recognised only when ``<<`` appears before any
    comment character, so ``echo ok # <<EOF`` is an ordinary comment.
    """
    comment = _hash_comment_start(line, allow_triple=False)[0]
    code = line if comment is None else line[:comment]
    if "<<" not in code:
        return None
    match = _HEREDOC_RE.search(code)
    if match is None:
        return None
    return match.group(1)


def _clean_lines(text: str) -> list[str]:
    return [line.rstrip("\r") for line in text.splitlines()]


def _directory_of(path: str) -> str:
    head, separator, _ = path.rpartition("/")
    return head if separator else ROOT_DIRECTORY


def _suffix_of(path: str) -> str:
    name = path.rsplit("/", 1)[-1].lower()
    if "." not in name:
        return ""
    return "." + name.rsplit(".", 1)[-1]


def _bounded(text: str, limit: int) -> str:
    """Return ``text`` bounded to ``limit`` characters, marking truncation."""
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _markdown_cell(text: str) -> str:
    return text.replace("|", "\\|")


def _require_non_negative_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
