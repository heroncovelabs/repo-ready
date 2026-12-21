"""Extract file:line and commit-SHA evidence citations from review notes.

Works on the free text of review and verification notes, for example Graded
acceptance notes about a public repo or a private repo.  Extraction is purely
textual: cited files and commits are never opened, resolved or verified.

Recognised file citations are ``path:line``, ``path:line:column``,
``path:start-end``, ``path#Lstart-Lend`` and ``/blob/<sha>/path#L..``
permalinks.  A path must contain ``/``, have an extension that starts with a
letter, or be a well-known file name such as ``Makefile``.  Absolute paths and
paths containing ``..`` are ignored, so results are always repository-relative.

A commit SHA is 7 to 40 hexadecimal characters.  A bare token must mix digits
and letters; after a word such as ``commit`` or ``sha``, or in a ``/commit/``
link, any hexadecimal token counts.  SHAs are reported in lower case.

Citations are de-duplicated and sorted, and each one lists every
``(source, note_line)`` where it was mentioned.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

SIGNATURE = "The Ormas team"

_KNOWN_FILENAMES = frozenset(
    {"Dockerfile", "Makefile", "LICENSE", "Gemfile", "Procfile", "Rakefile", "Jenkinsfile"}
)
# A bare ``name.tld:port`` is a network address rather than a file.
_HOST_SUFFIXES = frozenset({"com", "net", "org"})

_URL_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9+.-]*://[^\s<>()\[\]{}`\"'|]+")
_ANCHOR = r"\#L(?P<start>\d+)(?:C\d+)?(?:-L?(?P<stop>\d+)(?:C\d+)?)?"
_FILE_RE = re.compile(
    r"(?<![\w./\\~+@-])"
    r"(?P<path>(?:[\w.+@-]+/)*[\w.+@-]+)"
    r"(?::(?P<line>\d+)(?:[-\u2013](?P<end>\d+)|:(?P<column>\d+))?"
    rf"|{_ANCHOR})"
    r"(?!\w|\.\d)"
)
_COMMIT_URL_RE = re.compile(r"/commit/(?P<sha>[0-9a-fA-F]{7,40})(?![0-9A-Za-z])")
_BLOB_URL_RE = re.compile(
    r"/blob/(?P<sha>[0-9a-fA-F]{7,40})/(?P<path>[^?#]+)(?:\?[^#]*)?"
    rf"(?:{_ANCHOR})?"
)
_SHA_RE = re.compile(
    r"(?<![\w#/\\-])(?<!\w\.)"
    r"[0-9a-fA-F]{7,40}"
    r"(?![\w/\\-]|\.\w)"
)
_COMMIT_CONTEXT_RE = re.compile(
    r"\b(?:commit|sha|rev|revision)\b[\s:=#`*(]*\Z", re.IGNORECASE
)
_DIGEST_PREFIX_RE = re.compile(r"(?:sha256|sha384|sha512|md5):\Z", re.IGNORECASE)


@dataclass(frozen=True, order=True)
class Mention:
    """Where a citation appears: the note's name and its 1-based line."""

    source: str
    note_line: int


@dataclass(frozen=True)
class FileCitation:
    """A cited line or inclusive line range of a repository file."""

    path: str
    line: int
    end_line: int | None
    column: int | None
    mentions: tuple[Mention, ...]

    @property
    def citation(self) -> str:
        """Canonical ``path:line``, ``path:line:column`` or ``path:start-end``."""
        text = f"{self.path}:{self.line}"
        if self.end_line is not None:
            return f"{text}-{self.end_line}"
        if self.column is not None:
            return f"{text}:{self.column}"
        return text


@dataclass(frozen=True)
class CommitCitation:
    """A cited commit; abbreviated and full SHAs are kept as written."""

    sha: str
    mentions: tuple[Mention, ...]


@dataclass(frozen=True)
class CitationReport:
    files: tuple[FileCitation, ...]
    commits: tuple[CommitCitation, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "files": [
                {
                    "citation": f.citation,
                    "path": f.path,
                    "line": f.line,
                    "end_line": f.end_line,
                    "column": f.column,
                    "mentions": _mention_dicts(f.mentions),
                }
                for f in self.files
            ],
            "commits": [
                {"sha": c.sha, "mentions": _mention_dicts(c.mentions)} for c in self.commits
            ],
        }


_FileKey = tuple[str, int, "int | None", "int | None"]


def extract_citations(text: str, source: str = "<string>") -> CitationReport:
    """Extract the citations from a single note."""
    return extract_from_notes({source: text})


def extract_from_notes(notes: Mapping[str, str]) -> CitationReport:
    """Extract citations from several notes keyed by source name.

    The result does not depend on the mapping's iteration order.
    """
    files: dict[_FileKey, set[Mention]] = {}
    commits: dict[str, set[Mention]] = {}
    for source, text in notes.items():
        for note_line, line in enumerate(text.splitlines(), start=1):
            mention = Mention(source, note_line)
            file_keys, shas = _scan_line(line)
            for key in file_keys:
                files.setdefault(key, set()).add(mention)
            for sha in shas:
                commits.setdefault(sha, set()).add(mention)

    ordered = sorted(files, key=lambda k: (k[0], k[1], k[2] or 0, k[3] or 0))
    return CitationReport(
        files=tuple(FileCitation(*key, tuple(sorted(files[key]))) for key in ordered),
        commits=tuple(
            CommitCitation(sha, tuple(sorted(commits[sha]))) for sha in sorted(commits)
        ),
    )


def render_markdown(report: CitationReport) -> str:
    """Render the report as signed Markdown suitable for external sharing."""
    rows = [("file", f.citation, f.mentions) for f in report.files]
    rows += [("commit", c.sha, c.mentions) for c in report.commits]
    lines = ["## Evidence citations", ""]
    if rows:
        lines += ["| Kind | Citation | Mentioned at |", "| --- | --- | --- |"]
        for kind, citation, mentions in rows:
            where = ", ".join(f"{_cell(m.source)} line {m.note_line}" for m in mentions)
            lines.append(f"| {kind} | `{citation}` | {where} |")
    else:
        lines.append("No evidence citations found.")
    lines += ["", f"— {SIGNATURE}"]
    return "\n".join(lines) + "\n"


def _scan_line(line: str) -> tuple[list[_FileKey], list[str]]:
    files: list[_FileKey] = []
    shas: list[str] = []

    def take_url(match: re.Match[str]) -> str:
        url = match.group().rstrip(".,;:!?*")
        commit = _COMMIT_URL_RE.search(url)
        blob = _BLOB_URL_RE.search(url)
        if blob:
            shas.append(blob["sha"].lower())
            if blob["start"]:
                key = _file_key(blob["path"], blob["start"], blob["stop"], None)
                if key:
                    files.append(key)
        elif commit:
            shas.append(commit["sha"].lower())
        # URLs are consumed here so hosts, ports and fragments are not rescanned.
        return " "

    rest = _URL_RE.sub(take_url, line)

    for match in _FILE_RE.finditer(rest):
        key = _file_key(
            match["path"],
            match["line"] or match["start"],
            match["end"] or match["stop"],
            match["column"],
        )
        if key:
            files.append(key)

    for match in _SHA_RE.finditer(rest):
        token = match.group()
        before = rest[: match.start()]
        if _DIGEST_PREFIX_RE.search(before):
            continue
        mixed = not token.isdigit() and not token.isalpha()
        if mixed or _COMMIT_CONTEXT_RE.search(before):
            shas.append(token.lower())

    return files, shas


def _file_key(path: str, line: str, end: str | None, column: str | None) -> _FileKey | None:
    """Validate and normalise one candidate, or return ``None`` to reject it."""
    parts = [part for part in path.split("/") if part != "."]
    if not parts or "" in parts or ".." in parts:
        return None
    name = parts[-1]
    _, dot, suffix = name.rpartition(".")
    has_extension = bool(dot) and suffix[:1].isalpha()
    if len(parts) == 1:
        if not has_extension and name not in _KNOWN_FILENAMES:
            return None
        if suffix.lower() in _HOST_SUFFIXES:
            return None
    elif not any(char.isalpha() for char in path):
        return None

    start = int(line)
    stop = int(end) if end else None
    col = int(column) if column else None
    if start < 1 or col == 0 or (stop is not None and stop < start):
        return None
    if stop == start:
        stop = None
    return "/".join(parts), start, stop, col


def _mention_dicts(mentions: tuple[Mention, ...]) -> list[dict[str, object]]:
    return [{"source": m.source, "note_line": m.note_line} for m in mentions]


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")
