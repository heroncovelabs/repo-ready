"""Lint user-facing copy for locked product terminology.

Pure standard library.  :func:`lint_terminology` reads text (plain text or
Markdown) and reports wording that differs from the approved terms:

``public_repo_wording``
    "public repository", "public repositories" or "public-repo" instead of
    "public repo" / "public repos".
``private_repo_wording``
    The same variants of "private repo".
``graded_casing``
    "graded" in any casing other than "Graded".  Every standalone use counts,
    including compounds such as "non-graded".

The following is preserved, never reported:

- wire enums and identifiers: fenced code blocks, inline code spans, a quoted
  single token (``"graded"``), a whole ``key: value`` / ``key=value`` line with
  a lowercase key and at most one token as value, CLI flags (``--graded``),
  identifiers (``public_repo``, ``brief.graded``), file names and URLs;
- historical dated citations: a Markdown blockquote that carries a date (in the
  quote itself or in a dash attribution line directly below it), and quoted
  text on a line that carries a date.  A date alone does not exempt the rest of
  its line.

Dates are ``2024-03-01``, ``March 1, 2024`` or ``1 March 2024`` (month names
may be abbreviated).

Findings are sorted by path, line and column, so reports are deterministic.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

__all__ = [
    "RULES",
    "TerminologyFinding",
    "TerminologyReport",
    "lint_files",
    "lint_terminology",
    "render_report",
]

RULES = ("public_repo_wording", "private_repo_wording", "graded_casing")

SIGNATURE = "The Ormas team"

# Replaces preserved text: not a word or space character, so no term can match
# inside it or across it.
_MASK = "\x00"

_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?"
    r"|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
)
_DATE = re.compile(
    r"\b(?:(?:19|20)\d\d-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])"
    rf"|{_MONTH} \d{{1,2}}, (?:19|20)\d\d"
    rf"|\d{{1,2}} {_MONTH} (?:19|20)\d\d)\b"
)

_FENCE = re.compile(
    r"^[ \t]*(?P<fence>(?P<char>[`~])(?P=char){2,})[^\n]*"
    r"(?:\n(?![ \t]*(?P=fence)(?P=char)*[ \t]*$)[^\n]*)*"
    r"(?:\n[ \t]*(?P=fence)(?P=char)*[ \t]*$)?",
    re.MULTILINE,
)
_BLOCKQUOTE = re.compile(r"^[ \t]*>[^\n]*(?:\n[ \t]*>[^\n]*)*", re.MULTILINE)
_ATTRIBUTION = re.compile(r"\n(?:[ \t]*\n)?[ \t]*(?:\u2014|\u2013|--)[^\n]*")
_QUOTATION = re.compile(r'"[^"\n]*"|\u201c[^\u201d\n]*\u201d')

_WIRE_PATTERNS = (
    # Inline code span, delimited by backtick runs of equal length.
    re.compile(r"(?<!`)(`+)(?!`)[^\n]*?(?<!`)\1(?!`)"),
    # URLs, Markdown link targets and file names.
    re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s)>\]]+", re.IGNORECASE),
    re.compile(r"(?<=\]\()[^)\n]*(?=\))"),
    re.compile(r"[\w.-]*(?:/[\w.-]+)*\.(?:json|md|py|toml|txt|ya?ml)\b"),
    # Quoted single token, such as a JSON enum value.
    re.compile(r"""(["'])[A-Za-z0-9_.-]+\1"""),
    # Configuration line with a lowercase key.
    re.compile(
        r"^[ \t]*(?:-[ \t]+)?[a-z_][a-z0-9_]*[ \t]*[:=][ \t]*(?:[A-Za-z0-9_.-]+)?[ \t]*,?[ \t]*$",
        re.MULTILINE,
    ),
)

# Whitespace inside a term, allowing one soft line wrap but not a blank line.
_GAP = r"(?:[ \t]+(?:\n[ \t]*)?|\n[ \t]*|-)"
_REPO_TERM = re.compile(
    rf"(?<![\w.$/])(?<!--)(?P<visibility>public|private){_GAP}"
    r"(?P<noun>repositor(?:y|ies)|repos?)(?!\w|\.\w|[=(])",
    re.IGNORECASE,
)
_GRADED_TERM = re.compile(r"(?<![\w.$/])(?<!--)graded(?!\w|\.\w|[=(])", re.IGNORECASE)


@dataclass(frozen=True)
class TerminologyFinding:
    """One wording problem; ``line`` and ``column`` are 1-based."""

    path: str
    line: int
    column: int
    rule: str
    found: str
    expected: str


@dataclass(frozen=True)
class TerminologyReport:
    """Findings sorted by path, line and column."""

    findings: tuple[TerminologyFinding, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.findings

    def to_dict(self) -> dict[str, object]:
        return {"ok": self.ok, "findings": [asdict(finding) for finding in self.findings]}


def _blank(text: str) -> str:
    return "".join(char if char == "\n" else _MASK for char in text)


def _mask_match(match: re.Match[str]) -> str:
    return _blank(match.group())


def _mask_citations(text: str) -> str:
    spans = []
    for quote in _BLOCKQUOTE.finditer(text):
        attribution = _ATTRIBUTION.match(text, quote.end())
        end = attribution.end() if attribution else quote.end()
        if _DATE.search(text, quote.start(), end):
            spans.append((quote.start(), end))
    for start, end in spans:
        text = text[:start] + _blank(text[start:end]) + text[end:]

    lines = text.split("\n")
    for index, line in enumerate(lines):
        if _DATE.search(line):
            lines[index] = _QUOTATION.sub(_mask_match, line)
    return "\n".join(lines)


def _mask_preserved(text: str) -> str:
    """Blank out preserved regions while keeping every offset and newline."""

    text = _FENCE.sub(_mask_match, text)
    text = _mask_citations(text)
    for pattern in _WIRE_PATTERNS:
        text = pattern.sub(_mask_match, text)
    return text


def _repo_problem(match: re.Match[str]) -> tuple[str, str] | None:
    """Return ``(rule, expected)`` for a repo term, or ``None`` if approved."""

    visibility = match["visibility"]
    noun = match["noun"].lower()
    normalized = " ".join(match.group().lower().split())
    if normalized in (f"{visibility.lower()} repo", f"{visibility.lower()} repos"):
        return None
    plural = noun in ("repos", "repositories")
    first = "P" if visibility[0] == "P" else "p"
    expected = f"{first}{visibility[1:].lower()} repo{'s' if plural else ''}"
    return f"{visibility.lower()}_repo_wording", expected


def lint_terminology(text: str, *, path: str = "") -> TerminologyReport:
    """Lint ``text`` and label each finding with ``path``."""

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    text = text.replace("\r\n", "\n")
    masked = _mask_preserved(text)

    problems = []
    for match in _REPO_TERM.finditer(masked):
        problem = _repo_problem(match)
        if problem:
            problems.append((match, *problem))
    for match in _GRADED_TERM.finditer(masked):
        if match.group() != "Graded":
            problems.append((match, "graded_casing", "Graded"))

    findings = []
    for match, rule, expected in sorted(problems, key=lambda item: item[0].start()):
        start = match.start()
        findings.append(
            TerminologyFinding(
                path=path,
                line=text.count("\n", 0, start) + 1,
                column=start - text.rfind("\n", 0, start),
                rule=rule,
                found=" ".join(match.group().split()),
                expected=expected,
            )
        )
    return TerminologyReport(tuple(findings))


def lint_files(
    root: str | os.PathLike[str], paths: Iterable[str | os.PathLike[str]]
) -> TerminologyReport:
    """Lint UTF-8 files under ``root``.

    ``paths`` are relative to ``root``; duplicates are linted once.  A path that
    resolves outside ``root`` raises :class:`ValueError`, and an unreadable or
    non-UTF-8 file raises the usual :class:`OSError` or
    :class:`UnicodeDecodeError`.
    """

    base = Path(root).resolve()
    files: dict[str, Path] = {}
    for path in paths:
        target = (base / path).resolve()
        if not target.is_relative_to(base):
            raise ValueError(f"path is outside the root: {Path(path).name}")
        files[target.relative_to(base).as_posix()] = target

    findings: list[TerminologyFinding] = []
    for name in sorted(files):
        text = files[name].read_text(encoding="utf-8-sig")
        findings.extend(lint_terminology(text, path=name).findings)
    return TerminologyReport(tuple(findings))


def render_report(report: TerminologyReport) -> str:
    """Render ``report`` as signed plain text ending in a newline."""

    lines = [f"Terminology check: {len(report.findings)} finding(s)"]
    for finding in report.findings:
        location = f"{finding.path or '<text>'}:{finding.line}:{finding.column}"
        lines.append(
            f'{location} {finding.rule}: use "{finding.expected}" instead of "{finding.found}"'
        )
    lines += ["", SIGNATURE]
    return "\n".join(lines) + "\n"
