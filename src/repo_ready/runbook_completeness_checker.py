"""Check a Markdown operational runbook for required sections and substance.

``check_runbook_completeness`` parses a Markdown runbook document and checks
that each required operational section is present and has enough content:

- ``impact``       -- who or what is affected by the incident;
- ``detection``    -- how the problem is noticed / signalled;
- ``mitigation``   -- steps to stop or reduce the harm;
- ``rollback``     -- how to revert the change or restore a known-good state;
- ``escalation``   -- who to contact and when;
- ``verification`` -- how to confirm the service has recovered.

Sections are located by heading text.  Matching is case-insensitive and
accepts synonyms (``"Rollback"``, ``"Roll back"``, ``"Revert"`` ...), numbered
prefixes (``"3. Mitigation"``) and grouped headings using numbered
sub-headings (``"### 1. Impact"``).

Substance ("thin" versus complete) is measured on the section body with
Markdown syntax removed: inline code markers, link targets, emphasis markers,
list bullets, blockquote markers and table pipes are ignored, and lines inside
fenced code blocks count towards the body while fence markers themselves do
not.  A section is *thin* when it has fewer than ``min_words`` content words.

The completeness score is ``0.0`` to ``100.0``: every complete section earns
``words / cap`` (with ``words`` capped at ``4 * min_words``) and missing or
thin sections earn nothing; the total is divided by the number of required
sections and rounded to one decimal.  An empty ``required`` list scores
``100.0``.

Only the Python standard library is used and every observation is returned in
document order, so identical inputs always produce identical reports.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_MIN_WORDS",
    "DEFAULT_REQUIRED",
    "RunbookSection",
    "check_runbook_completeness",
    "render_runbook_report",
]

DEFAULT_MIN_WORDS = 5

#: Order of the canonical required sections.
DEFAULT_REQUIRED: tuple[str, ...] = (
    "impact",
    "detection",
    "mitigation",
    "rollback",
    "escalation",
    "verification",
)

#: Required section name -> accepted heading keywords (lower-case).
_SECTION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "impact": ("impact", "footprint"),
    "detection": ("detection", "detect", "monitoring", "alerting"),
    "mitigation": ("mitigation", "mitigate", "containment", "workaround", "remediation"),
    "rollback": ("rollback", "roll back", "revert", "reversion", "rollback plan"),
    "escalation": ("escalation", "escalate", "contacts", "on-call", "on call"),
    "verification": ("verification", "verify", "verification steps", "post-checks"),
}

_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*$")
_FENCE_RE = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")
_NUMBER_PREFIX_RE = re.compile(
    r"^(?:step\s+)?(?:\d+(?:\.\d+)*|[ivxlcdm]+)[.)\-:]?\s+", re.IGNORECASE
)
_INLINE_CODE_RE = re.compile(r"(`+)(.+?)\1")
_LINK_RE = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_REF_LINK_RE = re.compile(r"!?\[([^\]]*)\]\[[^\]]*\]")
_EMPHASIS_RE = re.compile(r"(\*\*|__|\*|_|~~)")
_LIST_MARKER_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(?:\[[ xX]\]\s*)?")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9'’\-]*")
_RULE_RE = re.compile(r"^[-*_\s|:]+$")


@dataclass(frozen=True)
class RunbookSection:
    """One required section's verdict inside a runbook.

    ``name`` is the canonical requirement name (``"impact"`` ...).
    ``found`` is false when no heading matched.  ``heading`` is the heading
    text that matched (without ``#`` markers) or ``None``.
    ``line`` is the 1-based line number of that heading, or ``None``.
    ``words`` counts content words in the section body; ``lines`` counts
    non-blank body lines.  ``status`` is ``"complete"``, ``"thin"`` or
    ``"missing"``.
    """

    name: str
    found: bool
    complete: bool
    thin: bool
    heading: str | None
    line: int | None
    words: int
    lines: int
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "found": self.found,
            "complete": self.complete,
            "thin": self.thin,
            "heading": self.heading,
            "line": self.line,
            "words": self.words,
            "lines": self.lines,
            "status": self.status,
        }


def _clean_heading(text: str) -> str:
    """Strip optional closing hashes (``## Title ##``) and surrounding space."""
    return re.sub(r"(^|[ \t]+)#+$", "", text).strip()


def _normalize_title(text: str) -> str:
    title = _clean_heading(text).lower()
    title = _EMPHASIS_RE.sub("", title)
    title = _INLINE_CODE_RE.sub(r"\2", title)
    return " ".join(title.split())


def _keyword_variants(name: str) -> tuple[str, ...]:
    known = _SECTION_KEYWORDS.get(name)
    if known is not None:
        return known
    norm = _normalize_title(name)
    if not norm:
        return ()
    return (norm, norm + "s", norm + "es", norm + "ing")


def _title_matches(title: str, keywords: tuple[str, ...]) -> bool:
    """Whether a normalized heading title names the section in ``keywords``."""
    if not title:
        return False
    candidates = [title]
    bare = _NUMBER_PREFIX_RE.sub("", title).strip()
    if bare and bare != title:
        candidates.append(bare)
    for candidate in candidates:
        for keyword in keywords:
            if candidate == keyword:
                return True
            if re.search(rf"(?<![a-z0-9]){re.escape(keyword)}(?![a-z0-9])", candidate):
                return True
    return False


def _match_section(title: str, required: tuple[str, ...]) -> str | None:
    """Return the first required section whose keywords match ``title``."""
    normalized = _normalize_title(title)
    for name in required:
        if _title_matches(normalized, _keyword_variants(name)):
            return name
    return None


def _scan_headings(lines: list[str]) -> list[dict[str, Any]]:
    """Collect ATX headings outside fenced code blocks."""
    headings: list[dict[str, Any]] = []
    open_fence: tuple[str, int] | None = None  # (char, length)
    for lineno, line in enumerate(lines, 1):
        fence = _FENCE_RE.match(line)
        if open_fence is not None:
            if fence:
                marker = fence.group(2)
                if (
                    marker[0] == open_fence[0]
                    and len(marker) >= open_fence[1]
                    and fence.group(3).strip() == ""
                ):
                    open_fence = None
            continue
        if fence and not (fence.group(2)[0] == "`" and "`" in fence.group(3)):
            open_fence = (fence.group(2)[0], len(fence.group(2)))
            continue
        match = _HEADING_RE.match(line)
        if match:
            headings.append(
                {
                    "level": len(match.group(1)),
                    "text": _clean_heading(match.group(2) or ""),
                    "line": lineno,
                }
            )
    return headings


def _body_span(headings: list[dict[str, Any]], index: int, total_lines: int) -> tuple[int, int]:
    """Return the 0-based ``[start, end)`` line slice of heading ``index``.

    The body runs from the line after the heading until the next heading of
    the same or a higher level (smaller level number).  Deeper sub-headings
    stay inside the body.
    """
    heading = headings[index]
    start = heading["line"]
    end = total_lines
    for later in headings[index + 1 :]:
        if later["level"] <= heading["level"]:
            end = later["line"] - 1
            break
    return start, end


def _strip_markdown(line: str) -> str:
    """Reduce one Markdown line to the plain words a reader would see."""
    stripped = line.strip()
    if not stripped or _RULE_RE.match(stripped):
        return ""
    stripped = stripped.lstrip(">").strip()
    stripped = _LIST_MARKER_RE.sub("", stripped)
    stripped = _LINK_RE.sub(r"\1", stripped)
    stripped = _REF_LINK_RE.sub(r"\1", stripped)
    stripped = _INLINE_CODE_RE.sub(r"\2", stripped)
    stripped = _HTML_TAG_RE.sub(" ", stripped)
    stripped = _EMPHASIS_RE.sub("", stripped)
    if _RULE_RE.match(stripped):
        return ""
    return stripped.replace("|", " ")


def _count_words(lines: list[str]) -> tuple[int, int]:
    """Return ``(words, non_blank_lines)`` for a section body.

    Lines inside fenced code blocks count as prose, but fence marker lines
    themselves (opening and closing) are skipped.
    """
    words = 0
    non_blank = 0
    open_fence: tuple[str, int] | None = None
    for line in lines:
        fence = _FENCE_RE.match(line)
        if open_fence is not None:
            if fence:
                marker = fence.group(2)
                if (
                    marker[0] == open_fence[0]
                    and len(marker) >= open_fence[1]
                    and fence.group(3).strip() == ""
                ):
                    open_fence = None
            plain = line.strip()
        elif fence and not (fence.group(2)[0] == "`" and "`" in fence.group(3)):
            open_fence = (fence.group(2)[0], len(fence.group(2)))
            continue
        else:
            plain = _strip_markdown(line)
        if not plain:
            continue
        non_blank += 1
        words += len(_WORD_RE.findall(plain))
    return words, non_blank


def _score(verdicts: list[RunbookSection], min_words: int) -> float:
    total = len(verdicts)
    if total == 0:
        return 100.0
    cap = max(min_words * 4, 1)
    earned = 0.0
    for verdict in verdicts:
        if verdict.complete:
            earned += min(verdict.words, cap) / cap
    return round(100.0 * earned / total, 1)


def _make_verdict(
    name: str,
    heading: dict[str, Any] | None,
    words: int,
    non_blank: int,
    min_words: int,
) -> RunbookSection:
    if heading is None:
        return RunbookSection(
            name=name,
            found=False,
            complete=False,
            thin=False,
            heading=None,
            line=None,
            words=0,
            lines=0,
            status="missing",
        )
    complete = words >= min_words and words > 0
    return RunbookSection(
        name=name,
        found=True,
        complete=complete,
        thin=not complete,
        heading=heading["text"],
        line=heading["line"],
        words=words,
        lines=non_blank,
        status="complete" if complete else "thin",
    )


def check_runbook_completeness(
    text: str,
    *,
    required: tuple[str, ...] | list[str] | None = None,
    min_words: int = DEFAULT_MIN_WORDS,
) -> dict[str, Any]:
    """Check a Markdown runbook and return a completeness report.

    ``required`` lists the section names to look for (defaults to
    :data:`DEFAULT_REQUIRED`).  ``min_words`` is the minimum number of content
    words a section body needs to count as complete.

    The returned dict has the keys:

    - ``ok``: true when every required section is present and complete.
    - ``sections``: the :class:`RunbookSection` verdicts, in ``required`` order.
    - ``missing``: names of sections with no matching heading, in order.
    - ``thin``: names of found sections whose body is too short, in order.
    - ``complete``: names of complete sections, in order.
    - ``score``: completeness score from ``0.0`` to ``100.0``.
    - ``summary``: one-line human readable summary of the score.

    Raises ``TypeError`` when ``text`` is not a ``str`` and ``ValueError``
    when ``min_words`` is negative or not an int (duplicate requirement names
    are collapsed to their first occurrence).
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not isinstance(min_words, int) or isinstance(min_words, bool) or min_words < 0:
        raise ValueError("min_words must be a non-negative int")

    raw_required = DEFAULT_REQUIRED if required is None else tuple(required)
    required_tuple: list[str] = []
    seen: set[str] = set()
    for name in raw_required:
        if not isinstance(name, str):
            raise TypeError("required section names must be str")
        if name not in seen:
            seen.add(name)
            required_tuple.append(name)

    lines = text.splitlines()
    headings = _scan_headings(lines)

    # First heading matching each requirement (case/synonym tolerant).
    matched: dict[str, dict[str, Any]] = {}
    for heading in headings:
        name = _match_section(heading["text"], tuple(required_tuple))
        if name is not None and name not in matched:
            matched[name] = heading

    verdicts: list[RunbookSection] = []
    heading_index = {id(h): i for i, h in enumerate(headings)}
    for name in required_tuple:
        heading = matched.get(name)
        if heading is None:
            verdicts.append(_make_verdict(name, None, 0, 0, min_words))
            continue
        start, end = _body_span(headings, heading_index[id(heading)], len(lines))
        words, non_blank = _count_words(lines[start:end])
        verdicts.append(_make_verdict(name, heading, words, non_blank, min_words))

    missing = [v.name for v in verdicts if not v.found]
    thin = [v.name for v in verdicts if v.thin]
    complete = [v.name for v in verdicts if v.complete]
    score = _score(verdicts, min_words)
    total = len(verdicts)
    summary = (
        f"{len(complete)}/{total} required sections complete"
        f" (score {score:.1f}%)"
    )
    return {
        "ok": not missing and not thin,
        "sections": verdicts,
        "missing": missing,
        "thin": thin,
        "complete": complete,
        "score": score,
        "summary": summary,
    }


def render_runbook_report(report: dict[str, Any]) -> str:
    """Render a report from :func:`check_runbook_completeness` as plain text."""
    if not isinstance(report, dict) or "sections" not in report:
        raise ValueError(
            "report must be the dict returned by check_runbook_completeness"
        )
    out: list[str] = [
        f"Runbook completeness: {float(report.get('score', 0.0)):.1f}%",
        str(report.get("summary", "")),
        "",
    ]
    markers = {"complete": "[OK]", "thin": "[THIN]", "missing": "[MISSING]"}
    for section in report["sections"]:
        if not isinstance(section, RunbookSection):
            raise ValueError("sections must contain RunbookSection instances")
        if section.found:
            detail = f"line {section.line}, {section.words} words"
        else:
            detail = "no heading found"
        out.append(f"{markers.get(section.status, '[?]')} {section.name}: {detail}")
    if report.get("missing"):
        out.append("")
        out.append("Missing: " + ", ".join(report["missing"]))
    if report.get("thin"):
        out.append("Thin: " + ", ".join(report["thin"]))
    return "\n".join(out)
