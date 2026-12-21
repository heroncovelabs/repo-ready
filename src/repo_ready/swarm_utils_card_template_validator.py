"""Deterministic validator for Graded-ready card Markdown documents.

A Graded-ready card is a Markdown document with a title heading and these
second-level sections: ``Summary``, ``Acceptance Criteria``, ``Allowed Paths``,
``Immutable Paths`` and ``Verification``.  ``validate_card`` checks that:

- the document is non-empty text with exactly one ``# Title`` heading;
- every required section is present, non-empty and appears once;
- acceptance criteria are bullet or numbered items with concrete text
  (a ``C<n>:`` id prefix is optional, but ids must not repeat) and there is
  at least one;
- allowed and immutable paths are relative, normalized and do not overlap.

Headings inside fenced code blocks are ignored.  The result is a plain
:class:`dict` that can be serialized directly to JSON.
"""

from __future__ import annotations

import re
from typing import Any

__all__ = ["REQUIRED_SECTIONS", "validate_card"]

REQUIRED_SECTIONS: tuple[str, ...] = (
    "Summary",
    "Acceptance Criteria",
    "Allowed Paths",
    "Immutable Paths",
    "Verification",
)

_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_HEADING_RE = re.compile(
    r"^ {0,3}(?P<hashes>#{1,6})[ \t]+(?P<title>.*?)(?:[ \t]+#+)?[ \t]*$"
)
_ITEM_RE = re.compile(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]+(?P<text>.*?)[ \t]*$")
_ID_RE = re.compile(r"^(?P<id>C\d+)[ \t]*:[ \t]*(?P<rest>.*)$")
_MIN_CRITERION_WORDS = 3
_VAGUE = frozenset({"tbd", "todo", "n/a", "na", "none", "etc", "..."})


def _strip_code(text: str) -> str:
    return text.strip().strip("`").strip()


def _split_sections(
    lines: list[str],
) -> tuple[list[str], list[tuple[str, list[str]]]]:
    titles: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    fence: str | None = None
    for line in lines:
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                fence = None
        elif fence is None:
            heading = _HEADING_RE.match(line)
            if heading:
                level = len(heading.group("hashes"))
                title = heading.group("title").strip()
                if level == 1:
                    titles.append(title)
                    continue
                if level == 2:
                    sections.append((title, []))
                    continue
        if sections:
            sections[-1][1].append(line)
    return titles, sections


def _items(body: list[str]) -> list[str]:
    found: list[str] = []
    for line in body:
        match = _ITEM_RE.match(line)
        if match:
            found.append(match.group("text"))
    return found


def _check_criteria(body: list[str], errors: list[str]) -> list[str]:
    criteria = _items(body)
    if not criteria:
        errors.append("Acceptance Criteria: no bullet or numbered items found")
        return []
    seen: set[str] = set()
    for index, item in enumerate(criteria, start=1):
        id_match = _ID_RE.match(item)
        text = id_match.group("rest") if id_match else item
        label = id_match.group("id") if id_match else f"item {index}"
        if id_match:
            if label in seen:
                errors.append(f"Acceptance Criteria: duplicate id {label}")
            seen.add(label)
        if (
            len(text.split()) < _MIN_CRITERION_WORDS
            or text.strip().lower().rstrip(".") in _VAGUE
        ):
            errors.append(f"Acceptance Criteria: {label} is not concrete")
    return criteria


def _check_paths(name: str, body: list[str], errors: list[str]) -> list[str]:
    paths: list[str] = []
    items = _items(body)
    if not items:
        errors.append(f"{name}: no paths listed")
    for raw in items:
        path = _strip_code(raw)
        if not path:
            errors.append(f"{name}: empty path")
        elif "\\" in path or path.startswith(("/", "./")) or ".." in path.split("/"):
            errors.append(f"{name}: path is not a normalized relative path: {path}")
        elif path in paths:
            errors.append(f"{name}: duplicate path {path}")
        else:
            paths.append(path)
    return paths


def validate_card(text: Any) -> dict[str, Any]:
    """Validate card Markdown ``text`` and return a JSON-friendly report.

    The report has ``valid`` (bool), ``errors`` (sorted list of messages),
    ``sections`` (level-2 headings found, in document order) and ``criteria``
    (the acceptance criteria items).  Non-string input yields a single error.
    """
    if not isinstance(text, str):
        return {
            "valid": False,
            "errors": ["card must be a string"],
            "sections": [],
            "criteria": [],
        }
    errors: list[str] = []
    lines = text.lstrip("\ufeff").splitlines()
    if not any(line.strip() for line in lines):
        errors.append("card is empty")
        return {"valid": False, "errors": errors, "sections": [], "criteria": []}

    titles, sections = _split_sections(lines)
    if not titles:
        errors.append("missing title heading")
    elif len(titles) > 1:
        errors.append("multiple title headings")

    by_name: dict[str, list[str]] = {}
    for title, body in sections:
        key = title.lower()
        if key in by_name:
            errors.append(f"duplicate section: {title}")
        else:
            by_name[key] = body

    criteria: list[str] = []
    paths: dict[str, list[str]] = {}
    for required in REQUIRED_SECTIONS:
        body = by_name.get(required.lower())
        if body is None:
            errors.append(f"missing section: {required}")
        elif not any(line.strip() for line in body):
            errors.append(f"empty section: {required}")
        elif required == "Acceptance Criteria":
            criteria = _check_criteria(body, errors)
        elif required in ("Allowed Paths", "Immutable Paths"):
            paths[required] = _check_paths(required, body, errors)

    overlap = set(paths.get("Allowed Paths", [])) & set(
        paths.get("Immutable Paths", [])
    )
    for path in sorted(overlap):
        errors.append(f"path is both allowed and immutable: {path}")

    errors = sorted(set(errors))
    return {
        "valid": not errors,
        "errors": errors,
        "sections": [title for title, _ in sections],
        "criteria": criteria,
    }
