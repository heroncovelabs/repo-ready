"""Audit README markdown for heading hierarchy, code fence balance and quick-start sections.

Pure standard library. Fenced code blocks are excluded from heading detection.
"""

from __future__ import annotations

import re
from typing import Any

__all__ = ["audit_readme_sections"]

DEFAULT_REQUIRED = ("install", "usage", "license")

_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*$")
_FENCE_RE = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")


def _clean_heading(text: str) -> str:
    # Strip optional closing hashes such as "## Title ##".
    return re.sub(r"(^|[ \t]+)#+$", "", text).strip()


def _scan(lines: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int | None]:
    """Return (headings, code_blocks, unclosed_line)."""
    headings: list[dict[str, Any]] = []
    code_blocks: list[dict[str, Any]] = []
    open_fence: tuple[str, int, int] | None = None  # (char, length, line)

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
                    code_blocks.append({"line": open_fence[2], "closed_line": lineno})
                    open_fence = None
            continue

        if fence and not (fence.group(2)[0] == "`" and "`" in fence.group(3)):
            open_fence = (fence.group(2)[0], len(fence.group(2)), lineno)
            continue

        heading = _HEADING_RE.match(line)
        if heading:
            headings.append(
                {
                    "level": len(heading.group(1)),
                    "text": _clean_heading(heading.group(2) or ""),
                    "line": lineno,
                }
            )

    unclosed = open_fence[2] if open_fence is not None else None
    return headings, code_blocks, unclosed


def _heading_issues(headings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    if headings and headings[0]["level"] != 1:
        issues.append(
            {
                "line": headings[0]["line"],
                "message": f"first heading is h{headings[0]['level']}, expected h1",
            }
        )
    previous_level = None
    for heading in headings:
        level = heading["level"]
        if previous_level is not None and level > previous_level + 1:
            issues.append(
                {
                    "line": heading["line"],
                    "message": f"heading level skips from h{previous_level} to h{level}",
                }
            )
        if not heading["text"]:
            issues.append({"line": heading["line"], "message": "empty heading text"})
        previous_level = level
    return issues


def audit_readme_sections(
    markdown_text: str,
    *,
    required: tuple[str, ...] | list[str] = DEFAULT_REQUIRED,
) -> dict[str, Any]:
    """Audit README markdown.

    Returns a dict with keys:
      ok: True when there are no heading issues, no unclosed code blocks and
          no missing required sections.
      headings: list of {"level", "text", "line"} (code blocks excluded).
      heading_issues: list of {"line", "message"}.
      code_blocks: {"balanced": bool, "closed": int, "unclosed_line": int | None}.
      missing_sections: required keywords with no matching heading, in order.
    """
    if not isinstance(markdown_text, str):
        raise TypeError("markdown_text must be a str")

    headings, code_blocks, unclosed = _scan(markdown_text.splitlines())
    issues = _heading_issues(headings)

    titles = [h["text"].lower() for h in headings]
    missing = [
        keyword
        for keyword in required
        if not any(keyword.lower() in title for title in titles)
    ]

    balanced = unclosed is None
    return {
        "ok": not issues and balanced and not missing,
        "headings": headings,
        "heading_issues": issues,
        "code_blocks": {
            "balanced": balanced,
            "closed": len(code_blocks),
            "unclosed_line": unclosed,
        },
        "missing_sections": missing,
    }
