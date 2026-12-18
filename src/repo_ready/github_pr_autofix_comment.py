"""Render readiness scores and autofix patches as a sticky PR comment and Step Summary.

Inputs are a scorecard from :func:`repo_ready.scorecard.compute_repo_scorecard`
and an autofix result from :func:`repo_ready.pr_autofix_patcher.build_autofix_patch`
(a mapping with ``fixes`` and ``patch``).  The output is Markdown:

- :func:`render_autofix_comment` starts with the hidden :data:`MARKER` so CI can
  find its previous comment (see :func:`find_sticky_comment`) and update it
  instead of posting a new one on every run;
- :func:`render_autofix_step_summary` is the same report without the marker,
  for appending to the file named by ``GITHUB_STEP_SUMMARY``.

The patch is embedded in a copy-pasteable ``git apply`` heredoc.  Patches longer
than ``max_patch_lines`` are shown as a truncated, clearly non-applicable
preview instead.  Only the Python standard library is used and the output is
fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from .pr_comment import escape_cell

__all__ = [
    "HEREDOC_DELIMITER",
    "MARKER",
    "find_sticky_comment",
    "render_autofix_comment",
    "render_autofix_step_summary",
]

MARKER = "<!-- repo-ready:autofix-comment -->"

HEREDOC_DELIMITER = "REPO_READY_PATCH"

GRADE_BADGES = {"A": "✅", "B": "✅", "C": "⚠️", "D": "⚠️", "F": "❌"}

_BACKTICK_RUN = re.compile(r"`+")


def render_autofix_comment(
    scorecard: Mapping[str, Any],
    autofix: Mapping[str, Any],
    *,
    max_patch_lines: int = 300,
) -> str:
    """Render the sticky PR comment for ``scorecard`` and ``autofix``."""
    return MARKER + "\n" + render_autofix_step_summary(scorecard, autofix, max_patch_lines=max_patch_lines)


def render_autofix_step_summary(
    scorecard: Mapping[str, Any],
    autofix: Mapping[str, Any],
    *,
    max_patch_lines: int = 300,
) -> str:
    """Render ``scorecard`` and ``autofix`` as Markdown for ``GITHUB_STEP_SUMMARY``.

    Raises ``TypeError`` for non-mapping inputs or a non-string patch and
    ``ValueError`` when ``max_patch_lines`` is not a non-negative integer.
    """
    if not isinstance(scorecard, Mapping) or not isinstance(autofix, Mapping):
        raise TypeError("scorecard and autofix must be mappings")
    if isinstance(max_patch_lines, bool) or not isinstance(max_patch_lines, int) or max_patch_lines < 0:
        raise ValueError("max_patch_lines must be a non-negative integer")
    patch = autofix.get("patch") or ""
    if not isinstance(patch, str):
        raise TypeError("autofix patch must be a string")
    lines = _score_lines(scorecard) + [""] + _autofix_lines(autofix.get("fixes") or (), patch, max_patch_lines)
    return "\n".join(lines) + "\n"


def find_sticky_comment(comments: Iterable[Mapping[str, Any]]) -> Any:
    """Return the ``id`` of the first comment whose ``body`` holds :data:`MARKER`, else ``None``."""
    for comment in comments:
        body = comment.get("body")
        if isinstance(body, str) and MARKER in body:
            return comment.get("id")
    return None


def _score_lines(scorecard: Mapping[str, Any]) -> list[str]:
    score = float(scorecard.get("score") or 0.0)
    grade = str(scorecard.get("grade") or "F")
    counts = scorecard.get("counts") or {}
    lines = [
        f"## {GRADE_BADGES.get(grade, '❔')} repo-ready readiness: **{score:.1f}/100 ({grade})**",
        "",
        f"{counts.get('pass', 0)} pass, {counts.get('warn', 0)} warn, {counts.get('fail', 0)} fail"
        f" across {scorecard.get('total_checks', 0)} check(s).",
    ]
    if scorecard.get("skipped"):
        lines.append(f"_{scorecard['skipped']} malformed check result(s) skipped._")

    categories = scorecard.get("categories") or ()
    if categories:
        lines += [
            "",
            "| Category | Score | Grade | Pass | Warn | Fail |",
            "| --- | ---: | :---: | ---: | ---: | ---: |",
        ]
        for category in categories:
            lines.append(
                f"| {escape_cell(str(category.get('name', '')))} | {float(category.get('score', 0.0)):.1f}"
                f" | {category.get('grade', '')} | {category.get('pass', 0)}"
                f" | {category.get('warn', 0)} | {category.get('fail', 0)} |"
            )

    issues = scorecard.get("issues") or ()
    if issues:
        lines += ["", "| Status | Category | Check |", "| --- | --- | --- |"]
        for issue in issues:
            lines.append(
                f"| {str(issue.get('status', '')).upper()} | {escape_cell(str(issue.get('category', '')))}"
                f" | {escape_cell(str(issue.get('name', '')))} |"
            )
    return lines


def _autofix_lines(fixes: Iterable[Mapping[str, Any]], patch: str, max_patch_lines: int) -> list[str]:
    lines = ["### Autofix", ""]
    if not patch:
        return lines + ["No automatic fixes available."]

    fixes = list(fixes)
    if fixes:
        lines += [f"{len(fixes)} fix(es) available:", ""]
        for fix in fixes:
            created = " (new file)" if fix.get("created") else ""
            lines.append(f"- `{fix.get('id', '')}`: `{escape_cell(str(fix.get('path', '')))}`{created}")
        lines.append("")

    patch_lines = patch.splitlines()
    if len(patch_lines) > max_patch_lines:
        preview = "\n".join(patch_lines[:max_patch_lines])
        fence = _fence(preview)
        return lines + [
            "<details>",
            f"<summary>Patch preview ({max_patch_lines} of {len(patch_lines)} lines)</summary>",
            "",
            f"{fence}diff",
            *patch_lines[:max_patch_lines],
            fence,
            "",
            f"_Patch truncated (max_patch_lines={max_patch_lines}); the preview cannot be applied as-is."
            " Regenerate the patch locally to apply it._",
            "",
            "</details>",
        ]

    delimiter = HEREDOC_DELIMITER
    while delimiter in patch_lines:
        delimiter += "_"
    fence = _fence(patch)
    return lines + [
        "<details>",
        "<summary>Apply with <code>git apply</code></summary>",
        "",
        f"{fence}bash",
        f"git apply <<'{delimiter}'",
        *patch_lines,
        delimiter,
        fence,
        "",
        "</details>",
    ]


def _fence(text: str) -> str:
    """A backtick fence longer than any backtick run in ``text``."""
    longest = max((len(run) for run in _BACKTICK_RUN.findall(text)), default=0)
    return "`" * max(3, longest + 1)
