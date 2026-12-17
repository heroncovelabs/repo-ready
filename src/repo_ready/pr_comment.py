"""Deterministic GitHub pull-request comment renderer.

``render_pr_comment`` turns a report dict (as produced by ``Report.to_dict`` or
the JSON renderer) into compact Markdown for a PR comment.  The output starts
with a hidden HTML marker so CI can find and update its previous comment
instead of posting a new one on every run.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from .diff_scope import filter_findings_to_paths
from .models import FAIL, PASS, SKIP, WARN, Finding

MARKER = "<!-- repo-ready:pr-comment -->"

# Most severe first: drives the summary table and the findings order.
SEVERITY_ORDER = (FAIL, WARN, SKIP, PASS)
STATUS_BADGES = {
    PASS: "\u2705",
    SKIP: "\u23ed\ufe0f",
    WARN: "\u26a0\ufe0f",
    FAIL: "\u274c",
}


def render_pr_comment(
    report: Mapping[str, Any],
    *,
    changed_paths: Iterable[str] | None = None,
    max_findings: int = 25,
) -> str:
    """Render ``report`` as a GitHub PR comment in Markdown.

    When ``changed_paths`` is given, only findings whose evidence touches one
    of those paths (plus repository-level findings without evidence) are
    counted and listed, using :func:`repo_ready.diff_scope.filter_findings_to_paths`.
    At most ``max_findings`` findings are listed; the rest are summarized in a
    truncation notice.
    """
    if isinstance(max_findings, bool) or not isinstance(max_findings, int) or max_findings < 0:
        raise ValueError("max_findings must be a non-negative integer")

    all_findings = tuple(_finding_from_dict(item) for item in report.get("findings") or ())
    if changed_paths is None:
        findings = all_findings
    else:
        changed = (changed_paths,) if isinstance(changed_paths, str) else tuple(changed_paths)
        findings = filter_findings_to_paths(all_findings, changed)
    findings = tuple(sorted(findings, key=_display_key))

    status = str(report.get("status") or PASS)
    badge = STATUS_BADGES.get(status, "\u2754")
    verdict = "passed" if status in (PASS, SKIP) else "failed"
    lines = [MARKER, f"## {badge} repo-ready check {verdict}: **{status}**", ""]

    if changed_paths is not None:
        lines += [
            f"Scoped to {len(changed)} changed path(s): "
            f"{len(findings)} of {len(all_findings)} finding(s) in scope.",
            "",
        ]

    lines += ["| Severity | Count |", "| --- | --- |"]
    for severity in SEVERITY_ORDER:
        count = sum(1 for finding in findings if finding.severity == severity)
        lines.append(f"| {STATUS_BADGES[severity]} {severity} | {count} |")
    lines.append("")

    if not findings:
        lines.append("No findings.")
        return "\n".join(lines) + "\n"

    shown = findings[:max_findings]
    lines += [
        "<details>",
        f"<summary>Findings ({len(findings)})</summary>",
        "",
        "| Severity | ID | Message | Evidence |",
        "| --- | --- | --- | --- |",
    ]
    for finding in shown:
        evidence = ", ".join(f"`{escape_cell(path)}`" for path in finding.evidence) or "-"
        lines.append(
            f"| {finding.severity} | `{escape_cell(finding.id)}` "
            f"| {escape_cell(finding.message)} | {evidence} |"
        )
    omitted = len(findings) - len(shown)
    if omitted:
        lines += [
            "",
            f"_Showing {len(shown)} of {len(findings)} findings; "
            f"{omitted} more omitted (max_findings={max_findings})._",
        ]
    lines += ["", "</details>"]
    return "\n".join(lines) + "\n"


def escape_cell(text: str) -> str:
    """Escape ``text`` so it stays inside a single GitHub Markdown table cell."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.replace("|", "\\|").replace("\n", "<br>")


def _finding_from_dict(item: Mapping[str, Any]) -> Finding:
    evidence = item.get("evidence") or ()
    if isinstance(evidence, str):
        evidence = (evidence,)
    return Finding(
        id=str(item.get("id", "")),
        severity=str(item.get("severity", "")),
        message=str(item.get("message", "")),
        evidence=tuple(evidence),
    )


def _display_key(finding: Finding) -> tuple[int, tuple[str, tuple[str, ...], str]]:
    return (SEVERITY_ORDER.index(finding.severity), finding.sort_key())
