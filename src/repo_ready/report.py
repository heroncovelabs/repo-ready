"""Report renderers and exit-code mapping."""

from __future__ import annotations

import json

from .models import FAIL, PASS, SKIP, WARN, Report

EXIT_OK = 0
EXIT_FINDINGS = 1
EXIT_ERROR = 2

FORMATS = ("text", "markdown", "json", "sarif", "github")

SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_LEVELS = {FAIL: "error", WARN: "warning"}
GITHUB_LEVELS = {FAIL: "error", WARN: "warning", PASS: "notice", SKIP: "notice"}


def exit_code(report: Report, fail_on: str = "warn") -> int:
    """Map a report to an exit code: 1 at or above the ``fail_on`` severity, otherwise 0.

    With ``fail_on="warn"`` (default) WARN or FAIL -> 1; with ``fail_on="fail"``
    only FAIL -> 1. Usage and runtime errors map to ``EXIT_ERROR`` (2) in the CLI.
    """
    if fail_on == "warn":
        failing = (WARN, FAIL)
    elif fail_on == "fail":
        failing = (FAIL,)
    else:
        raise ValueError(f"unknown fail_on: {fail_on!r}")
    return EXIT_FINDINGS if report.status in failing else EXIT_OK


def render(report: Report, fmt: str) -> str:
    if fmt == "text":
        return render_text(report)
    if fmt == "markdown":
        return render_markdown(report)
    if fmt == "json":
        return render_json(report)
    if fmt == "sarif":
        return render_sarif(report)
    if fmt == "github":
        return render_github(report)
    raise ValueError(f"unknown format: {fmt!r}")


def render_json(report: Report) -> str:
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_sarif(report: Report) -> str:
    """Render the report as a SARIF 2.1.0 log (one rule per finding id)."""
    rules: dict[str, dict[str, object]] = {}
    results: list[dict[str, object]] = []
    for finding in report.findings:
        rules.setdefault(
            finding.id,
            {"id": finding.id, "name": finding.id, "shortDescription": {"text": finding.message}},
        )
        result: dict[str, object] = {
            "ruleId": finding.id,
            "level": SARIF_LEVELS.get(finding.severity, "note"),
            "message": {"text": finding.message},
        }
        if finding.evidence:
            result["locations"] = [
                {"physicalLocation": {"artifactLocation": {"uri": path}}}
                for path in finding.evidence
            ]
        results.append(result)
    log = {
        "$schema": SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "repo-ready",
                        "rules": [rules[key] for key in sorted(rules)],
                    }
                },
                "results": results,
            }
        ],
    }
    return json.dumps(log, indent=2, sort_keys=True) + "\n"


def _escape_workflow_data(value: str) -> str:
    """Escape a workflow command message per GitHub Actions rules."""
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _escape_workflow_property(value: str) -> str:
    """Escape a workflow command property value per GitHub Actions rules."""
    return (
        value.replace("%", "%25")
        .replace("\r", "%0D")
        .replace("\n", "%0A")
        .replace(":", "%3A")
        .replace(",", "%2C")
    )


def render_github(report: Report) -> str:
    """Render the report as GitHub Actions workflow command annotations."""
    lines: list[str] = []
    for finding in report.findings:
        level = GITHUB_LEVELS[finding.severity]
        title = _escape_workflow_property(finding.id)
        message = _escape_workflow_data(finding.message)
        if finding.evidence:
            for path in finding.evidence:
                location = _escape_workflow_property(path)
                lines.append(f"::{level} file={location},title={title}::{message}")
        else:
            lines.append(f"::{level} title={title}::{message}")
    if not lines:
        return ""
    return "\n".join(lines) + "\n"


def _repeat_summary(report: Report) -> str:
    repeat = report.repeat
    if repeat is None:
        return "not run"
    return (
        f"{repeat.command}: {repeat.passed}/{repeat.runs} passed, "
        f"{repeat.failed} failed (flaky: {'yes' if repeat.flaky else 'no'})"
    )


def render_text(report: Report) -> str:
    lines = [
        f"repo-ready report (schema {report.schema_version})",
        f"status: {report.status}",
        "projects:" if report.projects else "projects: none",
        *(f"  {project}" for project in report.projects),
        "test commands:" if report.test_commands else "test commands: none",
        *(f"  {command}" for command in report.test_commands),
        "findings:" if report.findings else "findings: none",
    ]
    for finding in report.findings:
        lines.append(f"  [{finding.severity}] {finding.id}: {finding.message}")
        lines.extend(f"    evidence: {path}" for path in finding.evidence)
    lines.append(f"repeat: {_repeat_summary(report)}")
    if report.contract is None:
        lines.append("contract: not emitted")
    else:
        lines.append("contract:")
        lines.extend(f"  {key}: {value}" for key, value in sorted(report.contract.items()))
    return "\n".join(lines) + "\n"


def _bullets(items: tuple[str, ...]) -> list[str]:
    return [f"- `{item}`" for item in items] if items else ["- none"]


def render_markdown(report: Report) -> str:
    lines = [
        "# repo-ready report",
        "",
        f"- Schema version: `{report.schema_version}`",
        f"- Status: **{report.status}**",
        "",
        "## Projects",
        "",
        *_bullets(report.projects),
        "",
        "## Test commands",
        "",
        *_bullets(report.test_commands),
        "",
        "## Findings",
        "",
    ]
    if report.findings:
        lines.append("| Severity | ID | Message | Evidence |")
        lines.append("| --- | --- | --- | --- |")
        for finding in report.findings:
            evidence = ", ".join(f"`{path}`" for path in finding.evidence) or "-"
            lines.append(
                f"| {finding.severity} | `{finding.id}` | {finding.message} | {evidence} |"
            )
    else:
        lines.append("- none")
    lines += ["", "## Repeat", "", f"- {_repeat_summary(report)}", "", "## Contract", ""]
    if report.contract is None:
        lines.append("- not emitted")
    else:
        lines.extend(f"- {key}: `{value}`" for key, value in sorted(report.contract.items()))
    return "\n".join(lines) + "\n"
