"""Deterministic GitHub Actions runner output.

``run_action`` turns a report dict (as produced by ``Report.to_dict`` or the
JSON renderer) into the three things a GitHub Actions step needs:

* ``::error`` / ``::warning`` workflow-command annotations on stdout, one per
  FAIL / WARN finding;
* a Markdown checklist appended to the file named by ``GITHUB_STEP_SUMMARY``;
* an exit code that depends only on the findings and the ``fail_on`` threshold.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, TextIO

from .models import FAIL, PASS, SKIP, WARN, Finding

EXIT_OK = 0
EXIT_FINDINGS = 1
EXIT_USAGE = 2

# ``fail_on`` threshold -> severities that make the step fail.
FAIL_ON = {
    "fail": frozenset({FAIL}),
    "warn": frozenset({FAIL, WARN}),
    "never": frozenset(),
}

# Most severe first: drives the checklist order.
SEVERITY_ORDER = (FAIL, WARN, SKIP, PASS)
ANNOTATION_LEVELS = {FAIL: "error", WARN: "warning"}
CHECKBOXES = {PASS: "[x]", SKIP: "[x]", WARN: "[ ]", FAIL: "[ ]"}

_LINE_SUFFIX = re.compile(r"^(?P<file>.+?):(?P<line>[1-9][0-9]*)$")


def exit_code(findings: tuple[Finding, ...], fail_on: str = "fail") -> int:
    """Return :data:`EXIT_FINDINGS` if any finding trips ``fail_on``, else :data:`EXIT_OK`."""
    if fail_on not in FAIL_ON:
        raise ValueError(f"fail_on must be one of {sorted(FAIL_ON)}: {fail_on!r}")
    failing = FAIL_ON[fail_on]
    return EXIT_FINDINGS if any(f.severity in failing for f in findings) else EXIT_OK


def render_annotations(findings: tuple[Finding, ...]) -> list[str]:
    """Return one workflow-command annotation per FAIL / WARN finding."""
    return [
        _annotation(finding)
        for finding in _ordered(findings)
        if finding.severity in ANNOTATION_LEVELS
    ]


def render_step_summary(findings: tuple[Finding, ...], fail_on: str = "fail") -> str:
    """Render ``findings`` as a Markdown checklist for ``GITHUB_STEP_SUMMARY``."""
    code = exit_code(findings, fail_on)
    verdict = "passed" if code == EXIT_OK else "failed"
    lines = [f"## repo-ready check {verdict}", ""]
    counts = ", ".join(
        f"{sum(1 for f in findings if f.severity == severity)} {severity}"
        for severity in SEVERITY_ORDER
    )
    lines += [f"{counts} (fail_on={fail_on}, exit code {code})", ""]
    if not findings:
        lines.append("No findings.")
    for finding in _ordered(findings):
        evidence = ", ".join(_code_span(path) for path in finding.evidence)
        suffix = f" ({evidence})" if evidence else ""
        lines.append(
            f"- {CHECKBOXES[finding.severity]} **{finding.severity}** "
            f"{_code_span(finding.id)}: {_single_line(finding.message)}{suffix}"
        )
    return "\n".join(lines) + "\n"


def run_action(
    report: Mapping[str, Any],
    *,
    env: Mapping[str, str],
    stdout: TextIO,
    fail_on: str = "fail",
) -> int:
    """Emit annotations to ``stdout``, append the step summary, and return the exit code.

    The summary is appended to ``env["GITHUB_STEP_SUMMARY"]`` when that variable
    is set and non-empty; otherwise it is skipped. An unknown ``fail_on`` or a
    malformed report yields :data:`EXIT_USAGE` with an ``::error`` on ``stdout``.
    """
    try:
        if fail_on not in FAIL_ON:
            raise ValueError(f"fail_on must be one of {sorted(FAIL_ON)}: {fail_on!r}")
        findings = tuple(_finding_from_dict(item) for item in report.get("findings") or ())
    except (TypeError, ValueError, AttributeError) as error:
        stdout.write(f"::error title=repo-ready::{_escape_data(str(error))}\n")
        return EXIT_USAGE

    for line in render_annotations(findings):
        stdout.write(line + "\n")
    summary_path = env.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as handle:
            handle.write(render_step_summary(findings, fail_on))
    return exit_code(findings, fail_on)


def _annotation(finding: Finding) -> str:
    properties = []
    if finding.evidence:
        match = _LINE_SUFFIX.match(finding.evidence[0])
        if match:
            properties.append(f"file={_escape_property(match['file'])}")
            properties.append(f"line={match['line']}")
        else:
            properties.append(f"file={_escape_property(finding.evidence[0])}")
    properties.append(f"title={_escape_property(finding.id)}")
    level = ANNOTATION_LEVELS[finding.severity]
    return f"::{level} {','.join(properties)}::{_escape_data(finding.message)}"


def _escape_data(text: str) -> str:
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _escape_property(text: str) -> str:
    return _escape_data(text).replace(":", "%3A").replace(",", "%2C")


def _single_line(text: str) -> str:
    """Collapse line breaks so ``text`` stays on its checklist item."""
    return " ".join(text.splitlines())


def _code_span(text: str) -> str:
    # Backslash escapes are not honored inside code spans, so swap backticks out.
    return "`" + _single_line(text).replace("`", "'") + "`"


def _ordered(findings: tuple[Finding, ...]) -> list[Finding]:
    return sorted(findings, key=lambda f: (SEVERITY_ORDER.index(f.severity), f.sort_key()))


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
