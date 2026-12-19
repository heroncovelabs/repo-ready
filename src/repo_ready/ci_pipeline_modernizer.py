"""Audit GitHub Actions workflow text for outdated or risky pipeline settings.

Pure standard library: workflow YAML is scanned line by line as plain text,
so no YAML dependency is needed.  :func:`audit_github_workflow` reports:

- ``deprecated-action`` (error): an official action pinned below its current
  major version (``actions/checkout`` and ``actions/setup-node`` before ``v4``,
  ``actions/setup-python`` before ``v5``, ``actions/upload-artifact`` before
  ``v4``);
- ``unpinned-action`` (warning): a third-party action (an owner other than
  ``actions`` or ``github``) referenced by tag or branch instead of a full
  40-character commit SHA;
- ``missing-timeout`` (warning): a job without ``timeout-minutes``, which
  otherwise runs for up to six hours (jobs calling a reusable workflow are
  skipped, since they cannot set it);
- ``broad-permissions`` (error): ``permissions: write-all`` at workflow or
  job level;
- ``missing-permissions`` (warning): no workflow-level ``permissions`` block
  while some job declares none either, so the ``GITHUB_TOKEN`` falls back to
  the repository default, which may grant write access.

:func:`summarize_ci_modernization` aggregates findings into a
JSON-serializable dict with deterministic ordering.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "CURRENT_MAJORS",
    "WorkflowAuditFinding",
    "audit_github_workflow",
    "summarize_ci_modernization",
]

#: Current major version of tracked official actions; anything lower is deprecated.
CURRENT_MAJORS: dict[str, int] = {
    "actions/checkout": 4,
    "actions/setup-node": 4,
    "actions/setup-python": 5,
    "actions/upload-artifact": 4,
}

#: Action owners maintained by GitHub, which need not be pinned to a SHA.
_FIRST_PARTY_OWNERS = frozenset({"actions", "github"})

SEVERITIES = ("error", "warning")

_USES_RE = re.compile(r"^(?:-\s+)?uses\s*:\s*(\S.*)$")
_KEY_RE = re.compile(r"^([A-Za-z0-9_][\w.-]*)\s*:(.*)$")
_MAJOR_RE = re.compile(r"^v(\d+)(?:\.\d+)*$")
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class WorkflowAuditFinding:
    """One problem found in a workflow; ``line`` is 1-based."""

    workflow: str
    line: int
    rule: str
    severity: str
    message: str
    suggestion: str

    def to_dict(self) -> dict[str, object]:
        return {
            "workflow": self.workflow,
            "line": self.line,
            "rule": self.rule,
            "severity": self.severity,
            "message": self.message,
            "suggestion": self.suggestion,
        }


def _strip_comment(line: str) -> str:
    quote = None
    for index, char in enumerate(line):
        if quote:
            if char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char == "#" and (index == 0 or line[index - 1].isspace()):
            return line[:index]
    return line


def _unquote(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1].strip()
    return text


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _action_findings(name: str, lineno: int, reference: str) -> list[WorkflowAuditFinding]:
    if reference.startswith(("./", "docker://")) or "$" in reference:
        return []
    action, _, ref = reference.partition("@")
    # ``owner/repo/path@ref`` is versioned as ``owner/repo``.
    repo = "/".join(action.split("/")[:2]).lower()
    owner = repo.split("/")[0]
    if owner in _FIRST_PARTY_OWNERS:
        current = CURRENT_MAJORS.get(repo)
        major = _MAJOR_RE.match(ref)
        if current is not None and major and int(major.group(1)) < current:
            return [
                WorkflowAuditFinding(
                    name,
                    lineno,
                    "deprecated-action",
                    "error",
                    f"{action}@{ref} is a deprecated major version",
                    f"upgrade to {action}@v{current}",
                )
            ]
        return []
    if _SHA_RE.match(ref):
        return []
    shown = f"{action}@{ref}" if ref else action
    return [
        WorkflowAuditFinding(
            name,
            lineno,
            "unpinned-action",
            "warning",
            f"third-party action {shown} is not pinned to a commit SHA",
            "pin to a full 40-character commit SHA and note the tag in a comment",
        )
    ]


def _jobs(lines: list[str]) -> list[tuple[str, int, dict[str, tuple[int, str]]]]:
    """Return ``(job id, line index, {child key: (line index, value)})`` per job."""
    start = next(
        (i for i, line in enumerate(lines) if _indent(line) == 0 and line.strip() == "jobs:"),
        None,
    )
    if start is None:
        return []
    jobs: list[tuple[str, int, dict[str, tuple[int, str]]]] = []
    job_indent = child_indent = None
    for index in range(start + 1, len(lines)):
        line = lines[index]
        if not line.strip():
            continue
        indent = _indent(line)
        if indent == 0:
            break
        if job_indent is None:
            job_indent = indent
        if indent == job_indent:
            match = _KEY_RE.match(line.strip())
            if match:
                jobs.append((match.group(1), index, {}))
                child_indent = None
            continue
        if not jobs or indent < job_indent:
            continue
        if child_indent is None:
            child_indent = indent
        if indent == child_indent:
            match = _KEY_RE.match(line.strip())
            if match:
                jobs[-1][2][match.group(1)] = (index, _unquote(match.group(2)))
    return jobs


def audit_github_workflow(name: str, yaml_text: str) -> list[WorkflowAuditFinding]:
    """Audit one workflow's YAML text; ``name`` labels the findings.

    Findings are sorted by line, then rule.
    """
    lines = [_strip_comment(raw).rstrip() for raw in yaml_text.splitlines()]
    findings: list[WorkflowAuditFinding] = []

    for index, line in enumerate(lines):
        match = _USES_RE.match(line.strip())
        if match:
            findings.extend(_action_findings(name, index + 1, _unquote(match.group(1))))

    top_permissions = None
    for index, line in enumerate(lines):
        match = _KEY_RE.match(line) if _indent(line) == 0 else None
        if match and match.group(1) == "permissions":
            top_permissions = (index, _unquote(match.group(2)))

    permission_blocks = [top_permissions] if top_permissions else []
    jobs = _jobs(lines)
    for job, index, keys in jobs:
        if "permissions" in keys:
            permission_blocks.append(keys["permissions"])
        if "timeout-minutes" not in keys and "uses" not in keys:
            findings.append(
                WorkflowAuditFinding(
                    name,
                    index + 1,
                    "missing-timeout",
                    "warning",
                    f"job '{job}' has no timeout-minutes",
                    "set timeout-minutes so hung jobs do not run for six hours",
                )
            )

    for index, value in permission_blocks:
        if value.lower() == "write-all":
            findings.append(
                WorkflowAuditFinding(
                    name,
                    index + 1,
                    "broad-permissions",
                    "error",
                    "permissions: write-all grants the GITHUB_TOKEN write access to every scope",
                    "grant only the scopes needed, for example 'contents: read'",
                )
            )

    if top_permissions is None and any("permissions" not in keys for _, _, keys in jobs):
        findings.append(
            WorkflowAuditFinding(
                name,
                1,
                "missing-permissions",
                "warning",
                "no workflow-level permissions block; GITHUB_TOKEN uses the repository default",
                "add a top-level 'permissions: contents: read' and widen per job as needed",
            )
        )

    return sorted(findings, key=lambda f: (f.line, f.rule))


def summarize_ci_modernization(findings: list[WorkflowAuditFinding]) -> dict[str, object]:
    """Aggregate findings from one or more workflows.

    Returns ``total``, ``by_severity`` (every severity, zero included),
    ``by_rule`` and ``by_workflow`` (sorted by key), ``workflows`` (sorted
    names with findings), ``findings`` (as dicts, sorted by workflow, line
    and rule) and ``ok`` (true when no finding is an error).
    """
    ordered = sorted(findings, key=lambda f: (f.workflow, f.line, f.rule))
    by_severity = {severity: sum(f.severity == severity for f in ordered) for severity in SEVERITIES}
    by_rule: dict[str, int] = {}
    by_workflow: dict[str, int] = {}
    for finding in ordered:
        by_rule[finding.rule] = by_rule.get(finding.rule, 0) + 1
        by_workflow[finding.workflow] = by_workflow.get(finding.workflow, 0) + 1
    return {
        "total": len(ordered),
        "by_severity": by_severity,
        "by_rule": dict(sorted(by_rule.items())),
        "by_workflow": by_workflow,
        "workflows": list(by_workflow),
        "findings": [finding.to_dict() for finding in ordered],
        "ok": by_severity["error"] == 0,
    }
