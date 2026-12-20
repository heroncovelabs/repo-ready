"""Audit GitHub workflow ``uses:`` references for missing commit SHA pins.

:func:`auditWorkflowPins` scans the text of one workflow file for every
``uses:`` reference to a remote action or reusable workflow
(``owner/repo[/path]@ref``) and reports each one that is not pinned to a full
40-character commit SHA with one rule:

- ``unpinned_action`` (error): there is no ``@ref`` at all;
- ``floating_tag``: the ref names a moving target, either a branch or channel
  without any digit (``main``, ``master``, ``latest``) or a major or
  major.minor tag (``v4``, ``v1.2``);
- ``missing_sha``: the ref is an exact version tag (``v4.1.1``) that can
  still be re-pointed because it is not a commit SHA.

Third-party actions are riskier than first-party ones (owned by ``actions``
or ``github``), so ``floating_tag`` is an error for third-party actions and a
warning otherwise, and ``missing_sha`` is a warning for third-party actions
and info otherwise. Local actions (``./path``), ``docker://`` images (see
:mod:`repo_ready.container_image_pin_linter`) and references built from
``${{ }}`` expressions are skipped.

YAML is scanned line by line rather than parsed, so quoted values and
trailing ``#`` comments are handled but multi-line scalars are not. Only the
Python standard library is used and findings are sorted by severity, line and
rule, so results are fully deterministic.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

__all__ = ["RULES", "SEVERITIES", "PinFinding", "auditWorkflowPins"]

ERROR = "error"
WARNING = "warning"
INFO = "info"

# Severities from most to least severe; findings are reported in this order.
SEVERITIES = (ERROR, WARNING, INFO)

# Rule identifiers in the order findings of equal severity on one line are reported.
RULES = ("unpinned_action", "floating_tag", "missing_sha")

_SEVERITY_ORDER = {severity: index for index, severity in enumerate(SEVERITIES)}
_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

_FIRST_PARTY_OWNERS = frozenset({"actions", "github"})

_USES_KEY = re.compile(r"^\s*(?:-\s+)?uses\s*:\s*(.*)$")
_ACTION = re.compile(r"(?P<owner>[\w.-]+)/(?P<repo>[\w.-]+)(?:/[^@\s]*)?(?:@(?P<ref>\S*))?")
_COMMIT_SHA = re.compile(r"[0-9a-fA-F]{40}")
_FLOATING_VERSION = re.compile(r"v?\d+(?:\.\d+)?")


@dataclass(frozen=True)
class PinFinding:
    """One action reference not pinned by commit SHA: ``line`` is 1-based."""

    line: int
    action: str
    ref: str
    rule: str
    severity: str
    third_party: bool
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def _yaml_value(raw: str) -> str:
    """Return a YAML scalar without quotes or a trailing comment."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        return raw[1:end] if end > 0 else raw[1:]
    return raw.split(" #", 1)[0].strip()


def _remote_actions(text: str) -> list[tuple[int, str, re.Match[str]]]:
    actions = []
    for number, content in enumerate(text.splitlines(), start=1):
        match = _USES_KEY.match(content)
        if not match:
            continue
        value = _yaml_value(match.group(1))
        if not value or value.startswith(("./", "../", "docker://")) or "${{" in value:
            continue
        action = _ACTION.fullmatch(value)
        if action:
            actions.append((number, value, action))
    return actions


def _check_action(line: int, value: str, action: re.Match[str]) -> PinFinding | None:
    ref = action.group("ref") or ""
    third_party = action.group("owner").lower() not in _FIRST_PARTY_OWNERS
    if _COMMIT_SHA.fullmatch(ref):
        return None
    if not ref:
        rule, severity, reason = "unpinned_action", ERROR, "has no ref and is not pinned"
    elif not any(char.isdigit() for char in ref) or _FLOATING_VERSION.fullmatch(ref):
        rule, severity, reason = "floating_tag", ERROR if third_party else WARNING, f"uses the floating ref {ref!r}"
    else:
        rule, severity, reason = "missing_sha", WARNING if third_party else INFO, "is not pinned to a commit SHA"
    kind = "third-party" if third_party else "first-party"
    return PinFinding(line, value, ref, rule, severity, third_party, f"{kind} action {value} {reason}")


def auditWorkflowPins(workflowText: str) -> dict:
    """Audit the ``uses:`` references in the workflow ``workflowText``.

    Returns a dict with ``findings`` (:class:`PinFinding` records sorted by
    ``SEVERITIES`` order, line, ``RULES`` order and action) and ``summary``
    with ``actions`` (remote references scanned), ``pinned`` (those pinned
    to a commit SHA), ``findings``, a count per severity and ``ok`` (true
    when there is no error).

    Raises:
        TypeError: When ``workflowText`` is not a string.
    """
    if not isinstance(workflowText, str):
        raise TypeError("workflowText must be a string")
    actions = _remote_actions(workflowText)
    findings = [finding for finding in (_check_action(*item) for item in actions) if finding]
    findings.sort(key=lambda f: (_SEVERITY_ORDER[f.severity], f.line, _RULE_ORDER[f.rule], f.action))
    summary: dict[str, object] = {
        "actions": len(actions),
        "pinned": len(actions) - len(findings),
        "findings": len(findings),
    }
    summary.update({severity: sum(f.severity == severity for f in findings) for severity in SEVERITIES})
    summary["ok"] = summary[ERROR] == 0
    return {"findings": findings, "summary": summary}
