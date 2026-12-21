"""Lint Graded contracts for testable criteria, a scope criterion and clean paths.

A Graded contract is a JSON-style mapping that a public repo or private repo
job is reviewed against.  :func:`lint_contract` checks that it carries:

* a non-empty ``criteria`` list whose entries each have a unique, non-empty
  ``id`` and an explicit, testable ``statement`` (long enough to verify and
  free of placeholders such as ``TBD`` or vague phrasing such as
  ``as appropriate``);
* a mandatory ``scope`` criterion (``id == "scope"``, ``must`` true);
* a non-empty ``allowed_paths`` list (``expected_paths`` is accepted as a
  fallback) whose entries are valid repository-relative paths that do not
  overlap each other or any ``immutable_paths`` entry.

Problems are returned as sorted :class:`Finding` values so the output is
deterministic; only a contract that is not a mapping raises
:class:`CriteriaLintError`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from repo_ready.disjoint_path_guard import PathGuardError, normalize_path, paths_overlap

SCOPE_CRITERION_ID = "scope"
MIN_STATEMENT_WORDS = 4

_PLACEHOLDER_RE = re.compile(r"\b(?:tbd|todo|fixme|xxx)\b|\?\?\?", re.IGNORECASE)
_VAGUE_PHRASES = (
    "and so on",
    "as appropriate",
    "as needed",
    "etc.",
    "if possible",
    "where possible",
    "works well",
)


class CriteriaLintError(ValueError):
    """Raised when the input is not a contract mapping at all."""


@dataclass(frozen=True, order=True)
class Finding:
    """One problem found in a Graded contract.

    ``subject`` names the offending criterion id or path (``""`` when the
    finding concerns the contract as a whole).
    """

    code: str
    subject: str
    message: str

    def describe(self) -> str:
        where = f" [{self.subject}]" if self.subject else ""
        return f"{self.code}{where}: {self.message}"


@dataclass(frozen=True)
class LintReport:
    """All findings for one Graded contract."""

    findings: tuple[Finding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def render(self) -> str:
        if self.ok:
            return "Graded contract criteria lint: OK"
        lines = [f"Graded contract criteria lint: {len(self.findings)} finding(s)"]
        lines.extend(f"  {finding.describe()}" for finding in self.findings)
        return "\n".join(lines)


def lint_contract(contract: Mapping[str, object]) -> LintReport:
    """Return every criteria, scope and path problem in ``contract``."""
    if not isinstance(contract, Mapping):
        raise CriteriaLintError(
            f"contract must be a mapping, got {type(contract).__name__}"
        )
    findings = [*_lint_criteria(contract.get("criteria")), *_lint_paths(contract)]
    return LintReport(tuple(sorted(set(findings))))


def is_testable_statement(statement: str) -> bool:
    """Return whether ``statement`` is specific enough to verify."""
    text = statement.strip()
    if len(text.split()) < MIN_STATEMENT_WORDS or _PLACEHOLDER_RE.search(text):
        return False
    lowered = text.lower()
    return not any(phrase in lowered for phrase in _VAGUE_PHRASES)


def _lint_criteria(criteria: object) -> list[Finding]:
    if not isinstance(criteria, list) or not criteria:
        return [Finding("missing-criteria", "", "criteria must be a non-empty list")]
    findings: list[Finding] = []
    seen: set[str] = set()
    scope_found = False
    for index, criterion in enumerate(criteria):
        label = f"criteria[{index}]"
        if not isinstance(criterion, Mapping):
            findings.append(Finding("invalid-criterion", label, "criterion must be a mapping"))
            continue
        criterion_id = criterion.get("id")
        if not isinstance(criterion_id, str) or not criterion_id.strip():
            findings.append(Finding("missing-id", label, "criterion id must be a non-empty string"))
        else:
            label = criterion_id.strip()
            if label in seen:
                findings.append(Finding("duplicate-id", label, "criterion id is not unique"))
            seen.add(label)
        must = criterion.get("must", True)
        if not isinstance(must, bool):
            findings.append(Finding("invalid-must", label, "must must be a boolean"))
        statement = criterion.get("statement")
        if not isinstance(statement, str) or not statement.strip():
            findings.append(Finding("missing-statement", label, "statement must be a non-empty string"))
        elif not is_testable_statement(statement):
            findings.append(
                Finding("untestable-statement", label, "statement is too vague to verify")
            )
        if label == SCOPE_CRITERION_ID:
            scope_found = True
            if must is not True:
                findings.append(
                    Finding("scope-not-mandatory", label, "scope criterion must set must: true")
                )
    if not scope_found:
        findings.append(
            Finding("missing-scope", "", f"no criterion with id {SCOPE_CRITERION_ID!r}")
        )
    return findings


def _lint_paths(contract: Mapping[str, object]) -> list[Finding]:
    key = "allowed_paths" if "allowed_paths" in contract else "expected_paths"
    raw = contract.get(key)
    if not isinstance(raw, list) or not raw:
        return [Finding("missing-allowed-paths", "", "allowed_paths must be a non-empty list")]
    findings: list[Finding] = []
    allowed = _normalized(raw, findings, "invalid-allowed-path")
    immutable_raw = contract.get("immutable_paths", [])
    if not isinstance(immutable_raw, list):
        findings.append(Finding("invalid-immutable-paths", "", "immutable_paths must be a list"))
        immutable_raw = []
    immutable = _normalized(immutable_raw, findings, "invalid-immutable-path")

    for index, path_a in enumerate(allowed):
        for path_b in allowed[index + 1 :]:
            if path_a == path_b:
                findings.append(Finding("duplicate-allowed-path", path_a, "listed more than once"))
            elif paths_overlap(path_a, path_b):
                findings.append(
                    Finding("overlapping-allowed-paths", path_a, f"overlaps {path_b!r}")
                )
        for frozen in immutable:
            if paths_overlap(path_a, frozen):
                findings.append(
                    Finding("allowed-path-immutable", path_a, f"overlaps immutable {frozen!r}")
                )
    return findings


def _normalized(raw: list[object], findings: list[Finding], code: str) -> list[str]:
    paths: list[str] = []
    for entry in raw:
        if not isinstance(entry, str):
            findings.append(Finding(code, repr(entry), "path must be a string"))
            continue
        try:
            paths.append(normalize_path(entry))
        except PathGuardError as error:
            findings.append(Finding(code, repr(entry), str(error)))
    return sorted(paths)
