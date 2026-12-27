"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_report`` turns one JUnit XML document into per-test outcomes
using :mod:`xml.etree.ElementTree`.  Any document containing a ``<!DOCTYPE``
or ``<!ENTITY`` declaration is rejected before parsing (fail-closed), so no
internal or external entities are ever defined or expanded.

``classify_runs`` aggregates the outcomes of runs given oldest first.  Skipped
or absent results are not executions and are ignored; a test that never
executed is left out.  Each executed test gets one category:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: it passed, then failed in every execution since a
  single pass-to-fail transition;
- ``flaky``: any other mix of passes and failures.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method over executed runs.  ``render_json`` and
``render_markdown`` emit a triage table ranked by flakiness (the number of
pass/fail transitions), then failure count, then test id.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
# Severity used to merge repeated results of one test within a single run.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JunitReportError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    test_id: str
    outcome: str
    duration_s: float


@dataclass(frozen=True)
class TestFlakiness:
    test_id: str
    category: str
    executed: int
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    duration_p95_s: float

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "category": self.category,
            "executed": self.executed,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "transitions": self.transitions,
            "pass_rate": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "duration_p95_s": self.duration_p95_s,
        }


def parse_junit_report(xml_text: str) -> list[CaseResult]:
    """Parse one JUnit XML report into per-testcase results in report order."""
    if _DECLARATION_RE.search(xml_text):
        raise JunitReportError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise JunitReportError(f"invalid JUnit XML: {exc}") from None
    if root.tag not in _ROOT_TAGS:
        raise JunitReportError(f"unexpected root element <{root.tag}>")
    return [_parse_case(case) for case in root.iter("testcase")]


def _parse_case(case: ET.Element) -> CaseResult:
    name = (case.get("name") or "").strip()
    if not name:
        raise JunitReportError("testcase without a name")
    classname = (case.get("classname") or "").strip()
    test_id = f"{classname}::{name}" if classname else name
    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif child_tags & _SKIPPED_TAGS:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id, outcome, _parse_duration(test_id, case.get("time")))


def _parse_duration(test_id: str, raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise JunitReportError(f"invalid time for {test_id}: {raw!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise JunitReportError(f"invalid time for {test_id}: {raw!r}")
    return duration


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> list[TestFlakiness]:
    """Classify every executed test across runs ordered oldest first."""
    history: dict[str, list[CaseResult | None]] = {}
    for index, run in enumerate(runs):
        for result in _merge_run(run).values():
            history.setdefault(result.test_id, [None] * len(runs))[index] = result
    reports = (_classify(test_id, results) for test_id, results in history.items())
    return rank([report for report in reports if report is not None])


def _merge_run(run: Sequence[CaseResult]) -> dict[str, CaseResult]:
    """Collapse repeated results of a test in one run to the most severe one."""
    merged: dict[str, CaseResult] = {}
    for result in run:
        current = merged.get(result.test_id)
        if current is None or (
            _OUTCOME_SEVERITY[result.outcome],
            result.duration_s,
        ) > (_OUTCOME_SEVERITY[current.outcome], current.duration_s):
            merged[result.test_id] = result
    return merged


def _classify(test_id: str, results: list[CaseResult | None]) -> TestFlakiness | None:
    executed = [r for r in results if r is not None and r.outcome != SKIPPED]
    if not executed:
        return None
    outcomes = [r.outcome for r in executed]
    passed = outcomes.count(PASSED)
    failed = len(outcomes) - passed
    transitions = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
    if failed == 0:
        category = STABLE_PASS
    elif passed == 0:
        category = STABLE_FAIL
    elif transitions == 1 and outcomes[-1] == FAILED:
        category = NEWLY_REGRESSED
    else:
        category = FLAKY
    return TestFlakiness(
        test_id=test_id,
        category=category,
        executed=len(executed),
        passed=passed,
        failed=failed,
        skipped=sum(1 for r in results if r is not None and r.outcome == SKIPPED),
        transitions=transitions,
        pass_rate=Fraction(passed, len(executed)),
        duration_p95_s=_p95([r.duration_s for r in executed]),
    )


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile: the ceil(0.95 * n)-th smallest value."""
    ordered = sorted(durations)
    rank_index = (95 * len(ordered) + 99) // 100 - 1
    return ordered[rank_index]


def rank(reports: Sequence[TestFlakiness]) -> list[TestFlakiness]:
    """Order by transitions, then failures (both descending), then test id."""
    return sorted(reports, key=lambda r: (-r.transitions, -r.failed, r.test_id))


def render_json(reports: Sequence[TestFlakiness]) -> str:
    payload = {"tests": [report.to_dict() for report in rank(reports)]}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(reports: Sequence[TestFlakiness]) -> str:
    lines = [
        "| Rank | Test | Category | Transitions | Failed | Pass rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for position, report in enumerate(rank(reports), start=1):
        test_id = report.test_id.replace("|", "\\|")
        pass_rate = report.to_dict()["pass_rate"]
        lines.append(
            f"| {position} | `{test_id}` | {report.category} | {report.transitions}"
            f" | {report.failed} | {pass_rate} | {report.duration_p95_s:.3f} |"
        )
    if not reports:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    return "\n".join(lines) + "\n"
