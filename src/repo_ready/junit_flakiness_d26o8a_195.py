"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing (fail-closed), so no entity is ever defined or expanded.

Runs are given oldest first.  Skipped outcomes are ignored when classifying;
over the executed outcomes of a test, in run order:

* ``stable_pass``     -- every executed run passed;
* ``stable_fail``     -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky``           -- any other mix (including failures that recovered).

Tests that were never executed (skipped in every run they appear in) are
listed separately as ``never_executed``.  Pass rates are exact fractions and
duration p95 uses the nearest-rank method over executed runs.  Reports are
ranked by outcome transitions, then failure count, then identifier.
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

_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
# Precedence when a test case appears more than once in a single run.
_STATUS_PRECEDENCE = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitFlakinessError(ValueError):
    """Raised when a JUnit report is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passed + self.failed


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test statistics plus tests that never executed."""

    run_count: int
    tests: tuple[TestStats, ...]
    never_executed: tuple[str, ...]


def parse_junit_xml(text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into case results in document order.

    The root may be ``<testsuites>`` or a single ``<testsuite>``.
    """
    if _FORBIDDEN_DECLARATION_RE.search(text):
        raise JUnitFlakinessError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JUnitFlakinessError(f"invalid JUnit XML: {exc}") from None
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitFlakinessError(f"unexpected root element <{root.tag}>")
    return tuple(_parse_case(case) for case in root.iter("testcase"))


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name")
    if not name:
        raise JUnitFlakinessError("testcase without a name")
    classname = case.get("classname")
    identifier = f"{classname}.{name}" if classname else name

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(identifier, status, _parse_duration(case.get("time")))


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise JUnitFlakinessError(f"invalid testcase time {raw!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise JUnitFlakinessError(f"invalid testcase time {raw!r}")
    return duration


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate case results from runs ordered oldest first."""
    history: dict[str, list[CaseResult]] = {}
    for run in runs:
        per_run: dict[str, CaseResult] = {}
        for result in run:
            current = per_run.get(result.identifier)
            if current is None or (
                _STATUS_PRECEDENCE[result.status] > _STATUS_PRECEDENCE[current.status]
            ):
                per_run[result.identifier] = result
        for identifier, result in per_run.items():
            history.setdefault(identifier, []).append(result)

    tests = []
    never_executed = []
    for identifier, results in history.items():
        stats = _aggregate(identifier, results)
        if stats is None:
            never_executed.append(identifier)
        else:
            tests.append(stats)
    tests.sort(key=lambda s: (-s.transitions, -s.failed, s.identifier))
    return FlakinessReport(len(runs), tuple(tests), tuple(sorted(never_executed)))


def _aggregate(identifier: str, results: list[CaseResult]) -> TestStats | None:
    executed = [r for r in results if r.status != SKIPPED]
    if not executed:
        return None
    outcomes = [r.status for r in executed]
    passed = outcomes.count(PASSED)
    failed = len(outcomes) - passed
    transitions = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)

    if failed == 0:
        classification = STABLE_PASS
    elif passed == 0:
        classification = STABLE_FAIL
    elif transitions == 1 and outcomes[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    return TestStats(
        identifier=identifier,
        classification=classification,
        passed=passed,
        failed=failed,
        skipped=len(results) - len(executed),
        transitions=transitions,
        pass_rate=Fraction(passed, len(outcomes)),
        duration_p95=_p95([r.duration for r in executed]),
    )


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty list."""
    ordered = sorted(durations)
    rank = math.ceil(len(ordered) * 95 / 100)
    return ordered[rank - 1]


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "never_executed": list(report.never_executed),
        "tests": [
            {
                "identifier": s.identifier,
                "classification": s.classification,
                "passed": s.passed,
                "failed": s.failed,
                "skipped": s.skipped,
                "transitions": s.transitions,
                "pass_rate": f"{s.pass_rate.numerator}/{s.pass_rate.denominator}",
                "duration_p95": round(s.duration_p95, 6),
            }
            for s in report.tests
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Transitions | Failed | Pass rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, s in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_escape(s.identifier)} | {s.classification} "
            f"| {s.transitions} | {s.failed} | {s.passed}/{s.executed} "
            f"| {s.duration_p95:.3f} |"
        )
    if report.never_executed:
        lines += ["", "Never executed:", ""]
        lines += [f"- {_md_escape(name)}" for name in report.never_executed]
    return "\n".join(lines) + "\n"


def _md_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")
