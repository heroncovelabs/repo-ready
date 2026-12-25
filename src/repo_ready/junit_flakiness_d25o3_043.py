"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Parsing is
fail-closed: any document containing a ``<!DOCTYPE`` or ``<!ENTITY``
declaration anywhere in its text is rejected before it reaches the parser, so
no internal or external entities are ever defined or expanded.

Runs are aggregated oldest first.  Skipped cases are recorded but never count
as executions.  Every executed test is classified as:

* ``stable_pass`` -- every execution passed;
* ``stable_fail`` -- every execution failed;
* ``newly_regressed`` -- one or more passes followed only by failures, i.e. a
  single pass-to-fail transition with the latest execution failing;
* ``flaky`` -- any other mix of passes and failures.

Tests that were skipped in every run have no outcome to classify and are
listed separately as ``never_executed``.

Pass rates are exact :class:`~fractions.Fraction` values.  The duration p95
uses the nearest-rank method over executed runs.  Reports are ranked by
flakiness (outcome transitions per adjacent pair of executions), then failure
count, then test id, so the JSON and Markdown output is fully deterministic.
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

_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
# Within one run a duplicated test id keeps its most severe outcome.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "outcomes": list(self.outcomes),
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "transitions": self.transitions,
            "pass_rate": _fraction_str(self.pass_rate),
            "flakiness": _fraction_str(self.flakiness),
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked statistics for executed tests plus never-executed test ids."""

    run_count: int
    tests: tuple[TestStats, ...]
    never_executed: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        counts = {
            name: 0 for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
        }
        for stats in self.tests:
            counts[stats.classification] += 1
        return {
            "run_count": self.run_count,
            "summary": counts,
            "tests": [stats.to_dict() for stats in self.tests],
            "never_executed": list(self.never_executed),
        }


def parse_junit_xml(text: str) -> list[CaseResult]:
    """Parse one JUnit XML report into case results sorted by test id."""
    if _FORBIDDEN_DECL_RE.search(text):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in _ROOT_TAGS:
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    cases: dict[str, CaseResult] = {}
    for element in root.iter("testcase"):
        case = _parse_case(element)
        previous = cases.get(case.test_id)
        if previous is None or _SEVERITY[case.outcome] > _SEVERITY[previous.outcome]:
            cases[case.test_id] = case
    return [cases[test_id] for test_id in sorted(cases)]


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate case results of ordered runs (oldest first) into a report."""
    history: dict[str, list[CaseResult]] = {}
    for run in runs:
        for case in run:
            history.setdefault(case.test_id, []).append(case)

    tests: list[TestStats] = []
    never_executed: list[str] = []
    for test_id in sorted(history):
        stats = _aggregate(test_id, history[test_id])
        if stats is None:
            never_executed.append(test_id)
        else:
            tests.append(stats)
    tests.sort(key=lambda s: (-s.flakiness, -s.failed, s.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(never_executed))


def analyze_reports(reports: Sequence[str]) -> FlakinessReport:
    """Parse ordered JUnit XML reports (oldest first) and classify them."""
    return classify_runs([parse_junit_xml(report) for report in reports])


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked triage table as Markdown."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Transitions | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(stats.test_id)}` | {stats.classification}"
            f" | {stats.passed}/{stats.passed + stats.failed}"
            f" ({float(stats.pass_rate):.1%}) | {stats.failed}"
            f" | {stats.transitions} | {stats.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.never_executed:
        lines += ["", "## Never executed", ""]
        lines += [f"- `{_escape_cell(test_id)}`" for test_id in report.never_executed]
    return "\n".join(lines) + "\n"


def _parse_case(element: ET.Element) -> CaseResult:
    name = element.get("name")
    if not name:
        raise JUnitParseError("testcase without a name attribute")
    classname = element.get("classname")
    test_id = f"{classname}.{name}" if classname else name

    raw_time = element.get("time", "0")
    try:
        duration = float(raw_time)
    except ValueError:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from None
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")

    child_tags = {child.tag for child in element}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id, outcome, duration)


def _aggregate(test_id: str, cases: list[CaseResult]) -> TestStats | None:
    executed = [case for case in cases if case.outcome != SKIPPED]
    if not executed:
        return None
    outcomes = [case.outcome for case in executed]
    passed = outcomes.count(PASSED)
    failed = outcomes.count(FAILED)
    transitions = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)

    if failed == 0:
        classification = STABLE_PASS
    elif passed == 0:
        classification = STABLE_FAIL
    elif transitions == 1 and outcomes[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    flakiness = (
        Fraction(transitions, len(outcomes) - 1) if len(outcomes) > 1 else Fraction(0)
    )
    return TestStats(
        test_id=test_id,
        classification=classification,
        outcomes=tuple(case.outcome for case in cases),
        passed=passed,
        failed=failed,
        skipped=len(cases) - len(executed),
        transitions=transitions,
        pass_rate=Fraction(passed, len(outcomes)),
        flakiness=flakiness,
        duration_p95=_p95([case.duration for case in executed]),
    )


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty list."""
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def _fraction_str(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
