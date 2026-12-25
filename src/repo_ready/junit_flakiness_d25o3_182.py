"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

``parse_junit_run`` reads one JUnit XML report (``<testsuites>`` or a bare
``<testsuite>``) with the stdlib ``xml.etree.ElementTree`` parser. Payloads
containing ``<!DOCTYPE`` or ``<!ENTITY`` declarations are rejected before
parsing, so entity-expansion and external-entity tricks fail closed.

``classify_runs`` aggregates per-test outcomes across CI runs ordered oldest
first. Skipped executions are ignored; over the executed ones a test is:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: it passed, then failed in every later execution
  (exactly one pass -> fail transition);
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run are listed separately. Pass rates are
reported as exact fractions, and duration p95 uses the nearest-rank method.
``render_json`` and ``render_markdown`` emit the triage report ranked by
transition count, then failure count, then test id.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Iterable, Sequence

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

# When a test id repeats inside one run, the highest-priority outcome wins.
_OUTCOME_PRIORITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit report is malformed or unsafe to parse."""


@dataclass(frozen=True)
class TestCaseResult:
    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration_s: float


@dataclass(frozen=True)
class TestFlakiness:
    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    duration_p95_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "classification": self.classification,
            "duration_p95_s": self.duration_p95_s,
            "failed": self.failed,
            "pass_rate": float(self.pass_rate),
            "pass_rate_exact": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "passed": self.passed,
            "skipped": self.skipped,
            "test_id": self.test_id,
            "transitions": self.transitions,
        }


@dataclass(frozen=True)
class FlakinessReport:
    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_count": self.run_count,
            "skipped_only": list(self.skipped_only),
            "tests": [test.to_dict() for test in self.tests],
        }


def parse_junit_run(xml_text: str | bytes) -> tuple[TestCaseResult, ...]:
    """Parse one JUnit XML report into results sorted by test id."""
    if isinstance(xml_text, bytes):
        try:
            xml_text = xml_text.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit report must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECLARATION.search(xml_text):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(xml_text.lstrip("\N{ZERO WIDTH NO-BREAK SPACE}"))
    except ET.ParseError as exc:
        raise JUnitParseError(f"invalid JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, TestCaseResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = results.get(result.test_id)
        if previous is not None:
            result = TestCaseResult(
                test_id=result.test_id,
                outcome=max(previous.outcome, result.outcome, key=_OUTCOME_PRIORITY.__getitem__),
                duration_s=max(previous.duration_s, result.duration_s),
            )
        results[result.test_id] = result
    return tuple(results[test_id] for test_id in sorted(results))


def _parse_testcase(case: ET.Element) -> TestCaseResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}::{name}" if classname else name

    raw_time = case.get("time", "0").strip() or "0"
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not duration >= 0 or duration == float("inf"):
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")

    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestCaseResult(test_id=test_id, outcome=outcome, duration_s=duration)


def classify_runs(runs: Sequence[Iterable[TestCaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked flakiness report."""
    history: dict[str, list[TestCaseResult]] = {}
    for run in runs:
        for result in run:
            history.setdefault(result.test_id, []).append(result)

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for test_id in sorted(history):
        flakiness = _classify_test(test_id, history[test_id])
        if flakiness is None:
            skipped_only.append(test_id)
        else:
            tests.append(flakiness)
    tests.sort(key=lambda t: (-t.transitions, -t.failed, t.test_id))
    return FlakinessReport(run_count=len(runs), tests=tuple(tests), skipped_only=tuple(skipped_only))


def analyze_junit_runs(xml_reports: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit reports (oldest first) and classify their tests."""
    return classify_runs([parse_junit_run(report) for report in xml_reports])


def _classify_test(test_id: str, results: list[TestCaseResult]) -> TestFlakiness | None:
    executed = [result for result in results if result.outcome != SKIPPED]
    if not executed:
        return None
    outcomes = [result.outcome for result in executed]
    passed = outcomes.count(PASSED)
    failed = outcomes.count(FAILED)
    transitions = sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after)

    if failed == 0:
        classification = STABLE_PASS
    elif passed == 0:
        classification = STABLE_FAIL
    elif transitions == 1 and outcomes[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    return TestFlakiness(
        test_id=test_id,
        classification=classification,
        passed=passed,
        failed=failed,
        skipped=len(results) - len(executed),
        transitions=transitions,
        pass_rate=Fraction(passed, len(executed)),
        duration_p95_s=_p95([result.duration_s for result in executed]),
    )


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile, computed with integer rank arithmetic."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100
    return round(ordered[rank - 1], 6)


def render_json(report: FlakinessReport) -> str:
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    lines = [f"# Flaky test triage ({report.run_count} runs)", ""]
    if report.tests:
        lines.append("| Rank | Test | Classification | Pass rate | Failures | Transitions | p95 (s) |")
        lines.append("| ---: | --- | --- | ---: | ---: | ---: | ---: |")
        for rank, test in enumerate(report.tests, start=1):
            lines.append(
                f"| {rank} | `{_escape_cell(test.test_id)}` | {test.classification} "
                f"| {test.passed}/{test.passed + test.failed} | {test.failed} "
                f"| {test.transitions} | {test.duration_p95_s:.3f} |"
            )
    else:
        lines.append("No executed tests.")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'")
