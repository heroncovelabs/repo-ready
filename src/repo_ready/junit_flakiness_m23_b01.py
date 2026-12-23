"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit report (``<testsuites>`` or a bare
``<testsuite>``) with the stdlib ``xml.etree.ElementTree``. Payloads that
declare a DOCTYPE or ENTITY are rejected before parsing, so entity expansion
attacks fail closed instead of being resolved.

``classify_runs`` aggregates the results of CI runs given oldest first. Each
test's executed outcomes (skipped runs and runs where the test is missing are
ignored) map to one status:

- ``stable_pass``: passed in every executed run;
- ``stable_fail``: failed in every executed run;
- ``newly_regressed``: passed at first, then failed in every run up to the
  latest one;
- ``flaky``: any other mix of passes and failures.

Tests that never executed are listed separately as ``skipped_only``. Pass
rates are exact fractions and duration p95 uses the nearest-rank method, so
the same inputs always yield the same report. ``render_json`` and
``render_markdown`` rank tests by flakiness (pass/fail flips), then failure
count, then test id.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# When a test appears more than once in a run, the worst outcome wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitXMLError(ValueError):
    """Raised when a JUnit report is unsafe or malformed."""


@dataclass(frozen=True)
class TestResult:
    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    __test__ = False  # not a pytest test class

    test_id: str
    status: str
    runs: int
    passes: int
    failures: int
    flips: int
    pass_rate: Fraction
    duration_p95: float
    outcomes: tuple[str, ...]


@dataclass(frozen=True)
class FlakinessReport:
    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(text: str) -> list[TestResult]:
    """Return the test cases of one JUnit report in document order."""
    if _FORBIDDEN_DECLARATION.search(text):
        raise JUnitXMLError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JUnitXMLError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitXMLError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name", "")
    classname = case.get("classname", "")
    test_id = f"{classname}::{name}" if classname else name
    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    try:
        duration = float(case.get("time", "0") or 0)
    except ValueError as exc:
        raise JUnitXMLError(f"invalid time for {test_id!r}") from exc
    return TestResult(test_id=test_id, outcome=outcome, duration=max(duration, 0.0))


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Aggregate per-test outcomes across ``runs`` ordered oldest first."""
    executed: dict[str, list[TestResult]] = {}
    seen: set[str] = set()
    for run in runs:
        for result in _dedupe_run(run).values():
            seen.add(result.test_id)
            if result.outcome != SKIPPED:
                executed.setdefault(result.test_id, []).append(result)
    tests = sorted(
        (_summarise(test_id, results) for test_id, results in executed.items()), key=_rank_key
    )
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(tests),
        skipped_only=tuple(sorted(seen - executed.keys())),
    )


def classify_junit_runs(xml_runs: Sequence[str]) -> FlakinessReport:
    """Parse one JUnit report per CI run (oldest first) and classify them."""
    return classify_runs([parse_junit_xml(text) for text in xml_runs])


def _dedupe_run(run: Sequence[TestResult]) -> dict[str, TestResult]:
    merged: dict[str, TestResult] = {}
    for result in run:
        previous = merged.get(result.test_id)
        if previous is None:
            merged[result.test_id] = result
            continue
        outcome = max(previous.outcome, result.outcome, key=_OUTCOME_SEVERITY.__getitem__)
        merged[result.test_id] = TestResult(
            result.test_id, outcome, max(previous.duration, result.duration)
        )
    return merged


def _summarise(test_id: str, results: list[TestResult]) -> TestFlakiness:
    outcomes = tuple(result.outcome for result in results)
    passes = outcomes.count(PASSED)
    failures = len(outcomes) - passes
    flips = sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after)
    return TestFlakiness(
        test_id=test_id,
        status=_status(outcomes, failures, flips),
        runs=len(outcomes),
        passes=passes,
        failures=failures,
        flips=flips,
        pass_rate=Fraction(passes, len(outcomes)),
        duration_p95=_p95([result.duration for result in results]),
        outcomes=outcomes,
    )


def _status(outcomes: tuple[str, ...], failures: int, flips: int) -> str:
    if failures == 0:
        return STABLE_PASS
    if failures == len(outcomes):
        return STABLE_FAIL
    if flips == 1 and outcomes[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile: the ceil(0.95 * n)-th smallest value."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def _rank_key(test: TestFlakiness) -> tuple[int, int, str]:
    return (-test.flips, -test.failures, test.test_id)


def report_to_dict(report: FlakinessReport) -> dict[str, Any]:
    counts = {status: 0 for status in (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)}
    for test in report.tests:
        counts[test.status] += 1
    return {
        "run_count": report.run_count,
        "status_counts": counts,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "test_id": test.test_id,
                "status": test.status,
                "runs": test.runs,
                "passes": test.passes,
                "failures": test.failures,
                "flips": test.flips,
                "pass_rate": str(test.pass_rate),
                "duration_p95": round(test.duration_p95, 6),
                "outcomes": list(test.outcomes),
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }


def render_json(report: FlakinessReport) -> str:
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Status | Pass rate | Failures | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(test.test_id)}` | {test.status} "
            f"| {test.passes}/{test.runs} | {test.failures} | {test.flips} "
            f"| {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.skipped_only:
        skipped = ", ".join(f"`{_escape_cell(test_id)}`" for test_id in report.skipped_only)
        lines += ["", f"Skipped in every run: {skipped}"]
    return "\n".join(lines) + "\n"


def _escape_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("`", "'")
