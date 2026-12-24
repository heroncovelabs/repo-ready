"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` turns one JUnit XML report (``<testsuites>`` or a bare
``<testsuite>``) into ``TestResult`` records using the stdlib
``xml.etree.ElementTree``. Documents containing a DOCTYPE or ENTITY
declaration are rejected before parsing, so entity-expansion payloads never
reach the parser.

``analyze_runs`` aggregates results from CI runs ordered oldest first. Skipped
outcomes are ignored for classification; the remaining pass/fail sequence of
each test is classified as:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other sequence (the outcome changed in some other way).

Tests that were skipped in every run are listed separately in
``FlakinessReport.skipped_only``. Pass rates are exact ``Fraction`` values and
duration p95 uses the nearest-rank method over executed runs.

``report_to_json`` and ``report_to_markdown`` render the report with tests
ranked by flip rate, then failure count, then test id.
"""

from __future__ import annotations

import json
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

_UNSAFE_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_OUTCOME_PRECEDENCE = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S"}


class JUnitXMLError(ValueError):
    """Raised when a JUnit XML document is malformed or unsafe."""


@dataclass(frozen=True)
class TestResult:
    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    run_count: int
    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(text: str) -> list[TestResult]:
    """Parse one JUnit XML report into results sorted by test id.

    A test id appearing more than once in a report is merged: the worst
    outcome wins (failed over passed over skipped) and durations are summed.
    """
    if _UNSAFE_DECLARATION.search(text):
        raise JUnitXMLError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JUnitXMLError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitXMLError(f"unexpected root element <{root.tag}>")

    merged: dict[str, TestResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = merged.get(result.test_id)
        if previous is not None:
            outcome = max(previous.outcome, result.outcome, key=_OUTCOME_PRECEDENCE.__getitem__)
            result = TestResult(result.test_id, outcome, previous.duration + result.duration)
        merged[result.test_id] = result
    return [merged[test_id] for test_id in sorted(merged)]


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name")
    if not name:
        raise JUnitXMLError("<testcase> is missing a name attribute")
    classname = case.get("classname")
    test_id = f"{classname}::{name}" if classname else name

    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED

    raw_time = case.get("time", "0") or "0"
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitXMLError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not duration >= 0.0 or duration == float("inf"):
        raise JUnitXMLError(f"invalid time {raw_time!r} for {test_id}")
    return TestResult(test_id, outcome, duration)


def analyze_junit_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports ordered oldest first and analyze them."""
    return analyze_runs([parse_junit_xml(text) for text in xml_texts])


def analyze_runs(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Aggregate per-run results (oldest first) into a ranked report."""
    outcomes: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for run in runs:
        for result in run:
            outcomes.setdefault(result.test_id, []).append(result.outcome)
            if result.outcome != SKIPPED:
                durations.setdefault(result.test_id, []).append(result.duration)

    tests: list[TestStats] = []
    skipped_only: list[str] = []
    for test_id in sorted(outcomes):
        history = outcomes[test_id]
        executed = [outcome for outcome in history if outcome != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        passes = executed.count(PASSED)
        flips = sum(1 for before, after in zip(executed, executed[1:]) if before != after)
        tests.append(
            TestStats(
                test_id=test_id,
                classification=_classify(executed, flips),
                history=tuple(history),
                passes=passes,
                failures=len(executed) - passes,
                skips=len(history) - len(executed),
                pass_rate=Fraction(passes, len(executed)),
                flip_rate=Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0),
                duration_p95=_p95(durations[test_id]),
            )
        )
    tests.sort(key=lambda stats: (-stats.flip_rate, -stats.failures, stats.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(skipped_only))


def _classify(executed: list[str], flips: int) -> str:
    if flips == 0:
        return STABLE_PASS if executed[0] == PASSED else STABLE_FAIL
    if flips == 1 and executed[0] == PASSED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile: the ceil(0.95 * n)-th smallest value."""
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    return {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "classification": stats.classification,
                "duration_p95": stats.duration_p95,
                "failures": stats.failures,
                "flip_rate": str(stats.flip_rate),
                "history": "".join(_HISTORY_SYMBOLS[outcome] for outcome in stats.history),
                "pass_rate": str(stats.pass_rate),
                "passes": stats.passes,
                "skips": stats.skips,
                "test_id": stats.test_id,
            }
            for stats in report.tests
        ],
    }


def report_to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON with sorted keys."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def report_to_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flip rate | p95 (s) | History |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        history = "".join(_HISTORY_SYMBOLS[outcome] for outcome in stats.history)
        lines.append(
            f"| {rank} | `{_escape_cell(stats.test_id)}` | {stats.classification} "
            f"| {stats.passes}/{stats.passes + stats.failures} | {stats.failures} "
            f"| {stats.flip_rate} | {stats.duration_p95:.3f} | {history} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"


def _escape_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("`", "'").replace("\n", " ")
