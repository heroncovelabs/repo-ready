"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's JUnit XML is parsed with :mod:`xml.etree.ElementTree`.  Documents
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration are rejected before
parsing (fail-closed), so no entity is ever defined or expanded.

Outcomes are aggregated per test identifier (``classname.name``) across runs
in the order given, oldest first.  Skipped executions are counted but do not
take part in pass rates or classification.  A test with at least one executed
outcome is classified as:

* ``stable_pass`` -- every executed outcome passed;
* ``stable_fail`` -- every executed outcome failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures.

Tests that were only ever skipped are listed separately.  Reports rank tests
by flakiness (number of pass/fail transitions), then failure count, then
identifier, so output is byte-for-byte deterministic.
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
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitFlakinessError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case execution within a single run."""

    test_id: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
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
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classifications plus the identifiers of skip-only tests."""

    runs: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(text: str) -> list[CaseResult]:
    """Parse one JUnit XML document into case results in document order."""
    if _FORBIDDEN_DECL_RE.search(text):
        raise JUnitFlakinessError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JUnitFlakinessError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in _ROOT_TAGS:
        raise JUnitFlakinessError(f"unexpected root element <{root.tag}>")
    return [_parse_case(case) for case in root.iter("testcase")]


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitFlakinessError("testcase without a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}.{name}" if classname else name

    raw_time = case.get("time", "0") or "0"
    try:
        duration = float(raw_time)
    except ValueError:
        raise JUnitFlakinessError(f"invalid time for {test_id}") from None
    if not math.isfinite(duration) or duration < 0:
        raise JUnitFlakinessError(f"invalid time for {test_id}")

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(test_id=test_id, status=status, duration=duration)


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; ``0.0`` for no samples."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(status == FAILED for status in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _rank_key(test: TestFlakiness) -> tuple[int, int, str]:
    return (-test.transitions, -test.failed, test.test_id)


def aggregate_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate case results from ordered runs (oldest first)."""
    history: dict[str, list[CaseResult]] = {}
    for run in runs:
        for result in run:
            history.setdefault(result.test_id, []).append(result)

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for test_id, results in history.items():
        outcomes = tuple(result.status for result in results)
        executed = [status for status in outcomes if status != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        passed = executed.count(PASSED)
        transitions = sum(
            1 for prev, cur in zip(executed, executed[1:]) if prev != cur
        )
        durations = [r.duration for r in results if r.status != SKIPPED]
        tests.append(
            TestFlakiness(
                test_id=test_id,
                classification=_classify(executed),
                outcomes=outcomes,
                passed=passed,
                failed=len(executed) - passed,
                skipped=len(outcomes) - len(executed),
                transitions=transitions,
                pass_rate=Fraction(passed, len(executed)),
                duration_p95=_p95(durations),
            )
        )
    return FlakinessReport(
        runs=len(runs),
        tests=tuple(sorted(tests, key=_rank_key)),
        skipped_only=tuple(sorted(skipped_only)),
    )


def analyze_reports(xml_reports: Sequence[str]) -> FlakinessReport:
    """Parse ordered JUnit XML documents and aggregate their outcomes."""
    return aggregate_runs([parse_junit_xml(text) for text in xml_reports])


def _format_rate(rate: Fraction) -> str:
    return f"{rate.numerator}/{rate.denominator}"


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Convert a report to plain JSON-serializable data."""
    return {
        "runs": report.runs,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "test_id": test.test_id,
                "classification": test.classification,
                "outcomes": list(test.outcomes),
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "transitions": test.transitions,
                "pass_rate": _format_rate(test.pass_rate),
                "duration_p95": test.duration_p95,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.runs} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Passed | Failed "
        "| Skipped | Transitions | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_md_cell(test.test_id)}` | {test.classification} "
            f"| {_format_rate(test.pass_rate)} | {test.passed} | {test.failed} "
            f"| {test.skipped} | {test.transitions} "
            f"| {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - | - |")
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- `{_md_cell(test_id)}`" for test_id in report.skipped_only]
    return "\n".join(lines) + "\n"
