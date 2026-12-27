"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's JUnit XML is parsed with :mod:`xml.etree.ElementTree`.  Documents
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing (fail-closed), so no entity is ever defined or expanded.

Runs are supplied oldest first.  For every test, the executed outcomes
(passed or failed; skipped runs are ignored) are classified as:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures,
  i.e. a single pass-to-fail transition ending in the latest executed run;
* ``flaky`` -- any other mix of passes and failures.

Tests that were skipped in every run they appear in have no executed outcome
and are listed separately as ``skipped_only``.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method, so it is always an observed duration.  Results
are ranked by flip rate (outcome changes per consecutive executed pair), then
failure count, then test id, giving fully deterministic JSON and Markdown.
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
_SUITE_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# Within one run, a duplicated test id keeps its most severe outcome.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class TestResult:
    """The outcome of one test case in one run."""

    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float
    history: tuple[str, ...]


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked flakiness results plus tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(document: str | bytes) -> list[TestResult]:
    """Parse one JUnit XML report into per-test results in report order.

    Raises :class:`JUnitParseError` for DOCTYPE/ENTITY declarations, non
    UTF-8 bytes, malformed XML, an unexpected root element or bad ``time``.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECL_RE.search(document):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in _SUITE_TAGS:
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name", "")
    classname = case.get("classname", "")
    test_id = f"{classname}.{name}" if classname else name
    if not test_id:
        raise JUnitParseError("testcase is missing a name")
    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    raw_time = case.get("time", "0")
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")
    return TestResult(test_id=test_id, outcome=outcome, duration=duration)


def _merge_run(results: Sequence[TestResult]) -> dict[str, TestResult]:
    """Collapse duplicate test ids in one run: worst outcome, summed time."""
    merged: dict[str, TestResult] = {}
    for result in results:
        previous = merged.get(result.test_id)
        if previous is None:
            merged[result.test_id] = result
            continue
        outcome = max(previous.outcome, result.outcome, key=_SEVERITY.__getitem__)
        merged[result.test_id] = TestResult(
            test_id=result.test_id,
            outcome=outcome,
            duration=previous.duration + result.duration,
        )
    return merged


def _percentile_nearest_rank(values: Sequence[float], percent: int) -> float:
    ordered = sorted(values)
    rank = math.ceil(percent * len(ordered) / 100)
    return ordered[max(rank, 1) - 1]


def _classify(executed: Sequence[str], transitions: int) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    if transitions == 1 and executed[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Aggregate results from runs ordered oldest first into a ranked report."""
    merged_runs = [_merge_run(run) for run in runs]
    test_ids = sorted({test_id for run in merged_runs for test_id in run})
    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        results = [run[test_id] for run in merged_runs if test_id in run]
        history = tuple(result.outcome for result in results)
        executed_results = [r for r in results if r.outcome != SKIPPED]
        if not executed_results:
            skipped_only.append(test_id)
            continue
        executed = [result.outcome for result in executed_results]
        transitions = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
        passed = executed.count(PASSED)
        pairs = len(executed) - 1
        tests.append(
            TestFlakiness(
                test_id=test_id,
                classification=_classify(executed, transitions),
                passed=passed,
                failed=executed.count(FAILED),
                skipped=len(results) - len(executed),
                transitions=transitions,
                pass_rate=Fraction(passed, len(executed)),
                flip_rate=Fraction(transitions, pairs) if pairs else Fraction(0),
                duration_p95=_percentile_nearest_rank(
                    [result.duration for result in executed_results], 95
                ),
                history=history,
            )
        )
    tests.sort(key=lambda t: (-t.flip_rate, -t.failed, t.test_id))
    return FlakinessReport(
        run_count=len(runs), tests=tuple(tests), skipped_only=tuple(skipped_only)
    )


def analyze_reports(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML documents (oldest run first) and classify them."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def _test_to_dict(rank: int, test: TestFlakiness) -> dict[str, object]:
    return {
        "rank": rank,
        "test_id": test.test_id,
        "classification": test.classification,
        "passed": test.passed,
        "failed": test.failed,
        "skipped": test.skipped,
        "transitions": test.transitions,
        "pass_rate": f"{test.pass_rate.numerator}/{test.pass_rate.denominator}",
        "flip_rate": f"{test.flip_rate.numerator}/{test.flip_rate.denominator}",
        "duration_p95": test.duration_p95,
        "history": list(test.history),
    }


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "tests": [
            _test_to_dict(rank, test) for rank, test in enumerate(report.tests, 1)
        ],
        "skipped_only": list(report.skipped_only),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failed | Flip rate "
        "| p95 duration (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, 1):
        pass_rate = f"{test.pass_rate.numerator}/{test.pass_rate.denominator}"
        flip_rate = f"{test.flip_rate.numerator}/{test.flip_rate.denominator}"
        lines.append(
            f"| {rank} | {_escape_cell(test.test_id)} | {test.classification} "
            f"| {pass_rate} ({float(test.pass_rate):.2%}) | {test.failed} "
            f"| {flip_rate} | {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- {_escape_cell(test_id)}" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"
