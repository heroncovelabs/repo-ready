"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_xml`` turns one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>`` root) into per-test results.  It uses
:mod:`xml.etree.ElementTree` and fails closed: any document containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration, anywhere and in any letter case,
is rejected before parsing so no entity is ever defined or expanded.

``classify_runs`` aggregates the results of runs ordered oldest to newest.
Skipped executions are ignored for classification; of the executed runs:

- ``stable_pass``: every run passed;
- ``stable_fail``: every run failed;
- ``newly_regressed``: one or more passes followed only by failures, so the
  test switched from passing to failing exactly once and is failing now;
- ``flaky``: any other mix of passes and failures.

Tests skipped in every run are listed separately in ``skipped_only``.  Pass
and flip rates are exact :class:`fractions.Fraction` values and the duration
p95 uses the nearest-rank method, so it is always an observed duration.

``render_json`` and ``render_markdown`` emit deterministic triage output,
ranked by flip rate, then failure count, then test id.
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
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
# Higher value wins when a test id appears more than once in one run.
_STATUS_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class TestResult:
    """The outcome of one test case in one run."""

    __test__ = False  # not a pytest test class

    test_id: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across the executed runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float
    history: str


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test flakiness plus tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise JUnitParseError(f"invalid testcase time: {raw!r}") from None
    if not math.isfinite(value) or value < 0:
        raise JUnitParseError(f"invalid testcase time: {raw!r}")
    return value


def _case_status(case: ET.Element) -> str:
    tags = {child.tag for child in case}
    if tags & _FAILURE_TAGS:
        return FAILED
    if SKIPPED in tags:
        return SKIPPED
    return PASSED


def parse_junit_xml(text: str) -> tuple[TestResult, ...]:
    """Parse one JUnit XML report into results sorted by test id.

    A test id is ``classname.name`` (or ``name`` without a class).  If a test
    id occurs several times in one report, the most severe outcome wins
    (failed over passed over skipped) and the longest duration is kept.
    """
    if _FORBIDDEN_DECLARATION_RE.search(text):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in _ROOT_TAGS:
        raise JUnitParseError(f"unexpected root element: {root.tag!r}")

    results: dict[str, TestResult] = {}
    for case in root.iter("testcase"):
        name = case.get("name")
        if not name:
            raise JUnitParseError("testcase without a name")
        classname = case.get("classname")
        test_id = f"{classname}.{name}" if classname else name
        result = TestResult(test_id, _case_status(case), _parse_duration(case.get("time")))
        previous = results.get(test_id)
        if previous is not None:
            status = max(previous.status, result.status, key=_STATUS_SEVERITY.__getitem__)
            result = TestResult(test_id, status, max(previous.duration, result.duration))
        results[test_id] = result
    return tuple(sorted(results.values(), key=lambda r: r.test_id))


def _percentile_95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile computed with integer arithmetic."""
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(test_id: str, results: Sequence[TestResult | None]) -> TestFlakiness:
    seen = [result for result in results if result is not None]
    executed = [result for result in seen if result.status != SKIPPED]
    statuses = [result.status for result in executed]
    passes = statuses.count(PASSED)
    failures = statuses.count(FAILED)
    flips = sum(1 for before, after in zip(statuses, statuses[1:]) if before != after)
    history = "".join(
        "-" if result is None else result.status[0].upper() for result in results
    )
    return TestFlakiness(
        test_id=test_id,
        classification=_classify(statuses),
        passes=passes,
        failures=failures,
        skips=len(seen) - len(executed),
        pass_rate=Fraction(passes, len(executed)),
        flip_rate=Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0),
        duration_p95=_percentile_95([result.duration for result in executed]),
        history=history,
    )


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Aggregate parsed runs, ordered oldest to newest, into a ranked report.

    ``history`` holds one character per run: ``P`` passed, ``F`` failed,
    ``S`` skipped and ``-`` absent from that run.
    """
    by_run = [{result.test_id: result for result in run} for run in runs]
    test_ids = sorted({test_id for run in by_run for test_id in run})

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        results = [run.get(test_id) for run in by_run]
        if all(result is None or result.status == SKIPPED for result in results):
            skipped_only.append(test_id)
        else:
            tests.append(_aggregate(test_id, results))
    tests.sort(key=lambda t: (-t.flip_rate, -t.failures, t.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(skipped_only))


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-serialisable view of ``report`` with exact fractions as text."""
    return {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "test_id": test.test_id,
                "classification": test.classification,
                "passes": test.passes,
                "failures": test.failures,
                "skips": test.skips,
                "pass_rate": _fraction_text(test.pass_rate),
                "flip_rate": _fraction_text(test.flip_rate),
                "duration_p95": test.duration_p95,
                "history": test.history,
            }
            for test in report.tests
        ],
    }


def render_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic, key-sorted JSON."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table in ranked order."""
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Flip rate | Failures"
        " | Skips | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_markdown_cell(test.test_id)}` | {test.classification}"
            f" | {_fraction_text(test.pass_rate)} | {_fraction_text(test.flip_rate)}"
            f" | {test.failures} | {test.skips} | {test.duration_p95:.3f}"
            f" | `{test.history}` |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - | - |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- `{_markdown_cell(test_id)}`" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"
