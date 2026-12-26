"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is one JUnit XML document (``<testsuites>`` or a single
``<testsuite>`` root).  Documents are parsed with :mod:`xml.etree.ElementTree`
and rejected fail-closed if they contain any ``<!DOCTYPE`` or ``<!ENTITY``
declaration, so no entity is ever defined or expanded.

Runs are given oldest first.  For every test, the executed (passed or failed)
outcomes are classified as:

* ``stable_pass``      -- every executed run passed;
* ``stable_fail``      -- every executed run failed;
* ``newly_regressed``  -- one or more passes followed only by failures;
* ``flaky``            -- any other mix of passes and failures.

Skipped runs and runs in which a test is absent are not executed outcomes.
Tests that were never executed are listed separately as ``skipped_only``.
Pass rates are exact fractions and duration p95 uses the nearest-rank method
over executed runs.  Tests are ranked by outcome flips (most first), then
failure count (most first), then test id.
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
ABSENT = "absent"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", ABSENT: "-"}
# When a test id repeats within one run, the most severe outcome wins.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitXMLError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class TestResult:
    """One test case outcome from a single run."""

    __test__ = False  # not a pytest test class

    test_id: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "failed": self.failed,
            "flips": self.flips,
            "history": _history_string(self.history),
            "pass_rate": _fraction_string(self.pass_rate),
            "passed": self.passed,
            "skipped": self.skipped,
            "test_id": self.test_id,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test statistics plus tests that never executed."""

    run_count: int
    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        counts = {
            name: 0 for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
        }
        for stats in self.tests:
            counts[stats.classification] += 1
        return {
            "classification_counts": counts,
            "run_count": self.run_count,
            "skipped_only": list(self.skipped_only),
            "tests": [stats.to_dict() for stats in self.tests],
        }


def parse_junit_xml(document: str | bytes) -> list[TestResult]:
    """Parse one JUnit XML document into test results in report order."""
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitXMLError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECL_RE.search(document):
        raise JUnitXMLError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitXMLError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in _ROOT_TAGS:
        raise JUnitXMLError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def aggregate_runs(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Aggregate per-run results (oldest run first) into a ranked report."""
    histories: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for index, results in enumerate(runs):
        run_outcomes: dict[str, TestResult] = {}
        for result in results:
            previous = run_outcomes.get(result.test_id)
            if (
                previous is None
                or _SEVERITY[result.status] > _SEVERITY[previous.status]
            ):
                run_outcomes[result.test_id] = result
        for test_id, result in run_outcomes.items():
            history = histories.setdefault(test_id, [ABSENT] * len(runs))
            history[index] = result.status
            if result.status != SKIPPED:
                durations.setdefault(test_id, []).append(result.duration)

    tests: list[TestStats] = []
    skipped_only: list[str] = []
    for test_id, history in histories.items():
        if test_id in durations:
            tests.append(_build_stats(test_id, tuple(history), durations[test_id]))
        else:
            skipped_only.append(test_id)
    tests.sort(key=lambda stats: (-stats.flips, -stats.failed, stats.test_id))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(tests),
        skipped_only=tuple(sorted(skipped_only)),
    )


def analyze_reports(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML documents (oldest run first) and aggregate them."""
    return aggregate_runs([parse_junit_xml(document) for document in documents])


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Flips | Failed | Pass rate | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(stats.test_id)}` | {stats.classification} "
            f"| {stats.flips} | {stats.failed} "
            f"| {_fraction_string(stats.pass_rate)} ({float(stats.pass_rate):.2%}) "
            f"| {stats.duration_p95:.3f} | `{_history_string(stats.history)}` |"
        )
    if report.skipped_only:
        lines += ["", "## Never executed", ""]
        lines += [f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_only]
    return "\n".join(lines) + "\n"


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name")
    if not name:
        raise JUnitXMLError("<testcase> is missing a name attribute")
    classname = case.get("classname")
    test_id = f"{classname}.{name}" if classname else name
    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return TestResult(test_id=test_id, status=status, duration=_parse_duration(case))


def _parse_duration(case: ET.Element) -> float:
    raw = case.get("time")
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError as exc:
        raise JUnitXMLError(f"invalid testcase time {raw!r}") from exc
    if not duration >= 0.0 or duration == float("inf"):
        raise JUnitXMLError(f"invalid testcase time {raw!r}")
    return duration


def _build_stats(
    test_id: str, history: tuple[str, ...], durations: list[float]
) -> TestStats:
    executed = [status for status in history if status in (PASSED, FAILED)]
    passed = executed.count(PASSED)
    failed = executed.count(FAILED)
    flips = sum(1 for prev, cur in zip(executed, executed[1:]) if prev != cur)
    return TestStats(
        test_id=test_id,
        classification=_classify(executed, flips),
        history=history,
        passed=passed,
        failed=failed,
        skipped=history.count(SKIPPED),
        flips=flips,
        pass_rate=Fraction(passed, len(executed)),
        duration_p95=_nearest_rank_p95(durations),
    )


def _classify(executed: list[str], flips: int) -> str:
    if flips == 0:
        return STABLE_PASS if executed[0] == PASSED else STABLE_FAIL
    if flips == 1 and executed[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _nearest_rank_p95(durations: list[float]) -> float:
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in exact integers
    return ordered[rank - 1]


def _fraction_string(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _history_string(history: tuple[str, ...]) -> str:
    return "".join(_HISTORY_SYMBOLS[status] for status in history)


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'")
