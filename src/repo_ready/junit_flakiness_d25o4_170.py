"""Classify flaky tests from JUnit XML reports collected over several CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Documents that
contain a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing, so no entity is ever defined or expanded (fail-closed).

Runs are aggregated in the order given (oldest first).  Skipped outcomes are
counted but do not take part in classification; a test that was skipped in
every run it appeared in is reported separately as ``skipped_only``.  Tests
with at least one executed outcome are classified as:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method over executed runs, so results never depend on
floating point interpolation.  Triage output is ranked by flakiness score
(outcome transitions per executed run pair), then failure count, then test id.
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
# When a test id repeats within one run, the most severe outcome wins.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit report is unsafe or malformed."""


@dataclass(frozen=True)
class TestResult:
    """The outcome of one test case in one CI run."""

    __test__ = False  # not a pytest test class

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
            "pass_rate": _fraction_text(self.pass_rate),
            "flakiness": _fraction_text(self.flakiness),
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked statistics plus the tests that never executed."""

    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]
    run_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "run_count": self.run_count,
            "skipped_only": list(self.skipped_only),
            "tests": [stats.to_dict() for stats in self.tests],
        }


def parse_junit_xml(document: str | bytes) -> list[TestResult]:
    """Parse one JUnit XML report into per-test results sorted by test id."""
    if isinstance(document, bytes):
        # Decode strictly ourselves so the declaration check sees exactly the
        # text the parser will read (no alternate encodings slip past it).
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from None
    if _FORBIDDEN_DECLARATION_RE.search(document):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, TestResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = results.get(result.test_id)
        if previous is not None:
            outcome = max(previous.outcome, result.outcome, key=_SEVERITY.__getitem__)
            result = TestResult(result.test_id, outcome, max(previous.duration, result.duration))
        results[result.test_id] = result
    return [results[test_id] for test_id in sorted(results)]


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Aggregate ordered runs (oldest first) into a ranked flakiness report."""
    histories: dict[str, list[TestResult]] = {}
    for run in runs:
        for result in run:
            histories.setdefault(result.test_id, []).append(result)

    tests: list[TestStats] = []
    skipped_only: list[str] = []
    for test_id in sorted(histories):
        history = histories[test_id]
        executed = [result for result in history if result.outcome != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        tests.append(_aggregate(test_id, history, executed))

    tests.sort(key=lambda stats: (-stats.flakiness, -stats.failed, stats.test_id))
    return FlakinessReport(tuple(tests), tuple(skipped_only), len(runs))


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Flakiness | Failed | Passed | Skipped | Pass rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(stats.test_id)} | {stats.classification}"
            f" | {_fraction_text(stats.flakiness)} | {stats.failed} | {stats.passed}"
            f" | {stats.skipped} | {_fraction_text(stats.pass_rate)}"
            f" | {stats.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - | - |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- {_escape_cell(test_id)}" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name")
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname")
    test_id = f"{classname}::{name}" if classname else name

    raw_time = case.get("time", "0")
    try:
        duration = float(raw_time)
    except ValueError:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from None
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestResult(test_id, outcome, duration)


def _aggregate(
    test_id: str, history: Sequence[TestResult], executed: Sequence[TestResult]
) -> TestStats:
    outcomes = [result.outcome for result in executed]
    passed = outcomes.count(PASSED)
    failed = outcomes.count(FAILED)
    transitions = sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after)
    flakiness = Fraction(transitions, len(outcomes) - 1) if len(outcomes) > 1 else Fraction(0)
    return TestStats(
        test_id=test_id,
        classification=_classify(outcomes, transitions),
        outcomes=tuple(result.outcome for result in history),
        passed=passed,
        failed=failed,
        skipped=len(history) - len(executed),
        pass_rate=Fraction(passed, len(outcomes)),
        flakiness=flakiness,
        duration_p95=_nearest_rank_p95([result.duration for result in executed]),
    )


def _classify(outcomes: Sequence[str], transitions: int) -> str:
    if transitions == 0:
        return STABLE_PASS if outcomes[0] == PASSED else STABLE_FAIL
    if transitions == 1 and outcomes[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _nearest_rank_p95(durations: Sequence[float]) -> float:
    ordered = sorted(durations)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[rank - 1]


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")
