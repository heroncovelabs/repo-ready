"""Classify flaky tests from JUnit XML reports collected over several CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Documents carrying a
``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected before parsing,
so no internal or external entities are ever defined or expanded.  Byte input
must be UTF-8; anything else is rejected rather than guessed.

Runs are supplied oldest first.  Only executed outcomes (passed or failed)
count towards classification; skipped cases and runs in which a test is
absent are ignored, and tests that never executed are left out of the report.
For each test the executed outcome sequence is classified as:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures, i.e. a
  single pass-to-fail transition with the latest run failing;
* ``flaky`` -- any other mix of passes and failures.

Pass rates and flakiness scores are computed as exact fractions and only
rounded when rendered.  ``duration_p95`` uses the nearest-rank method over the
durations of executed runs.  Reports are ranked by flakiness (outcome flips per
consecutive executed pair) descending, then failure count descending, then
test id, so JSON and Markdown output are fully deterministic.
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
CATEGORIES = (NEWLY_REGRESSED, FLAKY, STABLE_FAIL, STABLE_PASS)

_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
_FORBIDDEN_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# When a test case appears more than once in one run, the worst outcome wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is malformed or unsafe to parse."""


@dataclass(frozen=True)
class TestResult:
    """One test case outcome from a single run."""

    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcome history and classification for one test."""

    __test__ = False  # not a pytest test class

    test_id: str
    category: str
    outcomes: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "category": self.category,
            "duration_p95": round(self.duration_p95, 3),
            "failed": self.failed,
            "flakiness": float(round(self.flakiness, 4)),
            "outcomes": list(self.outcomes),
            "pass_rate": float(round(self.pass_rate, 4)),
            "passed": self.passed,
            "skipped": self.skipped,
            "test_id": self.test_id,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of every executed test across all runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]

    def summary(self) -> dict[str, int]:
        counts = dict.fromkeys(CATEGORIES, 0)
        for test in self.tests:
            counts[test.category] += 1
        return counts


def parse_junit_xml(document: str | bytes) -> tuple[TestResult, ...]:
    """Parse one JUnit XML report into per-test results sorted by test id."""
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise JUnitParseError("JUnit XML bytes must be UTF-8") from None
    if _FORBIDDEN_RE.search(document):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in _ROOT_TAGS:
        raise JUnitParseError(f"unexpected JUnit root element: {root.tag!r}")

    results: dict[str, TestResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = results.get(result.test_id)
        if previous is None or (
            _OUTCOME_SEVERITY[result.outcome] > _OUTCOME_SEVERITY[previous.outcome]
        ):
            results[result.test_id] = result
    return tuple(results[test_id] for test_id in sorted(results))


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase is missing a name attribute")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}::{name}" if classname else name

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestResult(test_id, outcome, _parse_duration(case.get("time")))


def _parse_duration(raw: str | None) -> float:
    try:
        duration = float(raw) if raw is not None else 0.0
    except ValueError:
        raise JUnitParseError(f"invalid testcase time: {raw!r}") from None
    if not duration >= 0.0 or duration == float("inf"):
        raise JUnitParseError(f"invalid testcase time: {raw!r}")
    return duration


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Aggregate ordered runs (oldest first) into a ranked flakiness report."""
    history: dict[str, list[TestResult]] = {}
    for run in runs:
        for result in run:
            history.setdefault(result.test_id, []).append(result)

    tests = []
    for test_id, results in history.items():
        flakiness = _summarize(test_id, results)
        if flakiness is not None:
            tests.append(flakiness)
    tests.sort(key=lambda t: (-t.flakiness, -t.failed, t.test_id))
    return FlakinessReport(run_count=len(runs), tests=tuple(tests))


def _summarize(test_id: str, results: list[TestResult]) -> TestFlakiness | None:
    executed = [r for r in results if r.outcome != SKIPPED]
    if not executed:
        return None
    outcomes = tuple(r.outcome for r in executed)
    passed = outcomes.count(PASSED)
    failed = len(outcomes) - passed
    flips = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
    flakiness = Fraction(flips, len(outcomes) - 1) if len(outcomes) > 1 else Fraction(0)
    return TestFlakiness(
        test_id=test_id,
        category=_categorize(outcomes, flips),
        outcomes=tuple(r.outcome for r in results),
        passed=passed,
        failed=failed,
        skipped=len(results) - len(executed),
        pass_rate=Fraction(passed, len(outcomes)),
        flakiness=flakiness,
        duration_p95=_nearest_rank_p95([r.duration for r in executed]),
    )


def _categorize(outcomes: tuple[str, ...], flips: int) -> str:
    if flips == 0:
        return STABLE_PASS if outcomes[0] == PASSED else STABLE_FAIL
    if flips == 1 and outcomes[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _nearest_rank_p95(durations: list[float]) -> float:
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) in integer math
    return ordered[rank - 1]


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "summary": report.summary(),
        "tests": [test.to_dict() for test in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranked order."""
    lines = [
        "| Rank | Test | Category | Flakiness | Failures | Pass rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(test.test_id)} | {test.category} "
            f"| {float(test.flakiness):.4f} | {test.failed} "
            f"| {float(test.pass_rate) * 100:.2f}% | {test.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
