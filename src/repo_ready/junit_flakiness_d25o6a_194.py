"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_xml`` reads one report (a ``<testsuites>`` or ``<testsuite>``
root) with :mod:`xml.etree.ElementTree`.  Any document containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before parsing, so no
entity is ever defined or expanded.

``aggregate_runs`` takes the parsed runs ordered oldest to newest and, for
every test that executed at least once, picks one status from the ordered
sequence of its passed/failed outcomes (skipped runs are ignored):

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

Pass rates are exact :class:`fractions.Fraction` values and durations are
summarised by their nearest-rank 95th percentile.  Tests that were skipped in
every run are listed separately.  ``render_json`` and ``render_markdown``
emit the report ranked by flakiness, then failure count, then test id.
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

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# When a test id appears more than once in a run, the worst outcome wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JunitXmlError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


@dataclass(frozen=True)
class TestCaseResult:
    """One test case outcome from a single run."""

    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across the ordered runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    status: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    transitions: int
    duration_p95: float

    @property
    def executed(self) -> int:
        return self.passes + self.failures

    @property
    def pass_rate(self) -> Fraction:
        return Fraction(self.passes, self.executed)

    @property
    def flakiness(self) -> Fraction:
        """Share of consecutive executed runs whose outcome flipped."""
        if self.executed < 2:
            return Fraction(0)
        return Fraction(self.transitions, self.executed - 1)


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results plus the ids of tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_tests: tuple[str, ...]


def parse_junit_xml(source: str | bytes) -> list[TestCaseResult]:
    """Parse one JUnit XML report into test case results in document order."""
    if isinstance(source, bytes):
        try:
            source = source.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JunitXmlError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECL_RE.search(source):
        raise JunitXmlError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(source.lstrip(_BOM))
    except ET.ParseError as exc:
        raise JunitXmlError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JunitXmlError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> TestCaseResult:
    name = case.get("name")
    if not name:
        raise JunitXmlError("testcase is missing a name")
    classname = case.get("classname")
    test_id = f"{classname}::{name}" if classname else name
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
        raise JunitXmlError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JunitXmlError(f"invalid time {raw_time!r} for {test_id}")
    return TestCaseResult(test_id=test_id, outcome=outcome, duration=duration)


def aggregate_runs(runs: Sequence[Sequence[TestCaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs, ordered oldest to newest, into a ranked report."""
    per_run = [_index_run(run) for run in runs]
    test_ids = sorted({test_id for run in per_run for test_id in run})
    tests: list[TestFlakiness] = []
    skipped_tests: list[str] = []
    for test_id in test_ids:
        results = [run[test_id] for run in per_run if test_id in run]
        executed = [r for r in results if r.outcome != SKIPPED]
        if not executed:
            skipped_tests.append(test_id)
            continue
        outcomes = tuple(r.outcome for r in executed)
        tests.append(
            TestFlakiness(
                test_id=test_id,
                status=_classify(outcomes),
                outcomes=outcomes,
                passes=outcomes.count(PASSED),
                failures=outcomes.count(FAILED),
                skips=len(results) - len(executed),
                transitions=sum(a != b for a, b in zip(outcomes, outcomes[1:])),
                duration_p95=_p95([r.duration for r in executed]),
            )
        )
    tests.sort(key=lambda t: (-t.flakiness, -t.failures, t.test_id))
    return FlakinessReport(
        run_count=len(runs), tests=tuple(tests), skipped_tests=tuple(skipped_tests)
    )


def _index_run(run: Sequence[TestCaseResult]) -> dict[str, TestCaseResult]:
    indexed: dict[str, TestCaseResult] = {}
    for result in run:
        previous = indexed.get(result.test_id)
        if previous is None or (
            _OUTCOME_SEVERITY[result.outcome] > _OUTCOME_SEVERITY[previous.outcome]
        ):
            indexed[result.test_id] = result
    return indexed


def _classify(outcomes: tuple[str, ...]) -> str:
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if all(outcome == FAILED for outcome in outcomes[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    ordered = sorted(durations)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-ready view of the report, keeping the ranking order."""
    return {
        "run_count": report.run_count,
        "skipped_tests": list(report.skipped_tests),
        "tests": [
            {
                "rank": rank,
                "test_id": test.test_id,
                "status": test.status,
                "outcomes": list(test.outcomes),
                "passes": test.passes,
                "failures": test.failures,
                "skips": test.skips,
                "pass_rate": str(test.pass_rate),
                "flakiness": str(test.flakiness),
                "duration_p95": test.duration_p95,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [f"## Flaky test triage ({report.run_count} runs)", ""]
    if report.tests:
        lines.append(
            "| Rank | Test | Status | Pass rate | Failures | Flakiness | p95 (s) |"
        )
        lines.append("| ---: | --- | --- | ---: | ---: | ---: | ---: |")
        for rank, test in enumerate(report.tests, start=1):
            lines.append(
                f"| {rank} | `{_escape_cell(test.test_id)}` | {test.status} "
                f"| {test.passes}/{test.executed} ({float(test.pass_rate):.1%}) "
                f"| {test.failures} | {test.flakiness} "
                f"| {test.duration_p95:.3f} |"
            )
    else:
        lines.append("No executed tests.")
    if report.skipped_tests:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- `{_escape_cell(t)}`" for t in report.skipped_tests)
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
