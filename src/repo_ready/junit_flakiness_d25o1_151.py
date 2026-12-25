"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree`.  Any document
mentioning ``<!DOCTYPE`` or ``<!ENTITY`` is rejected before parsing (fail
closed), so no internal or external entities are ever defined or expanded.

Runs are given oldest first.  For every test, the executed (non-skipped)
outcomes are read in run order and the test is classified as:

* ``stable_pass`` - every executed outcome passed;
* ``stable_fail`` - every executed outcome failed;
* ``newly_regressed`` - one or more passes followed only by failures, i.e. a
  single pass-to-fail transition that is still failing in the latest run;
* ``flaky`` - any other mix, i.e. a failure was later followed by a pass.

Tests that were skipped in every run they appeared in have no executed
outcome and are listed separately as ``skipped_only``.

Results are ranked by flakiness (number of pass/fail flips), then failure
count, then test identifier, and can be rendered as sorted JSON or a Markdown
triage table.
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
# Worst outcome wins when a test id appears more than once in one run.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


@dataclass(frozen=True)
class TestResult:
    """The outcome of one test case in one CI run."""

    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs it was executed in."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    duration_p95: float

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passes + self.failures

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable view; ``pass_rate`` is rounded to 4 places."""
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "outcomes": list(self.outcomes),
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "executed": self.executed,
            "flips": self.flips,
            "pass_rate": round(float(self.pass_rate), 4),
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test flakiness plus tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute in seconds; a missing value means zero."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise JUnitParseError("invalid testcase time attribute") from None
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError("invalid testcase time attribute")
    return duration


def _parse_testcase(testcase: ET.Element) -> TestResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestResult(test_id, outcome, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> tuple[TestResult, ...]:
    """Parse one JUnit XML report into its test results in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected.  A case with a ``<failure>`` or ``<error>``
    child failed, one with a ``<skipped>`` child was skipped, and any other
    case passed.  Empty suites yield an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        JUnitParseError: if the document contains a DOCTYPE or ENTITY
            declaration, is not well-formed, has an unexpected root element or
            an invalid ``time`` attribute.  Messages never echo report content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECL_RE.search(xml_text):
        raise JUnitParseError(
            "JUnit XML with DOCTYPE or ENTITY declarations is rejected"
        )
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise JUnitParseError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise JUnitParseError("JUnit XML root must be <testsuites> or <testsuite>")

    return tuple(
        _parse_testcase(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge_run(results: Sequence[TestResult]) -> dict[str, TestResult]:
    """Collapse repeated test ids in one run, keeping the worst outcome."""
    merged: dict[str, TestResult] = {}
    for result in results:
        previous = merged.get(result.test_id)
        if previous is None:
            merged[result.test_id] = result
            continue
        outcome = max(previous.outcome, result.outcome, key=_SEVERITY.__getitem__)
        merged[result.test_id] = TestResult(
            result.test_id, outcome, max(previous.duration, result.duration)
        )
    return merged


def _p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of ``durations`` (0.0 if empty)."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a non-empty sequence of passed/failed outcomes in run order."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _rank_key(test: TestFlakiness) -> tuple[int, int, str]:
    return (-test.flips, -test.failures, test.test_id)


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Aggregate per-run results (oldest run first) into a ranked report.

    ``outcomes`` records each test's outcome in every run it appeared in;
    runs where it is absent are ignored.  ``pass_rate`` is the exact fraction
    of executed runs that passed and ``duration_p95`` the nearest-rank 95th
    percentile of executed durations.
    """
    history: dict[str, list[TestResult]] = {}
    for run in runs:
        for test_id, result in _merge_run(run).items():
            history.setdefault(test_id, []).append(result)

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for test_id, results in history.items():
        executed = [r for r in results if r.outcome != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        statuses = [r.outcome for r in executed]
        passes = statuses.count(PASSED)
        tests.append(
            TestFlakiness(
                test_id=test_id,
                classification=_classify(statuses),
                outcomes=tuple(r.outcome for r in results),
                passes=passes,
                failures=len(statuses) - passes,
                skips=len(results) - len(executed),
                flips=sum(a != b for a, b in zip(statuses, statuses[1:])),
                pass_rate=Fraction(passes, len(statuses)),
                duration_p95=_p95([r.duration for r in executed]),
            )
        )

    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(sorted(tests, key=_rank_key)),
        skipped_only=tuple(sorted(skipped_only)),
    )


def classify_junit_runs(xml_runs: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest run first) and classify their tests."""
    return classify_runs([parse_junit_run(xml_text) for xml_text in xml_runs])


def report_to_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic JSON with sorted keys."""
    payload = {
        "run_count": report.run_count,
        "tests": [test.to_dict() for test in report.tests],
        "skipped_only": list(report.skipped_only),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a ranked Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flips | Executed | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(test.test_id)} | {test.classification} "
            f"| {test.passes}/{test.executed} ({float(test.pass_rate):.2%}) "
            f"| {test.failures} | {test.flips} | {test.executed} "
            f"| {test.duration_p95:.3f} |"
        )
    if report.skipped_only:
        skipped = ", ".join(_escape_cell(test_id) for test_id in report.skipped_only)
        lines.extend(["", f"Skipped in every run: {skipped}"])
    return "\n".join(lines) + "\n"
