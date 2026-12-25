"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Documents that
contain a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing (fail-closed), so no entities are ever defined or expanded.

Outcomes are aggregated per test across the runs, oldest first.  Skipped
outcomes are not executions: they are counted but ignored for pass rates,
transitions, durations and classification.  Using the executed outcomes in
run order, a test is:

* ``stable_pass`` -- every execution passed;
* ``stable_fail`` -- every execution failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures.

Tests that never executed (skipped in every run they appear in) are listed
separately as ``skipped_only``.  Pass rates are exact :class:`~fractions.Fraction`
values and the duration p95 uses the nearest-rank method.  Results are ranked
by flips (pass/fail transitions between consecutive executions), then failure
count, both descending, then test identifier.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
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
_UNSAFE_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class UnsafeXMLError(ValueError):
    """Raised when a report contains a DOCTYPE or ENTITY declaration."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one ``<testcase>`` in one run."""

    test_id: str
    status: str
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
    flips: int
    pass_rate: Fraction
    duration_p95: float
    history: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable view of this result."""
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "flips": self.flips,
            "pass_rate": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "duration_p95": self.duration_p95,
            "history": list(self.history),
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of every test seen across the runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable view of this report."""
        return {
            "run_count": self.run_count,
            "tests": [test.to_dict() for test in self.tests],
            "skipped_only": list(self.skipped_only),
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; missing, invalid or negative values are 0."""
    try:
        value = float(raw) if raw is not None else 0.0
    except ValueError:
        return 0.0
    return value if 0.0 <= value < float("inf") else 0.0


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(test_id, status, _duration(testcase.get("time")))


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case results, in report order.

    The root element must be ``<testsuites>`` or ``<testsuite>``; an empty
    suite yields an empty tuple.  A case with a ``<failure>`` or ``<error>``
    child failed, one with a ``<skipped>`` child was skipped, any other passed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        UnsafeXMLError: if the text contains a DOCTYPE or ENTITY declaration.
        ValueError: if the document is malformed or has an unexpected root.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _UNSAFE_DECLARATION_RE.search(xml_text):
        raise UnsafeXMLError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile, or 0.0 for no durations."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in exact integers
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed outcomes in run order."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(test_id: str, results: Sequence[CaseResult]) -> TestFlakiness:
    """Aggregate one test's executed results (at least one) across runs."""
    executed = [result for result in results if result.status != SKIPPED]
    statuses = [result.status for result in executed]
    passed = statuses.count(PASSED)
    return TestFlakiness(
        test_id=test_id,
        classification=_classify(statuses),
        passed=passed,
        failed=statuses.count(FAILED),
        skipped=len(results) - len(executed),
        flips=sum(1 for prev, cur in zip(statuses, statuses[1:]) if prev != cur),
        pass_rate=Fraction(passed, len(statuses)),
        duration_p95=_p95([result.duration for result in executed]),
        history=tuple(result.status for result in results),
    )


def classify_runs(runs: Iterable[Iterable[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked :class:`FlakinessReport`."""
    by_test: dict[str, list[CaseResult]] = {}
    run_count = 0
    for run in runs:
        run_count += 1
        for result in run:
            by_test.setdefault(result.test_id, []).append(result)

    tests = [
        _aggregate(test_id, results)
        for test_id, results in by_test.items()
        if any(result.status != SKIPPED for result in results)
    ]
    tests.sort(key=lambda test: (-test.flips, -test.failed, test.test_id))
    skipped_only = sorted(
        test_id
        for test_id, results in by_test.items()
        if all(result.status == SKIPPED for result in results)
    )
    return FlakinessReport(run_count, tuple(tests), tuple(skipped_only))


def classify_junit_runs(xml_reports: Iterable[str]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest first) and classify their tests."""
    return classify_runs(parse_junit_xml(text) for text in xml_reports)


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    """Escape text for use inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a ranked Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(test.test_id)} | {test.classification} "
            f"| {test.pass_rate.numerator}/{test.pass_rate.denominator} "
            f"| {test.passed} | {test.failed} | {test.skipped} | {test.flips} "
            f"| {test.duration_p95:.3f} |"
        )
    if report.skipped_only:
        skipped = ", ".join(_md_cell(test_id) for test_id in report.skipped_only)
        lines += ["", f"Skipped in every run: {skipped}"]
    return "\n".join(lines) + "\n"
