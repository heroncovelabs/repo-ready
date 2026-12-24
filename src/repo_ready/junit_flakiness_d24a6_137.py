"""Classify flaky tests from the JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :func:`parse_junit_xml` into per-case
results, then :func:`classify_runs` aggregates the results of all runs (oldest
first) into one :class:`TestFlakiness` record per test identifier:

* ``stable_pass`` - every executed outcome passed.
* ``stable_fail`` - every executed outcome failed.
* ``newly_regressed`` - the test passed, then failed in every later execution
  (exactly one pass-to-fail transition, ending in failure).
* ``flaky`` - any other mix of passes and failures.

Skipped outcomes are neither passes nor failures: they are counted but ignored
for classification, pass rate and duration.  Tests skipped in every run cannot
be classified and are reported separately.

JUnit XML is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere is rejected
before parsing, so no entity is ever defined or expanded.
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
_SKIPPED_TAGS = frozenset({"skipped"})
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """The outcome and duration (seconds) of one ``<testcase>`` in one run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs.

    ``pass_rate`` is ``passed / (passed + failed)`` as an exact fraction,
    ``flips`` counts pass/fail transitions between consecutive executions and
    ``duration_p95`` is the nearest-rank 95th percentile of executed durations.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flips: int
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Classified tests in triage order plus tests skipped in every run."""

    tests: tuple[TestFlakiness, ...]
    skipped: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; a missing value counts as zero seconds."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError("JUnit testcase has a non-numeric time attribute") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("JUnit testcase time must be a finite, non-negative number")
    return duration


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into case results in document order.

    Every ``<testcase>`` is collected whatever its nesting under
    ``<testsuites>``/``<testsuite>``.  A case with a ``<failure>`` or
    ``<error>`` child failed, one with a ``<skipped>`` child was skipped, and
    any other case passed.  Empty input or empty suites yield no results.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, or has an invalid ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if not xml_text.strip():
        return ()
    if _DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a non-empty sequence of pass/fail outcomes, oldest first."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(identifier: str, results: Sequence[CaseResult]) -> TestFlakiness:
    """Aggregate one test's results, in run order, with at least one execution."""
    executed = [result for result in results if result.status != SKIPPED]
    statuses = [result.status for result in executed]
    passed = statuses.count(PASSED)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(statuses),
        passed=passed,
        failed=len(statuses) - passed,
        skipped=len(results) - len(executed),
        pass_rate=Fraction(passed, len(statuses)),
        flips=sum(1 for prev, cur in zip(statuses, statuses[1:]) if prev != cur),
        duration_p95=_p95([result.duration for result in executed]),
    )


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs, ordered oldest first, into a triage report.

    Tests missing from a run simply contribute no outcome for it; a test
    reported several times in one run contributes each occurrence in order.
    Classified tests are ranked by flips (descending), then failures
    (descending), then identifier.
    """
    by_test: dict[str, list[CaseResult]] = {}
    for run in runs:
        for result in run:
            by_test.setdefault(result.identifier, []).append(result)

    tests = [
        _aggregate(identifier, results)
        for identifier, results in by_test.items()
        if any(result.status != SKIPPED for result in results)
    ]
    tests.sort(key=lambda test: (-test.flips, -test.failed, test.identifier))
    skipped = sorted(
        identifier
        for identifier, results in by_test.items()
        if all(result.status == SKIPPED for result in results)
    )
    return FlakinessReport(tests=tuple(tests), skipped=tuple(skipped))


def _format_fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON with sorted keys."""
    payload = {
        "skipped": list(report.skipped),
        "tests": [
            {
                "classification": test.classification,
                "duration_p95": test.duration_p95,
                "failed": test.failed,
                "flips": test.flips,
                "identifier": test.identifier,
                "pass_rate": _format_fraction(test.pass_rate),
                "passed": test.passed,
                "skipped": test.skipped,
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    """Escape text for use inside a Markdown table cell."""
    return " ".join(text.split()).replace("|", "\\|")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranking order."""
    lines = [
        "| Rank | Test | Classification | Flips | Passed | Failed | Skipped "
        "| Pass rate | p95 duration (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} "
            f"| {test.flips} | {test.passed} | {test.failed} | {test.skipped} "
            f"| {_format_fraction(test.pass_rate)} ({float(test.pass_rate):.2%}) "
            f"| {test.duration_p95:.3f} |"
        )
    if report.skipped:
        names = ", ".join(_md_cell(name) for name in report.skipped)
        lines.extend(["", f"Skipped in every run: {names}"])
    return "\n".join(lines) + "\n"
