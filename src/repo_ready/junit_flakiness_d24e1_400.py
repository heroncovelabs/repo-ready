"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

:func:`parse_junit_xml` turns one JUnit XML document (``<testsuites>`` or a
single ``<testsuite>``) into per-test outcomes with durations.  It uses
:mod:`xml.etree.ElementTree` and fails closed on any ``<!DOCTYPE`` or
``<!ENTITY`` declaration, so no entities are ever defined or expanded.

:func:`classify_runs` aggregates the outcomes of runs given oldest first.
Skipped outcomes and runs where a test is absent are ignored; the remaining
(executed) outcomes decide the classification:

* ``stable_pass`` - every executed run passed;
* ``stable_fail`` - every executed run failed;
* ``newly_regressed`` - one or more passes followed only by failures, i.e. a
  single pass-to-fail transition that persists to the latest run;
* ``flaky`` - any other mix, such as fail-to-pass or repeated flips.

Tests that were never executed are listed separately in
:attr:`FlakinessReport.never_executed`.  Pass and flip rates are exact
:class:`fractions.Fraction` values and the duration p95 uses the
nearest-rank method.  :func:`report_to_json` and :func:`report_to_markdown`
render the report deterministically, ranked by flip rate, then failure
count, then identifier.
"""

from __future__ import annotations

import json
import math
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
_SKIPPED_TAGS = frozenset({"skipped"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_STATUS_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class TestOutcome:
    """The outcome of one test case in one run.

    ``identifier`` is ``classname.name`` (or just ``name`` when no class is
    given).  ``duration`` is the ``time`` attribute in seconds, or ``None``
    when the report does not give one.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across the classified runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float | None

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passed + self.failed


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results plus tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    never_executed: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    """Parse a ``time`` attribute, rejecting negative or non-finite values."""
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("JUnit testcase time must be a number") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("JUnit testcase time must be a finite, non-negative number")
    return value


def _testcase_outcome(testcase: ET.Element) -> TestOutcome:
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
    return TestOutcome(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_xml(xml_text: str) -> tuple[TestOutcome, ...]:
    """Parse one JUnit XML report into test outcomes in document order.

    The root element must be ``<testsuites>`` or ``<testsuite>``; every
    nested ``<testcase>`` is collected.  An empty suite yields ``()``.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has an unexpected root element or an invalid
            ``time`` attribute.  The message never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    return tuple(
        _testcase_outcome(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge_run(outcomes: Iterable[TestOutcome]) -> dict[str, TestOutcome]:
    """Collapse duplicate identifiers in one run, keeping the worst status.

    Duplicates arise from in-run retries; a failure in any attempt makes the
    run's outcome failed, and the longest attempt's duration is kept.
    """
    merged: dict[str, TestOutcome] = {}
    for outcome in outcomes:
        previous = merged.get(outcome.identifier)
        if previous is None:
            merged[outcome.identifier] = outcome
            continue
        status = max(previous.status, outcome.status, key=_STATUS_SEVERITY.__getitem__)
        durations = [d for d in (previous.duration, outcome.duration) if d is not None]
        merged[outcome.identifier] = TestOutcome(
            outcome.identifier, status, max(durations) if durations else None
        )
    return merged


def _p95(durations: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile, or ``None`` for no data."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in exact integers
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed statuses, oldest first."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(status == FAILED for status in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(identifier: str, runs: Sequence[TestOutcome]) -> TestFlakiness:
    """Aggregate one test's outcomes, which must include an executed run."""
    history = tuple(outcome.status for outcome in runs)
    executed = [status for status in history if status != SKIPPED]
    flips = sum(1 for older, newer in zip(executed, executed[1:]) if older != newer)
    passed = executed.count(PASSED)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(executed),
        history=history,
        passed=passed,
        failed=executed.count(FAILED),
        skipped=history.count(SKIPPED),
        pass_rate=Fraction(passed, len(executed)),
        flip_rate=Fraction(flips, max(len(executed) - 1, 1)),
        duration_p95=_p95(
            [
                outcome.duration
                for outcome in runs
                if outcome.status != SKIPPED and outcome.duration is not None
            ]
        ),
    )


def classify_runs(runs: Sequence[Iterable[TestOutcome]]) -> FlakinessReport:
    """Aggregate per-run outcomes, given oldest run first, into a report.

    Tests are ranked by flip rate (descending), then failure count
    (descending), then identifier, so the order is fully deterministic.
    """
    per_test: dict[str, list[TestOutcome]] = {}
    for run in runs:
        for identifier, outcome in _merge_run(run).items():
            per_test.setdefault(identifier, []).append(outcome)

    tests: list[TestFlakiness] = []
    never_executed: list[str] = []
    for identifier, outcomes in per_test.items():
        if all(outcome.status == SKIPPED for outcome in outcomes):
            never_executed.append(identifier)
        else:
            tests.append(_aggregate(identifier, outcomes))

    tests.sort(key=lambda test: (-test.flip_rate, -test.failed, test.identifier))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(tests),
        never_executed=tuple(sorted(never_executed)),
    )


def _fraction_text(value: Fraction) -> str:
    """Render a fraction as ``numerator/denominator``."""
    return f"{value.numerator}/{value.denominator}"


def report_to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON with sorted keys.

    Pass and flip rates are emitted as exact ``"numerator/denominator"``
    strings; tests keep their ranked order.
    """
    payload = {
        "run_count": report.run_count,
        "never_executed": list(report.never_executed),
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "history": list(test.history),
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": _fraction_text(test.pass_rate),
                "flip_rate": _fraction_text(test.flip_rate),
                "duration_p95": test.duration_p95,
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    """Escape characters that would break a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Flip rate | Failures | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        p95 = "-" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_markdown_cell(test.identifier)} | {test.classification} "
            f"| {_fraction_text(test.pass_rate)} ({float(test.pass_rate):.2%}) "
            f"| {_fraction_text(test.flip_rate)} | {test.failed} | {p95} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.never_executed:
        lines.extend(["", "Never executed (skipped in every run):", ""])
        lines.extend(f"- {_markdown_cell(name)}" for name in report.never_executed)
    return "\n".join(lines) + "\n"
