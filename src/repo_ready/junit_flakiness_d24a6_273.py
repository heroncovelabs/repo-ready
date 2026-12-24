"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is one JUnit XML document (``<testsuites>`` or a lone
``<testsuite>``) parsed with :mod:`xml.etree.ElementTree`.  Documents that
contain a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing, so no entity is ever defined or expanded.  Error messages
never echo document content.

Outcomes are aggregated per test identifier (``classname.name``) across runs
in the order given, oldest first.  Skipped cases, and runs in which a test is
absent, do not count as executions.  Considering only executed outcomes, a
test is:

* ``stable_pass`` -- every execution passed;
* ``stable_fail`` -- every execution failed;
* ``newly_regressed`` -- one or more passes followed only by failures, i.e.
  a single pass-to-fail transition ending in failure;
* ``flaky`` -- any other mix of passes and failures.

Tests that were never executed have no pass rate and are left out of the
report.  Pass rates are exact :class:`~fractions.Fraction` values and the
duration p95 uses the nearest-rank method over executed durations.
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
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
# Worst outcome wins when one run reports the same test more than once.
_STATUS_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class TestOutcome:
    """The outcome of one test case in one CI run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    transitions: int
    duration_p95: float

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passed + self.failed

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed runs that passed."""
        return Fraction(self.passed, self.executed)

    @property
    def flakiness(self) -> Fraction:
        """Share of consecutive executions whose outcome flipped."""
        if self.executed < 2:
            return Fraction(0)
        return Fraction(self.transitions, self.executed - 1)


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
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


def _testcase_outcome(testcase: ET.Element) -> TestOutcome:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return TestOutcome(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> dict[str, TestOutcome]:
    """Parse one JUnit XML report into outcomes keyed by test identifier.

    If a test appears more than once in the report, the worst status
    (failed over passed over skipped) and the longest duration are kept.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, is not
            well-formed, has a root other than ``testsuites``/``testsuite``,
            or carries an invalid ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECL_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    outcomes: dict[str, TestOutcome] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        outcome = _testcase_outcome(element)
        previous = outcomes.get(outcome.identifier)
        if previous is not None:
            status = max(previous.status, outcome.status, key=_STATUS_SEVERITY.__getitem__)
            duration = max(previous.duration, outcome.duration)
            outcome = TestOutcome(outcome.identifier, status, duration)
        outcomes[outcome.identifier] = outcome
    return outcomes


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed outcomes, oldest first."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(status == FAILED for status in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _rank_key(test: TestFlakiness) -> tuple[Fraction, int, str]:
    return (-test.flakiness, -test.failed, test.identifier)


def classify_runs(runs: Iterable[dict[str, TestOutcome]]) -> list[TestFlakiness]:
    """Aggregate parsed runs (oldest first) into a ranked flakiness report.

    Tests are ranked by flakiness, then failure count (both descending),
    then identifier.  ``history`` holds one entry per run, with ``skipped``
    for runs in which the test was skipped or absent.
    """
    run_list = list(runs)
    identifiers = sorted({identifier for run in run_list for identifier in run})

    report: list[TestFlakiness] = []
    for identifier in identifiers:
        history = tuple(
            run[identifier].status if identifier in run else SKIPPED for run in run_list
        )
        executed = [status for status in history if status != SKIPPED]
        if not executed:
            continue
        durations = [
            run[identifier].duration
            for run in run_list
            if identifier in run and run[identifier].status != SKIPPED
        ]
        report.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(executed),
                history=history,
                passed=executed.count(PASSED),
                failed=executed.count(FAILED),
                skipped=len(history) - len(executed),
                transitions=sum(a != b for a, b in zip(executed, executed[1:])),
                duration_p95=_p95(durations),
            )
        )
    return sorted(report, key=_rank_key)


def analyze_junit_runs(xml_runs: Iterable[str]) -> list[TestFlakiness]:
    """Parse JUnit XML reports (oldest first) and classify their tests."""
    return classify_runs(parse_junit_run(xml_text) for xml_text in xml_runs)


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def to_json(report: Sequence[TestFlakiness]) -> str:
    """Render a ranked report as deterministic, key-sorted JSON."""
    summary = {name: 0 for name in CLASSIFICATIONS}
    for test in report:
        summary[test.classification] += 1
    payload = {
        "summary": summary,
        "tests": [
            {
                "rank": rank,
                "identifier": test.identifier,
                "classification": test.classification,
                "history": list(test.history),
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "executed": test.executed,
                "pass_rate": _fraction_text(test.pass_rate),
                "flakiness": _fraction_text(test.flakiness),
                "duration_p95": test.duration_p95,
            }
            for rank, test in enumerate(report, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: Sequence[TestFlakiness]) -> str:
    """Render a ranked report as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report, start=1):
        lines.append(
            f"| {rank} | {_markdown_cell(test.identifier)} | {test.classification} "
            f"| {test.passed}/{test.executed} ({float(test.pass_rate):.2%}) "
            f"| {test.failed} | {_fraction_text(test.flakiness)} "
            f"| {test.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
