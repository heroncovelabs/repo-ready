"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Documents that
contain a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing (fail-closed), so no entity is ever defined or expanded.

Runs are given oldest first.  For every test, the outcomes of the runs in
which it was executed (skipped or absent runs are ignored) are classified:

* ``stable_pass``: every executed run passed;
* ``stable_fail``: every executed run failed;
* ``newly_regressed``: one or more passes followed only by failures, i.e. a
  single pass-to-fail transition that still holds in the latest run;
* ``flaky``: any other mix of passes and failures.

Tests that were never executed (skipped or absent in every run) are listed
separately instead of being classified.  Pass rates are exact fractions and
the duration p95 uses the nearest-rank method over executed runs.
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
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
# Severity used to merge duplicate test cases within a single run.
_STATUS_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run.

    ``duration`` is the ``time`` attribute in seconds, or ``None`` if absent.
    """

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    transitions: int
    duration_p95: float | None

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passed + self.failed

    @property
    def pass_rate(self) -> Fraction:
        """Exact fraction of executed runs that passed."""
        return Fraction(self.passed, self.executed)

    @property
    def flakiness(self) -> Fraction:
        """Fraction of consecutive executed runs whose outcome flipped."""
        if self.executed < 2:
            return Fraction(0)
        return Fraction(self.transitions, self.executed - 1)


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of every executed test plus never-executed ones."""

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
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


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
    """Parse one JUnit XML report into its test cases in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected.  A case with a ``<failure>`` or ``<error>``
    child failed, one with a ``<skipped>`` child was skipped, any other passed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has an unexpected root, or carries an invalid
            ``time`` attribute.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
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


def _merge_run(cases: Sequence[CaseResult]) -> dict[str, CaseResult]:
    """Index one run by identifier; duplicates keep the most severe outcome."""
    merged: dict[str, CaseResult] = {}
    for case in cases:
        previous = merged.get(case.identifier)
        if previous is None or (
            _STATUS_SEVERITY[case.status] > _STATUS_SEVERITY[previous.status]
        ):
            merged[case.identifier] = case
    return merged


def _p95(durations: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile, or ``None`` when empty."""
    if not durations:
        return None
    ordered = sorted(durations)
    return ordered[math.ceil(len(ordered) * 95 / 100) - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed outcomes in run order."""
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if all(outcome == FAILED for outcome in outcomes[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _rank_key(test: TestFlakiness) -> tuple[Fraction, int, str]:
    return (-test.flakiness, -test.failed, test.identifier)


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked :class:`FlakinessReport`.

    Tests are ranked by flakiness (share of flipped consecutive outcomes),
    then failure count, both descending, then identifier.
    """
    indexed = [_merge_run(run) for run in runs]
    identifiers = sorted({identifier for run in indexed for identifier in run})

    tests: list[TestFlakiness] = []
    never_executed: list[str] = []
    for identifier in identifiers:
        results = [run[identifier] for run in indexed if identifier in run]
        executed = [result for result in results if result.status != SKIPPED]
        if not executed:
            never_executed.append(identifier)
            continue
        outcomes = [result.status for result in executed]
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(outcomes),
                passed=outcomes.count(PASSED),
                failed=outcomes.count(FAILED),
                skipped=len(results) - len(executed),
                transitions=sum(
                    1 for before, after in zip(outcomes, outcomes[1:]) if before != after
                ),
                duration_p95=_p95(
                    [result.duration for result in executed if result.duration is not None]
                ),
            )
        )
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(sorted(tests, key=_rank_key)),
        never_executed=tuple(never_executed),
    )


def report_to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON with sorted keys."""
    payload = {
        "run_count": report.run_count,
        "never_executed": list(report.never_executed),
        "tests": [
            {
                "rank": rank,
                "identifier": test.identifier,
                "classification": test.classification,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "executed": test.executed,
                "pass_rate": str(test.pass_rate),
                "flakiness": str(test.flakiness),
                "duration_p95": test.duration_p95,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Executed | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        p95 = "-" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_markdown_cell(test.identifier)} | {test.classification} "
            f"| {test.pass_rate} | {test.failed} | {test.executed} "
            f"| {test.flakiness} | {p95} |"
        )
    if report.never_executed:
        names = ", ".join(_markdown_cell(name) for name in report.never_executed)
        lines.extend(["", f"Never executed: {names}"])
    return "\n".join(lines) + "\n"
