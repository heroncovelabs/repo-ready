"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_run`` turns one JUnit XML document into per-test results.  It
uses :mod:`xml.etree.ElementTree` and fails closed on any ``<!DOCTYPE`` or
``<!ENTITY`` declaration found anywhere in the text, so entities are never
defined or expanded.  Failure messages and captured output are dropped.

``analyze_runs`` aggregates the runs, oldest first, into one history per test
(``P`` passed, ``F`` failed, ``S`` skipped, ``-`` absent from that run) and
classifies every test that executed at least once, looking only at its passed
and failed runs:

- ``stable_pass``: it never failed;
- ``stable_fail``: it never passed;
- ``newly_regressed``: it passed, then failed in every executed run since its
  first failure;
- ``flaky``: any other mix of passes and failures.

Tests that were only skipped or absent are listed as never executed.  Pass
rates and flakiness (the share of consecutive executed runs whose outcome
flipped) are exact fractions, and the duration p95 uses the nearest-rank
method over executed runs.  Tests are ranked by flakiness, then failure count,
then identifier, so ``render_json`` and ``render_markdown`` are deterministic.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "P"
FAILED = "F"
SKIPPED = "S"
ABSENT = "-"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """The aggregated outcome of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: str
    duration_p95: float

    @property
    def passed(self) -> int:
        return self.history.count(PASSED)

    @property
    def failed(self) -> int:
        return self.history.count(FAILED)

    @property
    def skipped(self) -> int:
        return self.history.count(SKIPPED)

    @property
    def executed(self) -> int:
        return self.passed + self.failed

    @property
    def transitions(self) -> int:
        outcomes = _executed_outcomes(self.history)
        return sum(a != b for a, b in zip(outcomes, outcomes[1:]))

    @property
    def pass_rate(self) -> Fraction:
        return Fraction(self.passed, self.executed)

    @property
    def flakiness(self) -> Fraction:
        if self.executed < 2:
            return Fraction(0)
        return Fraction(self.transitions, self.executed - 1)


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results for a sequence of CI runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    never_executed: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError("JUnit testcase time is not a number") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("JUnit testcase time must be a finite, non-negative number")
    return duration


def _case_result(testcase: ET.Element) -> CaseResult:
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
    return CaseResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into results sorted by identifier.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected and namespaces are ignored.  A case with a
    ``<failure>`` or ``<error>`` child failed, one with ``<skipped>`` was
    skipped, and any other case passed.  When an identifier repeats within the
    run (e.g. reruns), the worst outcome and the longest duration are kept.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the text contains a DOCTYPE or ENTITY declaration, is
            not well-formed XML, has another root element, or has an invalid
            ``time`` attribute.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    results: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        result = _case_result(element)
        previous = results.get(result.identifier)
        if previous is not None:
            status = max(previous.status, result.status, key=_SEVERITY.__getitem__)
            duration = max(previous.duration, result.duration)
            result = CaseResult(result.identifier, status, duration)
        results[result.identifier] = result
    return tuple(results[identifier] for identifier in sorted(results))


def _executed_outcomes(history: str) -> str:
    return "".join(code for code in history if code in (PASSED, FAILED))


def classify_history(history: str) -> str:
    """Classify a run history containing at least one passed or failed run."""
    outcomes = _executed_outcomes(history)
    if not outcomes:
        raise ValueError("history has no executed runs")
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    if PASSED not in outcomes[outcomes.index(FAILED):]:
        return NEWLY_REGRESSED
    return FLAKY


def percentile_95(values: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of a non-empty sequence."""
    if not values:
        raise ValueError("percentile of an empty sequence")
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def aggregate_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs, oldest first, into a ranked report."""
    by_test: dict[str, list[CaseResult | None]] = {}
    for index, run in enumerate(runs):
        for result in run:
            slots = by_test.setdefault(result.identifier, [None] * len(runs))
            slots[index] = result

    tests: list[TestFlakiness] = []
    never_executed: list[str] = []
    for identifier, slots in by_test.items():
        history = "".join(ABSENT if result is None else result.status for result in slots)
        durations = [
            result.duration
            for result in slots
            if result is not None and result.status != SKIPPED
        ]
        if not durations:
            never_executed.append(identifier)
            continue
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=classify_history(history),
                history=history,
                duration_p95=percentile_95(durations),
            )
        )

    tests.sort(key=lambda test: (-test.flakiness, -test.failed, test.identifier))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(tests),
        never_executed=tuple(sorted(never_executed)),
    )


def analyze_runs(xml_reports: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports of ordered CI runs (oldest first) and rank them."""
    return aggregate_runs([parse_junit_run(text) for text in xml_reports])


def _ratio(numerator: int, denominator: int) -> str:
    return f"{numerator}/{denominator}"


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-ready mapping; ratios are exact ``"n/d"`` strings."""
    return {
        "run_count": report.run_count,
        "never_executed": list(report.never_executed),
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "history": test.history,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": _ratio(test.passed, test.executed),
                "flakiness": _ratio(test.transitions, max(test.executed - 1, 1)),
                "duration_p95": test.duration_p95,
            }
            for test in report.tests
        ],
    }


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in rank order."""
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | History | Flakiness | Failures | Pass rate | p95 (s) |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(test.identifier)}` | {test.classification}"
            f" | `{test.history}` | {float(test.flakiness):.2%}"
            f" | {test.failed} | {float(test.pass_rate):.2%}"
            f" ({_ratio(test.passed, test.executed)}) | {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | | | | | | |")
    if report.never_executed:
        lines.extend(["", "Never executed (skipped or absent in every run):", ""])
        lines.extend(f"- `{_escape_cell(name)}`" for name in report.never_executed)
    return "\n".join(lines) + "\n"
