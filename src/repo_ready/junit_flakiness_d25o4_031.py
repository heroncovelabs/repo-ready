"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Documents that
contain a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing (fail-closed), so no entities are ever defined or expanded.

Runs are supplied oldest first.  For every test the executed outcomes
(passed/failed, skips excluded) are classified as:

* ``stable_pass``: every executed run passed;
* ``stable_fail``: every executed run failed;
* ``newly_regressed``: one or more passes followed only by failures, i.e. a
  single pass-to-fail transition ending in the latest executed run;
* ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run they appeared in are not classified and
are listed separately.  Pass rates are exact :class:`fractions.Fraction`
values; duration p95 uses the nearest-rank method over executed attempts.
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

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class UnsafeXMLError(ValueError):
    """Raised when a report carries a DOCTYPE or ENTITY declaration."""


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` occurrence in a single report."""

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated cross-run statistics for one test."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passes: int
    failures: int
    skips: int
    transitions: int
    duration_p95: float | None

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passes + self.failures

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed runs that passed."""
        return Fraction(self.passes, self.executed)

    @property
    def flip_rate(self) -> Fraction:
        """Share of consecutive executed runs whose outcome changed."""
        if self.executed < 2:
            return Fraction(0)
        return Fraction(self.transitions, self.executed - 1)


@dataclass(frozen=True)
class FlakinessReport:
    """Triage report over all runs, tests ranked most suspicious first."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError(f"invalid time attribute for {identifier}") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid time attribute for {identifier}")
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
    return CaseResult(identifier, status, _parse_duration(testcase.get("time"), identifier))


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test cases in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; a suite without
    test cases yields an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        UnsafeXMLError: if the document contains a DOCTYPE or ENTITY
            declaration.
        ValueError: if the document is empty, malformed, has an unexpected
            root element or an invalid ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECL_RE.search(xml_text):
        raise UnsafeXMLError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        raise ValueError("empty JUnit XML document")
    try:
        root = ET.fromstring(text)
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


def _run_status(attempts: Sequence[CaseResult]) -> str:
    """Collapse repeated occurrences of a test within one run."""
    statuses = {attempt.status for attempt in attempts}
    if FAILED in statuses:
        return FAILED
    if PASSED in statuses:
        return PASSED
    return SKIPPED


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` without samples."""
    if not durations:
        return None
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(outcomes: Sequence[str], transitions: int) -> str:
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    if transitions == 1 and outcomes[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _ranking_key(test: TestFlakiness) -> tuple[Fraction, int, str]:
    return (-test.flip_rate, -test.failures, test.identifier)


def classify_runs(runs: Sequence[Iterable[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a :class:`FlakinessReport`.

    Tests are ranked by flip rate (descending), then failure count
    (descending), then identifier, so the output is fully deterministic.
    """
    per_test: dict[str, list[list[CaseResult]]] = {}
    for run in runs:
        attempts_by_test: dict[str, list[CaseResult]] = {}
        for case in run:
            attempts_by_test.setdefault(case.identifier, []).append(case)
        for identifier, attempts in attempts_by_test.items():
            per_test.setdefault(identifier, []).append(attempts)

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier, run_attempts in per_test.items():
        statuses = [_run_status(attempts) for attempts in run_attempts]
        outcomes = [status for status in statuses if status != SKIPPED]
        if not outcomes:
            skipped_only.append(identifier)
            continue
        transitions = sum(1 for prev, cur in zip(outcomes, outcomes[1:]) if prev != cur)
        durations = [
            attempt.duration
            for attempts in run_attempts
            for attempt in attempts
            if attempt.status != SKIPPED and attempt.duration is not None
        ]
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(outcomes, transitions),
                passes=outcomes.count(PASSED),
                failures=outcomes.count(FAILED),
                skips=statuses.count(SKIPPED),
                transitions=transitions,
                duration_p95=_p95(durations),
            )
        )

    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(sorted(tests, key=_ranking_key)),
        skipped_only=tuple(sorted(skipped_only)),
    )


def analyze_junit_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest first) and classify their tests."""
    return classify_runs([parse_junit_xml(text) for text in xml_texts])


def _rate(value: Fraction) -> float:
    return round(float(value), 4)


def _duration(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "classification": test.classification,
                "duration_p95": _duration(test.duration_p95),
                "executed": test.executed,
                "failures": test.failures,
                "flip_rate": _rate(test.flip_rate),
                "identifier": test.identifier,
                "pass_rate": _rate(test.pass_rate),
                "pass_rate_exact": f"{test.passes}/{test.executed}",
                "passes": test.passes,
                "skips": test.skips,
                "transitions": test.transitions,
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranking order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Flip rate | Failures | Skips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        p95 = "-" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} "
            f"| {test.passes}/{test.executed} ({float(test.pass_rate):.1%}) "
            f"| {float(test.flip_rate):.2f} | {test.failures} | {test.skips} | {p95} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- {_md_cell(identifier)}" for identifier in report.skipped_only)
    return "\n".join(lines) + "\n"
