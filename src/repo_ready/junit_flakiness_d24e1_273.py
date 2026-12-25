"""Classify flaky tests from the JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Documents containing
a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected before
parsing (fail-closed), so no internal or external entities are ever defined or
expanded.  Failure messages and captured output are dropped.

Reports are given oldest run first.  For every test the executed outcomes
(passed or failed; skipped runs and runs where the test is absent are
ignored) are classified as:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix, i.e. at least one failure followed by a pass.

Tests that were never executed (skipped or absent in every run) are listed
separately as unexecuted.  Pass rates are exact :class:`~fractions.Fraction`
values and duration p95 uses the nearest-rank method, so the JSON and
Markdown output is fully deterministic.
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

_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
_SUITE_ROOTS = frozenset({"testsuites", "testsuite"})
# Within one run a failed attempt outweighs a pass, which outweighs a skip.
_STATUS_PRECEDENCE = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_CODES = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` from a single report."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs.

    ``history`` has one character per run, oldest first: ``P`` passed,
    ``F`` failed, ``S`` skipped and ``-`` absent.  ``transitions`` counts
    pass/fail changes between consecutive executed runs.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: str
    passes: int
    failures: int
    skips: int
    transitions: int
    duration_p95: float

    @property
    def executions(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passes + self.failures

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed runs that passed."""
        return Fraction(self.passes, self.executions)

    @property
    def flip_rate(self) -> Fraction:
        """Exact share of consecutive executed runs whose outcome changed."""
        if self.executions < 2:
            return Fraction(0)
        return Fraction(self.transitions, self.executions - 1)


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results plus the identifiers of unexecuted tests."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    unexecuted: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; missing means zero seconds."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError("JUnit testcase time must be a number") from None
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
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test cases in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; suites without
    test cases yield an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document has a DOCTYPE or ENTITY declaration, is
            not well-formed, has another root element or an invalid ``time``.
            The message never includes document content.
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
    if _local_name(root.tag) not in _SUITE_ROOTS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")
    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge_run(cases: Iterable[CaseResult]) -> dict[str, tuple[str, float]]:
    """Collapse repeated cases in one run to a single status and total duration."""
    merged: dict[str, tuple[str, float]] = {}
    for case in cases:
        status, duration = merged.get(case.identifier, (SKIPPED, 0.0))
        if _STATUS_PRECEDENCE[case.status] > _STATUS_PRECEDENCE[status]:
            status = case.status
        merged[case.identifier] = (status, duration + case.duration)
    return merged


def _classify(outcomes: Sequence[str]) -> str:
    """Classify executed outcomes, oldest first."""
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    if PASSED not in outcomes[outcomes.index(FAILED):]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)
    return ordered[rank - 1]


def analyze_runs(reports: Sequence[str]) -> FlakinessReport:
    """Aggregate JUnit XML reports of ordered CI runs, oldest first.

    Tests are ranked by flip rate, then failure count (both descending),
    then identifier.

    Raises:
        TypeError: if ``reports`` is a single string instead of a sequence.
        ValueError: if any report is rejected by :func:`parse_junit_xml`.
    """
    if isinstance(reports, str):
        raise TypeError("reports must be a sequence of JUnit XML strings")
    runs = [_merge_run(parse_junit_xml(report)) for report in reports]
    identifiers = sorted({identifier for run in runs for identifier in run})

    tests: list[TestFlakiness] = []
    unexecuted: list[str] = []
    for identifier in identifiers:
        statuses = [run.get(identifier, (None, 0.0))[0] for run in runs]
        executed = [
            run[identifier]
            for run in runs
            if run.get(identifier, (SKIPPED, 0.0))[0] != SKIPPED
        ]
        if not executed:
            unexecuted.append(identifier)
            continue
        outcomes = [status for status, _ in executed]
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(outcomes),
                history="".join(_HISTORY_CODES[status] for status in statuses),
                passes=outcomes.count(PASSED),
                failures=outcomes.count(FAILED),
                skips=statuses.count(SKIPPED),
                transitions=sum(
                    before != after for before, after in zip(outcomes, outcomes[1:])
                ),
                duration_p95=_p95([duration for _, duration in executed]),
            )
        )

    tests.sort(key=lambda test: (-test.flip_rate, -test.failures, test.identifier))
    return FlakinessReport(len(runs), tuple(tests), tuple(unexecuted))


def _test_payload(test: TestFlakiness) -> dict[str, object]:
    return {
        "classification": test.classification,
        "duration_p95": round(test.duration_p95, 6),
        "failures": test.failures,
        "flip_rate": round(float(test.flip_rate), 6),
        "history": test.history,
        "identifier": test.identifier,
        "pass_rate": round(float(test.pass_rate), 6),
        "pass_rate_exact": f"{test.passes}/{test.executions}",
        "passes": test.passes,
        "skips": test.skips,
        "transitions": test.transitions,
    }


def to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "tests": [_test_payload(test) for test in report.tests],
        "unexecuted": list(report.unexecuted),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def to_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranked order."""
    lines = [f"# Flaky test triage ({report.run_count} runs)", ""]
    if report.tests:
        lines += [
            "| Rank | Test | Classification | Pass rate | Failures "
            "| Transitions | History | p95 (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | --- | ---: |",
        ]
        for rank, test in enumerate(report.tests, start=1):
            lines.append(
                f"| {rank} | {_markdown_cell(test.identifier)} "
                f"| {test.classification} "
                f"| {float(test.pass_rate):.2%} ({test.passes}/{test.executions}) "
                f"| {test.failures} | {test.transitions} | {test.history} "
                f"| {test.duration_p95:.3f} |"
            )
    else:
        lines.append("_No executed tests._")
    if report.unexecuted:
        lines += ["", "Unexecuted (skipped or absent in every run):", ""]
        lines += [f"- {_markdown_cell(identifier)}" for identifier in report.unexecuted]
    return "\n".join(lines) + "\n"
