"""Aggregate JUnit XML from ordered CI runs into a deterministic flakiness report.

Each run is a JUnit XML document parsed with :mod:`xml.etree.ElementTree`.
Documents containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration are rejected
before parsing (fail-closed), so no entities are ever defined or expanded.

Outcomes are aggregated per test identifier across the runs, in order.
Skipped outcomes are not executions: they never affect the pass rate, the
transitions or the classification, and only feed ``skipped_runs``.  A test
that was only ever skipped has no classification and is left out of the
report.

Classifications for executed tests:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: passed in one or more earlier runs, then failed in
  every run since (the failing streak is at the end of the history);
- ``flaky``: any other mixture of passes and failures.

``to_json`` and ``to_markdown`` render the report ranked by flakiness, then by
failure count, then by identifier, so the output is byte-for-byte stable for
the same input.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import asdict, dataclass

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FORBIDDEN_RE = re.compile(r"<!(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_STATUS_PRIORITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


@dataclass(frozen=True)
class TestCaseResult:
    """One ``<testcase>`` element: identifier, status and ``time`` in seconds."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated multi-run statistics and classification for one test.

    ``pass_rate`` is ``passed_runs / executed_runs`` rounded to four decimals.
    ``flakiness`` is the number of status changes between consecutive executed
    runs divided by ``executed_runs - 1`` (0.0 with fewer than two executions),
    rounded to four decimals.  ``duration_p95`` is the nearest-rank 95th
    percentile of the durations of executed runs.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executed_runs: int
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    pass_rate: float
    flakiness: float
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """All classified tests, ranked by flakiness, failure count and identifier."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestFlakiness, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_time(raw: str | None) -> float:
    """Return the ``time`` attribute as seconds; missing or blank means 0.0."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid time attribute on <testcase>") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid time attribute on <testcase>")
    return value


def _case_result(testcase: ET.Element) -> TestCaseResult:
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
    return TestCaseResult(
        identifier=identifier,
        status=status,
        duration=_parse_time(testcase.get("time")),
    )


def parse_junit_run(xml_text: str) -> tuple[TestCaseResult, ...]:
    """Parse one JUnit XML run into its test case results, in document order.

    Every ``<testcase>`` element is counted whatever its nesting under
    ``<testsuites>``/``<testsuite>``, and XML namespaces are ignored.  Empty or
    whitespace-only input and documents without test cases yield ``()``.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, is not
            well-formed XML, or has a ``time`` attribute that is not a finite,
            non-negative number.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _FORBIDDEN_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _run_outcomes(
    cases: Sequence[TestCaseResult],
) -> dict[str, tuple[str, tuple[float, ...]]]:
    """Merge one run's cases per identifier.

    A failure outranks a pass, which outranks a skip, when an identifier occurs
    more than once in the same run.  Durations are kept for executed cases only.
    """
    merged: dict[str, tuple[str, list[float]]] = {}
    for case in cases:
        status, durations = merged.get(case.identifier, (SKIPPED, []))
        if _STATUS_PRIORITY[case.status] > _STATUS_PRIORITY[status]:
            status = case.status
        if case.status != SKIPPED:
            durations.append(case.duration)
        merged[case.identifier] = (status, durations)
    return {
        identifier: (status, tuple(durations))
        for identifier, (status, durations) in merged.items()
    }


def _classify(statuses: Sequence[str]) -> str:
    """Classify the executed statuses of one test, in run order."""
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    if statuses[-1] == FAILED:
        end = len(statuses)
        while end > 0 and statuses[end - 1] == FAILED:
            end -= 1
        if end > 0 and all(status == PASSED for status in statuses[:end]):
            return NEWLY_REGRESSED
    return FLAKY


def _p95(values: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) without floats
    return ordered[rank - 1]


def analyze_runs(runs: Sequence[str]) -> FlakinessReport:
    """Aggregate JUnit XML runs given oldest first into a :class:`FlakinessReport`.

    An empty sequence, or runs without test cases, yield a report with no
    tests.  Tests that were only ever skipped are omitted from ``tests``.

    Raises:
        TypeError: if ``runs`` is a plain string or a run is not a string.
        ValueError: propagated from :func:`parse_junit_run`.
    """
    if isinstance(runs, str):
        raise TypeError("runs must be a sequence of JUnit XML strings")
    outcomes = [_run_outcomes(parse_junit_run(xml_text)) for xml_text in runs]

    tests: list[TestFlakiness] = []
    identifiers = sorted({identifier for run in outcomes for identifier in run})
    for identifier in identifiers:
        seen = [run[identifier] for run in outcomes if identifier in run]
        skipped_runs = sum(1 for status, _ in seen if status == SKIPPED)
        executed = [(status, durations) for status, durations in seen if status != SKIPPED]
        if not executed:
            continue

        statuses = [status for status, _ in executed]
        executed_runs = len(statuses)
        passed_runs = statuses.count(PASSED)
        failed_runs = statuses.count(FAILED)
        transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
        flakiness = round(transitions / (executed_runs - 1), 4) if executed_runs > 1 else 0.0
        durations = [value for _, values in executed for value in values]

        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(statuses),
                executed_runs=executed_runs,
                passed_runs=passed_runs,
                failed_runs=failed_runs,
                skipped_runs=skipped_runs,
                pass_rate=round(passed_runs / executed_runs, 4),
                flakiness=flakiness,
                duration_p95=_p95(durations),
            )
        )

    ranked = sorted(tests, key=lambda t: (-t.flakiness, -t.failed_runs, t.identifier))
    return FlakinessReport(run_count=len(outcomes), tests=tuple(ranked))


def to_json(report: FlakinessReport) -> str:
    """Render the report as JSON with sorted keys and two-space indentation."""
    payload = {
        "run_count": report.run_count,
        "tests": [asdict(test) for test in report.tests],
    }
    return json.dumps(payload, sort_keys=True, indent=2)


def _cell(value: str) -> str:
    """Make a value safe for one Markdown table cell."""
    return value.replace("\n", " ").replace("|", "\\|")


def to_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table, ranked like the JSON output."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
    ]
    if not report.tests:
        lines.append("No executed tests found.")
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "| Rank | Test | Classification | Executed | Passed | Failed | Skipped "
            "| Pass rate | Flakiness | p95 (s) |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_cell(test.identifier)} | {test.classification} "
            f"| {test.executed_runs} | {test.passed_runs} | {test.failed_runs} "
            f"| {test.skipped_runs} | {test.pass_rate:.4f} | {test.flakiness:.4f} "
            f"| {test.duration_p95} |"
        )
    return "\n".join(lines) + "\n"
