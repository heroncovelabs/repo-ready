"""Classify tests across ordered CI runs from JUnit XML reports.

``analyze_runs`` takes JUnit XML reports ordered oldest first and aggregates
each test's executed outcomes (``passed`` or ``failed``; ``skipped`` cases are
counted but never affect the classification).  Each test is assigned one of:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: passing runs followed by one or more failing runs;
- ``flaky``: any other mix of passes and failures.

Tests that were only skipped have no executed outcome and are left out of the
report.  Pass rate is ``passed / executed``.  ``duration_p95`` is the
nearest-rank 95th percentile of the ``time`` attribute over executed runs.

Reports are parsed by :func:`repo_ready.junit_parser.parse_junit_xml`, which
rejects DOCTYPE/ENTITY payloads before any parsing happens.

``to_json`` and ``to_markdown`` render a report deterministically.  Tests are
ranked by flakiness (transitions between outcomes), then failure count, then
identifier.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from repo_ready.junit_parser import (
    FAILED,
    PASSED,
    SKIPPED,
    parse_junit_xml,
)

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_P95_PERCENT = 95


@dataclass(frozen=True)
class TestTriage:
    """Aggregated multi-run result for one test identifier."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executed_runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flakiness: float
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked triage of every executed test across the analysed runs."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestTriage, ...]


def _parse_time(value: str | None) -> float:
    """Return a ``time`` attribute as seconds; a missing value counts as zero."""
    if value is None or not value.strip():
        return 0.0
    try:
        seconds = float(value)
    except ValueError:
        raise ValueError("testcase time is not a number") from None
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("testcase time must be a finite, non-negative number")
    return seconds


def _case_durations(xml_text: str) -> list[float]:
    """Return the duration of each ``<testcase>`` in report order.

    Must only be called on text already accepted by ``parse_junit_xml``.
    """
    if not xml_text.lstrip(_BOM).strip():
        return []
    root = ET.fromstring(xml_text.lstrip(_BOM))
    return [
        _parse_time(element.get("time"))
        for element in root.iter()
        if element.tag.rsplit("}", 1)[-1] == "testcase"
    ]


def _classify(statuses: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed PASSED/FAILED outcomes."""
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    first_failure = statuses.index(FAILED)
    if first_failure > 0 and all(status == FAILED for status in statuses[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _triage(identifier: str, observations: Sequence[tuple[str, float]]) -> TestTriage | None:
    """Build the triage row for one test; ``None`` if it never executed."""
    executed = [(status, duration) for status, duration in observations if status != SKIPPED]
    if not executed:
        return None
    statuses = [status for status, _ in executed]
    transitions = sum(1 for prev, cur in zip(statuses, statuses[1:]) if prev != cur)
    flakiness = round(transitions / (len(statuses) - 1), 4) if len(statuses) > 1 else 0.0
    durations = sorted(duration for _, duration in executed)
    rank = -(-_P95_PERCENT * len(durations) // 100)  # nearest-rank, ceil
    passed = statuses.count(PASSED)
    return TestTriage(
        identifier=identifier,
        classification=_classify(statuses),
        executed_runs=len(statuses),
        passed=passed,
        failed=statuses.count(FAILED),
        skipped=len(observations) - len(executed),
        pass_rate=round(passed / len(statuses), 4),
        flakiness=flakiness,
        duration_p95=durations[rank - 1],
    )


def analyze_runs(xml_reports: Sequence[str]) -> FlakinessReport:
    """Aggregate JUnit XML reports given oldest first into a ranked report.

    Raises:
        TypeError: if ``xml_reports`` is a string or any report is not a str.
        ValueError: if a report is malformed, has a DOCTYPE/ENTITY, or has a
            ``time`` attribute that is not a finite non-negative number.
    """
    if isinstance(xml_reports, str):
        raise TypeError("xml_reports must be a sequence of str, not a str")
    observations: dict[str, list[tuple[str, float]]] = {}
    run_count = 0
    for xml_text in xml_reports:
        summary = parse_junit_xml(xml_text)
        durations = _case_durations(xml_text)
        for case, duration in zip(summary.cases, durations):
            observations.setdefault(case.identifier, []).append((case.status, duration))
        run_count += 1

    triaged = [_triage(identifier, obs) for identifier, obs in observations.items()]
    tests = sorted(
        (test for test in triaged if test is not None),
        key=lambda test: (-test.flakiness, -test.failed, test.identifier),
    )
    return FlakinessReport(run_count=run_count, tests=tuple(tests))


def to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON with sorted keys."""
    counts = {name: 0 for name in CLASSIFICATIONS}
    for test in report.tests:
        counts[test.classification] += 1
    payload = {
        "run_count": report.run_count,
        "classifications": counts,
        "tests": [asdict(test) for test in report.tests],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    """Make free text safe for a Markdown table cell."""
    return text.replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def to_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table, ranked like ``analyze_runs``."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Runs | Passed | Failed | Skipped "
        "| Pass rate | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_cell(test.identifier)} | {test.classification} "
            f"| {test.executed_runs} | {test.passed} | {test.failed} | {test.skipped} "
            f"| {test.pass_rate:.4f} | {test.flakiness:.4f} | {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("")
        lines.append("_No executed tests found._")
    return "\n".join(lines) + "\n"
