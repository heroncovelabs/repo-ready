"""Classify test flakiness across ordered JUnit XML CI runs.

``analyze_junit_runs`` takes JUnit XML reports ordered oldest first and
assigns every executed test one classification:

- ``stable_pass``: passed in every run where it executed;
- ``stable_fail``: failed in every run where it executed;
- ``newly_regressed``: passed in every earlier run and failed in the latest;
- ``flaky``: any other mix of passes and failures.

Skipped outcomes are ignored for classification and pass rates.  A test that
was only ever skipped has no executed outcome and is left out of the report.

Each report is ranked by flakiness, then failure count, then identifier, and
can be rendered as deterministic sorted JSON or a Markdown triage table.
XML is parsed by :func:`repo_ready.junit_parser.parse_junit_xml`, which rejects
DOCTYPE/ENTITY payloads before any parsing takes place.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass

from repo_ready.junit_parser import FAILED, PASSED, SKIPPED, parse_junit_xml

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_KNOWN_STATUSES = frozenset({PASSED, FAILED, SKIPPED})


@dataclass(frozen=True)
class TestHistory:
    """Aggregated outcomes of one test across all analysed runs.

    ``executed_runs`` counts runs where the test passed or failed.
    ``pass_rate`` is ``passed / executed_runs`` rounded to four places.
    ``flakiness`` is the share of consecutive executed runs whose outcome
    changed, rounded to four places.  ``duration_p95`` is the nearest-rank
    95th percentile of the recorded ``time`` attributes, or ``None``.
    """

    identifier: str
    classification: str
    executed_runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flakiness: float
    duration_p95: float | None

    def to_dict(self) -> dict[str, object]:
        """Return a plain dictionary suitable for JSON output."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "executed_runs": self.executed_runs,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "pass_rate": self.pass_rate,
            "flakiness": self.flakiness,
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Result of analysing a sequence of CI runs."""

    runs: int
    tests: tuple[TestHistory, ...]


def classify_outcomes(outcomes: Sequence[str]) -> str | None:
    """Classify an ordered (oldest first) sequence of run outcomes.

    Skipped outcomes are ignored.  Returns ``None`` when no outcome executed.

    Raises:
        ValueError: if an outcome is not ``passed``, ``failed`` or ``skipped``.
    """
    for outcome in outcomes:
        if outcome not in _KNOWN_STATUSES:
            raise ValueError(f"unknown outcome: {outcome!r}")
    executed = [outcome for outcome in outcomes if outcome != SKIPPED]
    if not executed:
        return None
    if all(outcome == PASSED for outcome in executed):
        return STABLE_PASS
    if all(outcome == FAILED for outcome in executed):
        return STABLE_FAIL
    if executed[-1] == FAILED and all(o == PASSED for o in executed[:-1]):
        return NEWLY_REGRESSED
    return FLAKY


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_time(raw: str | None) -> float | None:
    """Convert a ``time`` attribute to seconds, or ``None`` when absent."""
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("testcase time attribute must be a finite non-negative number")
    return value


def _run_cases(xml_text: str) -> list[tuple[str, str, float | None]]:
    """Return ``(identifier, status, duration)`` for each case in one run."""
    summary = parse_junit_xml(xml_text)  # validates and rejects DOCTYPE/ENTITY
    if not summary.cases:
        return []
    root = ET.fromstring(xml_text.lstrip(_BOM))
    times = [
        _parse_time(element.get("time"))
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    ]
    return [
        (case.identifier, case.status, duration)
        for case, duration in zip(summary.cases, times)
    ]


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) in integers
    return ordered[rank - 1]


def _combine(statuses: Sequence[str]) -> str:
    """Collapse duplicate identifiers within one run: fail > pass > skip."""
    if FAILED in statuses:
        return FAILED
    if PASSED in statuses:
        return PASSED
    return SKIPPED


def _history(
    identifier: str,
    statuses: Sequence[str],
    durations: Sequence[float],
) -> TestHistory | None:
    """Build the history for one test, or ``None`` if it never executed."""
    executed = [status for status in statuses if status != SKIPPED]
    classification = classify_outcomes(statuses)
    if classification is None:
        return None
    passed = executed.count(PASSED)
    failed = executed.count(FAILED)
    transitions = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
    flakiness = round(transitions / (len(executed) - 1), 4) if len(executed) > 1 else 0.0
    return TestHistory(
        identifier=identifier,
        classification=classification,
        executed_runs=len(executed),
        passed=passed,
        failed=failed,
        skipped=statuses.count(SKIPPED),
        pass_rate=round(passed / len(executed), 4),
        flakiness=flakiness,
        duration_p95=_p95(durations),
    )


def analyze_junit_runs(xml_runs: Sequence[str]) -> FlakinessReport:
    """Analyse JUnit XML reports ordered oldest first.

    Empty suites contribute a run with no outcomes.  An empty sequence of runs
    yields an empty report.

    Raises:
        TypeError: if ``xml_runs`` is a str or contains non-str items.
        ValueError: if any report is malformed, carries a DOCTYPE, or has an
            invalid ``time`` attribute.
    """
    if isinstance(xml_runs, str):
        raise TypeError("xml_runs must be a sequence of XML strings, not a str")
    statuses_by_test: dict[str, list[str]] = {}
    durations_by_test: dict[str, list[float]] = {}
    for xml_text in xml_runs:
        if not isinstance(xml_text, str):
            raise TypeError("every JUnit run must be a str")
        grouped: dict[str, list[str]] = {}
        for identifier, status, duration in _run_cases(xml_text):
            grouped.setdefault(identifier, []).append(status)
            if duration is not None:
                durations_by_test.setdefault(identifier, []).append(duration)
        for identifier, statuses in grouped.items():
            statuses_by_test.setdefault(identifier, []).append(_combine(statuses))

    histories = []
    for identifier, statuses in statuses_by_test.items():
        history = _history(identifier, statuses, durations_by_test.get(identifier, []))
        if history is not None:
            histories.append(history)
    histories.sort(key=lambda h: (-h.flakiness, -h.failed, h.identifier))
    return FlakinessReport(runs=len(xml_runs), tests=tuple(histories))


def to_json(report: FlakinessReport) -> str:
    """Render the report as JSON with sorted keys and ranked test order."""
    payload = {
        "runs": report.runs,
        "tests": [history.to_dict() for history in report.tests],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table, ranked by flakiness."""
    lines = [
        "# JUnit flakiness triage",
        "",
        f"Runs analysed: {report.runs}",
        "",
    ]
    if not report.tests:
        lines.append("_No executed tests found._")
        return "\n".join(lines) + "\n"
    lines += [
        "| Rank | Test | Classification | Executed | Passed | Failed | Skipped "
        "| Pass rate | Flakiness | p95 (s) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for rank, history in enumerate(report.tests, start=1):
        p95 = "-" if history.duration_p95 is None else f"{history.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_cell(history.identifier)} | {history.classification} "
            f"| {history.executed_runs} | {history.passed} | {history.failed} "
            f"| {history.skipped} | {history.pass_rate:.4f} "
            f"| {history.flakiness:.4f} | {p95} |"
        )
    return "\n".join(lines) + "\n"
