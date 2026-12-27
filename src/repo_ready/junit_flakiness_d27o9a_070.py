"""Classify tests across ordered CI runs as stable, flaky or newly regressed.

``analyze_runs`` takes JUnit XML reports in CI order (oldest first).  Each
report is validated and parsed by :func:`repo_ready.junit_parser.parse_junit_xml`,
so DOCTYPE/ENTITY payloads are rejected fail-closed.  Tests that never ran
(only skipped) are listed separately and not classified.

For every classified test the module records the pass rate over executed runs,
the failure count, a flakiness score (status transitions divided by the number
of transitions possible) and the nearest-rank p95 of its durations.

Categories:

- ``stable_pass``: executed and always passed;
- ``stable_fail``: executed and always failed;
- ``newly_regressed``: passed in earlier runs, then failed in every later run;
- ``flaky``: any other mix of passes and failures.

``to_json`` and ``to_markdown`` render the report deterministically, with tests
ranked by flakiness, then failure count, then identifier.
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


@dataclass(frozen=True)
class TestHistory:
    """Aggregated history of one test across all analysed runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    category: str
    runs: int  # runs in which the test appeared, including skipped ones
    passed: int
    failed: int
    skipped: int
    pass_rate: float  # passed / (passed + failed)
    flakiness: float  # status transitions / possible transitions, 0.0 to 1.0
    duration_p95: float  # nearest-rank p95 of durations of executed runs


@dataclass(frozen=True)
class FlakinessReport:
    """Classified tests ranked by flakiness and failure count."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestHistory, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _testcase_times(xml_text: str) -> list[float]:
    """Return the ``time`` of every testcase, in document order.

    Must be called only on text already accepted by ``parse_junit_xml``.
    """
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return []
    root = ET.fromstring(text)
    times: list[float] = []
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        raw = element.get("time")
        if raw is None or not raw.strip():
            times.append(0.0)
            continue
        try:
            seconds = float(raw)
        except ValueError:
            raise ValueError("invalid testcase time attribute") from None
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("testcase time must be a finite, non-negative number")
        times.append(seconds)
    return times


def _run_outcomes(xml_text: str) -> dict[str, tuple[str, float]]:
    """Map each test identifier in one run to (status, total duration).

    Repeated identifiers within a run are merged: failed if any copy failed,
    otherwise passed if any copy passed, otherwise skipped.
    """
    summary = parse_junit_xml(xml_text)
    times = _testcase_times(xml_text)
    grouped: dict[str, list[tuple[str, float]]] = {}
    for case, seconds in zip(summary.cases, times, strict=True):
        grouped.setdefault(case.identifier, []).append((case.status, seconds))

    outcomes: dict[str, tuple[str, float]] = {}
    for identifier, entries in grouped.items():
        statuses = {status for status, _ in entries}
        if FAILED in statuses:
            status = FAILED
        elif PASSED in statuses:
            status = PASSED
        else:
            status = SKIPPED
        outcomes[identifier] = (status, sum(seconds for _, seconds in entries))
    return outcomes


def _category(statuses: Sequence[str]) -> str:
    """Classify the executed (passed/failed) outcomes of one test, in order."""
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    first_failure = statuses.index(FAILED)
    if all(status == FAILED for status in statuses[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile: an observed value, never interpolated."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n), exact in integers
    return ordered[rank - 1]


def analyze_runs(runs: Sequence[str]) -> FlakinessReport:
    """Analyse JUnit XML reports given in CI order (oldest first).

    Empty input or empty suites yield an empty report.

    Raises:
        TypeError: if a run is not a string.
        ValueError: if a run has a DOCTYPE, is not well-formed XML, or has an
            invalid ``time`` attribute.
    """
    histories: dict[str, list[tuple[str, float]]] = {}
    run_count = 0
    for xml_text in runs:
        run_count += 1
        for identifier, outcome in _run_outcomes(xml_text).items():
            histories.setdefault(identifier, []).append(outcome)

    classified: list[TestHistory] = []
    skipped_only: list[str] = []
    for identifier in sorted(histories):
        sequence = histories[identifier]
        executed = [(status, seconds) for status, seconds in sequence if status != SKIPPED]
        if not executed:
            skipped_only.append(identifier)
            continue
        statuses = [status for status, _ in executed]
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        transitions = sum(a != b for a, b in zip(statuses, statuses[1:]))
        flakiness = transitions / (len(statuses) - 1) if len(statuses) > 1 else 0.0
        classified.append(
            TestHistory(
                identifier=identifier,
                category=_category(statuses),
                runs=len(sequence),
                passed=passed,
                failed=failed,
                skipped=len(sequence) - len(executed),
                pass_rate=passed / (passed + failed),
                flakiness=flakiness,
                duration_p95=_p95([seconds for _, seconds in executed]),
            )
        )

    classified.sort(key=lambda test: (-test.flakiness, -test.failed, test.identifier))
    return FlakinessReport(
        run_count=run_count,
        tests=tuple(classified),
        skipped_only=tuple(skipped_only),
    )


def to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON (sorted keys, tests ranked)."""
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "category": test.category,
                "duration_p95": test.duration_p95,
                "failed": test.failed,
                "flakiness": test.flakiness,
                "identifier": test.identifier,
                "pass_rate": test.pass_rate,
                "passed": test.passed,
                "runs": test.runs,
                "skipped": test.skipped,
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render a triage table ranked by flakiness, then failure count."""
    lines = [
        "# Flakiness triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
    ]
    if not report.tests:
        lines.append("_No classified tests._")
    else:
        lines += [
            "| Rank | Test | Category | Pass rate | Flakiness | Failed | Skipped | p95 (s) |",
            "|---:|---|---|---:|---:|---:|---:|---:|",
        ]
        for rank, test in enumerate(report.tests, start=1):
            lines.append(
                f"| {rank} | {_cell(test.identifier)} | {test.category} "
                f"| {test.pass_rate:.4f} | {test.flakiness:.4f} | {test.failed} "
                f"| {test.skipped} | {test.duration_p95:.3f} |"
            )
    if report.skipped_only:
        lines += ["", "## Skipped only", ""]
        lines += [f"- {_cell(identifier)}" for identifier in report.skipped_only]
    return "\n".join(lines) + "\n"
