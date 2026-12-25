"""Classify tests across ordered CI runs from JUnit XML reports.

``analyze_runs`` takes the JUnit XML documents of several CI runs, oldest
first, and classifies every test that executed at least once:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: passed in one or more earlier runs, then failed in
  every later executed run;
- ``flaky``: any other mix of passes and failures.

Skipped runs are not executed: they do not count towards the pass rate or the
transitions, and a test skipped in every run is left out of the report.
Each document is parsed with :func:`repo_ready.junit_parser.parse_junit_xml`,
so DOCTYPE/ENTITY payloads are rejected before any parsing happens.

``FlakinessReport.to_json`` and ``FlakinessReport.to_markdown`` emit tests
ranked by flakiness (flip rate), then failure count, then identifier, so the
output is deterministic for the same input.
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
class TestFlakiness:
    """Aggregated outcome history of one test across ordered runs.

    ``runs`` counts executed runs (passed or failed); ``skipped`` counts the
    runs in which the test was skipped.  ``pass_rate`` is ``passed / runs``
    and ``flip_rate`` is the number of status changes between consecutive
    executed runs divided by ``runs - 1`` (0.0 for a single run).
    ``duration_p95`` is the nearest-rank 95th percentile, in seconds, of the
    durations of the executed cases.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flip_rate: float
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "runs": self.runs,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "pass_rate": self.pass_rate,
            "flip_rate": self.flip_rate,
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of every executed test across all runs."""

    __test__ = False  # not a pytest test class

    runs: int
    tests: tuple[TestFlakiness, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "runs": self.runs,
            "tests": [test.to_dict() for test in self.tests],
        }

    def to_json(self) -> str:
        """Return the report as JSON with sorted keys."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)

    def to_markdown(self) -> str:
        """Return the report as a Markdown triage table."""
        lines = [
            f"# Flakiness triage ({self.runs} runs)",
            "",
            "| Rank | Test | Classification | Runs | Passed | Failed | Skipped "
            "| Pass rate | Flip rate | Duration p95 (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rank, test in enumerate(self.tests, start=1):
            name = test.identifier.replace("|", "\\|")
            lines.append(
                f"| {rank} | {name} | {test.classification} | {test.runs} "
                f"| {test.passed} | {test.failed} | {test.skipped} "
                f"| {test.pass_rate:.4f} | {test.flip_rate:.4f} "
                f"| {test.duration_p95:.3f} |"
            )
        return "\n".join(lines) + "\n"


def _testcase_durations(xml_text: str) -> list[float]:
    """Return the ``time`` of every ``<testcase>`` in report order.

    Must be called only on text already accepted by ``parse_junit_xml``.
    """
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return []
    root = ET.fromstring(text)
    durations: list[float] = []
    for element in root.iter():
        if not isinstance(element.tag, str):
            continue
        if element.tag.rsplit("}", 1)[-1] != "testcase":
            continue
        raw = (element.get("time") or "").strip()
        if not raw:
            durations.append(0.0)
            continue
        try:
            value = float(raw)
        except ValueError:
            raise ValueError("invalid testcase time attribute") from None
        if not math.isfinite(value) or value < 0:
            raise ValueError("invalid testcase time attribute")
        durations.append(value)
    return durations


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; 0.0 for no values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n), in integers
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed statuses, oldest first."""
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    first_failure = statuses.index(FAILED)
    if all(status == PASSED for status in statuses[:first_failure]) and all(
        status == FAILED for status in statuses[first_failure:]
    ):
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(xml_documents: Sequence[str]) -> FlakinessReport:
    """Classify tests across JUnit XML documents given oldest run first.

    A test appearing several times in one run is failed if any occurrence
    failed, otherwise passed if any occurrence passed, otherwise skipped.

    Raises:
        TypeError: if ``xml_documents`` is not a sequence of strings.
        ValueError: if a document has a DOCTYPE, is malformed XML, or has an
            invalid ``time`` attribute on a ``<testcase>``.
    """
    if isinstance(xml_documents, (str, bytes)) or not isinstance(
        xml_documents, Sequence
    ):
        raise TypeError("xml_documents must be a sequence of str")

    statuses: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    skipped: dict[str, int] = {}

    for document in xml_documents:
        if not isinstance(document, str):
            raise TypeError("xml_documents must be a sequence of str")
        summary = parse_junit_xml(document)
        times = _testcase_durations(document)
        run_status: dict[str, str] = {}
        run_durations: dict[str, list[float]] = {}
        for case, duration in zip(summary.cases, times):
            current = run_status.get(case.identifier)
            if current is None or case.status == FAILED or (
                case.status == PASSED and current == SKIPPED
            ):
                run_status[case.identifier] = case.status
            if case.status != SKIPPED:
                run_durations.setdefault(case.identifier, []).append(duration)
        for identifier, status in run_status.items():
            if status == SKIPPED:
                skipped[identifier] = skipped.get(identifier, 0) + 1
                continue
            statuses.setdefault(identifier, []).append(status)
            durations.setdefault(identifier, []).extend(run_durations[identifier])

    tests: list[TestFlakiness] = []
    for identifier, history in statuses.items():
        executed = len(history)
        passed = history.count(PASSED)
        failed = executed - passed
        flips = sum(1 for a, b in zip(history, history[1:]) if a != b)
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(history),
                runs=executed,
                passed=passed,
                failed=failed,
                skipped=skipped.get(identifier, 0),
                pass_rate=passed / executed,
                flip_rate=flips / (executed - 1) if executed > 1 else 0.0,
                duration_p95=_p95(durations[identifier]),
            )
        )

    tests.sort(key=lambda t: (-t.flip_rate, -t.failed, t.identifier))
    return FlakinessReport(runs=len(xml_documents), tests=tuple(tests))
