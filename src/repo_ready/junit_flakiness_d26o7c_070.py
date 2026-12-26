"""Aggregate JUnit XML reports from ordered CI runs and classify flaky tests.

Each run is a JUnit XML document parsed with :func:`parse_junit_xml`, so the
same DOCTYPE/ENTITY rejection applies: a document carrying a ``<!DOCTYPE>``
declaration makes the whole classification fail closed.

Per test identifier the runs are considered oldest first.  Skipped outcomes
are ignored for classification and pass rate; only passed and failed
outcomes count ("executed" runs).  A test with no executed outcome is left
out of the report.  Classes:

* ``stable_pass``  - every executed run passed.
* ``stable_fail``  - every executed run failed.
* ``newly_regressed`` - the executed runs passed up to some point and then
  failed from that point on, with exactly one pass-to-fail transition.
* ``flaky``        - any other mix of passed and failed executed runs.

``pass_rate`` is ``passed / executed`` and ``flakiness`` is the number of
outcome changes between consecutive executed runs divided by
``executed - 1`` (zero when only one run executed).  Both are exact
:class:`fractions.Fraction` values.  ``duration_p95`` is the nearest-rank
95th percentile of the ``time`` attributes (seconds) of the executed runs.

The JSON and Markdown renderings are deterministic: tests are ranked by
flakiness, then failure count, then identifier.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from repo_ready.junit_parser import FAILED, PASSED, SKIPPED, parse_junit_xml

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test identifier across ordered runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs: int
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready mapping with exact fractions as ``"n/d"`` strings."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "runs": self.runs,
            "executed": self.executed,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "pass_rate": _fraction_text(self.pass_rate),
            "flakiness": _fraction_text(self.flakiness),
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every test seen across the ordered runs."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestFlakiness, ...]

    def by_classification(self, classification: str) -> tuple[TestFlakiness, ...]:
        """Return the tests in one class, in ranked order."""
        if classification not in CLASSIFICATIONS:
            raise ValueError(f"unknown classification: {classification!r}")
        return tuple(t for t in self.tests if t.classification == classification)

    def to_json(self) -> str:
        """Render the report as deterministic, key-sorted JSON."""
        payload = {
            "run_count": self.run_count,
            "tests": [test.to_dict() for test in self.tests],
        }
        return json.dumps(payload, indent=2, sort_keys=True) + "\n"

    def to_markdown(self) -> str:
        """Render a triage table ranked by flakiness and failure count."""
        lines = [
            f"# Flaky test triage ({self.run_count} runs)",
            "",
            "| Rank | Test | Class | Executed | Passed | Failed | Pass rate "
            "| Flakiness | p95 (s) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for rank, test in enumerate(self.tests, start=1):
            lines.append(
                f"| {rank} | {_escape_cell(test.identifier)} | {test.classification} "
                f"| {test.executed} | {test.passed} | {test.failed} "
                f"| {_fraction_text(test.pass_rate)} "
                f"| {_fraction_text(test.flakiness)} | {test.duration_p95:.3f} |"
            )
        return "\n".join(lines) + "\n"


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _nearest_rank_p95(values: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile; ``0.0`` for no values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[rank - 1]


def _case_times(xml_text: str) -> list[float]:
    """Return the ``time`` attribute of each testcase, in report order.

    Must be called only on text already accepted by :func:`parse_junit_xml`,
    so the document is known to be well-formed and free of DOCTYPE.
    """
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return []
    root = ET.fromstring(text)
    times: list[float] = []
    for element in root.iter():
        if not isinstance(element.tag, str):
            continue
        if element.tag.rsplit("}", 1)[-1] != "testcase":
            continue
        raw = element.get("time")
        try:
            value = float(raw) if raw is not None else 0.0
        except ValueError:
            value = 0.0
        times.append(value if math.isfinite(value) and value >= 0 else 0.0)
    return times


@dataclass(frozen=True)
class _RunOutcome:
    """Per-run result for one identifier: its status and durations."""

    status: str
    durations: tuple[float, ...]


def _run_outcomes(xml_text: str) -> dict[str, _RunOutcome]:
    """Collapse one run into one outcome per identifier.

    A failure in any case with the identifier makes the test failed, else a
    pass in any case makes it passed, else it is skipped.
    """
    summary = parse_junit_xml(xml_text)
    times = _case_times(xml_text)
    if len(times) != len(summary.cases):  # pragma: no cover - parser invariant
        raise ValueError("internal error: testcase count mismatch")

    grouped: dict[str, tuple[set[str], list[float]]] = {}
    for case, duration in zip(summary.cases, times):
        statuses, durations = grouped.setdefault(case.identifier, (set(), []))
        statuses.add(case.status)
        durations.append(duration)

    outcomes: dict[str, _RunOutcome] = {}
    for identifier, (statuses, durations) in grouped.items():
        if FAILED in statuses:
            status = FAILED
        elif PASSED in statuses:
            status = PASSED
        else:
            status = SKIPPED
        outcomes[identifier] = _RunOutcome(status, tuple(durations))
    return outcomes


def _classify(results: Sequence[str]) -> str:
    """Classify an ordered sequence of executed results (PASSED/FAILED)."""
    transitions = sum(1 for a, b in zip(results, results[1:]) if a != b)
    if transitions == 0:
        return STABLE_PASS if results[0] == PASSED else STABLE_FAIL
    if transitions == 1 and results[0] == PASSED:
        return NEWLY_REGRESSED
    return FLAKY


def _build_test(
    identifier: str, history: Sequence[tuple[int, _RunOutcome]], run_count: int
) -> TestFlakiness:
    """Build the aggregate for one identifier from its (run index, outcome) list."""
    statuses = [outcome.status for _, outcome in history]
    executed_statuses = [status for status in statuses if status != SKIPPED]
    executed = len(executed_statuses)
    passed = executed_statuses.count(PASSED)
    failed = executed_statuses.count(FAILED)
    skipped = statuses.count(SKIPPED)

    transitions = sum(
        1 for a, b in zip(executed_statuses, executed_statuses[1:]) if a != b
    )
    flakiness = Fraction(transitions, executed - 1) if executed > 1 else Fraction(0)
    durations = [d for _, outcome in history if outcome.status != SKIPPED
                 for d in outcome.durations]
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(executed_statuses),
        runs=run_count,
        executed=executed,
        passed=passed,
        failed=failed,
        skipped=skipped,
        pass_rate=Fraction(passed, executed),
        flakiness=flakiness,
        duration_p95=_nearest_rank_p95(durations),
    )


def analyze_runs(xml_reports: Sequence[str]) -> FlakinessReport:
    """Classify every test across ordered JUnit XML reports (oldest first).

    Each element of ``xml_reports`` is one CI run.  Tests that were only
    skipped, or never seen, are left out of the report.

    Raises:
        TypeError: if ``xml_reports`` is a string or not a sequence of strings.
        ValueError: if no runs are given, or a report is malformed or contains
            a DOCTYPE declaration (see :func:`parse_junit_xml`).
    """
    if isinstance(xml_reports, (str, bytes)) or not isinstance(xml_reports, Sequence):
        raise TypeError("xml_reports must be a sequence of str")
    if any(not isinstance(report, str) for report in xml_reports):
        raise TypeError("every run must be a str")
    if len(xml_reports) == 0:
        raise ValueError("at least one run is required")

    histories: dict[str, list[tuple[int, _RunOutcome]]] = {}
    for index, report in enumerate(xml_reports):
        for identifier, outcome in _run_outcomes(report).items():
            histories.setdefault(identifier, []).append((index, outcome))

    tests = [
        _build_test(identifier, history, len(xml_reports))
        for identifier, history in histories.items()
        if any(outcome.status != SKIPPED for _, outcome in history)
    ]
    tests.sort(key=lambda t: (-t.flakiness, -t.failed, t.identifier))
    return FlakinessReport(run_count=len(xml_reports), tests=tuple(tests))
