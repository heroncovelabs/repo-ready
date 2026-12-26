"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML report.  :func:`parse_junit_run` turns one report
into per-test outcomes (reusing :mod:`repo_ready.junit_parser` for the XML
handling, which rejects DOCTYPE/ENTITY payloads before parsing).  Runs are
then supplied in chronological order to :func:`classify_runs`, which assigns
every test one of four classes:

``stable_pass``
    Executed at least once and never failed (skips do not count as runs).
``stable_fail``
    Executed at least once and failed in every execution.
``flaky``
    Both passed and failed across the executed runs.
``newly_regressed``
    Passed in every earlier executed run, but failed in the most recent one
    that executed it.  A test that has never passed (e.g. it fails from its
    first execution) is ``stable_fail``, not regressed.

Tests that were only ever skipped have ``executed_runs == 0`` and the
classification ``not_run``; they are excluded from the Markdown ranking.

Pass rates are exact :class:`fractions.Fraction` values
(passes / executed runs).  Duration p95 uses the nearest-rank method on the
sorted durations of the executions of that test.

Output is deterministic: tests are sorted by identifier, JSON uses sorted
keys, and the Markdown triage table is ranked by flakiness (descending),
then failure count (descending), then identifier.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from repo_ready.junit_parser import FAILED, PASSED, SKIPPED, parse_junit_xml
import xml.etree.ElementTree as ET

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
NOT_RUN = "not_run"

CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED, NOT_RUN)


@dataclass(frozen=True)
class TestExecution:
    """One execution of one test within one run.

    ``status`` is ``passed``, ``failed`` or ``skipped``; ``duration`` is the
    ``time`` attribute of the testcase in seconds (``0.0`` when absent).
    """

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float = 0.0


@dataclass(frozen=True)
class RunResult:
    """All test executions parsed from one CI run, in report order."""

    __test__ = False  # not a pytest test class

    label: str
    executions: tuple[TestExecution, ...]


@dataclass(frozen=True)
class TestHistory:
    """Aggregated multi-run history and classification for one test.

    ``pass_rate`` is a :class:`fractions.Fraction` (passes / executed runs),
    or ``None`` when the test was never executed.  ``duration_p95`` is the
    nearest-rank 95th percentile of its execution durations in seconds, or
    ``None`` when it was never executed.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs_seen: int
    executed_runs: int
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction | None
    duration_p95: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every test seen across the ordered runs."""

    __test__ = False  # not a pytest test class

    run_labels: tuple[str, ...]
    tests: tuple[TestHistory, ...]

    def counts(self) -> dict[str, int]:
        """Number of tests in each classification (all keys always present)."""
        result = {name: 0 for name in CLASSIFICATIONS}
        for test in self.tests:
            result[test.classification] += 1
        return result


def _duration(testcase: ET.Element) -> float:
    """Return the ``time`` attribute of a testcase in seconds (``0.0`` if absent)."""
    raw = (testcase.get("time") or "").strip()
    if not raw:
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("testcase time attribute is not a number") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("testcase time attribute must be a finite non-negative number")
    return value


def parse_junit_run(label: str, xml_text: str) -> RunResult:
    """Parse one JUnit XML report into a :class:`RunResult`.

    The XML is validated by :func:`repo_ready.junit_parser.parse_junit_xml`,
    so DOCTYPE/ENTITY payloads are rejected and malformed XML raises
    :class:`ValueError`.  Executions are returned in report order.

    Raises:
        TypeError: if ``label`` or ``xml_text`` is not a string.
        ValueError: if ``label`` is empty, the XML is rejected, or a
            ``time`` attribute is not a finite non-negative number.
    """
    if not isinstance(label, str):
        raise TypeError("label must be a str")
    if not label.strip():
        raise ValueError("label must be a non-empty string")
    summary = parse_junit_xml(xml_text)

    # parse_junit_xml already validated the document; re-walk the testcase
    # elements to read their time attributes in the same report order.
    root = ET.fromstring(xml_text.lstrip("\N{ZERO WIDTH NO-BREAK SPACE}")) if xml_text.strip() else None
    durations: list[float] = []
    if root is not None:
        for element in root.iter():
            if isinstance(element.tag, str) and element.tag.rsplit("}", 1)[-1] == "testcase":
                durations.append(_duration(element))

    executions = tuple(
        TestExecution(identifier=case.identifier, status=case.status, duration=durations[index])
        for index, case in enumerate(summary.cases)
    )
    return RunResult(label=label.strip(), executions=executions)


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile: the value at rank ceil(0.95 * n)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[max(rank, 1) - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify a test from its executed statuses in chronological order.

    ``statuses`` contains only ``passed``/``failed`` entries (skips removed).
    """
    if not statuses:
        return NOT_RUN
    passes = statuses.count(PASSED)
    if passes == len(statuses):
        return STABLE_PASS
    if passes == 0:
        return STABLE_FAIL
    if statuses[-1] == FAILED and all(status == PASSED for status in statuses[:-1]):
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Iterable[RunResult]) -> FlakinessReport:
    """Aggregate ordered CI runs and classify every test seen in them.

    ``runs`` must be in chronological order (earliest first).  Skipped
    executions are ignored for classification and pass rates.

    Raises:
        TypeError: if an element of ``runs`` is not a :class:`RunResult`.
        ValueError: if ``runs`` is empty or contains duplicate labels.
    """
    ordered_runs = list(runs)
    if not ordered_runs:
        raise ValueError("at least one run is required")
    for run in ordered_runs:
        if not isinstance(run, RunResult):
            raise TypeError("runs must contain RunResult instances")
    labels = [run.label for run in ordered_runs]
    if len(set(labels)) != len(labels):
        raise ValueError("run labels must be unique")

    statuses: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    runs_seen: dict[str, int] = {}
    skips: dict[str, int] = {}
    for run in ordered_runs:
        seen_this_run: set[str] = set()
        for execution in run.executions:
            ident = execution.identifier
            statuses.setdefault(ident, [])
            durations.setdefault(ident, [])
            skips.setdefault(ident, 0)
            if ident not in seen_this_run:
                runs_seen[ident] = runs_seen.get(ident, 0) + 1
                seen_this_run.add(ident)
            if execution.status == SKIPPED:
                skips[ident] += 1
            else:
                # Only real executions contribute to pass rate and duration p95.
                statuses[ident].append(execution.status)
                durations[ident].append(execution.duration)
    # runs_seen counts each test once per run, including runs where only skipped.
    # Tests seen only via skips still appear with executed_runs == 0.

    histories: list[TestHistory] = []
    for ident in sorted(statuses):
        history_statuses = statuses[ident]
        executed = len(history_statuses)
        passes = history_statuses.count(PASSED)
        failures = executed - passes
        histories.append(
            TestHistory(
                identifier=ident,
                classification=_classify(history_statuses),
                runs_seen=runs_seen[ident],
                executed_runs=executed,
                passes=passes,
                failures=failures,
                skips=skips[ident],
                pass_rate=Fraction(passes, executed) if executed else None,
                duration_p95=_p95(durations[ident]),
            )
        )
    return FlakinessReport(run_labels=tuple(labels), tests=tuple(histories))


def _history_dict(test: TestHistory) -> dict[str, Any]:
    """JSON-ready dict for one test; rates are rendered as ``"p/q"`` strings."""
    return {
        "identifier": test.identifier,
        "classification": test.classification,
        "runs_seen": test.runs_seen,
        "executed_runs": test.executed_runs,
        "passes": test.passes,
        "failures": test.failures,
        "skips": test.skips,
        "pass_rate": (
            f"{test.pass_rate.numerator}/{test.pass_rate.denominator}"
            if test.pass_rate is not None
            else None
        ),
        "duration_p95": test.duration_p95,
    }


def report_to_json(report: FlakinessReport) -> str:
    """Serialise a report to deterministic JSON (sorted keys, sorted tests).

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    if not isinstance(report, FlakinessReport):
        raise TypeError("report must be a FlakinessReport")
    payload = {
        "run_labels": list(report.run_labels),
        "counts": report.counts(),
        "tests": [_history_dict(test) for test in report.tests],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _triage_key(test: TestHistory) -> tuple[Any, ...]:
    """Rank by flakiness (descending), then failure count (descending), then name."""
    # Flakiness peaks at a 50% pass rate: min(pass, fail) fraction, so
    # stable tests (0 or 1) rank last.
    rate = test.pass_rate if test.pass_rate is not None else Fraction(0)
    flakiness = min(rate, 1 - rate)
    return (-flakiness, -test.failures, test.identifier)


def report_to_markdown(report: FlakinessReport) -> str:
    """Render the ranked triage table (excluding ``not_run`` tests) as Markdown.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    if not isinstance(report, FlakinessReport):
        raise TypeError("report must be a FlakinessReport")
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | p95 (s) |",
        "| ---: | --- | --- | --- | ---: | ---: |",
    ]
    ranked = sorted(
        (test for test in report.tests if test.executed_runs),
        key=_triage_key,
    )
    for rank, test in enumerate(ranked, start=1):
        p95 = "" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        rate = f"{test.passes}/{test.executed_runs}"
        lines.append(
            f"| {rank} | {test.identifier} | {test.classification} | {rate} | "
            f"{test.failures} | {p95} |"
        )
    return "\n".join(lines) + "\n"
