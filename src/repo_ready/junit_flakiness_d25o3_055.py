"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML report.  Runs are supplied in chronological order;
the parser in :mod:`repo_ready.junit_parser` is reused for the per-run
outcomes, so DOCTYPE/ENTITY payloads are rejected fail-closed before any
element is parsed.

Classification of one test identifier across the ordered runs it appears in:

* ``stable_pass``: it ran at least once and never failed.
* ``stable_fail``: it ran at least once and failed in every run it ran in.
* ``flaky``: it both passed and failed across the runs.
* ``newly_regressed``: it passed in every earlier run it appeared in and
  failed in the most recent run it appeared in.

Skipped runs are not counted towards pass rates.  A test whose every
appearance was skipped is classified ``stable_pass`` only if it has at least
one passed run; otherwise it is reported with ``runs`` counting only executed
runs and classification ``stable_pass`` is NOT assigned (it is reported as
``skipped_only``).  Pass rate is ``passed / (passed + failed)`` rounded to
six decimal places, or ``None`` when the test never executed.  Duration p95
uses the nearest-rank method over the durations of executed runs.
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
SKIPPED_ONLY = "skipped_only"

CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED, SKIPPED_ONLY)

_PASS_RATE_PLACES = 6


@dataclass(frozen=True)
class RunReport:
    """One CI run: an ordered label plus its JUnit XML text."""

    __test__ = False  # not a pytest test class

    label: str
    junit_xml: str


@dataclass(frozen=True)
class TestHistory:
    """Aggregated outcome history for one test identifier.

    ``pass_rate`` is ``None`` when the test never executed (only skipped).
    ``duration_p95`` is ``None`` when no executed run recorded a duration.
    ``runs`` is the number of runs the test appeared in (including skips).
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float | None
    duration_p95: float | None
    failure_count: int


def _validate_runs(runs: Sequence[RunReport]) -> tuple[RunReport, ...]:
    """Check run inputs and return them as an immutable tuple."""
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of RunReport")
    ordered = tuple(runs)
    if not ordered:
        raise ValueError("at least one run is required")
    for run in ordered:
        if not isinstance(run, RunReport):
            raise TypeError("every run must be a RunReport")
        if not isinstance(run.label, str) or not run.label.strip():
            raise ValueError("run label must be a non-empty string")
        if not isinstance(run.junit_xml, str):
            raise TypeError("run junit_xml must be a str")
    return ordered


def _junit_durations(xml_text: str) -> dict[str, list[float]]:
    """Map each test identifier to the ``time`` values of its testcase elements.

    Mirrors the identifier rules of :mod:`repo_ready.junit_parser` so the
    durations line up with the parsed outcomes.  Only well-formed numeric
    ``time`` attributes are kept.
    """
    text = xml_text.lstrip("\N{ZERO WIDTH NO-BREAK SPACE}")
    durations: dict[str, list[float]] = {}
    if not text.strip():  # empty reports have no testcase elements
        return durations
    root = ET.fromstring(text)
    for element in root.iter():
        tag = element.tag if isinstance(element.tag, str) else ""
        if tag.rsplit("}", 1)[-1] != "testcase":
            continue
        name = (element.get("name") or "").strip()
        classname = (element.get("classname") or "").strip()
        identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"
        raw = element.get("time")
        if raw is None:
            continue
        try:
            value = float(raw)
        except ValueError:
            continue
        if math.isfinite(value) and value >= 0:
            durations.setdefault(identifier, []).append(value)
    return durations


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify an ordered sequence of executed outcomes (passed/failed).

    ``outcomes`` must be non-empty and contain only PASSED or FAILED.
    """
    if all(status == PASSED for status in outcomes):
        return STABLE_PASS
    if all(status == FAILED for status in outcomes):
        return STABLE_FAIL
    if outcomes[-1] == FAILED and all(status == PASSED for status in outcomes[:-1]):
        return NEWLY_REGRESSED
    return FLAKY


def aggregate_runs(runs: Sequence[RunReport]) -> tuple[TestHistory, ...]:
    """Aggregate ordered CI runs into one :class:`TestHistory` per test.

    Results are sorted by descending flakiness, then descending failure count,
    then identifier, so the output is deterministic.  See the module docstring
    for the classification rules.

    Raises:
        TypeError: for a non-sequence ``runs`` or a non-RunReport item, or a
            non-string ``junit_xml``.
        ValueError: for empty ``runs``, an empty label, or a report that is
            malformed or contains a DOCTYPE.
    """
    ordered = _validate_runs(runs)

    # identifier -> list of (status, duration-or-None) in run order
    history: dict[str, list[tuple[str, float | None]]] = {}
    for run in ordered:
        summary = parse_junit_xml(run.junit_xml)
        durations = _junit_durations(run.junit_xml)
        seen_in_run: dict[str, int] = {}
        for case in summary.cases:
            index = seen_in_run.get(case.identifier, 0)
            seen_in_run[case.identifier] = index + 1
            times = durations.get(case.identifier, [])
            duration = times[index] if index < len(times) else None
            history.setdefault(case.identifier, []).append((case.status, duration))

    results = [_history_for(identifier, entries) for identifier, entries in history.items()]
    results.sort(key=lambda item: (-_flakiness(item), -item.failure_count, item.identifier))
    return tuple(results)


def _history_for(identifier: str, entries: Sequence[tuple[str, float | None]]) -> TestHistory:
    """Build the :class:`TestHistory` for one identifier."""
    executed = [(status, dur) for status, dur in entries if status != SKIPPED]
    passed = sum(1 for status, _ in entries if status == PASSED)
    failed = sum(1 for status, _ in entries if status == FAILED)
    skipped = sum(1 for status, _ in entries if status == SKIPPED)
    if executed:
        classification = _classify([status for status, _ in executed])
        pass_rate = round(passed / (passed + failed), _PASS_RATE_PLACES)
    else:
        classification = SKIPPED_ONLY
        pass_rate = None
    durations = [dur for _, dur in executed if dur is not None]
    return TestHistory(
        identifier=identifier,
        classification=classification,
        runs=len(entries),
        passed=passed,
        failed=failed,
        skipped=skipped,
        pass_rate=pass_rate,
        duration_p95=_p95(durations),
        failure_count=failed,
    )


def _flakiness(item: TestHistory) -> float:
    """Flakiness score: 0 for non-flaky tests, otherwise the minimum of the
    pass and fail shares, so 50/50 tests score highest."""
    if item.pass_rate is None or item.classification != FLAKY:
        return 0.0
    return min(item.pass_rate, 1.0 - item.pass_rate)


def _history_dict(item: TestHistory) -> dict[str, object]:
    """Return a JSON-ready mapping with a fixed key set."""
    return {
        "identifier": item.identifier,
        "classification": item.classification,
        "runs": item.runs,
        "passed": item.passed,
        "failed": item.failed,
        "skipped": item.skipped,
        "pass_rate": item.pass_rate,
        "duration_p95": item.duration_p95,
        "failure_count": item.failure_count,
    }


def render_json(histories: Sequence[TestHistory]) -> str:
    """Render histories as deterministic JSON (sorted keys, input order kept).

    Raises:
        TypeError: if ``histories`` is a string or contains a non-TestHistory.
    """
    if isinstance(histories, (str, bytes)) or not isinstance(histories, Sequence):
        raise TypeError("histories must be a sequence of TestHistory")
    if not all(isinstance(item, TestHistory) for item in histories):
        raise TypeError("histories must contain only TestHistory items")
    payload = {
        "count": len(histories),
        "tests": [_history_dict(item) for item in histories],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _cell(value: object) -> str:
    """Format one Markdown table cell; ``None`` renders as a dash."""
    if value is None:
        return "-"
    text = f"{value:.6f}" if isinstance(value, float) else str(value)
    return text.replace("|", "\\|")


def render_markdown(histories: Sequence[TestHistory]) -> str:
    """Render histories as a Markdown triage table.

    Input order is preserved, so pass the output of :func:`aggregate_runs`
    to get the ranking by flakiness and failure count.

    Raises:
        TypeError: if ``histories`` is a string or contains a non-TestHistory.
    """
    if isinstance(histories, (str, bytes)) or not isinstance(histories, Sequence):
        raise TypeError("histories must be a sequence of TestHistory")
    if not all(isinstance(item, TestHistory) for item in histories):
        raise TypeError("histories must contain only TestHistory items")
    lines = [
        "| Rank | Test | Classification | Runs | Failures | Pass rate | Duration p95 |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, item in enumerate(histories, start=1):
        lines.append(
            "| "
            + " | ".join(
                _cell(value)
                for value in (
                    rank,
                    item.identifier,
                    item.classification,
                    item.runs,
                    item.failure_count,
                    item.pass_rate,
                    item.duration_p95,
                )
            )
            + " |"
        )
    return "\n".join(lines) + "\n"
