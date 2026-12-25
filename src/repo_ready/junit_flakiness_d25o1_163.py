"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML report.  Runs are supplied in chronological order;
the parser in :mod:`repo_ready.junit_parser` is reused for each report, so
DOCTYPE/ENTITY payloads are rejected fail-closed and no failure text is kept.

Per test identifier the outcomes across runs are classified as:

``stable_pass``
    every observed run passed (skipped runs are ignored for this decision).
``stable_fail``
    every observed run failed.
``newly_regressed``
    the test passed in every run before the last one and failed in the last.
``flaky``
    the test both passed and failed across the observed runs (any other mix).
``skipped``
    the test was only ever skipped.

Pass rate is ``passed / (passed + failed)`` over the executed runs, rounded to
six decimals; ``None`` when the test never executed.  Duration p95 uses the
nearest-rank method on the sorted per-run durations of executed runs.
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
SKIPPED_ONLY = "skipped"

_CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED, SKIPPED_ONLY)


@dataclass(frozen=True)
class RunOutcome:
    """One test's result in one run.

    ``duration`` is the ``time`` attribute of the testcase in seconds, or
    ``None`` when the report does not provide one.
    """

    __test__ = False  # not a pytest test class

    status: str
    duration: float | None


@dataclass(frozen=True)
class TestHistory:
    """Aggregated history of one test identifier across ordered runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float | None
    duration_p95: float | None
    classification: str


def _parse_duration(raw: str | None) -> float | None:
    """Return a non-negative finite duration, or ``None`` if absent."""
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def _run_outcomes(xml_text: str) -> dict[str, RunOutcome]:
    """Map each identifier in one report to its outcome.

    When an identifier appears several times in one report, a failure wins
    over a skip, which wins over a pass; durations are summed.
    """
    summary = parse_junit_xml(xml_text)
    durations = _case_durations(xml_text)
    outcomes: dict[str, RunOutcome] = {}
    for case in summary.cases:
        duration = durations.get(case.identifier)
        previous = outcomes.get(case.identifier)
        if previous is None:
            outcomes[case.identifier] = RunOutcome(case.status, duration)
            continue
        status = _merge_status(previous.status, case.status)
        total: float | None
        if previous.duration is None and duration is None:
            total = None
        else:
            total = (previous.duration or 0.0) + (duration or 0.0)
        outcomes[case.identifier] = RunOutcome(status, total)
    return outcomes


_RANK = {PASSED: 0, SKIPPED: 1, FAILED: 2}


def _merge_status(first: str, second: str) -> str:
    """Return the more severe of two statuses (failed > skipped > passed)."""
    return first if _RANK[first] >= _RANK[second] else second


def _case_durations(xml_text: str) -> dict[str, float | None]:
    """Return the ``time`` attribute of each testcase, keyed like the parser.

    Only called after :func:`parse_junit_xml` has accepted the document, so
    the input is known to be well-formed and free of DOCTYPE declarations.
    """
    text = xml_text.lstrip("\N{ZERO WIDTH NO-BREAK SPACE}")
    if not text.strip():
        return {}
    root = ET.fromstring(text)
    result: dict[str, float | None] = {}
    for element in root.iter():
        tag = element.tag if isinstance(element.tag, str) else ""
        if tag.rsplit("}", 1)[-1] != "testcase":
            continue
        name = (element.get("name") or "").strip()
        classname = (element.get("classname") or "").strip()
        identifier = ".".join(p for p in (classname, name) if p) or "<unnamed>"
        result.setdefault(identifier, _parse_duration(element.get("time")))
    return result


def _classify(statuses: Sequence[str]) -> str:
    """Classify a test from its executed statuses, oldest run first.

    Skipped runs are excluded before calling this function.  An empty
    sequence means the test never executed.
    """
    if not statuses:
        return SKIPPED_ONLY
    if (
        len(statuses) >= 2
        and all(status == PASSED for status in statuses[:-1])
        and statuses[-1] == FAILED
    ):
        return NEWLY_REGRESSED
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    return FLAKY


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile of ``values``; ``None`` when empty."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def aggregate_runs(xml_reports: Sequence[str]) -> tuple[TestHistory, ...]:
    """Aggregate ordered JUnit XML reports into per-test histories.

    ``xml_reports`` lists one JUnit XML document per CI run, oldest first.  A
    test absent from a run is not counted for that run.  Skipped results do
    not count as passes or failures.  Only the executed results (passed or
    failed) in run order feed the classification: ``newly_regressed`` means
    every earlier executed result passed and the latest one failed.

    The result is ranked for triage: most flaky first (flakiness is
    ``min(passed, failed) / executed``), then most failures, then identifier.

    Raises:
        TypeError: if ``xml_reports`` is a string or contains a non-string.
        ValueError: if ``xml_reports`` is empty, or a report is malformed or
            declares a DOCTYPE (raised by the JUnit parser).
    """
    if isinstance(xml_reports, (str, bytes)) or not isinstance(xml_reports, Sequence):
        raise TypeError("xml_reports must be a sequence of JUnit XML strings")
    if len(xml_reports) == 0:
        raise ValueError("at least one run is required")
    for report in xml_reports:
        if not isinstance(report, str):
            raise TypeError("every run must be a JUnit XML str")

    per_run = [_run_outcomes(report) for report in xml_reports]
    identifiers = sorted({ident for run in per_run for ident in run})

    histories: list[TestHistory] = []
    for identifier in identifiers:
        observed = [run[identifier] for run in per_run if identifier in run]
        executed = [o for o in observed if o.status in (PASSED, FAILED)]
        passed = sum(1 for o in executed if o.status == PASSED)
        failed = len(executed) - passed
        skipped = len(observed) - len(executed)
        pass_rate = round(passed / len(executed), 6) if executed else None
        p95 = _p95([o.duration for o in executed if o.duration is not None])
        histories.append(
            TestHistory(
                identifier=identifier,
                runs=len(observed),
                passed=passed,
                failed=failed,
                skipped=skipped,
                pass_rate=pass_rate,
                duration_p95=p95,
                classification=_classify([o.status for o in executed]),
            )
        )
    return tuple(sorted(histories, key=_triage_key))


def _flakiness(history: TestHistory) -> float:
    """``min(passed, failed) / executed``; 0.0 when the test never executed."""
    executed = history.passed + history.failed
    if executed == 0:
        return 0.0
    return min(history.passed, history.failed) / executed


def _triage_key(history: TestHistory) -> tuple[float, int, str]:
    """Sort key: most flaky, then most failures, then identifier."""
    return (-_flakiness(history), -history.failed, history.identifier)


def to_json(histories: Sequence[TestHistory]) -> str:
    """Serialize histories as deterministic JSON (sorted keys, ranked order)."""
    records = [
        {
            "identifier": h.identifier,
            "classification": h.classification,
            "runs": h.runs,
            "passed": h.passed,
            "failed": h.failed,
            "skipped": h.skipped,
            "pass_rate": h.pass_rate,
            "duration_p95": h.duration_p95,
            "flakiness": round(_flakiness(h), 6),
        }
        for h in histories
    ]
    return json.dumps(records, sort_keys=True, indent=2) + "\n"


def _cell(value: object) -> str:
    """Render one Markdown table cell; ``None`` becomes ``-``."""
    if value is None:
        return "-"
    text = str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(histories: Sequence[TestHistory]) -> str:
    """Render histories as a Markdown triage table in ranked order."""
    lines = [
        "| # | Test | Classification | Runs | Passed | Failed | Skipped "
        "| Pass rate | Duration p95 (s) | Flakiness |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, h in enumerate(histories, start=1):
        pass_rate = "-" if h.pass_rate is None else f"{h.pass_rate:.6f}"
        p95 = "-" if h.duration_p95 is None else f"{h.duration_p95:.3f}"
        cells = (
            rank,
            _cell(h.identifier),
            h.classification,
            h.runs,
            h.passed,
            h.failed,
            h.skipped,
            pass_rate,
            p95,
            f"{_flakiness(h):.6f}",
        )
        lines.append("| " + " | ".join(_cell(c) for c in cells) + " |")
    return "\n".join(lines) + "\n"
