"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML report.  Runs are supplied in chronological order;
the parser reuses :func:`repo_ready.junit_parser.parse_junit_xml`, which rejects
DOCTYPE/ENTITY payloads before parsing.  Per test identifier we keep the ordered
outcome sequence (``passed``, ``failed`` or ``skipped``) and the durations seen
in each run, then classify:

* ``stable_pass``      - every executed run passed (no failures, no skips-only history).
* ``stable_fail``      - every executed run failed.
* ``newly_regressed``  - the test passed in every run before the latest one and
                         failed in the latest run.
* ``flaky``            - the executed outcomes both passed and failed, and the
                         test is not newly regressed.

Tests that were only ever skipped are reported as ``skipped``.  Skipped runs are
not counted as executions, so pass rates use only executed runs.

Durations come from the ``time`` attribute of ``<testcase>`` elements.  p95 uses
the nearest-rank method (rank = ceil(0.95 * n)), which is deterministic and
needs no interpolation.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from repo_ready.junit_parser import FAILED, PASSED, SKIPPED, parse_junit_xml

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
ONLY_SKIPPED = "skipped"

_CLASSIFICATIONS = frozenset(
    {STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED, ONLY_SKIPPED}
)
_P95 = 0.95


@dataclass(frozen=True)
class RunOutcome:
    """One test's result in one run.

    ``duration`` is in seconds (``None`` when the report gave no ``time``).
    """

    __test__ = False  # not a pytest test class

    status: str
    duration: float | None


@dataclass(frozen=True)
class TestHistory:
    """Aggregated history of one test identifier across ordered runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skipped: int
    pass_rate: float | None
    duration_p95: float | None
    classification: str


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _testcase_durations(xml_text: str) -> dict[str, float | None]:
    """Map each testcase identifier to its ``time`` attribute (seconds).

    Uses the same identifier rule as the junit parser so durations line up
    with outcomes.  Duplicate identifiers keep the sum of their durations when
    every duplicate has a time, otherwise ``None``.
    """
    text = xml_text.lstrip("\N{ZERO WIDTH NO-BREAK SPACE}")
    if not text.strip():
        return {}
    root = ET.fromstring(text)
    durations: dict[str, float | None] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        name = (element.get("name") or "").strip()
        classname = (element.get("classname") or "").strip()
        identifier = ".".join(p for p in (classname, name) if p) or "<unnamed>"
        raw = element.get("time")
        value: float | None
        try:
            value = float(raw) if raw is not None else None
        except ValueError:
            value = None
        if value is not None and not math.isfinite(value):
            value = None
        if identifier in durations:
            previous = durations[identifier]
            if previous is None or value is None:
                durations[identifier] = None
            else:
                durations[identifier] = previous + value
        else:
            durations[identifier] = value
    return durations


def nearest_rank_p95(values: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile of ``values`` (``None`` if empty)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(_P95 * len(ordered))
    return ordered[max(rank, 1) - 1]


def classify(outcomes: Sequence[str]) -> str:
    """Classify an ordered outcome sequence (oldest first).

    Raises:
        ValueError: if an outcome is not passed/failed/skipped, or the
            sequence is empty.
    """
    if not outcomes:
        raise ValueError("outcomes must not be empty")
    for status in outcomes:
        if status not in (PASSED, FAILED, SKIPPED):
            raise ValueError(f"unknown outcome: {status!r}")
    executed = [status for status in outcomes if status != SKIPPED]
    if not executed:
        return ONLY_SKIPPED
    if all(status == PASSED for status in executed):
        return STABLE_PASS
    if all(status == FAILED for status in executed):
        return STABLE_FAIL
    latest = outcomes[-1]
    previous = outcomes[:-1]
    previous_executed = [s for s in previous if s != SKIPPED]
    if (
        latest == FAILED
        and previous_executed
        and all(s == PASSED for s in previous_executed)
    ):
        return NEWLY_REGRESSED
    return FLAKY


def _history(identifier: str, runs: Sequence[tuple[str, float | None]]) -> TestHistory:
    """Build the history for one identifier from its (status, duration) runs."""
    outcomes = tuple(status for status, _ in runs)
    passes = outcomes.count(PASSED)
    failures = outcomes.count(FAILED)
    skipped = outcomes.count(SKIPPED)
    executed = passes + failures
    pass_rate = passes / executed if executed else None
    durations = [d for _, d in runs if d is not None]
    return TestHistory(
        identifier=identifier,
        outcomes=outcomes,
        passes=passes,
        failures=failures,
        skipped=skipped,
        pass_rate=pass_rate,
        duration_p95=nearest_rank_p95(durations),
        classification=classify(outcomes),
    )


def aggregate_runs(xml_runs: Iterable[str]) -> tuple[TestHistory, ...]:
    """Aggregate ordered JUnit XML runs (oldest first) into per-test histories.

    A test contributes one outcome per run in which it appears; runs in which
    it is absent are not counted.  The result is sorted by identifier.

    Raises:
        TypeError: if ``xml_runs`` is not an iterable of strings.
        ValueError: if no runs are given, or a run is malformed or has a DOCTYPE.
    """
    if isinstance(xml_runs, (str, bytes)):
        raise TypeError("xml_runs must be an iterable of XML strings, not one string")
    runs = list(xml_runs)
    if not runs:
        raise ValueError("at least one run is required")

    per_test: dict[str, list[tuple[str, float | None]]] = {}
    for run_index, xml_text in enumerate(runs, start=1):
        if not isinstance(xml_text, str):
            raise TypeError(f"run {run_index} must be a str")
        summary = parse_junit_xml(xml_text)
        durations = _testcase_durations(xml_text)
        # Every case in report order yields one (status, duration) entry; a
        # duplicate identifier reuses the run-level duration (summed or None).
        for case in summary.cases:
            per_test.setdefault(case.identifier, []).append(
                (case.status, durations.get(case.identifier))
            )

    return tuple(
        _history(identifier, per_test[identifier]) for identifier in sorted(per_test)
    )


def flakiness_score(history: TestHistory) -> float:
    """Return ``min(passes, failures) / executed`` (0.0 when nothing executed).

    A test that never changes outcome scores 0.0; an even split scores 0.5.
    """
    executed = history.passes + history.failures
    if executed == 0:
        return 0.0
    return min(history.passes, history.failures) / executed


def rank_histories(histories: Iterable[TestHistory]) -> tuple[TestHistory, ...]:
    """Sort by flakiness score, then failure count (both descending), then identifier."""
    return tuple(
        sorted(
            histories,
            key=lambda h: (-flakiness_score(h), -h.failures, h.identifier),
        )
    )


def _format_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _format_seconds(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def to_json(histories: Iterable[TestHistory]) -> str:
    """Serialize histories as deterministic JSON (sorted keys, ranked order)."""
    payload = []
    for history in rank_histories(histories):
        payload.append(
            {
                "identifier": history.identifier,
                "classification": history.classification,
                "outcomes": list(history.outcomes),
                "passes": history.passes,
                "failures": history.failures,
                "skipped": history.skipped,
                "pass_rate": history.pass_rate,
                "duration_p95": history.duration_p95,
                "flakiness_score": flakiness_score(history),
            }
        )
    return json.dumps({"tests": payload}, indent=2, sort_keys=True) + "\n"


def to_markdown(histories: Iterable[TestHistory]) -> str:
    """Render a Markdown triage table ranked by flakiness and failure count."""
    lines = [
        "| Rank | Test | Classification | Passes | Failures | Skipped | Pass rate | p95 (s) | Flakiness |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, history in enumerate(rank_histories(histories), start=1):
        lines.append(
            "| {rank} | {test} | {cls} | {passes} | {failures} | {skipped} | {rate} | {p95} | {flak:.4f} |".format(
                rank=rank,
                test=history.identifier.replace("|", "\\|"),
                cls=history.classification,
                passes=history.passes,
                failures=history.failures,
                skipped=history.skipped,
                rate=_format_rate(history.pass_rate),
                p95=_format_seconds(history.duration_p95),
                flak=flakiness_score(history),
            )
        )
    return "\n".join(lines) + "\n"
