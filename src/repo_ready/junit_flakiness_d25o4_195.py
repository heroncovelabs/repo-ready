"""Aggregate JUnit XML reports from ordered CI runs and classify flaky tests.

Each CI run is given as a :class:`JUnitRun` (a run identifier plus its JUnit
XML text).  Runs are processed in the order given.  Every run is parsed with
:func:`repo_ready.junit_parser.parse_junit_xml`, so DOCTYPE/ENTITY payloads are
rejected before any XML entity handling takes place.

Per test identifier the history across runs is classified as:

* ``stable_pass``: every executed run passed.
* ``stable_fail``: every executed run failed.
* ``newly_regressed``: the test passed in one or more earlier executed runs,
  and every executed run from its first failure onwards failed.
* ``flaky``: executed outcomes are mixed in any other way.
* ``skipped``: the test was only ever skipped (no executed outcome exists).

Skipped runs are not counted as executed, so they do not change the pass rate.
``pass_rate`` is ``passed / executed`` rounded to four decimals (``None`` when
nothing executed).  ``duration_p95`` is the nearest-rank 95th percentile of the
``time`` attributes (seconds) over every run where the test appeared; a missing
``time`` counts as 0.0.  ``flakiness_score`` is ``min(passed, failed) / executed``
(0.0 when nothing executed).

Ranking is deterministic: flakiness score, then failure count (both
descending), then identifier.  JSON output uses sorted keys.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from repo_ready.junit_parser import (
    FAILED,
    PASSED,
    SKIPPED,
    _junit_outcome,
    _local_name,
    parse_junit_xml,
)

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
SKIPPED_ONLY = SKIPPED

CATEGORIES = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED, SKIPPED_ONLY)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
# Precedence when one test id appears several times in the same run:
# any failure fails the run for that test, otherwise any pass passes it.
_RANK = {FAILED: 2, PASSED: 1, SKIPPED: 0}


@dataclass(frozen=True)
class JUnitRun:
    """One CI run: an identifier and the JUnit XML it produced."""

    run_id: str
    xml_text: str

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str):
            raise TypeError("run_id must be a str")
        if not self.run_id.strip():
            raise ValueError("run_id must not be empty")
        if not isinstance(self.xml_text, str):
            raise TypeError("xml_text must be a str")


@dataclass(frozen=True)
class TestFlakiness:
    """Classification and statistics for one test identifier."""

    identifier: str
    category: str
    passed: int
    failed: int
    skipped: int
    pass_rate: float | None
    duration_p95: float
    flakiness_score: float

    @property
    def executed(self) -> int:
        """Runs in which the test passed or failed."""
        return self.passed + self.failed


@dataclass(frozen=True)
class FlakinessReport:
    """Result of aggregating ordered CI runs."""

    run_ids: tuple[str, ...]
    tests: tuple[TestFlakiness, ...]

    def ranked(self) -> tuple[TestFlakiness, ...]:
        """Tests from most to least flaky, then by failures, then identifier."""
        return tuple(
            sorted(
                self.tests,
                key=lambda t: (-t.flakiness_score, -t.failed, t.identifier),
            )
        )

    def category_counts(self) -> dict[str, int]:
        """Number of tests in each category (all categories always present)."""
        counts = {category: 0 for category in CATEGORIES}
        for test in self.tests:
            counts[test.category] += 1
        return counts

    def to_dict(self) -> dict[str, object]:
        """Plain-data form of the report, ranked as in :meth:`ranked`."""
        return {
            "run_ids": list(self.run_ids),
            "category_counts": self.category_counts(),
            "tests": [
                {
                    "identifier": t.identifier,
                    "category": t.category,
                    "passed": t.passed,
                    "failed": t.failed,
                    "skipped": t.skipped,
                    "pass_rate": t.pass_rate,
                    "duration_p95": t.duration_p95,
                    "flakiness_score": t.flakiness_score,
                }
                for t in self.ranked()
            ],
        }

    def to_json(self) -> str:
        """Deterministic JSON text (sorted keys, two-space indent)."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=2) + "\n"

    def to_markdown(self) -> str:
        """Markdown triage table ranked like :meth:`ranked`."""
        lines = [
            "| Rank | Test | Category | Passed | Failed | Skipped | Pass rate "
            "| p95 (s) | Flakiness |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rank, t in enumerate(self.ranked(), start=1):
            rate = "n/a" if t.pass_rate is None else f"{t.pass_rate:.4f}"
            name = t.identifier.replace("|", "\\|")
            lines.append(
                f"| {rank} | {name} | {t.category} | {t.passed} | {t.failed} "
                f"| {t.skipped} | {rate} | {t.duration_p95:.3f} "
                f"| {t.flakiness_score:.4f} |"
            )
        return "\n".join(lines) + "\n"


def _run_outcomes(run: JUnitRun) -> tuple[dict[str, str], dict[str, list[float]]]:
    """Return per-identifier status and duration lists for one run.

    Statuses are merged per identifier with failure taking precedence over
    pass, and pass over skip.  Durations come from every ``<testcase>``
    ``time`` attribute (missing means 0.0).

    Raises:
        ValueError: if the XML is rejected or a ``time`` value is malformed.
    """
    summary = parse_junit_xml(run.xml_text)  # rejects DOCTYPE and malformed XML

    statuses: dict[str, str] = {}
    for case in summary.cases:
        previous = statuses.get(case.identifier)
        if previous is None or _RANK[case.status] > _RANK[previous]:
            statuses[case.identifier] = case.status

    durations: dict[str, list[float]] = {}
    text = run.xml_text.lstrip(_BOM)
    if text.strip():
        root = ET.fromstring(text)
        for element in root.iter():
            if _local_name(element.tag) != "testcase":
                continue
            identifier = _junit_outcome(element).identifier
            raw = element.get("time")
            value = 0.0
            if raw is not None and raw.strip():
                try:
                    value = float(raw)
                except ValueError:
                    raise ValueError(
                        f"invalid testcase time in run {run.run_id!r}"
                    ) from None
                if not math.isfinite(value) or value < 0:
                    raise ValueError(
                        f"testcase time must be a finite non-negative number "
                        f"in run {run.run_id!r}"
                    )
            durations.setdefault(identifier, []).append(value)
    return statuses, durations


def classify_history(statuses: Sequence[str]) -> str:
    """Classify an ordered sequence of per-run statuses for one test.

    ``statuses`` holds one of ``passed``/``failed``/``skipped`` per run, oldest
    first.  Skipped runs are ignored for classification.

    Returns:
        One of :data:`STABLE_PASS`, :data:`STABLE_FAIL`, :data:`NEWLY_REGRESSED`,
        :data:`FLAKY` or :data:`SKIPPED_ONLY`.
    """
    executed = [status for status in statuses if status != SKIPPED]
    if not executed:
        return SKIPPED_ONLY
    if all(status == PASSED for status in executed):
        return STABLE_PASS
    if all(status == FAILED for status in executed):
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(status == FAILED for status in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def aggregate_runs(runs: Iterable[JUnitRun]) -> FlakinessReport:
    """Aggregate ordered CI runs into a :class:`FlakinessReport`.

    Args:
        runs: the runs, oldest first.  An empty iterable gives an empty report.

    Raises:
        TypeError: if an item is not a :class:`JUnitRun`.
        ValueError: if a run's XML is rejected (DOCTYPE, malformed) or has a
            malformed ``time`` attribute.  The message names the run only.
    """
    ordered_runs = list(runs)
    for run in ordered_runs:
        if not isinstance(run, JUnitRun):
            raise TypeError("runs must contain JUnitRun instances")

    history: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for run in ordered_runs:
        try:
            statuses, run_durations = _run_outcomes(run)
        except ValueError as exc:
            raise ValueError(f"run {run.run_id!r}: {exc}") from None
        for identifier in set(statuses) | set(run_durations):
            history.setdefault(identifier, [])
        for identifier, status in statuses.items():
            history[identifier].append(status)
        for identifier, values in run_durations.items():
            durations.setdefault(identifier, []).extend(values)

    tests: list[TestFlakiness] = []
    for identifier in sorted(history):
        statuses_seen = history[identifier]
        passed = statuses_seen.count(PASSED)
        failed = statuses_seen.count(FAILED)
        skipped = statuses_seen.count(SKIPPED)
        executed = passed + failed
        tests.append(
            TestFlakiness(
                identifier=identifier,
                category=classify_history(statuses_seen),
                passed=passed,
                failed=failed,
                skipped=skipped,
                pass_rate=round(passed / executed, 4) if executed else None,
                duration_p95=_p95(durations[identifier]),
                flakiness_score=(
                    round(min(passed, failed) / executed, 4) if executed else 0.0
                ),
            )
        )
    return FlakinessReport(
        run_ids=tuple(run.run_id for run in ordered_runs),
        tests=tuple(tests),
    )
