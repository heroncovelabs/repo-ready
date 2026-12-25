"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML report.  Runs are supplied in chronological order
and parsed with :func:`repo_ready.junit_parser.parse_junit_xml`, which rejects
DOCTYPE/ENTITY payloads before parsing.  Per test identifier the outcomes
across runs are then classified as:

* ``stable_pass``      - every observed run passed (skips are ignored);
* ``stable_fail``      - every observed run failed;
* ``flaky``            - the test both passed and failed across runs;
* ``newly_regressed``  - the test passed in every earlier run in which it was
  observed and failed in the latest observed run.

A test whose only observations are skips is classified ``skipped`` (the
``SKIPPED_ONLY`` value) and has no pass rate.

Pass rate is ``passed / (passed + failed)`` over runs where the test was not
skipped, rounded to 4 decimals; ``None`` when there is no such run.  Duration
p95 uses the nearest-rank method on the sorted per-run durations in seconds.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from repo_ready.junit_parser import FAILED, PASSED, SKIPPED, parse_junit_xml
import xml.etree.ElementTree as ET

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
SKIPPED_ONLY = "skipped"

CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED, SKIPPED_ONLY)


@dataclass(frozen=True)
class RunObservation:
    """One test's outcome and duration inside one CI run."""

    __test__ = False  # not a pytest test class

    status: str
    duration: float


@dataclass(frozen=True)
class TestHistory:
    """Aggregated multi-run history for one test identifier."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float | None
    duration_p95: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Classified histories for all tests across an ordered list of runs."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestHistory, ...]

    def by_classification(self, classification: str) -> tuple[TestHistory, ...]:
        """Return the histories with the given classification, in sorted order."""
        return tuple(t for t in self.tests if t.classification == classification)


def _validate_duration(value: object, where: str) -> float:
    """Return a finite, non-negative duration or raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{where}: duration must be a number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{where}: duration must be finite and non-negative")
    return number


def duration_p95(durations: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile of ``durations``.

    The rank is ``ceil(0.95 * n)`` (1-based) over the sorted values, so for
    ``n`` values the result is the element at that rank.  Returns ``None`` for
    an empty sequence.

    Raises:
        TypeError: if ``durations`` is not a sequence of real numbers.
        ValueError: if any duration is negative or not finite.
    """
    if isinstance(durations, (str, bytes)) or not isinstance(durations, Sequence):
        raise TypeError("durations must be a sequence of numbers")
    values = sorted(
        _validate_duration(value, "duration_p95") for value in durations
    )
    if not values:
        return None
    rank = math.ceil(0.95 * len(values))
    return values[rank - 1]


def pass_rate(passed: int, failed: int) -> float | None:
    """Return ``passed / (passed + failed)`` rounded to 4 decimals.

    Returns ``None`` when there were no pass/fail observations.

    Raises:
        TypeError: if a count is not an int.
        ValueError: if a count is negative.
    """
    for name, value in (("passed", passed), ("failed", failed)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an int")
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
    decided = passed + failed
    if decided == 0:
        return None
    return round(passed / decided, 4)


def classify(statuses: Sequence[str]) -> str:
    """Classify an ordered (oldest first) sequence of run statuses.

    ``statuses`` holds :data:`PASSED`, :data:`FAILED` or :data:`SKIPPED` values
    in chronological order.  Skipped runs are ignored for classification.

    Raises:
        ValueError: if ``statuses`` is empty or holds an unknown status.
    """
    if not statuses:
        raise ValueError("statuses must not be empty")
    for status in statuses:
        if status not in (PASSED, FAILED, SKIPPED):
            raise ValueError(f"unknown status: {status!r}")
    decided = [status for status in statuses if status != SKIPPED]
    if not decided:
        return SKIPPED_ONLY
    if all(status == PASSED for status in decided):
        return STABLE_PASS
    if all(status == FAILED for status in decided):
        return STABLE_FAIL
    if decided[-1] == FAILED and all(status == PASSED for status in decided[:-1]):
        return NEWLY_REGRESSED
    return FLAKY


def _history(
    identifier: str, observations: Sequence[RunObservation]
) -> TestHistory:
    """Build the :class:`TestHistory` for one identifier."""
    statuses = [obs.status for obs in observations]
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)
    return TestHistory(
        identifier=identifier,
        classification=classify(statuses),
        runs=len(observations),
        passed=passed,
        failed=failed,
        skipped=statuses.count(SKIPPED),
        pass_rate=pass_rate(passed, failed),
        duration_p95=duration_p95([obs.duration for obs in observations]),
    )


def aggregate_runs(
    runs: Iterable[Iterable[tuple[str, str, float]]],
) -> FlakinessReport:
    """Aggregate ordered CI runs into a :class:`FlakinessReport`.

    Each run is an iterable of ``(identifier, status, duration)`` tuples, in
    chronological order (oldest first).  ``status`` is ``"passed"``,
    ``"failed"`` or ``"skipped"``; ``duration`` is seconds.  A test that is
    absent from a run is not counted for that run.  Duplicate identifiers
    within one run are all counted as separate observations.

    Raises:
        TypeError: if a run is not iterable of 3-tuples or a field has the
            wrong type.
        ValueError: if a status is unknown or a duration is negative/non-finite.
    """
    per_test: dict[str, list[RunObservation]] = {}
    run_count = 0
    for run in runs:
        run_count += 1
        for entry in run:
            if not isinstance(entry, tuple) or len(entry) != 3:
                raise TypeError("each entry must be an (identifier, status, duration) tuple")
            identifier, status, duration = entry
            if not isinstance(identifier, str) or not identifier:
                raise ValueError("identifier must be a non-empty string")
            if status not in (PASSED, FAILED, SKIPPED):
                raise ValueError(f"unknown status: {status!r}")
            value = _validate_duration(duration, identifier)
            per_test.setdefault(identifier, []).append(RunObservation(status, value))

    histories = [
        _history(identifier, per_test[identifier]) for identifier in sorted(per_test)
    ]
    return FlakinessReport(run_count=run_count, tests=tuple(histories))


def aggregate_junit_reports(xml_reports: Iterable[str]) -> FlakinessReport:
    """Parse ordered JUnit XML reports (oldest first) and aggregate them.

    Each element is one CI run's JUnit XML document.  Durations are read from
    the ``time`` attribute of each ``<testcase>`` (seconds, default ``0``).
    Uses :func:`repo_ready.junit_parser.parse_junit_xml` for the outcomes,
    so DOCTYPE/ENTITY payloads are rejected with ``ValueError``.

    Raises:
        TypeError: if a report is not a string.
        ValueError: if a report is rejected by the parser or a ``time``
            attribute is not a finite non-negative number.
    """
    runs: list[list[tuple[str, str, float]]] = []
    for report in xml_reports:
        summary = parse_junit_xml(report)
        durations = _junit_durations(report)
        entries: list[tuple[str, str, float]] = []
        for index, case in enumerate(summary.cases):
            entries.append((case.identifier, case.status, durations[index]))
        runs.append(entries)
    return aggregate_runs(runs)


def _junit_durations(xml_text: str) -> list[float]:
    """Return the ``time`` attribute of each testcase in report order.

    Mirrors the traversal of :func:`parse_junit_xml` (every ``testcase``
    element, namespaces ignored) so durations line up with ``cases``.
    """
    text = xml_text.lstrip("\N{ZERO WIDTH NO-BREAK SPACE}")
    if not text.strip():
        return []
    root = ET.fromstring(text)
    durations: list[float] = []
    for element in root.iter():
        if not isinstance(element.tag, str):
            continue
        if element.tag.rsplit("}", 1)[-1] != "testcase":
            continue
        raw = element.get("time")
        if raw is None or not raw.strip():
            durations.append(0.0)
            continue
        try:
            value = float(raw)
        except ValueError:
            raise ValueError("testcase time must be a number") from None
        durations.append(_validate_duration(value, "testcase time"))
    return durations


def _flakiness_score(history: TestHistory) -> float:
    """Share of the minority outcome among pass/fail runs (0 when stable).

    A consistently failing test scores 0 here, so a test that alternates
    between passing and failing outranks it, as triage needs.
    """
    decided = history.passed + history.failed
    if decided == 0:
        return 0.0
    return min(history.passed, history.failed) / decided


def _rank_key(history: TestHistory) -> tuple:
    """Sort key: most flaky first, then most failures, then identifier."""
    return (-_flakiness_score(history), -history.failed, history.identifier)


def to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, sorted JSON.

    Tests are ordered by the triage ranking (flakiness, then failure count,
    then identifier).  Keys are sorted.
    """
    payload = {
        "run_count": report.run_count,
        "tests": [
            {
                "identifier": t.identifier,
                "classification": t.classification,
                "runs": t.runs,
                "passed": t.passed,
                "failed": t.failed,
                "skipped": t.skipped,
                "pass_rate": t.pass_rate,
                "duration_p95": t.duration_p95,
            }
            for t in sorted(report.tests, key=_rank_key)
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def to_markdown(report: FlakinessReport) -> str:
    """Render a Markdown triage table ranked like :func:`to_json`.

    Only tests that are not ``stable_pass`` are listed, so the table is a
    triage queue.  An empty queue renders the header and a note.
    """
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Failed | Pass rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: |",
    ]
    rows = [t for t in sorted(report.tests, key=_rank_key) if t.classification != STABLE_PASS]
    for rank, t in enumerate(rows, start=1):
        pass_text = "n/a" if t.pass_rate is None else f"{t.pass_rate:.4f}"
        p95_text = "n/a" if t.duration_p95 is None else f"{t.duration_p95:.3f}"
        lines.append(
            f"| {rank} | `{t.identifier}` | {t.classification} | {t.failed} | "
            f"{pass_text} | {p95_text} |"
        )
    if not rows:
        lines.append("| - | none | - | - | - | - |")
    return "\n".join(lines) + "\n"
