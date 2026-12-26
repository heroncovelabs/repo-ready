"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML report.  Runs are supplied in chronological order;
the outcome of every test identifier is collected across them and classified
as one of:

* ``stable_pass``      - every run in which the test appeared passed;
* ``stable_fail``      - every run in which the test appeared failed;
* ``flaky``            - the test both passed and failed across runs;
* ``newly_regressed``  - the latest run failed after earlier runs passed
  (and the test has no failure history beyond that transition).

Skipped outcomes are recorded but ignored for classification: a test whose
only outcomes are skipped is reported as ``"skipped"``; a test with a pass
and a skip is ``stable_pass``.  Parsing is delegated to
:mod:`repo_ready.junit_parser`, which rejects DOCTYPE/ENTITY payloads before
parsing.

All output is sorted so repeated calls on the same input are byte-identical.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import xml.etree.ElementTree as ET

from repo_ready.junit_parser import (
    _BOM,
    FAILED,
    PASSED,
    SKIPPED,
    _local_name,
    parse_junit_xml,
)

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
SKIPPED_ONLY = "skipped"

_CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED, SKIPPED_ONLY)


@dataclass(frozen=True)
class TestHistory:
    """Aggregated outcomes of one test identifier across ordered runs.

    ``outcomes`` holds the per-run statuses (``passed``/``failed``/``skipped``)
    in run order, only for runs in which the test appeared.  ``durations``
    holds the reported durations in seconds for those runs that supplied one.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    outcomes: tuple[str, ...]
    durations: tuple[float, ...]

    @property
    def runs(self) -> int:
        """Number of runs in which the test appeared."""
        return len(self.outcomes)

    @property
    def passes(self) -> int:
        return self.outcomes.count(PASSED)

    @property
    def failures(self) -> int:
        return self.outcomes.count(FAILED)

    @property
    def skips(self) -> int:
        return self.outcomes.count(SKIPPED)

    @property
    def pass_rate(self) -> float:
        """Passes divided by non-skipped runs, rounded to 4 places (0.0 if none)."""
        counted = self.passes + self.failures
        if counted == 0:
            return 0.0
        return round(self.passes / counted, 4)

    @property
    def duration_p95(self) -> float | None:
        """95th percentile duration (nearest-rank), or ``None`` without data."""
        return percentile_95(self.durations)


@dataclass(frozen=True)
class FlakinessRecord:
    """Classification and statistics for one test identifier."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs: int
    passes: int
    failures: int
    skips: int
    pass_rate: float
    duration_p95: float | None


def percentile_95(values: Iterable[float]) -> float | None:
    """Return the nearest-rank 95th percentile of ``values``.

    The rank is ``ceil(0.95 * n)`` (1-based) over the sorted values, so for
    20 values the result is the 19th smallest.  Returns ``None`` when empty.

    Raises:
        TypeError: if a value is not a real number (bools are rejected).
        ValueError: if a value is negative, NaN or infinite.
    """
    checked: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("durations must be real numbers")
        number = float(value)
        if math.isnan(number) or math.isinf(number) or number < 0:
            raise ValueError("durations must be finite and non-negative")
        checked.append(number)
    if not checked:
        return None
    checked.sort()
    rank = math.ceil(0.95 * len(checked))
    return checked[rank - 1]


def classify(outcomes: Sequence[str]) -> str:
    """Classify an ordered sequence of per-run statuses.

    Skipped entries are ignored for classification.  Rules, applied to the
    non-skipped outcomes in run order:

    * no non-skipped outcome -> ``"skipped"``;
    * only passes -> ``stable_pass``; only failures -> ``stable_fail``;
    * both present and the latest is a failure, with the earlier outcomes all
      passing (a single pass followed by failure at the end) -> ``newly_regressed``;
    * any other mix -> ``flaky``.

    Raises:
        ValueError: if an outcome is not passed/failed/skipped.
    """
    for status in outcomes:
        if status not in (PASSED, FAILED, SKIPPED):
            raise ValueError(f"unknown outcome status: {status!r}")
    counted = [status for status in outcomes if status != SKIPPED]
    if not counted:
        return SKIPPED_ONLY
    if all(status == PASSED for status in counted):
        return STABLE_PASS
    if all(status == FAILED for status in counted):
        return STABLE_FAIL
    if counted[-1] == FAILED and all(status == PASSED for status in counted[:-1]):
        return NEWLY_REGRESSED
    return FLAKY


def _run_outcomes(xml_text: str) -> dict[str, tuple[str, float | None]]:
    """Map each test identifier in one run to (status, duration).

    Validation (DOCTYPE rejection, well-formedness) is delegated to
    :func:`parse_junit_xml`; the durations are then read from the same
    document.  If an identifier appears more than once in a run, the last
    occurrence wins, matching report order.
    """
    summary = parse_junit_xml(xml_text)
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return {}
    root = ET.fromstring(text)
    testcases = [e for e in root.iter() if _local_name(e.tag) == "testcase"]
    # parse_junit_xml and this walk visit the same elements in the same order.
    if len(testcases) != len(summary.cases):
        raise ValueError("internal mismatch between parsed cases and elements")
    result: dict[str, tuple[str, float | None]] = {}
    for element, case in zip(testcases, summary.cases):
        result[case.identifier] = (case.status, _duration(element))
    return result


def _duration(element: object) -> float | None:
    """Return the ``time`` attribute of a testcase in seconds, if present."""
    raw = element.get("time")  # type: ignore[attr-defined]
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("testcase time attribute must be a number") from None
    if math.isnan(value) or math.isinf(value) or value < 0:
        raise ValueError("testcase time attribute must be finite and non-negative")
    return value


def aggregate_runs(xml_reports: Sequence[str]) -> tuple[FlakinessRecord, ...]:
    """Aggregate ordered JUnit XML reports and classify every test identifier.

    ``xml_reports`` lists one JUnit XML document per CI run, oldest first.
    A test absent from a run contributes no outcome for that run.  Records
    are returned sorted for triage: flakier tests first (higher flakiness
    score), then more failures, then identifier.

    The flakiness score is ``min(passes, failures) / (passes + failures)``
    over non-skipped runs, so 0.0 means no disagreement between runs.

    An empty sequence yields an empty tuple.

    Raises:
        TypeError: if ``xml_reports`` is a string or contains a non-string.
        ValueError: if any report is malformed or has an invalid ``time``.
    """
    if isinstance(xml_reports, (str, bytes)) or not isinstance(xml_reports, Sequence):
        raise TypeError("xml_reports must be a sequence of XML strings")
    outcomes: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for report in xml_reports:
        if not isinstance(report, str):
            raise TypeError("each report must be a str")
        for identifier, (status, duration) in _run_outcomes(report).items():
            outcomes.setdefault(identifier, []).append(status)
            if duration is not None:
                durations.setdefault(identifier, []).append(duration)

    records = []
    for identifier in outcomes:
        statuses = tuple(outcomes[identifier])
        history = TestHistory(
            identifier=identifier,
            outcomes=statuses,
            durations=tuple(durations.get(identifier, ())),
        )
        records.append(
            FlakinessRecord(
                identifier=identifier,
                classification=classify(statuses),
                runs=history.runs,
                passes=history.passes,
                failures=history.failures,
                skips=history.skips,
                pass_rate=history.pass_rate,
                duration_p95=history.duration_p95,
            )
        )
    return tuple(sorted(records, key=_triage_key))


def flakiness_score(record: FlakinessRecord) -> float:
    """Return ``min(passes, failures) / (passes + failures)``, 0.0 if no runs counted."""
    counted = record.passes + record.failures
    if counted == 0:
        return 0.0
    return round(min(record.passes, record.failures) / counted, 4)


def _triage_key(record: FlakinessRecord) -> tuple[float, int, str]:
    return (-flakiness_score(record), -record.failures, record.identifier)


def to_json(records: Sequence[FlakinessRecord], runs: int) -> str:
    """Render records as deterministic JSON (sorted keys, two-space indent).

    ``runs`` is the number of reports aggregated and must be non-negative.

    Raises:
        TypeError: if ``runs`` is not an int (bools are rejected).
        ValueError: if ``runs`` is negative.
    """
    if isinstance(runs, bool) or not isinstance(runs, int):
        raise TypeError("runs must be an int")
    if runs < 0:
        raise ValueError("runs must be non-negative")
    tests = [
        {
            "identifier": record.identifier,
            "classification": record.classification,
            "runs": record.runs,
            "passes": record.passes,
            "failures": record.failures,
            "skips": record.skips,
            "pass_rate": record.pass_rate,
            "duration_p95": record.duration_p95,
            "flakiness_score": flakiness_score(record),
        }
        for record in records
    ]
    payload = {"runs": runs, "tests": tests}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def to_markdown(records: Sequence[FlakinessRecord]) -> str:
    """Render records as a Markdown triage table in the order given.

    Pipes in identifiers are escaped so the table stays well formed.
    """
    lines = [
        "| Test | Classification | Runs | Passes | Failures | Skips | Pass rate | p95 (s) | Flakiness |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for record in records:
        p95 = "-" if record.duration_p95 is None else f"{record.duration_p95:g}"
        name = record.identifier.replace("|", "\\|")
        lines.append(
            f"| {name} | {record.classification} | {record.runs} | "
            f"{record.passes} | {record.failures} | {record.skips} | "
            f"{record.pass_rate:.4f} | {p95} | {flakiness_score(record):.4f} |"
        )
    return "\n".join(lines) + "\n"
