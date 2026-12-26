"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML report.  Runs are supplied in chronological order;
the outcome of every test case in every run is collected with
:func:`repo_ready.junit_parser.parse_junit_xml`, which rejects DOCTYPE and
ENTITY payloads before parsing.

Classification of a test identifier across the ordered runs:

* ``stable_pass``      -- seen at least once, every observed run passed.
* ``stable_fail``      -- seen at least once, every observed run failed.
* ``newly_regressed``  -- the most recent observed run failed, and every
  earlier observed run passed (a fresh regression).
* ``flaky``            -- observed both passing and failing outcomes, and not
  matching ``newly_regressed``.

Skipped observations are excluded from the pass rate and from the
classification; a test observed only as skipped is classified ``skipped``.

Pass rate is ``passed / (passed + failed)`` rounded to 4 decimal places
(``None`` when there is no pass/fail observation).  Duration p95 uses the
nearest-rank method over the per-observation durations in seconds
(``None`` when no durations are recorded for the test).
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from repo_ready.junit_parser import FAILED, PASSED, SKIPPED, parse_junit_xml

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
SKIPPED_ONLY = "skipped"

CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED, SKIPPED_ONLY)

_PASS_RATE_DIGITS = 4


@dataclass(frozen=True)
class RunInput:
    """One CI run: a label and its raw JUnit XML report text."""

    label: str
    junit_xml: str


@dataclass(frozen=True)
class TestObservation:
    """One outcome of a test case in one run.

    ``duration`` is the case time in seconds when the report carries a
    ``time`` attribute, otherwise ``None``.
    """

    __test__ = False  # not a pytest test class

    run_label: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history and classification for one test identifier."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs_observed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float | None
    duration_p95: float | None
    observations: tuple[TestObservation, ...]


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every test seen across the ordered runs."""

    __test__ = False  # not a pytest test class

    run_labels: tuple[str, ...]
    tests: tuple[TestFlakiness, ...]

    def count(self, classification: str) -> int:
        """Number of tests carrying ``classification``."""
        return sum(1 for test in self.tests if test.classification == classification)


def nearest_rank_p95(values: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile of ``values``.

    The rank is ``ceil(0.95 * n)`` (1-based) over the sorted values.  Returns
    ``None`` for an empty sequence.
    """
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _parse_duration(testcase: ET.Element) -> float | None:
    """Read the ``time`` attribute of a ``<testcase>``; ``None`` if absent."""
    raw = testcase.get("time")
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def _case_durations(xml_text: str) -> dict[str, list[float]]:
    """Map each case identifier to its durations, in report order.

    Built from the same identifier rule as the parser so durations line up
    with the outcomes returned by :func:`parse_junit_xml`.
    """
    durations: dict[str, list[float]] = {}
    text = xml_text.lstrip("\N{ZERO WIDTH NO-BREAK SPACE}")
    if not text.strip():
        # Blank reports are an empty summary in parse_junit_xml; nothing to read.
        return durations
    root = ET.fromstring(text)
    for element in root.iter():
        tag = element.tag if isinstance(element.tag, str) else ""
        if tag.rsplit("}", 1)[-1] != "testcase":
            continue
        name = (element.get("name") or "").strip()
        classname = (element.get("classname") or "").strip()
        identifier = ".".join(p for p in (classname, name) if p) or "<unnamed>"
        duration = _parse_duration(element)
        if duration is not None:
            durations.setdefault(identifier, []).append(duration)
    return durations


def _validate_runs(runs: Sequence[RunInput]) -> tuple[RunInput, ...]:
    """Check the run sequence and return it as a tuple."""
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of RunInput")
    ordered = tuple(runs)
    if not ordered:
        raise ValueError("at least one run is required")
    seen: set[str] = set()
    for run in ordered:
        if not isinstance(run, RunInput):
            raise TypeError("runs must contain RunInput items")
        if not isinstance(run.label, str) or not run.label.strip():
            raise ValueError("run label must be a non-empty string")
        if run.label in seen:
            raise ValueError(f"duplicate run label: {run.label}")
        if not isinstance(run.junit_xml, str):
            raise TypeError("run junit_xml must be a str")
        seen.add(run.label)
    return ordered


def _classify(statuses: Sequence[str]) -> str:
    """Classify a test from its pass/fail statuses in run order.

    ``statuses`` holds only PASSED and FAILED entries (skips are removed by
    the caller).  The caller guarantees the sequence is non-empty.
    """
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    if statuses[-1] == FAILED and all(s == PASSED for s in statuses[:-1]):
        return NEWLY_REGRESSED
    return FLAKY


def aggregate_runs(runs: Sequence[RunInput]) -> FlakinessReport:
    """Aggregate ordered JUnit runs and classify every test identifier.

    Args:
        runs: CI runs in chronological order (oldest first).  Labels must be
            unique and non-empty.

    Returns:
        A :class:`FlakinessReport` whose tests are sorted by identifier.

    Raises:
        TypeError: if ``runs`` is not a sequence of :class:`RunInput`, or a
            run's XML is not a string.
        ValueError: if ``runs`` is empty, a label is empty or duplicated, or a
            run's XML is malformed or contains a DOCTYPE.
    """
    ordered = _validate_runs(runs)

    per_test: dict[str, list[TestObservation]] = {}
    for run in ordered:
        summary = parse_junit_xml(run.junit_xml)
        durations = _case_durations(run.junit_xml)
        # Durations are consumed in report order per identifier, so repeated
        # identifiers within one run line up with their own time attributes.
        cursor: dict[str, int] = {}
        for case in summary.cases:
            index = cursor.get(case.identifier, 0)
            cursor[case.identifier] = index + 1
            values = durations.get(case.identifier, [])
            duration = values[index] if index < len(values) else None
            per_test.setdefault(case.identifier, []).append(
                TestObservation(run.label, case.status, duration)
            )

    tests = []
    for identifier in sorted(per_test):
        observations = tuple(per_test[identifier])
        passed = sum(1 for o in observations if o.status == PASSED)
        failed = sum(1 for o in observations if o.status == FAILED)
        skipped = sum(1 for o in observations if o.status == SKIPPED)
        decisive = [o.status for o in observations if o.status != SKIPPED]
        if decisive:
            classification = _classify(decisive)
            pass_rate = round(passed / (passed + failed), _PASS_RATE_DIGITS)
        else:
            classification = SKIPPED_ONLY
            pass_rate = None
        durations = [o.duration for o in observations if o.duration is not None]
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=classification,
                runs_observed=len(observations),
                passed=passed,
                failed=failed,
                skipped=skipped,
                pass_rate=pass_rate,
                duration_p95=nearest_rank_p95(durations),
                observations=observations,
            )
        )
    return FlakinessReport(
        run_labels=tuple(run.label for run in ordered),
        tests=tuple(tests),
    )


def flakiness_score(test: TestFlakiness) -> float:
    """Return how evenly a test split between passing and failing, in [0, 1].

    ``2 * min(passed, failed) / (passed + failed)``: 0.0 for tests that never
    flipped (stable pass or stable fail, or no pass/fail observation), 1.0
    for an exact even split.
    """
    decisive = test.passed + test.failed
    if decisive == 0:
        return 0.0
    return round(2 * min(test.passed, test.failed) / decisive, _PASS_RATE_DIGITS)


def triage_ranking(report: FlakinessReport) -> tuple[TestFlakiness, ...]:
    """Return the tests that need triage, most urgent first.

    Only ``flaky``, ``newly_regressed`` and ``stable_fail`` tests are included.
    Ordering is by failure count (descending), then flakiness score
    (descending), then identifier (ascending), so the output is deterministic.
    """
    actionable = [
        test
        for test in report.tests
        if test.classification in (FLAKY, NEWLY_REGRESSED, STABLE_FAIL)
    ]
    return tuple(
        sorted(
            actionable,
            key=lambda t: (-t.failed, -flakiness_score(t), t.identifier),
        )
    )


def _test_to_dict(test: TestFlakiness) -> dict[str, object]:
    """Convert one test to a JSON-ready dict with stable key order."""
    return {
        "identifier": test.identifier,
        "classification": test.classification,
        "runs_observed": test.runs_observed,
        "passed": test.passed,
        "failed": test.failed,
        "skipped": test.skipped,
        "pass_rate": test.pass_rate,
        "duration_p95": test.duration_p95,
        "flakiness_score": flakiness_score(test),
        "observations": [
            {
                "run": obs.run_label,
                "status": obs.status,
                "duration": obs.duration,
            }
            for obs in test.observations
        ],
    }


def report_to_json(report: FlakinessReport) -> str:
    """Serialize a report to deterministic JSON.

    Tests are sorted by identifier, keys are sorted, and the run order is
    kept as given.  Includes per-classification counts.
    """
    payload = {
        "run_labels": list(report.run_labels),
        "counts": {name: report.count(name) for name in CLASSIFICATIONS},
        "tests": [_test_to_dict(test) for test in report.tests],
        "triage": [test.identifier for test in triage_ranking(report)],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _fmt(value: float | None) -> str:
    """Render an optional number for a Markdown table cell."""
    if value is None:
        return "-"
    return f"{value:.4f}"


def report_to_markdown(report: FlakinessReport) -> str:
    """Render the triage table as Markdown, ranked as in :func:`triage_ranking`.

    Columns: rank, test, classification, failed, passed, skipped, pass rate,
    flakiness score, p95 duration.  Missing values are shown as ``-``.
    """
    lines = [
        "# Flaky test triage",
        "",
        f"Runs (oldest first): {', '.join(report.run_labels)}",
        "",
    ]
    ranked = triage_ranking(report)
    if not ranked:
        lines.append("No flaky, regressed or failing tests.")
        return "\n".join(lines) + "\n"
    lines.extend(
        [
            "| Rank | Test | Classification | Failed | Passed | Skipped | "
            "Pass rate | Flakiness | p95 (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for rank, test in enumerate(ranked, start=1):
        lines.append(
            f"| {rank} | {test.identifier} | {test.classification} | "
            f"{test.failed} | {test.passed} | {test.skipped} | "
            f"{_fmt(test.pass_rate)} | {_fmt(flakiness_score(test))} | "
            f"{_fmt(test.duration_p95)} |"
        )
    return "\n".join(lines) + "\n"
