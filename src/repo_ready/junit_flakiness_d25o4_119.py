"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML report.  Runs are supplied in chronological order;
the parser (``junit_parser.parse_junit_xml``) normalises each one and this
module folds the outcomes of every run into per-test histories.

Classification (deterministic, evaluated on the ordered history of one test,
where ``S`` means the test was observed as skipped and is excluded from pass
rates):

* ``stable_pass``      - every observed run passed.
* ``stable_fail``      - every observed run failed.
* ``newly_regressed``  - the test passed in the earlier runs and failed in the
  most recent observed run (a pass->fail transition at the end of history).
* ``flaky``            - the test both passed and failed in its history and
  is not ``newly_regressed``.

A test that was only ever skipped is ``skipped_only``; such tests are reported
but are not ranked.  Pass rate is ``passed / (passed + failed)`` rounded to
six decimals, or ``None`` when there is no executed run.  Duration p95 uses the
nearest-rank method over the sorted durations of the executed runs.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from repo_ready.junit_parser import FAILED, PASSED, SKIPPED, parse_junit_xml

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
SKIPPED_ONLY = "skipped_only"

CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED, SKIPPED_ONLY)

_PASS_RATE_DECIMALS = 6


@dataclass(frozen=True)
class RunInput:
    """One CI run: a label and its JUnit XML report text."""

    label: str
    xml_text: str


@dataclass(frozen=True)
class TestHistory:
    """Ordered outcomes of one test across the runs it appeared in.

    ``outcomes`` holds ``passed``/``failed``/``skipped`` per run, in run order.
    ``durations`` holds the seconds of each executed (non-skipped) run that
    reported a ``time`` attribute, in run order.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    outcomes: tuple[str, ...]
    durations: tuple[float, ...]


@dataclass(frozen=True)
class TestClassification:
    """Classification and statistics for one test identifier."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float | None
    failure_count: int
    duration_p95: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Classifications for all tests, sorted by flakiness then failures."""

    __test__ = False  # not a pytest test class

    run_labels: tuple[str, ...]
    tests: tuple[TestClassification, ...]

    def count(self, classification: str) -> int:
        """Number of tests carrying ``classification``."""
        return sum(1 for test in self.tests if test.classification == classification)


def _validate_run_label(label: object) -> str:
    if not isinstance(label, str):
        raise TypeError("run label must be a str")
    if not label.strip():
        raise ValueError("run label must not be empty")
    return label


def _validate_runs(runs: Iterable[RunInput]) -> tuple[RunInput, ...]:
    ordered = tuple(runs)
    if not ordered:
        raise ValueError("at least one run is required")
    seen: set[str] = set()
    for run in ordered:
        if not isinstance(run, RunInput):
            raise TypeError("runs must be RunInput instances")
        label = _validate_run_label(run.label)
        if label in seen:
            raise ValueError(f"duplicate run label: {label!r}")
        seen.add(label)
        if not isinstance(run.xml_text, str):
            raise TypeError("run xml_text must be a str")
    return ordered


def _case_duration(xml_text: str) -> dict[str, float]:
    """Map identifier -> seconds for every ``<testcase>`` with a valid ``time``.

    Durations are read here (the shared parser drops attributes).  Malformed
    or negative ``time`` values are ignored rather than failing the run.
    """
    # The XML has already been validated by parse_junit_xml, so it is safe to
    # parse again; DOCTYPE payloads never reach this point.
    durations: dict[str, float] = {}
    text = xml_text.lstrip("\N{ZERO WIDTH NO-BREAK SPACE}")
    if not text.strip():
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
            durations.setdefault(identifier, value)
    return durations


def collect_histories(runs: Iterable[RunInput]) -> tuple[TestHistory, ...]:
    """Fold ordered JUnit runs into one :class:`TestHistory` per identifier.

    A test absent from a run contributes no outcome for that run.  The
    result is sorted by identifier.

    Raises:
        TypeError: for non-``RunInput`` items or non-string fields.
        ValueError: for an empty run sequence, an empty or duplicate label, or
            a malformed/DOCTYPE report (propagated from the parser).
    """
    ordered = _validate_runs(runs)
    outcomes: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for run in ordered:
        summary = parse_junit_xml(run.xml_text)
        run_durations = _case_duration(run.xml_text)
        seen_in_run: dict[str, str] = {}
        for case in summary.cases:
            # Several cases with one identifier in a run: a failure wins.
            previous = seen_in_run.get(case.identifier)
            if previous == FAILED or case.status == FAILED:
                seen_in_run[case.identifier] = FAILED
            elif previous is None or previous == SKIPPED:
                seen_in_run[case.identifier] = case.status
        for identifier, status in seen_in_run.items():
            outcomes.setdefault(identifier, []).append(status)
            if status != SKIPPED and identifier in run_durations:
                durations.setdefault(identifier, []).append(run_durations[identifier])
    return tuple(
        TestHistory(
            identifier=identifier,
            outcomes=tuple(outcomes[identifier]),
            durations=tuple(durations.get(identifier, ())),
        )
        for identifier in sorted(outcomes)
    )


def classify_outcomes(outcomes: Sequence[str]) -> str:
    """Classify an ordered outcome history (``passed``/``failed``/``skipped``).

    Raises:
        ValueError: for an unknown status, or when ``outcomes`` is empty.
    """
    if not outcomes:
        raise ValueError("outcome history must not be empty")
    for status in outcomes:
        if status not in (PASSED, FAILED, SKIPPED):
            raise ValueError(f"unknown outcome status: {status!r}")
    executed = [status for status in outcomes if status != SKIPPED]
    if not executed:
        return SKIPPED_ONLY
    if all(status == PASSED for status in executed):
        return STABLE_PASS
    if all(status == FAILED for status in executed):
        return STABLE_FAIL
    # Newly regressed: every earlier executed run passed and the latest failed.
    # A failure earlier in the history makes the test flaky instead.
    if executed[-1] == FAILED and all(s == PASSED for s in executed[:-1]):
        return NEWLY_REGRESSED
    return FLAKY


def pass_rate(passed: int, failed: int) -> float | None:
    """``passed / (passed + failed)`` to six decimals; ``None`` if nothing ran.

    Raises:
        ValueError: if either count is negative.
    """
    if passed < 0 or failed < 0:
        raise ValueError("counts must not be negative")
    executed = passed + failed
    if executed == 0:
        return None
    return round(passed / executed, _PASS_RATE_DECIMALS)


def duration_p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile of ``durations``; ``None`` when empty.

    The rank is ``ceil(0.95 * n)`` (1-based) over the sorted values, so for
    ten values the p95 is the 10th (largest) value and for twenty it is the
    19th.

    Raises:
        ValueError: if any duration is negative or not finite.
    """
    if not durations:
        return None
    for value in durations:
        if not math.isfinite(value) or value < 0:
            raise ValueError("durations must be finite and non-negative")
    ordered = sorted(durations)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def classify_history(history: TestHistory) -> TestClassification:
    """Compute the :class:`TestClassification` for one :class:`TestHistory`."""
    passed = history.outcomes.count(PASSED)
    failed = history.outcomes.count(FAILED)
    skipped = history.outcomes.count(SKIPPED)
    return TestClassification(
        identifier=history.identifier,
        classification=classify_outcomes(history.outcomes),
        runs=len(history.outcomes),
        passed=passed,
        failed=failed,
        skipped=skipped,
        pass_rate=pass_rate(passed, failed),
        failure_count=failed,
        duration_p95=duration_p95(history.durations),
    )


def _flakiness_key(test: TestClassification) -> tuple:
    """Sort key: flakiest first, then most failures, then identifier.

    Flakiness is ``1 - pass_rate`` for tests with a pass rate in (0, 1) only;
    other tests rank by their failure count alone.
    """
    if test.pass_rate is None:
        flakiness = 0.0
    else:
        flakiness = 1.0 - test.pass_rate
    is_flaky = test.classification in (FLAKY, NEWLY_REGRESSED)
    return (
        0 if is_flaky else 1,
        -flakiness,
        -test.failure_count,
        test.identifier,
    )


def build_report(runs: Iterable[RunInput]) -> FlakinessReport:
    """Aggregate ordered CI runs into a deterministic :class:`FlakinessReport`.

    Tests are ranked by flakiness (flaky and newly regressed first, then by
    pass rate ascending), then by failure count descending, then identifier.

    Raises:
        TypeError / ValueError: as for :func:`collect_histories`.
    """
    ordered = _validate_runs(runs)
    histories = collect_histories(ordered)
    classified = [classify_history(history) for history in histories]
    classified.sort(key=_flakiness_key)
    return FlakinessReport(
        run_labels=tuple(run.label for run in ordered),
        tests=tuple(classified),
    )


def report_to_dict(report: FlakinessReport) -> dict:
    """Plain, JSON-ready dict with keys in a fixed order."""
    return {
        "run_labels": list(report.run_labels),
        "summary": {name: report.count(name) for name in CLASSIFICATIONS},
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "runs": test.runs,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": test.pass_rate,
                "failure_count": test.failure_count,
                "duration_p95": test.duration_p95,
            }
            for test in report.tests
        ],
    }


def report_to_json(report: FlakinessReport) -> str:
    """Deterministic JSON text (sorted keys, two-space indent, trailing newline)."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def _md_cell(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value).replace("|", "\\|")


def report_to_markdown(report: FlakinessReport) -> str:
    """Markdown triage table, ranked in the same order as :attr:`FlakinessReport.tests`."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs (in order): {', '.join(report.run_labels)}",
        "",
        "| Rank | Test | Classification | Runs | Passed | Failed | Skipped "
        "| Pass rate | Failures | Duration p95 (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            "| "
            + " | ".join(
                _md_cell(value)
                for value in (
                    rank,
                    test.identifier,
                    test.classification,
                    test.runs,
                    test.passed,
                    test.failed,
                    test.skipped,
                    test.pass_rate,
                    test.failure_count,
                    test.duration_p95,
                )
            )
            + " |"
        )
    return "\n".join(lines) + "\n"
