"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML report.  Runs are supplied in chronological order.
Every test identifier seen in at least one run is classified as:

Outcomes are judged over the ordered pass/fail runs of a test (skipped runs
are ignored):

* ``stable_pass``      - every judged outcome is ``passed``.
* ``stable_fail``      - every judged outcome is ``failed``.
* ``newly_regressed``  - the history is passes followed by failures only: it
  opens with a pass, ends with a failure, and never passes after the first
  failure.
* ``flaky``            - any other mix, i.e. the test both passed and failed
  and flipped back after a failure (for example fail-then-pass).

Skipped outcomes are not evidence either way: they are excluded from pass
rates and do not change the classification.  A test observed only as skipped
is classified ``stable_pass`` only if it has passing evidence; otherwise it is
left out of the classification (``skipped_only`` list) so it cannot be
mislabelled.

XML parsing is delegated to :func:`repo_ready.junit_parser.parse_junit_xml`,
which rejects DOCTYPE/ENTITY payloads fail-closed.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from repo_ready.junit_parser import FAILED, PASSED, SKIPPED, parse_junit_xml

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)


@dataclass(frozen=True)
class TestRunRecord:
    """One observed run of one test.

    ``duration`` is the test's wall-clock time in seconds (``None`` when the
    report did not carry a ``time`` attribute).  Only the summary outcome is
    stored here; no failure text is retained.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float | None = None


@dataclass(frozen=True)
class TestHistory:
    """Aggregated outcomes of one test across ordered runs."""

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


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every test seen across the ordered runs."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestHistory, ...]
    skipped_only: tuple[str, ...] = field(default=())


def _validate_status(status: object) -> str:
    if status not in (PASSED, FAILED, SKIPPED):
        raise ValueError(f"unknown status: {status!r}")
    return status  # type: ignore[return-value]


def _validate_identifier(identifier: object) -> str:
    if not isinstance(identifier, str) or not identifier.strip():
        raise ValueError("identifier must be a non-empty string")
    return identifier


def _validate_duration(duration: object) -> float | None:
    if duration is None:
        return None
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise ValueError("duration must be a non-negative number or None")
    value = float(duration)
    if math.isnan(value) or math.isinf(value) or value < 0:
        raise ValueError("duration must be a finite non-negative number")
    return value


def duration_p95(durations: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile of ``durations``.

    The nearest-rank method picks the value at 1-based rank
    ``ceil(0.95 * n)``, so for ``n`` values the result is always an observed
    value.  Returns ``None`` for an empty sequence.
    """
    if not durations:
        return None
    ordered = sorted(float(value) for value in durations)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str | None:
    """Classify an ordered sequence of pass/fail outcomes.

    Returns ``None`` when there is no pass/fail evidence (skipped only).
    """
    outcomes = [status for status in statuses if status != SKIPPED]
    if not outcomes:
        return None
    if all(status == PASSED for status in outcomes):
        return STABLE_PASS
    if all(status == FAILED for status in outcomes):
        return STABLE_FAIL
    # Regression: the judged history is PASS+ followed by FAIL+ (it passed,
    # then started failing and never recovered).  A pass after a failure
    # means the test flipped, so that case stays flaky.
    first_fail = outcomes.index(FAILED)
    if (
        outcomes[0] == PASSED
        and outcomes[-1] == FAILED
        and all(status == FAILED for status in outcomes[first_fail:])
    ):
        return NEWLY_REGRESSED
    return FLAKY


def aggregate_runs(
    runs: Iterable[Iterable[TestRunRecord]],
) -> FlakinessReport:
    """Classify tests across ordered runs.

    ``runs`` is an ordered iterable (oldest first); each run is an iterable of
    :class:`TestRunRecord`.  A test may appear at most once per run.

    Raises:
        ValueError: on a malformed record or a test listed twice in one run.
    """
    ordered_runs: list[list[TestRunRecord]] = []
    for run in runs:
        records = list(run)
        seen: set[str] = set()
        for record in records:
            if not isinstance(record, TestRunRecord):
                raise ValueError("each record must be a TestRunRecord")
            _validate_identifier(record.identifier)
            _validate_status(record.status)
            _validate_duration(record.duration)
            if record.identifier in seen:
                raise ValueError(
                    f"test listed twice in one run: {record.identifier!r}"
                )
            seen.add(record.identifier)
        ordered_runs.append(records)

    history: dict[str, list[tuple[str, float | None]]] = {}
    for records in ordered_runs:
        for record in records:
            history.setdefault(record.identifier, []).append(
                (record.status, record.duration)
            )

    tests: list[TestHistory] = []
    skipped_only: list[str] = []
    for identifier in sorted(history):
        observations = history[identifier]
        statuses = [status for status, _ in observations]
        classification = _classify(statuses)
        if classification is None:
            skipped_only.append(identifier)
            continue
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        skipped = statuses.count(SKIPPED)
        judged = passed + failed
        durations = [d for _, d in observations if d is not None]
        tests.append(
            TestHistory(
                identifier=identifier,
                classification=classification,
                runs=len(statuses),
                passed=passed,
                failed=failed,
                skipped=skipped,
                pass_rate=round(passed / judged, 6) if judged else None,
                duration_p95=duration_p95(durations),
                failure_count=failed,
            )
        )
    return FlakinessReport(
        run_count=len(ordered_runs),
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )


def records_from_junit_xml(xml_text: str) -> list[TestRunRecord]:
    """Parse one JUnit XML report into :class:`TestRunRecord` values.

    Durations are read from the ``time`` attribute of each ``<testcase>``
    element when present.  Raises ``ValueError`` for DOCTYPE payloads or
    malformed XML (see :func:`parse_junit_xml`).
    """
    summary = parse_junit_xml(xml_text)
    durations = _durations_by_identifier(xml_text)
    records: list[TestRunRecord] = []
    counts: dict[str, int] = {}
    for case in summary.cases:
        # Duplicate identifiers within one report: keep report order.
        index = counts.get(case.identifier, 0)
        counts[case.identifier] = index + 1
        values = durations.get(case.identifier, [])
        duration = values[index] if index < len(values) else None
        records.append(
            TestRunRecord(identifier=case.identifier, status=case.status, duration=duration)
        )
    return records


def _durations_by_identifier(xml_text: str) -> Mapping[str, list[float | None]]:
    """Map identifiers to durations in report order (helper for JUnit time)."""
    import xml.etree.ElementTree as ET

    from repo_ready.junit_parser import _junit_outcome, _local_name

    text = xml_text.lstrip("\N{ZERO WIDTH NO-BREAK SPACE}")
    if not text.strip():
        return {}
    root = ET.fromstring(text)
    result: dict[str, list[float | None]] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        identifier = _junit_outcome(element).identifier
        raw = element.get("time")
        duration: float | None = None
        if raw is not None:
            try:
                duration = _validate_duration(float(raw))
            except ValueError:
                duration = None
        result.setdefault(identifier, []).append(duration)
    return result


def _ranking_key(test: TestHistory) -> tuple[float, int, str]:
    """Sort key: most flaky first, then most failures, then identifier.

    Flakiness is ``1 - pass_rate`` for tests with judged outcomes; tests with
    no judged outcome rank last among equals.  Ties are broken by failure
    count (descending) and identifier (ascending) so output is deterministic.
    """
    flakiness = 0.0 if test.pass_rate is None else round(1.0 - test.pass_rate, 6)
    return (-flakiness, -test.failure_count, test.identifier)


def ranked_tests(report: FlakinessReport) -> tuple[TestHistory, ...]:
    """Return the report's tests ranked by flakiness, then failure count."""
    return tuple(sorted(report.tests, key=_ranking_key))


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-ready dict with keys in deterministic order."""
    return {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "runs": test.runs,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": test.pass_rate,
                "duration_p95": test.duration_p95,
                "failure_count": test.failure_count,
            }
            for test in ranked_tests(report)
        ],
    }


def to_json(report: FlakinessReport) -> str:
    """Serialize the report to deterministic, sorted-key JSON."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _cell(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6f}".rstrip("0").rstrip(".") if value else "0"
    return str(value).replace("|", "\\|")


def to_markdown(report: FlakinessReport) -> str:
    """Render a Markdown triage table ranked by flakiness and failure count."""
    lines = [
        f"# Flaky-test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Runs | Passed | Failed | Skipped "
        "| Pass rate | p95 duration (s) | Failures |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(ranked_tests(report), start=1):
        lines.append(
            "| "
            + " | ".join(
                _cell(value)
                for value in (
                    rank,
                    test.identifier,
                    test.classification,
                    test.runs,
                    test.passed,
                    test.failed,
                    test.skipped,
                    test.pass_rate,
                    test.duration_p95,
                    test.failure_count,
                )
            )
            + " |"
        )
    if report.skipped_only:
        lines.extend(["", "Skipped in every run (not classified):", ""])
        lines.extend(f"- {name.replace('|', chr(92) + '|')}" for name in report.skipped_only)
    return "\n".join(lines) + "\n"
