"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit report (``<testsuites>`` or a bare
``<testsuite>``) with :mod:`xml.etree.ElementTree`. Documents containing a
DOCTYPE or ENTITY declaration are rejected before parsing, so entity
expansion attacks fail closed with :class:`UnsafeXMLError`.

``aggregate_runs`` combines parsed runs, ordered oldest first, into one
:class:`TestSummary` per test. Skipped executions do not count towards the
pass rate. Tests with at least one executed run are classified as:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run are listed separately in
``FlakinessReport.skipped_only``. ``report_to_json`` and
``report_to_markdown`` render the report ranked by flip rate (how often the
outcome changed between consecutive executed runs), then failure count,
then test id, so identical input always yields identical output.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Sequence

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

# Worst outcome wins when a test id appears more than once in a single run.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class UnsafeXMLError(ValueError):
    """Raised when a JUnit document contains DOCTYPE or ENTITY declarations."""


@dataclass(frozen=True)
class TestOutcome:
    """Result of one test case in one run."""

    __test__ = False  # Not a pytest test class.

    test_id: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestSummary:
    """Aggregated history of one test across all runs."""

    __test__ = False  # Not a pytest test class.

    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    transitions: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float
    history: tuple[str, ...]

    @property
    def executed(self) -> int:
        return self.passes + self.failures


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked summaries plus the ids of tests that never executed."""

    run_count: int
    tests: tuple[TestSummary, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(document: str | bytes) -> list[TestOutcome]:
    """Parse one JUnit XML report into test outcomes in document order.

    ``bytes`` must be UTF-8. Any DOCTYPE or ENTITY declaration raises
    :class:`UnsafeXMLError`; malformed XML or an unexpected root element
    raises ``ValueError``. ``<error>`` counts as a failure, and missing or
    invalid ``time`` attributes count as zero seconds.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("JUnit XML bytes must be UTF-8") from exc
    if not isinstance(document, str):
        raise TypeError(f"document must be str or bytes, not {type(document).__name__}")
    if _FORBIDDEN_DECLARATION_RE.search(document):
        raise UnsafeXMLError("DOCTYPE and ENTITY declarations are not allowed")

    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise ValueError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise ValueError(f"unexpected JUnit root element <{root.tag}>")

    return [_parse_testcase(case) for case in root.iter("testcase")]


def aggregate_runs(runs: Sequence[Iterable[TestOutcome]]) -> FlakinessReport:
    """Aggregate parsed runs, ordered oldest first, into a ranked report.

    A test missing from a run is treated as skipped in that run.
    """
    per_run: list[dict[str, TestOutcome]] = []
    for run in runs:
        outcomes: dict[str, TestOutcome] = {}
        for outcome in run:
            previous = outcomes.get(outcome.test_id)
            if previous is None or (
                _OUTCOME_SEVERITY[outcome.status] > _OUTCOME_SEVERITY[previous.status]
            ):
                outcomes[outcome.test_id] = outcome
        per_run.append(outcomes)

    test_ids = sorted({test_id for outcomes in per_run for test_id in outcomes})
    summaries: list[TestSummary] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        history = [outcomes.get(test_id) for outcomes in per_run]
        summary = _summarise(test_id, history)
        if summary is None:
            skipped_only.append(test_id)
        else:
            summaries.append(summary)

    summaries.sort(key=lambda s: (-s.flip_rate, -s.failures, s.test_id))
    return FlakinessReport(len(per_run), tuple(summaries), tuple(skipped_only))


def analyze_junit_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit documents, ordered oldest first, and aggregate them."""
    return aggregate_runs([parse_junit_xml(document) for document in documents])


def report_to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "test_id": s.test_id,
                "classification": s.classification,
                "passes": s.passes,
                "failures": s.failures,
                "skips": s.skips,
                "transitions": s.transitions,
                "pass_rate": round(float(s.pass_rate), 4),
                "pass_rate_exact": str(s.pass_rate),
                "flip_rate": round(float(s.flip_rate), 4),
                "duration_p95": s.duration_p95,
                "history": list(s.history),
            }
            for rank, s in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def report_to_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [f"## Flaky test triage ({report.run_count} runs)", ""]
    if report.tests:
        lines.append(
            "| Rank | Test | Classification | Pass rate | Failures | Flip rate | p95 (s) |"
        )
        lines.append("| ---: | --- | --- | ---: | ---: | ---: | ---: |")
        for rank, s in enumerate(report.tests, start=1):
            lines.append(
                f"| {rank} | `{_escape_cell(s.test_id)}` | {s.classification} "
                f"| {float(s.pass_rate):.1%} ({s.passes}/{s.executed}) | {s.failures} "
                f"| {float(s.flip_rate):.2f} | {s.duration_p95:.3f} |"
            )
    else:
        lines.append("_No executed tests._")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"


def _parse_testcase(case: ET.Element) -> TestOutcome:
    name = case.get("name", "").strip()
    classname = case.get("classname", "").strip()
    test_id = f"{classname}::{name}" if classname else name
    if case.find("failure") is not None or case.find("error") is not None:
        status = FAILED
    elif case.find("skipped") is not None:
        status = SKIPPED
    else:
        status = PASSED
    return TestOutcome(test_id, status, _parse_duration(case.get("time")))


def _parse_duration(raw: str | None) -> float:
    try:
        duration = float(raw) if raw is not None else 0.0
    except ValueError:
        return 0.0
    return duration if math.isfinite(duration) and duration > 0 else 0.0


def _summarise(test_id: str, history: list[TestOutcome | None]) -> TestSummary | None:
    statuses = tuple(SKIPPED if outcome is None else outcome.status for outcome in history)
    executed = [outcome for outcome in history if outcome is not None and outcome.status != SKIPPED]
    if not executed:
        return None

    executed_statuses = [outcome.status for outcome in executed]
    passes = executed_statuses.count(PASSED)
    failures = len(executed_statuses) - passes
    transitions = sum(a != b for a, b in zip(executed_statuses, executed_statuses[1:]))
    return TestSummary(
        test_id=test_id,
        classification=_classify(executed_statuses, passes, failures, transitions),
        passes=passes,
        failures=failures,
        skips=len(statuses) - len(executed),
        transitions=transitions,
        pass_rate=Fraction(passes, len(executed)),
        flip_rate=Fraction(transitions, len(executed) - 1) if len(executed) > 1 else Fraction(0),
        duration_p95=_p95([outcome.duration for outcome in executed]),
        history=statuses,
    )


def _classify(statuses: list[str], passes: int, failures: int, transitions: int) -> str:
    if failures == 0:
        return STABLE_PASS
    if passes == 0:
        return STABLE_FAIL
    if transitions == 1 and statuses[0] == PASSED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile."""
    ordered = sorted(durations)
    index = math.ceil(0.95 * len(ordered)) - 1
    return ordered[index]


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
