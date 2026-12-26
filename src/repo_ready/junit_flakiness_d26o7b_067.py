"""Classify flaky tests from JUnit XML reports collected over several CI runs.

``parse_junit_run`` turns one JUnit XML document (a ``<testsuites>`` or a
single ``<testsuite>`` root) into per-test results.  Documents are parsed with
:mod:`xml.etree.ElementTree`; any ``<!DOCTYPE`` or ``<!ENTITY`` declaration is
rejected before parsing (fail-closed), so no entity is ever defined or
expanded.  Byte input must be UTF-8 so the check cannot be bypassed through
another encoding.

``classify_runs`` aggregates results from runs given oldest first.  Skipped
executions are ignored; the remaining outcome sequence of each test decides
its status:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run carry no signal and are listed
separately.  Pass rates are exact :class:`fractions.Fraction` values and the
duration p95 uses the nearest-rank method over executed runs.

``render_json`` and ``render_markdown`` emit deterministic triage reports,
ranked by flakiness (outcome flips per consecutive executed pair), then by
failure count, then by test id.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})


class UnsafeXMLError(ValueError):
    """Raised when a JUnit document contains a DOCTYPE or ENTITY declaration."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test in one run; ``status`` is passed/failed/skipped."""

    test_id: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated history of one test across runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    status: str
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "status": self.status,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "pass_rate": str(self.pass_rate),
            "flakiness": str(self.flakiness),
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked test statistics plus ids of tests never executed."""

    runs: int
    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "runs": self.runs,
            "tests": [stats.to_dict() for stats in self.tests],
            "skipped_only": list(self.skipped_only),
        }


def parse_junit_run(document: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML document into per-test results in report order."""
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("JUnit XML bytes must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECL_RE.search(document):
        raise UnsafeXMLError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise ValueError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise ValueError(f"unexpected JUnit root element: {root.tag!r}")
    return [_parse_case(case) for case in root.iter("testcase")]


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name")
    if not name:
        raise ValueError("testcase without a name")
    classname = case.get("classname")
    test_id = f"{classname}::{name}" if classname else name
    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    raw_time = case.get("time", "0")
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise ValueError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid time {raw_time!r} for {test_id}")
    return CaseResult(test_id, status, duration)


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate per-run results, given oldest run first, into a ranked report.

    A test reported several times in one run (e.g. by a rerun plugin) counts
    as failed in that run if any report failed, else passed if any passed.
    """
    histories: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for run in runs:
        run_status: dict[str, str] = {}
        for case in run:
            run_status[case.test_id] = _merge_status(run_status.get(case.test_id), case.status)
            if case.status != SKIPPED:
                durations.setdefault(case.test_id, []).append(case.duration)
        for test_id, status in run_status.items():
            histories.setdefault(test_id, []).append(status)

    tests = []
    skipped_only = []
    for test_id, history in histories.items():
        executed = [status for status in history if status != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        passed = executed.count(PASSED)
        flips = sum(1 for prev, cur in zip(executed, executed[1:]) if prev != cur)
        tests.append(
            TestStats(
                test_id=test_id,
                status=_classify(executed),
                passed=passed,
                failed=len(executed) - passed,
                skipped=len(history) - len(executed),
                pass_rate=Fraction(passed, len(executed)),
                flakiness=Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0),
                duration_p95=_p95(durations[test_id]),
            )
        )
    tests.sort(key=lambda stats: (-stats.flakiness, -stats.failed, stats.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(sorted(skipped_only)))


def analyze_junit_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML documents, oldest run first, and classify the tests."""
    return classify_runs([parse_junit_run(document) for document in documents])


def _merge_status(previous: str | None, current: str) -> str:
    if previous is None:
        return current
    for status in (FAILED, PASSED):
        if status in (previous, current):
            return status
    return SKIPPED


def _classify(executed: list[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def render_json(report: FlakinessReport) -> str:
    """Render the report as sorted, indented JSON."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        f"## Flaky test triage ({report.runs} runs)",
        "",
        "| Rank | Test | Status | Pass rate | Failures | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(stats.test_id)} | {stats.status} "
            f"| {stats.passed}/{stats.passed + stats.failed} | {stats.failed} "
            f"| {stats.flakiness} | {stats.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- {_escape_cell(test_id)}" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
