"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is a JUnit XML document (``<testsuites>`` or a single
``<testsuite>`` root) parsed with :mod:`xml.etree.ElementTree`.  Documents
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration are rejected before
parsing, and any malformed input raises :class:`JUnitFlakinessError`, so
entity expansion can never happen (fail-closed).

Runs are given oldest first.  For every test the executed (non-skipped)
outcomes are aggregated in run order and the test is classified as:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures up to
  the latest executed run;
* ``flaky`` -- any other mix of passes and failures.

Tests that never executed (skipped or absent in every run) are not
classified and are listed separately.  Pass rates are exact fractions and
the duration p95 uses the nearest-rank method over executed runs.  Reports
are ranked by flakiness (number of pass/fail transitions), then failure
count, then test id, and rendered as deterministic JSON or Markdown.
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

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_STATUS_PRIORITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitFlakinessError(ValueError):
    """Raised when a JUnit report is unsafe or malformed."""


@dataclass(frozen=True)
class TestOutcome:
    """The outcome of one test case in one run."""

    __test__ = False  # not a pytest test class

    test_id: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "history": list(self.history),
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "transitions": self.transitions,
            "pass_rate": _format_fraction(self.pass_rate),
            "pass_rate_percent": _percent(self.pass_rate),
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test statistics plus tests that never executed."""

    run_count: int
    tests: tuple[TestStats, ...]
    never_executed: tuple[str, ...]


def parse_junit_xml(text: str) -> list[TestOutcome]:
    """Parse one JUnit XML document into per-test outcomes.

    Duplicate test ids within a run (e.g. retries) are merged: any failure
    wins over a pass, which wins over a skip; the longest duration is kept.
    """
    if _FORBIDDEN_DECL_RE.search(text):
        raise JUnitFlakinessError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JUnitFlakinessError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in _ROOT_TAGS:
        raise JUnitFlakinessError(f"unexpected root element <{root.tag}>")

    merged: dict[str, TestOutcome] = {}
    for case in root.iter("testcase"):
        outcome = _parse_testcase(case)
        previous = merged.get(outcome.test_id)
        if previous is not None:
            status = max(
                previous.status, outcome.status, key=_STATUS_PRIORITY.__getitem__
            )
            duration = max(previous.duration, outcome.duration)
            outcome = TestOutcome(outcome.test_id, status, duration)
        merged[outcome.test_id] = outcome
    return [merged[test_id] for test_id in sorted(merged)]


def _parse_testcase(case: ET.Element) -> TestOutcome:
    name = (case.get("name") or "").strip()
    if not name:
        raise JUnitFlakinessError("testcase without a name")
    classname = (case.get("classname") or "").strip()
    test_id = f"{classname}.{name}" if classname else name

    raw_time = case.get("time", "0") or "0"
    try:
        duration = float(raw_time)
    except ValueError:
        raise JUnitFlakinessError(f"invalid time for {test_id!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise JUnitFlakinessError(f"invalid time for {test_id!r}")

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return TestOutcome(test_id, status, duration)


def analyze_junit_runs(xml_runs: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML documents (oldest first) and classify every test."""
    return classify_runs([parse_junit_xml(text) for text in xml_runs])


def classify_runs(runs: Sequence[Sequence[TestOutcome]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked report.

    A test absent from a run is recorded as skipped for that run.
    """
    by_run = [{outcome.test_id: outcome for outcome in run} for run in runs]
    test_ids = sorted({test_id for run in by_run for test_id in run})

    stats: list[TestStats] = []
    never_executed: list[str] = []
    for test_id in test_ids:
        outcomes = [run.get(test_id) for run in by_run]
        history = tuple(o.status if o else SKIPPED for o in outcomes)
        executed = [o for o in outcomes if o is not None and o.status != SKIPPED]
        if not executed:
            never_executed.append(test_id)
            continue
        statuses = [o.status for o in executed]
        passed = statuses.count(PASSED)
        stats.append(
            TestStats(
                test_id=test_id,
                classification=_classify(statuses),
                history=history,
                passed=passed,
                failed=len(statuses) - passed,
                skipped=len(history) - len(statuses),
                transitions=sum(a != b for a, b in zip(statuses, statuses[1:])),
                pass_rate=Fraction(passed, len(statuses)),
                duration_p95=_p95([o.duration for o in executed]),
            )
        )

    stats.sort(key=lambda s: (-s.transitions, -s.failed, s.test_id))
    return FlakinessReport(len(runs), tuple(stats), tuple(never_executed))


def _classify(statuses: Sequence[str]) -> str:
    if FAILED not in statuses:
        return STABLE_PASS
    if PASSED not in statuses:
        return STABLE_FAIL
    first_failure = statuses.index(FAILED)
    if first_failure > 0 and PASSED not in statuses[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float:
    ordered = sorted(durations)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _format_fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _percent(value: Fraction) -> float:
    return round(float(value * 100), 2)


def report_to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "tests": [s.to_dict() for s in report.tests],
        "never_executed": list(report.never_executed),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def report_to_markdown(report: FlakinessReport) -> str:
    """Render the report as a ranked Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Transitions "
        "| p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, s in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(s.test_id)} | {s.classification} "
            f"| {_format_fraction(s.pass_rate)} ({_percent(s.pass_rate):.2f}%) "
            f"| {s.failed} | {s.transitions} | {s.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.extend(["", "_No executed tests._"])
    if report.never_executed:
        lines.extend(["", "Never executed (skipped in every run):", ""])
        lines.extend(f"- {_escape_cell(t)}" for t in report.never_executed)
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
