"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML report (a ``<testsuites>`` or
``<testsuite>`` root) with :mod:`xml.etree.ElementTree`. Documents that
declare a DOCTYPE or ENTITY are rejected before parsing, fail-closed, so
entity-expansion payloads never reach the parser.

``classify_runs`` aggregates the parsed results of CI runs, given in
chronological order, and classifies every executed test:

- ``stable_pass``: passed in every run where it executed;
- ``stable_fail``: failed in every run where it executed;
- ``newly_regressed``: passed at first, then failed in every later run;
- ``flaky``: any other mix of passes and failures.

Skipped outcomes and runs where a test is absent are ignored; tests that never
executed are listed separately. ``render_json`` and ``render_markdown`` emit
deterministic triage reports ranked by flakiness (outcome flips between
consecutive executed runs), then failure count, then test id.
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
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """Outcome of one test case in a single run."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class CaseReport:
    """Aggregated outcome of one test across all runs."""

    test_id: str
    classification: str
    executed: int
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "executed": self.executed,
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "flips": self.flips,
            "pass_rate": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test reports plus tests that never executed."""

    run_count: int
    tests: tuple[CaseReport, ...]
    never_executed: tuple[str, ...]

    def summary(self) -> dict[str, int]:
        counts = dict.fromkeys(CLASSIFICATIONS, 0)
        for test in self.tests:
            counts[test.classification] += 1
        return counts


def parse_junit_xml(xml_text: str | bytes) -> list[CaseResult]:
    """Parse a JUnit XML report into per-test results in document order.

    A ``<failure>`` or ``<error>`` child marks a test as failed, a
    ``<skipped>`` child as skipped, otherwise it passed. Test ids are
    ``classname::name`` (or just ``name`` without a classname). Raises
    :class:`JUnitParseError` for DOCTYPE/ENTITY declarations, malformed XML,
    an unexpected root element, or an invalid ``time`` attribute.
    """
    if isinstance(xml_text, bytes):
        xml_text = xml_text.decode("utf-8", errors="replace")
    if FORBIDDEN_DECLARATION_RE.search(xml_text):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate chronologically ordered runs into a ranked flakiness report.

    A test appearing several times within one run (e.g. retries) counts as
    failed if any attempt failed, passed if any attempt passed, else skipped;
    its duration is the longest attempt.
    """
    histories: dict[str, list[CaseResult]] = {}
    for run in runs:
        for test_id, result in sorted(_merge_attempts(run).items()):
            histories.setdefault(test_id, []).append(result)

    reports = []
    never_executed = []
    for test_id, history in sorted(histories.items()):
        executed = [result for result in history if result.outcome != SKIPPED]
        if not executed:
            never_executed.append(test_id)
            continue
        outcomes = [result.outcome for result in executed]
        passes = outcomes.count(PASSED)
        reports.append(
            CaseReport(
                test_id=test_id,
                classification=_classify(outcomes),
                executed=len(outcomes),
                passes=passes,
                failures=len(outcomes) - passes,
                skips=len(history) - len(executed),
                flips=sum(1 for prev, cur in zip(outcomes, outcomes[1:]) if prev != cur),
                pass_rate=Fraction(passes, len(outcomes)),
                duration_p95=_p95([result.duration for result in executed]),
            )
        )
    reports.sort(key=lambda report: (-report.flips, -report.failures, report.test_id))
    return FlakinessReport(len(runs), tuple(reports), tuple(never_executed))


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "summary": report.summary(),
        "tests": [test.to_dict() for test in report.tests],
        "never_executed": list(report.never_executed),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranked order."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        test_id = test.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {test.classification} "
            f"| {test.passes}/{test.executed} | {test.failures} | {test.flips} "
            f"| {test.duration_p95:.3f} |"
        )
    if report.never_executed:
        lines.append("")
        lines.append("Never executed: " + ", ".join(f"`{t}`" for t in report.never_executed))
    return "\n".join(lines) + "\n"


def _parse_testcase(case: ET.Element) -> CaseResult:
    name = case.get("name", "")
    classname = case.get("classname", "")
    test_id = f"{classname}::{name}" if classname else name
    if not test_id:
        raise JUnitParseError("testcase without name or classname")
    raw_time = case.get("time", "0") or "0"
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")
    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id, outcome, duration)


def _merge_attempts(run: Sequence[CaseResult]) -> dict[str, CaseResult]:
    priority = {SKIPPED: 0, PASSED: 1, FAILED: 2}
    merged: dict[str, CaseResult] = {}
    for result in run:
        previous = merged.get(result.test_id)
        if previous is None:
            merged[result.test_id] = result
            continue
        outcome = max(previous.outcome, result.outcome, key=priority.__getitem__)
        duration = max(previous.duration, result.duration)
        merged[result.test_id] = CaseResult(result.test_id, outcome, duration)
    return merged


def _classify(outcomes: Sequence[str]) -> str:
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if PASSED not in outcomes[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile."""
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]
