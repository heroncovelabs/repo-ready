"""Classify tests as stable or flaky from JUnit XML reports of several CI runs.

``parse_junit_runs`` parses one JUnit XML document (a ``<testsuites>`` or a
single ``<testsuite>`` root) per CI run with :mod:`xml.etree.ElementTree`.
Documents containing ``<!DOCTYPE`` or ``<!ENTITY`` anywhere are rejected with
:class:`UnsafeXMLError` before parsing, so no entity is ever defined or expanded.

``classify_runs`` aggregates the runs, given oldest first, per test id
(``classname::name``).  Skipped outcomes are ignored; over the remaining
executed outcomes a test is:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: it passed, then failed in every run from some point on
  up to and including the latest run (a single pass-to-fail transition);
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run have no executed outcome to classify and
are listed separately as ``skipped_only``.  Pass rates are exact
:class:`~fractions.Fraction` values and the duration p95 uses the
nearest-rank method over executed runs.

``render_json`` and ``render_markdown`` emit deterministic triage reports
ranked by flakiness (number of pass/fail transitions), then failure count,
then test id.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

PASS = "pass"
FAIL = "fail"
SKIP = "skip"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_UNSAFE_MARKUP_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
# When a test appears more than once in a run, the worst outcome wins.
_OUTCOME_SEVERITY = {SKIP: 0, PASS: 1, FAIL: 2}


class UnsafeXMLError(ValueError):
    """Raised when a report declares a DOCTYPE or entities."""


class JUnitParseError(ValueError):
    """Raised when a report is not well-formed JUnit XML."""


@dataclass(frozen=True)
class TestResult:
    """The outcome of one test case in one CI run."""

    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestSummary:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    outcomes: tuple[str, ...]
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
            "outcomes": list(self.outcomes),
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "transitions": self.transitions,
            "pass_rate": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked summaries of executed tests plus tests that never ran."""

    run_count: int
    summaries: tuple[TestSummary, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        counts = {
            name: sum(1 for s in self.summaries if s.classification == name)
            for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
        }
        return {
            "run_count": self.run_count,
            "counts": counts,
            "tests": [summary.to_dict() for summary in self.summaries],
            "skipped_only": list(self.skipped_only),
        }


def parse_junit_xml(document: str | bytes) -> list[TestResult]:
    """Parse one JUnit XML report into per-test results, in report order."""
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    if _UNSAFE_MARKUP_RE.search(document):
        raise UnsafeXMLError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name", "")
    classname = case.get("classname", "")
    test_id = f"{classname}::{name}" if classname else name
    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAIL
    elif "skipped" in child_tags:
        outcome = SKIP
    else:
        outcome = PASS
    try:
        duration = float(case.get("time") or 0.0)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time for test {test_id!r}") from exc
    return TestResult(test_id=test_id, outcome=outcome, duration=duration)


def parse_junit_runs(documents: Iterable[str | bytes]) -> list[list[TestResult]]:
    """Parse one JUnit XML report per CI run, preserving run order."""
    return [parse_junit_xml(document) for document in documents]


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Aggregate ordered runs (oldest first) into a ranked flakiness report."""
    history: dict[str, list[TestResult | None]] = {}
    for index, run in enumerate(runs):
        for result in _merge_duplicates(run):
            history.setdefault(result.test_id, [None] * len(runs))[index] = result

    summaries = []
    skipped_only = []
    for test_id, results in history.items():
        present = [result for result in results if result is not None]
        executed = [result for result in present if result.outcome != SKIP]
        if not executed:
            skipped_only.append(test_id)
            continue
        summaries.append(_summarize(test_id, present, executed))

    summaries.sort(key=lambda s: (-s.transitions, -s.failed, s.test_id))
    return FlakinessReport(
        run_count=len(runs),
        summaries=tuple(summaries),
        skipped_only=tuple(sorted(skipped_only)),
    )


def _merge_duplicates(run: Sequence[TestResult]) -> list[TestResult]:
    merged: dict[str, TestResult] = {}
    for result in run:
        previous = merged.get(result.test_id)
        if previous is None:
            merged[result.test_id] = result
            continue
        outcome = max(previous.outcome, result.outcome, key=_OUTCOME_SEVERITY.__getitem__)
        duration = max(previous.duration, result.duration)
        merged[result.test_id] = TestResult(result.test_id, outcome, duration)
    return list(merged.values())


def _summarize(
    test_id: str, present: list[TestResult], executed: list[TestResult]
) -> TestSummary:
    outcomes = [result.outcome for result in executed]
    passed = outcomes.count(PASS)
    failed = outcomes.count(FAIL)
    transitions = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
    if failed == 0:
        classification = STABLE_PASS
    elif passed == 0:
        classification = STABLE_FAIL
    elif transitions == 1 and outcomes[-1] == FAIL:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY
    return TestSummary(
        test_id=test_id,
        classification=classification,
        outcomes=tuple(result.outcome for result in present),
        passed=passed,
        failed=failed,
        skipped=len(present) - len(executed),
        transitions=transitions,
        pass_rate=Fraction(passed, len(executed)),
        duration_p95=_p95([result.duration for result in executed]),
    )


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile: the ceil(0.95 * n)-th smallest value."""
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)
    return ordered[rank - 1]


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranked order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Transitions | Failed | Pass rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, summary in enumerate(report.summaries, start=1):
        rate = summary.pass_rate
        lines.append(
            f"| {rank} | `{_escape_cell(summary.test_id)}` | {summary.classification} "
            f"| {summary.transitions} | {summary.failed} "
            f"| {rate.numerator}/{rate.denominator} ({float(rate):.1%}) "
            f"| {summary.duration_p95:.3f} |"
        )
    if not report.summaries:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_only]
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'")
