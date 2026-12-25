"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Documents that carry
a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected before
parsing (fail-closed), so no entity is ever defined or expanded.

Outcomes of every test are aggregated across the runs in the order given
(oldest first).  Skipped executions are ignored for classification; a test is

* ``stable_pass`` when every executed run passed,
* ``stable_fail`` when every executed run failed,
* ``newly_regressed`` when it passed at first and failed in every run since
  its first failure (exactly one pass-to-fail transition, none back),
* ``flaky`` otherwise (it recovered after failing at least once).

Tests that were skipped in every run they appeared in are listed separately.
Pass rates are exact fractions and ``p95`` durations use the nearest-rank
method.  Reports are ranked by status transitions, then failure count, then
test identifier, so the JSON and Markdown output is fully deterministic.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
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
_SKIPPED_TAGS = frozenset({"skipped"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
# Merging duplicate cases within one run keeps the most severe status.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JunitParseError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """Outcome of one test case in a single run."""

    test_id: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passed: int
    failed: int
    skipped: int
    transitions: int
    duration_p95: float
    history: tuple[str, ...]

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passed + self.failed

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed runs that passed."""
        return Fraction(self.passed, self.executed)


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test statistics for a sequence of runs."""

    run_count: int
    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]


def _reject_declarations(text: str) -> None:
    if _FORBIDDEN_DECL_RE.search(text):
        raise JunitParseError("DOCTYPE/ENTITY declarations are not allowed")


def _case_status(case: ET.Element) -> str:
    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        return FAILED
    if child_tags & _SKIPPED_TAGS:
        return SKIPPED
    return PASSED


def _case_duration(case: ET.Element) -> float:
    raw = case.get("time")
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise JunitParseError(f"invalid testcase time: {raw!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise JunitParseError(f"invalid testcase time: {raw!r}")
    return duration


def parse_junit_xml(source: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into case results in document order.

    Accepts a ``<testsuites>`` or ``<testsuite>`` root; nested suites are
    searched recursively.  The test identifier is ``classname::name`` or just
    ``name`` when no class is given.
    """
    if isinstance(source, bytes):
        try:
            text = source.decode("utf-8")
        except UnicodeDecodeError:
            raise JunitParseError("report is not valid UTF-8") from None
    else:
        text = source
    _reject_declarations(text)
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JunitParseError(f"malformed XML: {exc}") from None
    if root.tag not in _ROOT_TAGS:
        raise JunitParseError(f"unexpected root element: {root.tag!r}")

    results = []
    for case in root.iter("testcase"):
        name = case.get("name", "").strip()
        if not name:
            raise JunitParseError("testcase without a name")
        classname = case.get("classname", "").strip()
        test_id = f"{classname}::{name}" if classname else name
        results.append(CaseResult(test_id, _case_status(case), _case_duration(case)))
    return tuple(results)


def _merge_run(cases: Iterable[CaseResult]) -> dict[str, CaseResult]:
    """Collapse duplicate test ids in one run, keeping the worst outcome."""
    merged: dict[str, CaseResult] = {}
    for case in cases:
        previous = merged.get(case.test_id)
        if previous is None:
            merged[case.test_id] = case
            continue
        status = max(previous.status, case.status, key=_SEVERITY.__getitem__)
        merged[case.test_id] = CaseResult(
            case.test_id, status, max(previous.duration, case.duration)
        )
    return merged


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; ``0.0`` when there are no samples."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = math.ceil(len(ordered) * 95 / 100)
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(status == FAILED for status in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _count_transitions(executed: Sequence[str]) -> int:
    return sum(1 for before, after in zip(executed, executed[1:]) if before != after)


def analyze_runs(runs: Sequence[Iterable[CaseResult]]) -> FlakinessReport:
    """Aggregate case results of ordered runs (oldest first) into a report."""
    merged_runs = [_merge_run(run) for run in runs]
    test_ids = sorted({test_id for run in merged_runs for test_id in run})

    stats = []
    skipped_only = []
    for test_id in test_ids:
        appearances = [run[test_id] for run in merged_runs if test_id in run]
        executed = [case.status for case in appearances if case.status != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        stats.append(
            TestStats(
                test_id=test_id,
                classification=_classify(executed),
                passed=executed.count(PASSED),
                failed=executed.count(FAILED),
                skipped=len(appearances) - len(executed),
                transitions=_count_transitions(executed),
                duration_p95=_p95(
                    [case.duration for case in appearances if case.status != SKIPPED]
                ),
                history=tuple(case.status for case in appearances),
            )
        )
    stats.sort(key=lambda item: (-item.transitions, -item.failed, item.test_id))
    return FlakinessReport(len(merged_runs), tuple(stats), tuple(skipped_only))


def analyze_junit_runs(reports: Sequence[str | bytes]) -> FlakinessReport:
    """Parse ordered JUnit XML reports and aggregate them into a report."""
    return analyze_runs([parse_junit_xml(report) for report in reports])


def _format_rate(rate: Fraction) -> str:
    return f"{rate.numerator}/{rate.denominator}"


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Convert a report into JSON-serializable data in rank order."""
    counts = {
        name: 0 for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
    }
    for item in report.tests:
        counts[item.classification] += 1
    return {
        "run_count": report.run_count,
        "summary": counts,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "test_id": item.test_id,
                "classification": item.classification,
                "passed": item.passed,
                "failed": item.failed,
                "skipped": item.skipped,
                "executed": item.executed,
                "pass_rate": _format_rate(item.pass_rate),
                "pass_rate_pct": round(float(item.pass_rate) * 100, 2),
                "transitions": item.transitions,
                "duration_p95": round(item.duration_p95, 6),
                "history": list(item.history),
            }
            for rank, item in enumerate(report.tests, start=1)
        ],
    }


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked triage table as Markdown."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.run_count}",
        "",
    ]
    if report.tests:
        lines += [
            "| Rank | Test | Classification | Pass rate | Failures | Transitions | p95 (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for rank, item in enumerate(report.tests, start=1):
            lines.append(
                f"| {rank} | `{_md_cell(item.test_id)}` | {item.classification} "
                f"| {_format_rate(item.pass_rate)} | {item.failed} "
                f"| {item.transitions} | {item.duration_p95:.3f} |"
            )
    else:
        lines.append("No executed tests.")
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- `{_md_cell(test_id)}`" for test_id in report.skipped_only]
    return "\n".join(lines) + "\n"
