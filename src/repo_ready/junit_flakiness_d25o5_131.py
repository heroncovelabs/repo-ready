"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_xml`` turns one report into per-test results.  It uses
:mod:`xml.etree.ElementTree` and fails closed: any document containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before parsing, so no
entity is ever defined or expanded.

``classify_runs`` aggregates results across runs given oldest first.  Skipped
results are counted but ignored for classification; the executed outcomes are
classified as:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures, i.e. a
  single pass-to-fail transition with the latest run failing;
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run they appear in are listed separately as
``skipped_only``.  Pass rates are exact :class:`fractions.Fraction` values of
passes over executed runs and duration p95 uses the nearest-rank method.

``render_json`` and ``render_markdown`` emit deterministic triage tables
ranked by flakiness (pass/fail flips), then failure count, then test id.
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
_SUITE_TAGS = frozenset({"testsuites", "testsuite"})
# Worst outcome wins when a test appears more than once in one run.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit report is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test statistics for a sequence of runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(document: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into results in report order.

    Raises :class:`JUnitParseError` for DOCTYPE/ENTITY declarations, malformed
    XML, an unexpected root element, unnamed test cases or invalid durations.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit report is not valid UTF-8") from exc
    if _FORBIDDEN_DECLARATION_RE.search(document):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in _SUITE_TAGS:
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    return tuple(_parse_case(case) for case in root.iter("testcase"))


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}.{name}" if classname else name

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id, outcome, _parse_duration(case.get("time")))


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise JUnitParseError(f"invalid testcase time {raw!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid testcase time {raw!r}")
    return duration


def analyze_junit_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit reports of ordered runs (oldest first) and classify them."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate per-run results (oldest first) into a ranked report."""
    histories: dict[str, list[CaseResult]] = {}
    for run in runs:
        merged: dict[str, CaseResult] = {}
        for result in run:
            previous = merged.get(result.test_id)
            if previous is not None:
                result = _merge_duplicate(previous, result)
            merged[result.test_id] = result
        for test_id, result in merged.items():
            histories.setdefault(test_id, []).append(result)

    tests = []
    skipped_only = []
    for test_id, results in histories.items():
        stats = _summarize(test_id, results)
        if stats is None:
            skipped_only.append(test_id)
        else:
            tests.append(stats)
    tests.sort(key=lambda item: (-item.flips, -item.failed, item.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(sorted(skipped_only)))


def _merge_duplicate(first: CaseResult, second: CaseResult) -> CaseResult:
    """Combine repeated entries of one test in a single run (e.g. reruns)."""
    outcome = max(first.outcome, second.outcome, key=_OUTCOME_SEVERITY.__getitem__)
    return CaseResult(first.test_id, outcome, first.duration + second.duration)


def _summarize(test_id: str, results: list[CaseResult]) -> TestFlakiness | None:
    history = tuple(result.outcome for result in results)
    executed = [outcome for outcome in history if outcome != SKIPPED]
    if not executed:
        return None
    passed = executed.count(PASSED)
    failed = executed.count(FAILED)
    flips = sum(1 for prev, cur in zip(executed, executed[1:]) if prev != cur)
    durations = [result.duration for result in results if result.outcome != SKIPPED]
    return TestFlakiness(
        test_id=test_id,
        classification=_classify(executed, flips),
        history=history,
        passed=passed,
        failed=failed,
        skipped=len(history) - len(executed),
        flips=flips,
        pass_rate=Fraction(passed, len(executed)),
        duration_p95=_p95(durations),
    )


def _classify(executed: list[str], flips: int) -> str:
    if flips == 0:
        return STABLE_PASS if executed[0] == PASSED else STABLE_FAIL
    if flips == 1 and executed[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty list of durations."""
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def render_json(report: FlakinessReport) -> str:
    """Render the report as JSON with sorted keys and tests in rank order."""
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "test_id": stats.test_id,
                "classification": stats.classification,
                "history": list(stats.history),
                "passed": stats.passed,
                "failed": stats.failed,
                "skipped": stats.skipped,
                "flips": stats.flips,
                "pass_rate": _format_rate(stats.pass_rate),
                "pass_rate_exact": f"{stats.pass_rate.numerator}/{stats.pass_rate.denominator}",
                "duration_p95": round(stats.duration_p95, 6),
            }
            for rank, stats in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in rank order."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        test_id = stats.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {stats.classification} "
            f"| {_format_rate(stats.pass_rate)} | {stats.passed} | {stats.failed} "
            f"| {stats.skipped} | {stats.flips} | {stats.duration_p95:.3f} |"
        )
    if report.skipped_only:
        lines.append("")
        lines.append("Skipped in every run: " + ", ".join(f"`{t}`" for t in report.skipped_only))
    return "\n".join(lines) + "\n"


def _format_rate(rate: Fraction) -> float:
    return round(float(rate), 4)
