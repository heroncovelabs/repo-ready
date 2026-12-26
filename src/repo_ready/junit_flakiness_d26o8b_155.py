"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Documents that
contain a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing (fail closed), so no entity is ever defined or expanded.

Runs are given oldest first.  For every test the executed outcomes (passed or
failed; skipped runs are ignored) are aggregated into exact pass rates,
nearest-rank p95 durations and one of four classifications:

* ``stable_pass`` -- passed in every executed run;
* ``stable_fail`` -- failed in every executed run;
* ``newly_regressed`` -- passed in earlier runs, then failed from some run
  onwards without ever passing again;
* ``flaky`` -- any other mix of passes and failures.

Tests that were skipped in every run have no executed outcome and are left out
of the report.  Results are ranked by flip rate (outcome changes between
consecutive executed runs), then failure count, then test identifier, and can
be rendered as deterministic JSON or a Markdown triage table.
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
_SKIPPED_TAGS = frozenset({"skipped"})
_SUITE_ROOTS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(rb"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# Within one run a retried test keeps its worst outcome.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit report is malformed or unsafe to parse."""


@dataclass(frozen=True)
class TestResult:
    """The outcome of one test case in one run."""

    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float

    @property
    def executed(self) -> int:
        return self.passes + self.failures


def parse_junit_xml(document: str | bytes) -> list[TestResult]:
    """Parse one JUnit XML report into per-test results sorted by test id.

    Repeated test cases (for example reruns) are merged: the worst outcome
    wins (failed over passed over skipped) and durations are summed.
    """
    raw = document.encode("utf-8") if isinstance(document, str) else document
    if _FORBIDDEN_DECL_RE.search(raw):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in _SUITE_ROOTS:
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    merged: dict[str, TestResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = merged.get(result.test_id)
        if previous is not None:
            worst = max(
                previous.outcome, result.outcome, key=_OUTCOME_SEVERITY.__getitem__
            )
            result = TestResult(
                result.test_id, worst, previous.duration + result.duration
            )
        merged[result.test_id] = result
    return [merged[test_id] for test_id in sorted(merged)]


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}.{name}" if classname else name

    time_attr = case.get("time", "0").strip() or "0"
    try:
        duration = float(time_attr)
    except ValueError:
        raise JUnitParseError(f"invalid time for {test_id!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time for {test_id!r}")

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif child_tags & _SKIPPED_TAGS:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestResult(test_id, outcome, duration)


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> list[TestStats]:
    """Aggregate ordered runs (oldest first) into ranked per-test statistics."""
    histories: dict[str, list[TestResult]] = {}
    for run in runs:
        for result in run:
            histories.setdefault(result.test_id, []).append(result)

    stats = []
    for test_id, history in histories.items():
        executed = [r for r in history if r.outcome != SKIPPED]
        if not executed:
            continue
        outcomes = tuple(r.outcome for r in executed)
        passes = outcomes.count(PASSED)
        failures = len(outcomes) - passes
        flips = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
        stats.append(
            TestStats(
                test_id=test_id,
                classification=_classify(outcomes, flips),
                outcomes=outcomes,
                passes=passes,
                failures=failures,
                skips=len(history) - len(executed),
                pass_rate=Fraction(passes, len(outcomes)),
                flip_rate=Fraction(flips, max(len(outcomes) - 1, 1)),
                duration_p95=_p95([r.duration for r in executed]),
            )
        )
    stats.sort(key=lambda s: (-s.flip_rate, -s.failures, s.test_id))
    return stats


def analyze_reports(documents: Sequence[str | bytes]) -> list[TestStats]:
    """Parse JUnit XML reports of ordered runs and classify their tests."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def _classify(outcomes: tuple[str, ...], flips: int) -> str:
    if flips == 0:
        return STABLE_PASS if outcomes[0] == PASSED else STABLE_FAIL
    if flips == 1 and outcomes[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty list."""
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def render_json(stats: Sequence[TestStats]) -> str:
    """Render ranked statistics as deterministic, key-sorted JSON."""
    counts = {
        name: 0 for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
    }
    tests = []
    for rank, item in enumerate(stats, start=1):
        counts[item.classification] += 1
        tests.append(
            {
                "rank": rank,
                "test_id": item.test_id,
                "classification": item.classification,
                "outcomes": list(item.outcomes),
                "passes": item.passes,
                "failures": item.failures,
                "skips": item.skips,
                "executed": item.executed,
                "pass_rate": _fraction_text(item.pass_rate),
                "flip_rate": _fraction_text(item.flip_rate),
                "duration_p95": round(item.duration_p95, 6),
            }
        )
    payload = {"summary": counts, "tests": tests}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(stats: Sequence[TestStats]) -> str:
    """Render ranked statistics as a Markdown triage table."""
    if not stats:
        return "_No executed tests._\n"
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flip rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, item in enumerate(stats, start=1):
        test_id = item.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {item.classification} "
            f"| {item.passes}/{item.executed} ({float(item.pass_rate):.2%}) "
            f"| {item.failures} | {_fraction_text(item.flip_rate)} "
            f"| {item.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"
