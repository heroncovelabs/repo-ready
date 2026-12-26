"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Documents that
contain a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing (fail-closed), so no entity is ever defined or expanded.

Runs are given oldest first.  For every test the executed (non-skipped)
outcomes are classified as:

* ``stable_pass`` - every executed run passed;
* ``stable_fail`` - every executed run failed;
* ``newly_regressed`` - one or more passes followed only by failures, i.e. a
  single pass-to-fail transition that persists through the latest run;
* ``flaky`` - any other mix of passes and failures.

Tests that were skipped in every run they appear in have no executed outcome
and are left out of the classification.  Pass rates are exact fractions and
the duration p95 uses the nearest-rank method over executed runs.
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
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_SUITE_TAGS = frozenset({"testsuites", "testsuite"})
# Within one run a repeated test keeps its worst outcome.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JunitParseError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


@dataclass(frozen=True)
class TestResult:
    """One test case outcome from a single JUnit report."""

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
    flips: int
    pass_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "failures": self.failures,
            "flips": self.flips,
            "outcomes": list(self.outcomes),
            "pass_rate": _format_fraction(self.pass_rate),
            "passes": self.passes,
            "skips": self.skips,
            "test_id": self.test_id,
        }


def parse_junit_xml(text: str | bytes) -> list[TestResult]:
    """Parse a JUnit XML report into test results in document order."""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    if _FORBIDDEN_DECL_RE.search(text):
        raise JunitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JunitParseError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in _SUITE_TAGS:
        raise JunitParseError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name", "").strip()
    if not name:
        raise JunitParseError("testcase without a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}.{name}" if classname else name

    try:
        duration = float(case.get("time", "0") or "0")
    except ValueError:
        raise JunitParseError(f"invalid time for {test_id}") from None
    if not math.isfinite(duration) or duration < 0:
        raise JunitParseError(f"invalid time for {test_id}")

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestResult(test_id, outcome, duration)


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> list[TestStats]:
    """Aggregate ordered runs (oldest first) into ranked per-test stats."""
    history: dict[str, list[TestResult]] = {}
    for run in runs:
        for test_id, result in _merge_run(run).items():
            history.setdefault(test_id, []).append(result)

    stats = [
        entry
        for test_id, results in history.items()
        if (entry := _summarize(test_id, results)) is not None
    ]
    return rank(stats)


def _merge_run(run: Sequence[TestResult]) -> dict[str, TestResult]:
    merged: dict[str, TestResult] = {}
    for result in run:
        previous = merged.get(result.test_id)
        if previous is None:
            merged[result.test_id] = result
            continue
        worst = max(previous, result, key=lambda r: _OUTCOME_SEVERITY[r.outcome])
        merged[result.test_id] = TestResult(
            result.test_id,
            worst.outcome,
            max(previous.duration, result.duration),
        )
    return merged


def _summarize(test_id: str, results: list[TestResult]) -> TestStats | None:
    executed = [r for r in results if r.outcome != SKIPPED]
    if not executed:
        return None
    sequence = [r.outcome for r in executed]
    passes = sequence.count(PASSED)
    failures = len(sequence) - passes
    flips = sum(1 for a, b in zip(sequence, sequence[1:]) if a != b)
    return TestStats(
        test_id=test_id,
        classification=_classify(sequence, flips),
        outcomes=tuple(r.outcome for r in results),
        passes=passes,
        failures=failures,
        skips=len(results) - len(executed),
        flips=flips,
        pass_rate=Fraction(passes, len(sequence)),
        duration_p95=_p95([r.duration for r in executed]),
    )


def _classify(sequence: list[str], flips: int) -> str:
    if flips == 0:
        return STABLE_PASS if sequence[0] == PASSED else STABLE_FAIL
    if flips == 1 and sequence[0] == PASSED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    ordered = sorted(durations)
    rank_index = math.ceil(0.95 * len(ordered)) - 1
    return ordered[rank_index]


def rank(stats: Sequence[TestStats]) -> list[TestStats]:
    """Order by flips, then failures (both descending), then test id."""
    return sorted(stats, key=lambda s: (-s.flips, -s.failures, s.test_id))


def render_json(stats: Sequence[TestStats]) -> str:
    """Render ranked stats as deterministic JSON."""
    payload = [entry.to_dict() for entry in rank(stats)]
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(stats: Sequence[TestStats]) -> str:
    """Render ranked stats as a Markdown triage table."""
    lines = [
        "| Test | Classification | Flips | Failures | Pass rate | p95 (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for entry in rank(stats):
        test_id = entry.test_id.replace("|", "\\|")
        lines.append(
            f"| {test_id} | {entry.classification} | {entry.flips} "
            f"| {entry.failures} | {_format_fraction(entry.pass_rate)} "
            f"| {entry.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"


def _format_fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"
