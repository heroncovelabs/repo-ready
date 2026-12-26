"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree`.  Any document
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before it
reaches the parser (fail-closed), so no entities are ever defined or expanded.

Per test, the outcomes of the runs (oldest first) are aggregated.  Skipped
outcomes are reported but never count towards classification:

* ``stable_pass`` -- every executed outcome passed.
* ``stable_fail`` -- every executed outcome failed.
* ``newly_regressed`` -- one or more passes followed only by failures.
* ``flaky`` -- any other mix of passes and failures.

Tests that were skipped in every run they appear in have no classification and
are listed separately.  Pass rates are ``passed / (passed + failed)``, the flip
rate is the share of consecutive executed outcomes that differ, and the
duration p95 uses the nearest-rank method over executed attempts.  The JSON and
Markdown outputs are byte-for-byte deterministic for the same input.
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
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_RATE_DIGITS = 4
_DURATION_DIGITS = 3


class JunitParseError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated history of one test across the ordered runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flip_rate: float
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "failed": self.failed,
            "flip_rate": self.flip_rate,
            "history": list(self.history),
            "pass_rate": self.pass_rate,
            "passed": self.passed,
            "skipped": self.skipped,
            "test_id": self.test_id,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test statistics plus the ids of tests that never executed."""

    run_count: int
    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        counts = {
            name: 0 for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
        }
        for stats in self.tests:
            counts[stats.classification] += 1
        return {
            "classification_counts": counts,
            "run_count": self.run_count,
            "skipped_only": list(self.skipped_only),
            "tests": [stats.to_dict() for stats in self.tests],
        }


def parse_junit_xml(document: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML report into case results in document order.

    Bytes must be UTF-8.  Duplicate test ids within one report are rejected
    because a run must yield exactly one outcome per test.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JunitParseError("JUnit report is not valid UTF-8") from exc
    if _FORBIDDEN_DECL_RE.search(document):
        raise JunitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JunitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in _ROOT_TAGS:
        raise JunitParseError(f"unexpected root element <{root.tag}>")

    results: list[CaseResult] = []
    seen: set[str] = set()
    for case in root.iter("testcase"):
        result = _parse_case(case)
        if result.test_id in seen:
            raise JunitParseError(f"duplicate test case {result.test_id!r}")
        seen.add(result.test_id)
        results.append(result)
    return results


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name", "").strip()
    if not name:
        raise JunitParseError("testcase without a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}::{name}" if classname else name

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED

    raw_time = case.get("time", "0").strip() or "0"
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JunitParseError(f"invalid time for {test_id!r}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JunitParseError(f"invalid time for {test_id!r}")
    return CaseResult(test_id=test_id, outcome=outcome, duration=duration)


def classify(outcomes: Sequence[str]) -> str | None:
    """Classify an ordered outcome history; ``None`` if nothing executed."""
    executed = [outcome for outcome in outcomes if outcome != SKIPPED]
    if not executed:
        return None
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(outcome == FAILED for outcome in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def duration_p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile (0.0 for no durations)."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def build_report(runs: Sequence[Iterable[CaseResult]]) -> FlakinessReport:
    """Aggregate case results of runs given oldest first into a ranked report."""
    histories: dict[str, list[CaseResult]] = {}
    for run in runs:
        for result in run:
            histories.setdefault(result.test_id, []).append(result)

    ranked: list[tuple[tuple[Fraction, int, str], TestStats]] = []
    skipped_only: list[str] = []
    for test_id, results in histories.items():
        outcomes = tuple(result.outcome for result in results)
        classification = classify(outcomes)
        if classification is None:
            skipped_only.append(test_id)
            continue
        executed = [result for result in results if result.outcome != SKIPPED]
        passed = outcomes.count(PASSED)
        failed = outcomes.count(FAILED)
        flips = sum(
            1
            for before, after in zip(executed, executed[1:])
            if before.outcome != after.outcome
        )
        flip_rate = Fraction(flips, max(len(executed) - 1, 1))
        stats = TestStats(
            test_id=test_id,
            classification=classification,
            history=outcomes,
            passed=passed,
            failed=failed,
            skipped=outcomes.count(SKIPPED),
            pass_rate=round(float(Fraction(passed, len(executed))), _RATE_DIGITS),
            flip_rate=round(float(flip_rate), _RATE_DIGITS),
            duration_p95=round(
                duration_p95([result.duration for result in executed]),
                _DURATION_DIGITS,
            ),
        )
        ranked.append(((-flip_rate, -failed, test_id), stats))

    ranked.sort(key=lambda item: item[0])
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(stats for _, stats in ranked),
        skipped_only=tuple(sorted(skipped_only)),
    )


def analyze_reports(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML reports of runs given oldest first and build the report."""
    return build_report([parse_junit_xml(document) for document in documents])


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranked order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Flip rate | Failed | Passed | Skipped "
        "| Pass rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(stats.test_id)} | {stats.classification} "
            f"| {stats.flip_rate:.{_RATE_DIGITS}f} | {stats.failed} "
            f"| {stats.passed} | {stats.skipped} "
            f"| {stats.pass_rate:.{_RATE_DIGITS}f} "
            f"| {stats.duration_p95:.{_DURATION_DIGITS}f} |"
        )
    if not report.tests:
        lines.append("")
        lines.append("_No executed tests._")
    if report.skipped_only:
        lines.append("")
        lines.append("Skipped in every run:")
        lines.extend(f"- {_escape_cell(test_id)}" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
