"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>`` root) parsed with :mod:`xml.etree.ElementTree`.  Any document
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before it
reaches the parser, so no entity is ever defined or expanded (fail-closed:
such text inside CDATA is rejected too).

Runs are given oldest first.  Skipped cases, and runs in which a test does not
appear, are not executions and are ignored for classification.  From the
executed outcomes of a test:

* ``stable_pass``     – every execution passed;
* ``stable_fail``     – every execution failed;
* ``newly_regressed`` – one or more passes followed only by failures up to the
  latest execution (a single pass-to-fail transition);
* ``flaky``           – any other mix of passes and failures.

Tests that were never executed are listed separately as ``skipped_only``.
Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method over executed runs, so it is always an observed
sample.  Reports are ranked by transition count (flakiness), then failure
count, then test id, and render to deterministic JSON and Markdown.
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

_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_SUITE_ROOTS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
# When a test id repeats within one run, the most severe outcome wins.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JunitParseError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float
    outcomes: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "failures": self.failures,
            "outcomes": list(self.outcomes),
            "pass_rate": _format_fraction(self.pass_rate),
            "passes": self.passes,
            "skips": self.skips,
            "test_id": self.test_id,
            "transitions": self.transitions,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test statistics plus tests that never executed."""

    run_count: int
    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "run_count": self.run_count,
            "skipped_only": list(self.skipped_only),
            "tests": [stats.to_dict() for stats in self.tests],
        }


def parse_junit_xml(source: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into case results sorted by test id."""
    if isinstance(source, bytes):
        try:
            source = source.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JunitParseError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECL_RE.search(source):
        raise JunitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(source)
    except ET.ParseError as exc:
        raise JunitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in _SUITE_ROOTS:
        raise JunitParseError(f"unexpected root element <{root.tag}>")

    merged: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        result = _parse_case(case)
        previous = merged.get(result.test_id)
        if previous is not None:
            result = _merge_duplicate(previous, result)
        merged[result.test_id] = result
    return tuple(merged[test_id] for test_id in sorted(merged))


def classify_runs(runs: Sequence[Iterable[CaseResult]]) -> FlakinessReport:
    """Aggregate per-run case results (oldest run first) into a report."""
    per_run = [{result.test_id: result for result in run} for run in runs]
    test_ids = sorted({test_id for run in per_run for test_id in run})

    tests: list[TestStats] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        stats = _aggregate(test_id, [run.get(test_id) for run in per_run])
        if stats is None:
            skipped_only.append(test_id)
        else:
            tests.append(stats)
    tests.sort(key=lambda s: (-s.transitions, -s.failures, s.test_id))
    return FlakinessReport(
        run_count=len(per_run),
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )


def analyze_junit_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse one JUnit XML document per run (oldest first) and classify."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Transitions | Failures | Pass rate"
        " | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(stats.test_id)} | {stats.classification}"
            f" | {stats.transitions} | {stats.failures}"
            f" | {_format_fraction(stats.pass_rate)}"
            f" ({float(stats.pass_rate):.2%}) | {stats.duration_p95:.3f} |"
        )
    if report.skipped_only:
        lines += ["", "## Skipped in every run", ""]
        lines += [f"- {_escape_cell(test_id)}" for test_id in report.skipped_only]
    return "\n".join(lines) + "\n"


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name", "").strip()
    if not name:
        raise JunitParseError("<testcase> is missing a name")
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
        duration = float(raw.replace(",", ""))
    except ValueError as exc:
        raise JunitParseError(f"invalid testcase time {raw!r}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JunitParseError(f"invalid testcase time {raw!r}")
    return duration


def _merge_duplicate(first: CaseResult, second: CaseResult) -> CaseResult:
    worst = max(first, second, key=lambda result: _SEVERITY[result.outcome])
    return CaseResult(
        first.test_id, worst.outcome, max(first.duration, second.duration)
    )


def _aggregate(
    test_id: str, results: Sequence[CaseResult | None]
) -> TestStats | None:
    executed = [r for r in results if r is not None and r.outcome != SKIPPED]
    if not executed:
        return None
    sequence = [r.outcome for r in executed]
    passes = sequence.count(PASSED)
    failures = sequence.count(FAILED)
    transitions = sum(1 for a, b in zip(sequence, sequence[1:]) if a != b)
    return TestStats(
        test_id=test_id,
        classification=_classify(passes, failures, transitions, sequence),
        passes=passes,
        failures=failures,
        skips=sum(1 for r in results if r is not None and r.outcome == SKIPPED),
        transitions=transitions,
        pass_rate=Fraction(passes, len(sequence)),
        duration_p95=_p95([r.duration for r in executed]),
        outcomes=tuple(r.outcome if r is not None else "missing" for r in results),
    )


def _classify(
    passes: int, failures: int, transitions: int, sequence: Sequence[str]
) -> str:
    if failures == 0:
        return STABLE_PASS
    if passes == 0:
        return STABLE_FAIL
    if transitions == 1 and sequence[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float:
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # exact ceil(0.95 * n)
    return ordered[rank - 1]


def _format_fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
