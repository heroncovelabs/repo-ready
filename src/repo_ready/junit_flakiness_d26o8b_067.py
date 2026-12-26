"""Classify flaky tests from JUnit XML reports collected over several CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Documents containing
a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected before
parsing (fail-closed), so no entities are ever defined or expanded.

Runs are given oldest first.  For every test the executed (non-skipped)
outcomes are aggregated into one of four classifications:

* ``stable_pass`` - every executed run passed.
* ``stable_fail`` - every executed run failed.
* ``newly_regressed`` - one or more passes followed only by failures, i.e. a
  single pass-to-fail transition ending in the latest executed run.
* ``flaky`` - any other mix of passes and failures.

Tests that were skipped in every run they appear in have no executed outcome
and are listed separately as ``skipped_only``.  Pass rates and flakiness are
exact :class:`fractions.Fraction` values; duration p95 uses the nearest-rank
method over executed runs.  Reports rank tests by flakiness, then failure
count, then test identifier, so output is fully deterministic.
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
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# Within one run a repeated test keeps its worst outcome.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JunitParseError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """One test case outcome from a single JUnit report."""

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
    flakiness: Fraction
    duration_p95: float

    @property
    def executed(self) -> int:
        return self.passes + self.failures


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test statistics plus tests that never executed."""

    run_count: int
    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(document: str | bytes) -> list[CaseResult]:
    """Parse a JUnit ``<testsuites>``/``<testsuite>`` document.

    Raises :class:`JunitParseError` for DOCTYPE/ENTITY declarations, invalid
    XML, non-UTF-8 bytes, an unexpected root element or a bad ``time``.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JunitParseError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECL_RE.search(document):
        raise JunitParseError("DOCTYPE/ENTITY declarations are not allowed")
    # ElementTree rejects str input that carries an encoding declaration.
    try:
        root = ET.fromstring(document.encode("utf-8"))
    except ET.ParseError as exc:
        raise JunitParseError(f"invalid JUnit XML: {exc}") from exc
    if root.tag not in _ROOT_TAGS:
        raise JunitParseError(f"unexpected root element <{root.tag}>")
    return [_parse_case(case) for case in root.iter("testcase")]


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name", "")
    classname = case.get("classname", "")
    test_id = f"{classname}.{name}" if classname else name
    if not test_id:
        raise JunitParseError("testcase without name or classname")
    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    raw_time = case.get("time", "0")
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JunitParseError(f"invalid time for {test_id!r}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JunitParseError(f"invalid time for {test_id!r}")
    return CaseResult(test_id, outcome, duration)


def classify_runs(runs: Sequence[Iterable[CaseResult]]) -> FlakinessReport:
    """Aggregate ordered runs (oldest first) into a ranked report."""
    history: dict[str, list[CaseResult]] = {}
    for run in runs:
        for test_id, result in _merge_run(run).items():
            history.setdefault(test_id, []).append(result)

    stats: list[TestStats] = []
    skipped_only: list[str] = []
    for test_id, results in history.items():
        executed = [r for r in results if r.outcome != SKIPPED]
        if executed:
            stats.append(_summarize(test_id, results, executed))
        else:
            skipped_only.append(test_id)
    stats.sort(key=lambda s: (-s.flakiness, -s.failures, s.test_id))
    return FlakinessReport(len(runs), tuple(stats), tuple(sorted(skipped_only)))


def _merge_run(run: Iterable[CaseResult]) -> dict[str, CaseResult]:
    merged: dict[str, CaseResult] = {}
    for result in run:
        previous = merged.get(result.test_id)
        if previous is None or (
            _OUTCOME_SEVERITY[result.outcome] > _OUTCOME_SEVERITY[previous.outcome]
        ):
            merged[result.test_id] = result
    return merged


def _summarize(
    test_id: str, results: list[CaseResult], executed: list[CaseResult]
) -> TestStats:
    outcomes = [r.outcome for r in executed]
    passes = outcomes.count(PASSED)
    failures = len(outcomes) - passes
    transitions = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
    if failures == 0:
        classification = STABLE_PASS
    elif passes == 0:
        classification = STABLE_FAIL
    elif transitions == 1 and outcomes[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY
    flakiness = (
        Fraction(transitions, len(outcomes) - 1) if len(outcomes) > 1 else Fraction(0)
    )
    return TestStats(
        test_id=test_id,
        classification=classification,
        passes=passes,
        failures=failures,
        skips=len(results) - len(executed),
        transitions=transitions,
        pass_rate=Fraction(passes, len(outcomes)),
        flakiness=flakiness,
        duration_p95=_p95([r.duration for r in executed]),
    )


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile: the ceil(0.95 * n)-th smallest value."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def report_to_json(report: FlakinessReport) -> str:
    """Serialize a report as sorted, indented JSON with exact fractions."""
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "test_id": s.test_id,
                "classification": s.classification,
                "passes": s.passes,
                "failures": s.failures,
                "skips": s.skips,
                "transitions": s.transitions,
                "pass_rate": _fraction_text(s.pass_rate),
                "flakiness": _fraction_text(s.flakiness),
                "duration_p95": s.duration_p95,
            }
            for rank, s in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def report_to_markdown(report: FlakinessReport) -> str:
    """Render the ranked triage table as GitHub-flavoured Markdown."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flakiness "
        "| Skips | p95 (s) |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for rank, s in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(s.test_id)}` | {s.classification} "
            f"| {_fraction_text(s.pass_rate)} ({float(s.pass_rate):.1%}) "
            f"| {s.failures} | {_fraction_text(s.flakiness)} | {s.skips} "
            f"| {s.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- `{_escape_cell(t)}`" for t in report.skipped_only]
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
