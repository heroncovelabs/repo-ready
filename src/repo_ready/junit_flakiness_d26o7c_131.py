"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree`.  Any document
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration, in any encoding, is
rejected before parsing (fail-closed), so no internal or external entities are
ever expanded.

Runs are given oldest first.  For every test the executed (non-skipped)
outcomes are aggregated in run order and the test is classified as:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures.

Tests that were skipped in every run have no executed outcome; they are
listed separately as never executed instead of being classified.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method over executed runs.  Reports are ranked by
outcome transitions (flakiness), then failure count, then test identifier.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from xml.parsers import expat

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FORBIDDEN_DECLARATION_RE = re.compile(rb"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
# When a test appears more than once in one run, the worst outcome wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitFlakinessError(ValueError):
    """Raised when a JUnit report is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    identifier: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float
    history: tuple[str, ...]

    @property
    def executed(self) -> int:
        """Number of runs in which the test actually ran."""
        return self.passed + self.failed


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked flakiness results for a sequence of runs."""

    run_ids: tuple[str, ...]
    tests: tuple[TestFlakiness, ...]
    never_executed: tuple[str, ...]


def parse_junit_xml(document: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into case results in report order.

    Raises :class:`JUnitFlakinessError` for DOCTYPE/ENTITY declarations,
    malformed XML, unexpected root elements or invalid ``time`` attributes.
    """
    raw = document.encode("utf-8") if isinstance(document, str) else document
    if _FORBIDDEN_DECLARATION_RE.search(raw):
        raise JUnitFlakinessError("DOCTYPE/ENTITY declarations are not allowed")
    _reject_declarations_in_any_encoding(raw)
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise JUnitFlakinessError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitFlakinessError(f"unexpected root element <{root.tag}>")
    return tuple(_parse_case(case) for case in root.iter("testcase"))


def _reject_declarations_in_any_encoding(raw: bytes) -> None:
    """Pre-scan with expat so non-UTF-8 encodings cannot hide declarations."""

    def forbid(*_args: object) -> None:
        raise JUnitFlakinessError("DOCTYPE/ENTITY declarations are not allowed")

    scanner = expat.ParserCreate()
    scanner.StartDoctypeDeclHandler = forbid
    scanner.EntityDeclHandler = forbid
    try:
        scanner.Parse(raw, True)
    except expat.ExpatError as exc:
        raise JUnitFlakinessError(f"malformed JUnit XML: {exc}") from None


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name", "")
    classname = case.get("classname", "")
    identifier = f"{classname}.{name}" if classname else name
    if not identifier:
        raise JUnitFlakinessError("testcase without a name")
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
    except ValueError:
        raise JUnitFlakinessError(
            f"invalid time {raw_time!r} for {identifier}"
        ) from None
    if not math.isfinite(duration) or duration < 0:
        raise JUnitFlakinessError(f"invalid time {raw_time!r} for {identifier}")
    return CaseResult(identifier, outcome, duration)


def _merge_run(cases: Iterable[CaseResult]) -> dict[str, CaseResult]:
    """Collapse repeated cases in one run, keeping the worst outcome."""
    merged: dict[str, CaseResult] = {}
    for case in cases:
        previous = merged.get(case.identifier)
        if previous is None:
            merged[case.identifier] = case
            continue
        worst = max(previous.outcome, case.outcome, key=_OUTCOME_SEVERITY.get)
        duration = max(previous.duration, case.duration)
        merged[case.identifier] = CaseResult(case.identifier, worst, duration)
    return merged


def classify_history(history: Sequence[str]) -> str | None:
    """Classify executed outcomes in run order; ``None`` if nothing ran."""
    executed = [outcome for outcome in history if outcome != SKIPPED]
    if not executed:
        return None
    if all(outcome == PASSED for outcome in executed):
        return STABLE_PASS
    if all(outcome == FAILED for outcome in executed):
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and all(o == FAILED for o in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def duration_p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence of durations."""
    if not durations:
        raise ValueError("duration_p95 requires at least one duration")
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in exact integers
    return ordered[rank - 1]


def _count_transitions(executed: Sequence[str]) -> int:
    return sum(1 for a, b in zip(executed, executed[1:]) if a != b)


def aggregate_runs(runs: Sequence[tuple[str, str | bytes]]) -> FlakinessReport:
    """Aggregate ``(run_id, junit_xml)`` pairs given oldest run first."""
    run_ids = tuple(run_id for run_id, _ in runs)
    if len(set(run_ids)) != len(run_ids):
        raise JUnitFlakinessError("run ids must be unique")
    per_run = [_merge_run(parse_junit_xml(document)) for _, document in runs]
    identifiers = sorted({ident for run in per_run for ident in run})

    tests: list[TestFlakiness] = []
    never_executed: list[str] = []
    for identifier in identifiers:
        results = [run[identifier] for run in per_run if identifier in run]
        history = tuple(result.outcome for result in results)
        classification = classify_history(history)
        if classification is None:
            never_executed.append(identifier)
            continue
        executed = [r for r in results if r.outcome != SKIPPED]
        passed = sum(1 for r in executed if r.outcome == PASSED)
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=classification,
                passed=passed,
                failed=len(executed) - passed,
                skipped=len(results) - len(executed),
                transitions=_count_transitions([r.outcome for r in executed]),
                pass_rate=Fraction(passed, len(executed)),
                duration_p95=duration_p95([r.duration for r in executed]),
                history=history,
            )
        )
    tests.sort(key=lambda t: (-t.transitions, -t.failed, t.identifier))
    return FlakinessReport(run_ids, tuple(tests), tuple(never_executed))


def _test_to_dict(rank: int, test: TestFlakiness) -> dict[str, object]:
    return {
        "rank": rank,
        "id": test.identifier,
        "classification": test.classification,
        "passed": test.passed,
        "failed": test.failed,
        "skipped": test.skipped,
        "executed": test.executed,
        "transitions": test.transitions,
        "pass_rate": str(test.pass_rate),
        "duration_p95": test.duration_p95,
        "history": list(test.history),
    }


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    counts = {
        name: sum(1 for t in report.tests if t.classification == name)
        for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
    }
    payload = {
        "runs": list(report.run_ids),
        "summary": counts,
        "tests": [
            _test_to_dict(rank, test)
            for rank, test in enumerate(report.tests, start=1)
        ],
        "never_executed": list(report.never_executed),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked triage table as Markdown."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs: {len(report.run_ids)}",
        "",
    ]
    if report.tests:
        lines += [
            "| Rank | Test | Classification | Pass rate | Passed | Failed "
            "| Skipped | Transitions | p95 (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rank, test in enumerate(report.tests, start=1):
            lines.append(
                f"| {rank} | {_escape_cell(test.identifier)} "
                f"| {test.classification} "
                f"| {test.pass_rate} ({float(test.pass_rate):.2%}) "
                f"| {test.passed} | {test.failed} | {test.skipped} "
                f"| {test.transitions} | {test.duration_p95:.3f} |"
            )
    else:
        lines.append("No executed tests.")
    if report.never_executed:
        lines += ["", "## Never executed", ""]
        lines += [f"- {_escape_cell(ident)}" for ident in report.never_executed]
    return "\n".join(lines) + "\n"
