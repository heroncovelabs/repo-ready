"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing, so no entities are ever defined or expanded (fail-closed).

Runs are given oldest first.  For every test, only runs in which it actually
executed (passed or failed) take part in classification:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures, i.e. a
  single pass-to-fail transition that is still failing in the latest run;
* ``flaky`` -- any other mix of passes and failures.

Tests that were skipped (or absent) in every run are not classified and are
listed separately.  Pass rates are exact :class:`fractions.Fraction` values
and the duration p95 uses the nearest-rank method over executed runs.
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
ABSENT = "absent"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
# Fail closed: reject a declaration anywhere in the document, in any case.
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# When one run reports the same test more than once, the worst outcome wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", ABSENT: "-"}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    test_id: str
    outcome: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    duration_p95: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "failed": self.failed,
            "flips": self.flips,
            "history": _history(self.outcomes),
            "pass_rate": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "passed": self.passed,
            "skipped": self.skipped,
            "test_id": self.test_id,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Classified tests in triage order plus tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    never_executed: tuple[str, ...]


def parse_junit_xml(text: str) -> list[CaseResult]:
    """Parse one JUnit XML report into case results in document order."""
    if _DECLARATION_RE.search(text):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in _ROOT_TAGS:
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    return [_parse_case(case) for case in root.iter("testcase")]


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name")
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname")
    test_id = f"{classname}.{name}" if classname else name
    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id, outcome, _parse_duration(case.get("time"), test_id))


def _parse_duration(raw: str | None, test_id: str) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise JUnitParseError(f"invalid time for {test_id}: {raw!r}") from None
    if not math.isfinite(value) or value < 0:
        raise JUnitParseError(f"invalid time for {test_id}: {raw!r}")
    return value


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate ordered runs (oldest first) into a ranked report."""
    merged: list[dict[str, CaseResult]] = [_merge_run(run) for run in runs]
    test_ids = sorted({test_id for run in merged for test_id in run})
    tests: list[TestFlakiness] = []
    never_executed: list[str] = []
    for test_id in test_ids:
        results = [run.get(test_id) for run in merged]
        flakiness = _classify(test_id, results)
        if flakiness is None:
            never_executed.append(test_id)
        else:
            tests.append(flakiness)
    tests.sort(key=lambda t: (-t.flips, -t.failed, t.test_id))
    return FlakinessReport(len(merged), tuple(tests), tuple(never_executed))


def analyze_junit_runs(reports: Sequence[str]) -> FlakinessReport:
    """Parse ordered JUnit XML reports (oldest first) and classify them."""
    return classify_runs([parse_junit_xml(report) for report in reports])


def _merge_run(run: Sequence[CaseResult]) -> dict[str, CaseResult]:
    merged: dict[str, CaseResult] = {}
    for result in run:
        previous = merged.get(result.test_id)
        if previous is None:
            merged[result.test_id] = result
            continue
        worst = max(previous, result, key=lambda r: _OUTCOME_SEVERITY[r.outcome])
        durations = [d for d in (previous.duration, result.duration) if d is not None]
        merged[result.test_id] = CaseResult(
            result.test_id, worst.outcome, sum(durations) if durations else None
        )
    return merged


def _classify(
    test_id: str, results: Sequence[CaseResult | None]
) -> TestFlakiness | None:
    outcomes = tuple(ABSENT if r is None else r.outcome for r in results)
    executed = [o for o in outcomes if o in (PASSED, FAILED)]
    if not executed:
        return None
    passed = executed.count(PASSED)
    failed = executed.count(FAILED)
    flips = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
    if failed == 0:
        classification = STABLE_PASS
    elif passed == 0:
        classification = STABLE_FAIL
    elif flips == 1 and executed[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY
    durations = [
        r.duration
        for r in results
        if r is not None and r.outcome != SKIPPED and r.duration is not None
    ]
    return TestFlakiness(
        test_id=test_id,
        classification=classification,
        outcomes=outcomes,
        passed=passed,
        failed=failed,
        skipped=outcomes.count(SKIPPED),
        flips=flips,
        pass_rate=Fraction(passed, len(executed)),
        duration_p95=_p95(durations),
    )


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile: the ceil(0.95 * n)-th smallest value."""
    if not values:
        return None
    rank = (95 * len(values) + 99) // 100
    return sorted(values)[rank - 1]


def _history(outcomes: Sequence[str]) -> str:
    return "".join(_HISTORY_SYMBOLS[o] for o in outcomes)


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "never_executed": list(report.never_executed),
        "run_count": report.run_count,
        "tests": [test.to_dict() for test in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranked order."""
    lines = [
        "| Rank | Test | Classification | Flips | Failed | Pass rate | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        rate = test.pass_rate
        p95 = "n/a" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | `{_escape_cell(test.test_id)}` | {test.classification} "
            f"| {test.flips} | {test.failed} "
            f"| {rate.numerator}/{rate.denominator} ({float(rate):.2%}) "
            f"| {p95} | `{_history(test.outcomes)}` |"
        )
    if report.never_executed:
        lines.append("")
        lines.append("Never executed: " + ", ".join(
            f"`{_escape_cell(test_id)}`" for test_id in report.never_executed
        ))
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'")
