"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Documents that
contain a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing (fail-closed), so no entity is ever defined or expanded.

Outcomes are aggregated per test identifier (``classname.name``, or ``name``
when no class is given) across the runs in the order they are supplied.
Skipped outcomes and runs where a test is absent do not count as executions.
Each test with at least one execution is classified as:

* ``stable_pass`` -- every execution passed;
* ``stable_fail`` -- every execution failed;
* ``newly_regressed`` -- one or more passes followed only by failures, i.e.
  the latest executions fail after a clean history;
* ``flaky`` -- any other mix of passes and failures.

Tests that never executed are listed separately as ``skipped_only``.
Pass rates are exact fractions; the duration p95 uses the nearest-rank
method over executed runs.  Results are ranked by flip count (pass/fail
transitions between consecutive executions), then failure count, then
identifier, so the JSON and Markdown output is fully deterministic.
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
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_FAILURE_TAGS = frozenset({"failure", "error"})
_FORBIDDEN_DECL_RE = re.compile(rb"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# Within one run a test may appear more than once (e.g. reruns); the worst
# outcome wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in a single run."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable mapping of this result."""
        return {
            "classification": self.classification,
            "duration_p95": round(self.duration_p95, 6),
            "failed": self.failed,
            "flips": self.flips,
            "pass_rate": round(float(self.pass_rate), 6),
            "pass_rate_exact": f"{self.passed}/{self.passed + self.failed}",
            "passed": self.passed,
            "skipped": self.skipped,
            "test_id": self.test_id,
        }


def parse_junit_xml(document: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into case results in document order.

    Accepts a ``<testsuites>`` or a bare ``<testsuite>`` root.  Raises
    :class:`JUnitParseError` for DOCTYPE/ENTITY declarations, malformed XML,
    an unexpected root element, or an invalid ``time`` attribute.
    """
    raw = document.encode("utf-8") if isinstance(document, str) else document
    if _FORBIDDEN_DECL_RE.search(raw):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    return tuple(_parse_case(case) for case in root.iter("testcase"))


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name", "")
    classname = case.get("classname", "")
    test_id = f"{classname}.{name}" if classname else name
    if not test_id:
        raise JUnitParseError("testcase without a name")
    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id, outcome, _parse_duration(case.get("time")))


def _parse_duration(value: str | None) -> float:
    if value is None or not value.strip():
        return 0.0
    try:
        duration = float(value)
    except ValueError:
        raise JUnitParseError(f"invalid testcase time {value!r}") from None
    if not math.isfinite(duration) or duration < 0.0:
        raise JUnitParseError(f"invalid testcase time {value!r}")
    return duration


def _merge_run(run: Sequence[CaseResult]) -> dict[str, CaseResult]:
    """Collapse duplicate test ids within one run (worst outcome wins)."""
    merged: dict[str, CaseResult] = {}
    for case in run:
        previous = merged.get(case.test_id)
        if previous is None:
            merged[case.test_id] = case
            continue
        outcome = max(
            previous.outcome, case.outcome, key=_OUTCOME_SEVERITY.__getitem__
        )
        merged[case.test_id] = CaseResult(
            case.test_id, outcome, previous.duration + case.duration
        )
    return merged


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(outcome == FAILED for outcome in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(
    runs: Sequence[Sequence[CaseResult]],
) -> tuple[tuple[TestFlakiness, ...], tuple[str, ...]]:
    """Aggregate ordered runs into ranked results and skipped-only test ids."""
    history: dict[str, list[CaseResult]] = {}
    for run in runs:
        for test_id, case in _merge_run(run).items():
            history.setdefault(test_id, []).append(case)

    results: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for test_id, cases in history.items():
        executed = [case for case in cases if case.outcome != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        outcomes = [case.outcome for case in executed]
        passed = outcomes.count(PASSED)
        results.append(
            TestFlakiness(
                test_id=test_id,
                classification=_classify(outcomes),
                passed=passed,
                failed=len(outcomes) - passed,
                skipped=len(cases) - len(executed),
                flips=sum(a != b for a, b in zip(outcomes, outcomes[1:])),
                pass_rate=Fraction(passed, len(outcomes)),
                duration_p95=_p95([case.duration for case in executed]),
            )
        )
    results.sort(key=lambda r: (-r.flips, -r.failed, r.test_id))
    return tuple(results), tuple(sorted(skipped_only))


def build_report(runs: Sequence[Sequence[CaseResult]]) -> dict[str, object]:
    """Build the triage report mapping for the given ordered runs."""
    results, skipped_only = classify_runs(runs)
    summary = {name: 0 for name in CLASSIFICATIONS}
    for result in results:
        summary[result.classification] += 1
    return {
        "runs": len(runs),
        "skipped_only": list(skipped_only),
        "summary": summary,
        "tests": [result.to_dict() for result in results],
    }


def render_json(report: dict[str, object]) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def render_markdown(report: dict[str, object]) -> str:
    """Render the report as a Markdown triage table in ranked order."""
    lines = [
        f"# Flaky test triage ({report['runs']} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Passed | Failed "
        "| Skipped | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tests = report["tests"]
    assert isinstance(tests, list)
    for rank, test in enumerate(tests, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(test['test_id'])} "
            f"| {test['classification']} | {test['pass_rate_exact']} "
            f"| {test['passed']} | {test['failed']} | {test['skipped']} "
            f"| {test['flips']} | {test['duration_p95']:.3f} |"
        )
    if not tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - | - |")
    skipped_only = report["skipped_only"]
    assert isinstance(skipped_only, list)
    if skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- {_escape_cell(test_id)}" for test_id in skipped_only]
    return "\n".join(lines) + "\n"
