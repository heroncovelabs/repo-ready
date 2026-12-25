"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_xml`` turns one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>``) into per-test outcomes using :mod:`xml.etree.ElementTree`.
Documents containing ``<!DOCTYPE`` or ``<!ENTITY`` anywhere are rejected
before parsing (fail-closed), so no entities are ever defined or expanded.

``aggregate_runs`` takes the parsed runs oldest first and classifies every
test that executed at least once.  Skipped runs are ignored for the
classification and pass rate; tests skipped in every run are omitted.  Using
the executed outcomes in run order:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures, i.e. the
  test broke once and has stayed broken;
- ``flaky``: any other mix of passes and failures.

Pass rates are exact :class:`~fractions.Fraction` values and the duration p95
uses the nearest-rank method over executed runs.  ``render_json`` and
``render_markdown`` emit byte-for-byte deterministic triage reports ranked by
classification, outcome flips and failure count.
"""

from __future__ import annotations

import json
import math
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

# Triage order: the most actionable classifications come first.
CLASSIFICATION_RANK = {FLAKY: 0, NEWLY_REGRESSED: 1, STABLE_FAIL: 2, STABLE_PASS: 3}

# Within one run a duplicated test id keeps its worst outcome.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_MARKUP = ("<!DOCTYPE", "<!ENTITY")
_SUITE_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class TestCaseResult:
    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration_s: float


@dataclass(frozen=True)
class TestFlakiness:
    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    duration_p95_s: float

    @property
    def executed(self) -> int:
        return self.passed + self.failed


@dataclass(frozen=True)
class FlakinessReport:
    run_count: int
    tests: tuple[TestFlakiness, ...]


def parse_junit_xml(text: str) -> list[TestCaseResult]:
    """Parse one JUnit XML report into test results in document order."""
    upper = text.upper()
    if any(marker in upper for marker in _FORBIDDEN_MARKUP):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in _SUITE_TAGS:
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> TestCaseResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}::{name}" if classname else name

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestCaseResult(test_id, outcome, _parse_duration(case.get("time"), test_id))


def _parse_duration(raw: str | None, test_id: str) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw.replace(",", ""))
    except ValueError:
        raise JUnitParseError(f"invalid time for {test_id!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time for {test_id!r}")
    return duration


def aggregate_runs(runs: Sequence[Sequence[TestCaseResult]]) -> FlakinessReport:
    """Classify every executed test across ``runs`` ordered oldest first."""
    history: dict[str, list[TestCaseResult | None]] = {}
    for run_index, run in enumerate(runs):
        for result in _merge_duplicates(run):
            history.setdefault(result.test_id, [None] * len(runs))[run_index] = result

    tests = []
    for test_id, results in history.items():
        present = [result for result in results if result is not None]
        executed = [result for result in present if result.outcome != SKIPPED]
        if executed:
            tests.append(_summarise(test_id, executed, len(present) - len(executed)))
    tests.sort(key=_triage_key)
    return FlakinessReport(run_count=len(runs), tests=tuple(tests))


def _merge_duplicates(run: Sequence[TestCaseResult]) -> list[TestCaseResult]:
    merged: dict[str, TestCaseResult] = {}
    for result in run:
        previous = merged.get(result.test_id)
        if previous is None:
            merged[result.test_id] = result
            continue
        outcome = max(previous.outcome, result.outcome, key=_OUTCOME_SEVERITY.__getitem__)
        merged[result.test_id] = TestCaseResult(
            result.test_id, outcome, previous.duration_s + result.duration_s
        )
    return list(merged.values())


def _summarise(test_id: str, executed: list[TestCaseResult], skipped: int) -> TestFlakiness:
    outcomes = [result.outcome for result in executed]
    passed = outcomes.count(PASSED)
    failed = len(outcomes) - passed
    flips = sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after)
    return TestFlakiness(
        test_id=test_id,
        classification=_classify(outcomes, passed, failed, flips),
        passed=passed,
        failed=failed,
        skipped=skipped,
        flips=flips,
        pass_rate=Fraction(passed, len(outcomes)),
        duration_p95_s=_p95([result.duration_s for result in executed]),
    )


def _classify(outcomes: list[str], passed: int, failed: int, flips: int) -> str:
    if failed == 0:
        return STABLE_PASS
    if passed == 0:
        return STABLE_FAIL
    if flips == 1 and outcomes[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) in integer arithmetic
    return ordered[rank - 1]


def _triage_key(test: TestFlakiness) -> tuple[int, int, int, str]:
    return (CLASSIFICATION_RANK[test.classification], -test.flips, -test.failed, test.test_id)


def _test_to_dict(test: TestFlakiness) -> dict[str, object]:
    return {
        "test_id": test.test_id,
        "classification": test.classification,
        "passed": test.passed,
        "failed": test.failed,
        "skipped": test.skipped,
        "executed": test.executed,
        "flips": test.flips,
        "pass_rate": f"{test.pass_rate.numerator}/{test.pass_rate.denominator}",
        "duration_p95_s": round(test.duration_p95_s, 6),
    }


def render_json(report: FlakinessReport) -> str:
    """Render the report as sorted, indented JSON ending with a newline."""
    summary = {name: 0 for name in CLASSIFICATION_RANK}
    for test in report.tests:
        summary[test.classification] += 1
    payload = {
        "run_count": report.run_count,
        "summary": summary,
        "tests": [_test_to_dict(test) for test in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(value: str) -> str:
    return " ".join(value.split()).replace("|", "\\|")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranked order."""
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
    ]
    if not report.tests:
        lines.append("No executed tests.")
        return "\n".join(lines) + "\n"
    lines += [
        "| Rank | Test | Classification | Pass rate | Failures | Flips | Skipped | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(test.test_id)}` | {test.classification}"
            f" | {test.passed}/{test.executed} ({float(test.pass_rate):.1%})"
            f" | {test.failed} | {test.flips} | {test.skipped}"
            f" | {test.duration_p95_s:.3f} |"
        )
    return "\n".join(lines) + "\n"
