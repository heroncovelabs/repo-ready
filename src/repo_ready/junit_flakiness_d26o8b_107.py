"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML report (a ``<testsuites>`` or
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree`` parser.
Documents containing a DOCTYPE or ENTITY declaration are rejected before
parsing, so entity-expansion payloads fail closed.

``classify_runs`` aggregates the parsed results of CI runs ordered oldest
first. Skipped executions are ignored; every test executed at least once gets
one classification:

- ``stable_pass``: passed in every executed run;
- ``stable_fail``: failed in every executed run;
- ``newly_regressed``: passed, then failed in every run since the first
  failure (a single pass-to-fail transition);
- ``flaky``: any other mix of passes and failures.

Pass rates are exact fractions and the duration p95 uses the nearest-rank
method. ``render_json`` and ``render_markdown`` emit triage reports ranked by
outcome transitions (flakiness), then failure count, then test id.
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

_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_SUITE_TAGS = frozenset({"testsuites", "testsuite"})


class JUnitSecurityError(ValueError):
    """Raised when a report contains a DOCTYPE or ENTITY declaration."""


@dataclass(frozen=True)
class TestResult:
    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestSummary:
    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passes: int
    failures: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float

    @property
    def executed(self) -> int:
        return self.passes + self.failures

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "executed": self.executed,
            "failures": self.failures,
            "pass_rate": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "passes": self.passes,
            "skipped": self.skipped,
            "test_id": self.test_id,
            "transitions": self.transitions,
        }


def parse_junit_xml(text: str | bytes) -> list[TestResult]:
    """Parse one JUnit XML report into test results, in document order."""
    if isinstance(text, bytes):
        try:
            text = text.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECLARATION.search(text):
        raise JUnitSecurityError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError(f"invalid JUnit XML: {exc}") from exc
    if root.tag not in _SUITE_TAGS:
        raise ValueError(f"unexpected JUnit root element: {root.tag!r}")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name", "")
    if not name:
        raise ValueError("testcase without a name")
    classname = case.get("classname", "")
    test_id = f"{classname}::{name}" if classname else name
    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestResult(test_id, outcome, _parse_duration(case.get("time")))


def _parse_duration(value: str | None) -> float:
    if value is None or not value.strip():
        return 0.0
    try:
        duration = float(value)
    except ValueError as exc:
        raise ValueError(f"invalid testcase time: {value!r}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid testcase time: {value!r}")
    return duration


def _merge_run(results: Sequence[TestResult]) -> dict[str, TestResult]:
    """Collapse repeated test ids within one run; a failure dominates."""
    rank = {SKIPPED: 0, PASSED: 1, FAILED: 2}
    merged: dict[str, TestResult] = {}
    for result in results:
        previous = merged.get(result.test_id)
        if previous is None:
            merged[result.test_id] = result
            continue
        outcome = max(previous.outcome, result.outcome, key=rank.__getitem__)
        duration = max(previous.duration, result.duration)
        merged[result.test_id] = TestResult(result.test_id, outcome, duration)
    return merged


def _p95(durations: Sequence[float]) -> float:
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if all(outcome == FAILED for outcome in outcomes[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> list[TestSummary]:
    """Classify every executed test across runs ordered oldest first.

    Tests that were skipped in every run have no executed outcome and are
    omitted. The result is ranked as described in the module docstring.
    """
    history: dict[str, list[TestResult]] = {}
    for run in runs:
        for test_id, result in _merge_run(run).items():
            history.setdefault(test_id, []).append(result)

    summaries = []
    for test_id, results in history.items():
        executed = [result for result in results if result.outcome != SKIPPED]
        if not executed:
            continue
        outcomes = [result.outcome for result in executed]
        passes = outcomes.count(PASSED)
        summaries.append(
            TestSummary(
                test_id=test_id,
                classification=_classify(outcomes),
                passes=passes,
                failures=len(outcomes) - passes,
                skipped=len(results) - len(executed),
                transitions=sum(a != b for a, b in zip(outcomes, outcomes[1:])),
                pass_rate=Fraction(passes, len(outcomes)),
                duration_p95=_p95([result.duration for result in executed]),
            )
        )
    summaries.sort(key=lambda s: (-s.transitions, -s.failures, s.test_id))
    return summaries


def render_json(summaries: Sequence[TestSummary]) -> str:
    """Render ranked summaries as deterministic, key-sorted JSON."""
    payload = {"tests": [summary.to_dict() for summary in summaries]}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(summaries: Sequence[TestSummary]) -> str:
    """Render ranked summaries as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Transitions "
        "| Executed | Skipped | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, summary in enumerate(summaries, start=1):
        test_id = summary.test_id.replace("|", "\\|")
        pass_rate = f"{float(summary.pass_rate) * 100:.2f}%"
        lines.append(
            f"| {rank} | `{test_id}` | {summary.classification} | {pass_rate} "
            f"| {summary.failures} | {summary.transitions} | {summary.executed} "
            f"| {summary.skipped} | {summary.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
