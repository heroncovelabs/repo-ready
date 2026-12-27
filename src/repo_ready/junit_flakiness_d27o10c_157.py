"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` turns one JUnit XML report (a ``<testsuites>`` or a bare
``<testsuite>`` root) into per-test outcomes using the stdlib
``xml.etree.ElementTree``. Payloads containing a DOCTYPE or ENTITY declaration
are rejected before parsing, so entity-expansion tricks never reach the parser.

``classify_runs`` aggregates outcomes across CI runs ordered oldest first and
assigns each executed test one classification:

- ``stable_pass``: it never failed;
- ``stable_fail``: it never passed;
- ``newly_regressed``: it passed, then failed in every later run that executed it;
- ``flaky``: any other mix of passes and failures.

Skipped or missing runs do not count as executions. Tests that never executed
are listed separately as ``skipped_tests``. Pass rates are exact fractions and
duration p95 uses the nearest-rank method over executed runs.

``render_json`` and ``render_markdown`` emit deterministic triage output ranked
by flakiness (outcome transitions), then failure count, then test id.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

# History symbols per run; "-" marks a run where the test was absent.
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S"}
_MISSING_SYMBOL = "-"

# When a test id repeats within one run, the most severe outcome wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}

_FORBIDDEN_DECLARATIONS = ("<!DOCTYPE", "<!ENTITY")


class JUnitParseError(ValueError):
    """Raised when a JUnit XML payload is malformed or unsafe."""


@dataclass(frozen=True)
class TestCaseResult:
    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float
    history: str

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": round(self.duration_p95, 6),
            "failures": self.failures,
            "history": self.history,
            "pass_rate": _format_fraction(self.pass_rate),
            "passes": self.passes,
            "skips": self.skips,
            "test_id": self.test_id,
            "transitions": self.transitions,
        }


@dataclass(frozen=True)
class FlakinessReport:
    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_tests: tuple[str, ...]

    def counts(self) -> dict[str, int]:
        counts = {STABLE_PASS: 0, STABLE_FAIL: 0, FLAKY: 0, NEWLY_REGRESSED: 0}
        for test in self.tests:
            counts[test.classification] += 1
        return counts


def parse_junit_xml(payload: str | bytes) -> dict[str, TestCaseResult]:
    """Parse one JUnit XML report into outcomes keyed by test id."""
    if isinstance(payload, bytes):
        try:
            payload = payload.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    upper = payload.upper()
    for declaration in _FORBIDDEN_DECLARATIONS:
        if declaration in upper:
            raise JUnitParseError(f"refusing JUnit XML containing {declaration}")
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected JUnit root element <{root.tag}>")

    results: dict[str, TestCaseResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = results.get(result.test_id)
        if previous is not None:
            result = _merge_duplicate(previous, result)
        results[result.test_id] = result
    return results


def classify_runs(runs: Sequence[Mapping[str, TestCaseResult]]) -> FlakinessReport:
    """Aggregate per-run outcomes (oldest run first) into a flakiness report."""
    test_ids = sorted({test_id for run in runs for test_id in run})
    tests: list[TestFlakiness] = []
    skipped_tests: list[str] = []
    for test_id in test_ids:
        history = [run.get(test_id) for run in runs]
        executed = [r for r in history if r is not None and r.outcome != SKIPPED]
        if not executed:
            skipped_tests.append(test_id)
            continue
        tests.append(_summarize(test_id, history, executed))
    tests.sort(key=lambda t: (-t.transitions, -t.failures, t.test_id))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(tests),
        skipped_tests=tuple(skipped_tests),
    )


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    document = {
        "counts": report.counts(),
        "run_count": report.run_count,
        "skipped_tests": list(report.skipped_tests),
        "tests": [test.to_dict() for test in report.tests],
    }
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Transitions | Failures | Pass rate | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(test.test_id)}` | {test.classification} "
            f"| {test.transitions} | {test.failures} "
            f"| {_format_fraction(test.pass_rate)} ({float(test.pass_rate) * 100:.2f}%) "
            f"| {test.duration_p95:.3f} | `{test.history}` |"
        )
    if report.skipped_tests:
        lines.append("")
        lines.append("Never executed (skipped or missing in every run):")
        lines.extend(f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_tests)
    return "\n".join(lines) + "\n"


def _parse_testcase(case: ET.Element) -> TestCaseResult:
    name = case.get("name")
    if not name:
        raise JUnitParseError("testcase element is missing a name")
    classname = case.get("classname")
    test_id = f"{classname}::{name}" if classname else name

    raw_time = case.get("time", "0")
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")

    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestCaseResult(test_id=test_id, outcome=outcome, duration=duration)


def _merge_duplicate(previous: TestCaseResult, current: TestCaseResult) -> TestCaseResult:
    worst = max(previous, current, key=lambda r: _OUTCOME_SEVERITY[r.outcome])
    return TestCaseResult(
        test_id=worst.test_id,
        outcome=worst.outcome,
        duration=max(previous.duration, current.duration),
    )


def _summarize(
    test_id: str,
    history: list[TestCaseResult | None],
    executed: list[TestCaseResult],
) -> TestFlakiness:
    outcomes = [r.outcome for r in executed]
    passes = outcomes.count(PASSED)
    failures = outcomes.count(FAILED)
    transitions = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)

    if failures == 0:
        classification = STABLE_PASS
    elif passes == 0:
        classification = STABLE_FAIL
    elif transitions == 1 and outcomes[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    return TestFlakiness(
        test_id=test_id,
        classification=classification,
        passes=passes,
        failures=failures,
        skips=sum(1 for r in history if r is not None and r.outcome == SKIPPED),
        transitions=transitions,
        pass_rate=Fraction(passes, len(outcomes)),
        duration_p95=_nearest_rank_p95([r.duration for r in executed]),
        history="".join(
            _MISSING_SYMBOL if r is None else _HISTORY_SYMBOLS[r.outcome] for r in history
        ),
    )


def _nearest_rank_p95(durations: list[float]) -> float:
    ordered = sorted(durations)
    # Integer ceil(0.95 * n) avoids float rounding at exact multiples of 20.
    rank = -(-95 * len(ordered) // 100)
    return ordered[rank - 1]


def _format_fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'")
