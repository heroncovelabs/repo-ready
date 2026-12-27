"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` turns one JUnit XML report (a ``<testsuites>`` or a bare
``<testsuite>`` root) into per-test results. Documents containing a DOCTYPE or
ENTITY declaration are rejected before parsing, which rules out entity
expansion ("billion laughs") and external entity payloads. The check is a
plain text scan, so it is fail-closed: it may also reject a harmless report
that merely mentions ``<!DOCTYPE`` inside a failure message.

``classify_runs`` aggregates results from CI runs ordered oldest to newest.
Skipped executions are ignored for classification; each test that executed
at least once gets one classification:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

Pass rates are exact fractions and duration p95 uses the nearest-rank method,
so results never depend on floating-point interpolation. ``render_json`` and
``render_markdown`` emit triage output ranked by flakiness (number of outcome
flips between consecutive executions), then failure count, then test id.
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

# When a test id repeats within one run (e.g. reruns), the worst outcome wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a document is not a well-formed JUnit report."""


class UnsafeXMLError(JUnitParseError):
    """Raised when a document carries a DOCTYPE or ENTITY declaration."""


@dataclass(frozen=True)
class CaseResult:
    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class CaseStats:
    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "failures": self.failures,
            "pass_rate": round(float(self.pass_rate), 6),
            "pass_rate_exact": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "passes": self.passes,
            "skips": self.skips,
            "test_id": self.test_id,
            "transitions": self.transitions,
        }


@dataclass(frozen=True)
class TriageReport:
    run_count: int
    tests: tuple[CaseStats, ...]
    never_executed: tuple[str, ...]

    def summary(self) -> dict[str, int]:
        counts = dict.fromkeys(CLASSIFICATIONS, 0)
        for stats in self.tests:
            counts[stats.classification] += 1
        return counts

    def to_dict(self) -> dict[str, object]:
        return {
            "never_executed": list(self.never_executed),
            "run_count": self.run_count,
            "summary": self.summary(),
            "tests": [stats.to_dict() for stats in self.tests],
        }


def parse_junit_xml(xml_text: str) -> list[CaseResult]:
    """Parse one JUnit report into results sorted by test id."""
    if _FORBIDDEN_DECLARATION.search(xml_text):
        raise UnsafeXMLError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    merged: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = merged.get(result.test_id)
        if previous is not None:
            result = CaseResult(
                test_id=result.test_id,
                outcome=max(previous.outcome, result.outcome, key=_OUTCOME_SEVERITY.__getitem__),
                duration=max(previous.duration, result.duration),
            )
        merged[result.test_id] = result
    return [merged[test_id] for test_id in sorted(merged)]


def _parse_testcase(case: ET.Element) -> CaseResult:
    name = case.get("name")
    if not name:
        raise JUnitParseError("<testcase> without a name attribute")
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
    return CaseResult(test_id=test_id, outcome=outcome, duration=duration)


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> TriageReport:
    """Aggregate per-run results (ordered oldest to newest) into a ranked report."""
    histories: dict[str, list[CaseResult]] = {}
    for run in runs:
        for result in run:
            histories.setdefault(result.test_id, []).append(result)

    tests: list[CaseStats] = []
    never_executed: list[str] = []
    for test_id, history in histories.items():
        executed = [result for result in history if result.outcome != SKIPPED]
        if not executed:
            never_executed.append(test_id)
            continue
        tests.append(_aggregate(test_id, executed, skips=len(history) - len(executed)))

    tests.sort(key=lambda stats: (-stats.transitions, -stats.failures, stats.test_id))
    return TriageReport(
        run_count=len(runs),
        tests=tuple(tests),
        never_executed=tuple(sorted(never_executed)),
    )


def _aggregate(test_id: str, executed: list[CaseResult], skips: int) -> CaseStats:
    outcomes = [result.outcome for result in executed]
    passes = outcomes.count(PASSED)
    failures = len(outcomes) - passes
    transitions = sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after)

    if failures == 0:
        classification = STABLE_PASS
    elif passes == 0:
        classification = STABLE_FAIL
    elif transitions == 1 and outcomes[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    return CaseStats(
        test_id=test_id,
        classification=classification,
        passes=passes,
        failures=failures,
        skips=skips,
        transitions=transitions,
        pass_rate=Fraction(passes, len(outcomes)),
        duration_p95=_nearest_rank_p95([result.duration for result in executed]),
    )


def _nearest_rank_p95(durations: list[float]) -> float:
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def render_json(report: TriageReport) -> str:
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: TriageReport) -> str:
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(stats.test_id)}` | {stats.classification} "
            f"| {float(stats.pass_rate) * 100:.2f}% | {stats.failures} "
            f"| {stats.transitions} | {stats.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.never_executed:
        lines.extend(["", "Never executed (skipped in every run):", ""])
        lines.extend(f"- `{_escape_cell(test_id)}`" for test_id in report.never_executed)
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
