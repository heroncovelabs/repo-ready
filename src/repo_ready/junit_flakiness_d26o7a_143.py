"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_report`` reads one JUnit XML document (``<testsuites>`` or a
bare ``<testsuite>``) with the stdlib ``xml.etree.ElementTree`` parser. Any
markup declaration other than comments and CDATA sections (``<!DOCTYPE``,
``<!ENTITY`` ...) is rejected before parsing, so entity-expansion payloads fail
closed with ``UnsafeXMLError``.

``analyze_runs`` aggregates reports from CI runs ordered oldest to newest.
Skipped results and runs where a test is absent are ignored for
classification; the remaining pass/fail sequence decides the status:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed (errors count as failures);
- ``newly_regressed``: one or more passes followed only by failures up to the
  latest run;
- ``flaky``: any other mix of passes and failures.

Tests that never executed are listed separately in ``never_executed``. Pass
rates are exact ``Fraction`` values and the duration p95 uses the nearest-rank
method over executed runs. Results are ranked by flakiness (pass/fail flips
per executed transition), then failure count, then test id, and render to
sorted JSON or a Markdown triage table.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

# Within one run a duplicated test id keeps its most severe outcome.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}

# Markup declarations other than comments and CDATA sections.
_UNSAFE_DECLARATION = re.compile(r"<!(?!--|\[CDATA\[)")

_NEWLY_REGRESSED_PATTERN = re.compile(r"P+F+")


class JUnitParseError(ValueError):
    """Raised when a document is not a well-formed JUnit report."""


class UnsafeXMLError(JUnitParseError):
    """Raised when a document carries DOCTYPE/ENTITY or other declarations."""


@dataclass(frozen=True)
class TestResult:
    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    test_id: str
    status: str
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction
    flips: int
    flakiness: Fraction
    duration_p95: float
    last_outcome: str

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "status": self.status,
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "pass_rate": _fraction_text(self.pass_rate),
            "flips": self.flips,
            "flakiness": _fraction_text(self.flakiness),
            "duration_p95": self.duration_p95,
            "last_outcome": self.last_outcome,
        }


@dataclass(frozen=True)
class FlakinessReport:
    run_count: int
    tests: tuple[TestStats, ...]
    never_executed: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "run_count": self.run_count,
            "tests": [stats.to_dict() for stats in self.tests],
            "never_executed": list(self.never_executed),
        }


def parse_junit_report(xml_text: str | bytes) -> tuple[TestResult, ...]:
    """Parse one JUnit XML report into per-test results sorted by test id."""
    if isinstance(xml_text, bytes):
        try:
            xml_text = xml_text.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit report is not valid UTF-8") from exc
    if _UNSAFE_DECLARATION.search(xml_text):
        raise UnsafeXMLError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, TestResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = results.get(result.test_id)
        if previous is None or _SEVERITY[result.outcome] > _SEVERITY[previous.outcome]:
            results[result.test_id] = result
    return tuple(results[test_id] for test_id in sorted(results))


def analyze_runs(reports: Sequence[str | bytes]) -> FlakinessReport:
    """Classify every test across JUnit reports ordered oldest to newest."""
    history: dict[str, list[TestResult]] = {}
    for report in reports:
        for result in parse_junit_report(report):
            history.setdefault(result.test_id, []).append(result)

    tests = []
    never_executed = []
    for test_id in sorted(history):
        executed = [r for r in history[test_id] if r.outcome != SKIPPED]
        if not executed:
            never_executed.append(test_id)
            continue
        tests.append(_summarize(test_id, history[test_id], executed))
    tests.sort(key=lambda s: (-s.flakiness, -s.failures, s.test_id))
    return FlakinessReport(
        run_count=len(reports),
        tests=tuple(tests),
        never_executed=tuple(never_executed),
    )


def render_json(report: FlakinessReport) -> str:
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Status | Pass rate | Passes | Failures | Skips | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(stats.test_id)}` | {stats.status} "
            f"| {float(stats.pass_rate):.2%} | {stats.passes} | {stats.failures} "
            f"| {stats.skips} | {stats.flips} | {stats.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - | - |")
    if report.never_executed:
        lines.extend(["", "Never executed:", ""])
        lines.extend(f"- `{_escape_cell(test_id)}`" for test_id in report.never_executed)
    return "\n".join(lines) + "\n"


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}::{name}" if classname else name
    try:
        duration = float(case.get("time", "0") or "0")
    except ValueError as exc:
        raise JUnitParseError(f"invalid time for {test_id}") from exc
    if not duration >= 0:
        raise JUnitParseError(f"invalid time for {test_id}")

    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestResult(test_id=test_id, outcome=outcome, duration=duration)


def _summarize(
    test_id: str, results: list[TestResult], executed: list[TestResult]
) -> TestStats:
    sequence = "".join("P" if r.outcome == PASSED else "F" for r in executed)
    passes = sequence.count("P")
    failures = sequence.count("F")
    flips = sum(1 for a, b in zip(sequence, sequence[1:]) if a != b)

    if failures == 0:
        status = STABLE_PASS
    elif passes == 0:
        status = STABLE_FAIL
    elif _NEWLY_REGRESSED_PATTERN.fullmatch(sequence):
        status = NEWLY_REGRESSED
    else:
        status = FLAKY

    return TestStats(
        test_id=test_id,
        status=status,
        passes=passes,
        failures=failures,
        skips=len(results) - len(executed),
        pass_rate=Fraction(passes, len(executed)),
        flips=flips,
        flakiness=Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0),
        duration_p95=_p95([r.duration for r in executed]),
        last_outcome=executed[-1].outcome,
    )


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty list."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'")
