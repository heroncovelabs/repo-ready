"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_run`` turns one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>``) into per-test outcomes using :mod:`xml.etree.ElementTree`.
Any document mentioning ``<!DOCTYPE`` or ``<!ENTITY`` is rejected before
parsing, so entities are never defined or expanded; unparsable documents are
rejected too.

``analyze_runs`` aggregates the runs, oldest first.  Skipped tests, and tests
missing from a run, do not count as executions.  Each executed test gets one
classification, based on its pass/fail sequence:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: it passed, then failed in every execution since the
  first failure (exactly one pass-to-fail transition);
- ``flaky``: any other mix of passes and failures.

Tests that were never executed are listed separately as ``never_executed``.
Pass rates are exact fractions of executed runs and ``duration_p95`` uses the
nearest-rank method over executed durations.  The report is ranked by
flakiness (number of pass/fail transitions), then failure count, then test id,
and renders to deterministic JSON or a Markdown triage table.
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

_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
# When a test id repeats within one run, the most severe outcome wins.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """Outcome of one test case in one run; ``duration`` is in seconds."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across the analysed runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float

    @property
    def executions(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passes + self.failures


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked flakiness results for a sequence of runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    never_executed: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view of the report."""
        counts = {name: 0 for name in CLASSIFICATIONS}
        for test in self.tests:
            counts[test.classification] += 1
        return {
            "run_count": self.run_count,
            "summary": counts,
            "never_executed": list(self.never_executed),
            "tests": [
                {
                    "test_id": test.test_id,
                    "classification": test.classification,
                    "outcomes": list(test.outcomes),
                    "passes": test.passes,
                    "failures": test.failures,
                    "skips": test.skips,
                    "transitions": test.transitions,
                    "pass_rate": str(test.pass_rate),  # exact, e.g. "2/3"
                    "duration_p95": test.duration_p95,
                }
                for test in self.tests
            ],
        }

    def to_json(self) -> str:
        """Render the report as deterministic, key-sorted JSON."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    def to_markdown(self) -> str:
        """Render the ranked report as a Markdown triage table."""
        lines = [
            "| Rank | Test | Classification | Pass rate | Failures | Transitions | p95 (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for rank, test in enumerate(self.tests, start=1):
            lines.append(
                f"| {rank} | {_escape_cell(test.test_id)} | {test.classification}"
                f" | {test.passes}/{test.executions} ({float(test.pass_rate):.1%})"
                f" | {test.failures} | {test.transitions} | {test.duration_p95:.3f} |"
            )
        if not self.tests:
            lines.append("| - | _no executed tests_ | - | - | - | - | - |")
        return "\n".join(lines) + "\n"


def parse_junit_run(xml_text: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into per-test results sorted by test id.

    ``bytes`` must be UTF-8.  DOCTYPE/ENTITY declarations, malformed XML, an
    unexpected root element, missing test names and invalid ``time`` values
    raise :class:`JUnitParseError`.
    """
    if isinstance(xml_text, bytes):
        try:
            xml_text = xml_text.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML bytes must be UTF-8") from exc
    if not isinstance(xml_text, str):
        raise TypeError(f"xml_text must be str or bytes, not {type(xml_text).__name__}")
    if _FORBIDDEN_DECLARATION_RE.search(xml_text):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        result = _parse_case(case)
        previous = results.get(result.test_id)
        if previous is None or _SEVERITY[result.outcome] > _SEVERITY[previous.outcome]:
            results[result.test_id] = result
    return tuple(results[test_id] for test_id in sorted(results))


def analyze_runs(runs: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML reports, ordered oldest first, and rank their tests."""
    parsed_runs = [
        {result.test_id: result for result in parse_junit_run(run)} for run in runs
    ]
    test_ids = sorted({test_id for run in parsed_runs for test_id in run})

    tests: list[TestFlakiness] = []
    never_executed: list[str] = []
    for test_id in test_ids:
        history = [run[test_id] for run in parsed_runs if test_id in run]
        executed = [result for result in history if result.outcome != SKIPPED]
        if not executed:
            never_executed.append(test_id)
            continue
        tests.append(_aggregate(test_id, history, executed))

    tests.sort(key=lambda test: (-test.transitions, -test.failures, test.test_id))
    return FlakinessReport(len(parsed_runs), tuple(tests), tuple(never_executed))


def _parse_case(case: ET.Element) -> CaseResult:
    """Build a :class:`CaseResult` from a ``<testcase>`` element."""
    name = (case.get("name") or "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = (case.get("classname") or "").strip()
    test_id = f"{classname}.{name}" if classname else name

    raw_time = (case.get("time") or "0").strip()
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time for {test_id!r}: {raw_time!r}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time for {test_id!r}: {raw_time!r}")

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id, outcome, duration)


def _aggregate(
    test_id: str, history: list[CaseResult], executed: list[CaseResult]
) -> TestFlakiness:
    """Summarise one test's history; ``executed`` excludes skipped runs."""
    sequence = [result.outcome for result in executed]
    passes = sequence.count(PASSED)
    failures = len(sequence) - passes
    transitions = sum(1 for before, after in zip(sequence, sequence[1:]) if before != after)

    if failures == 0:
        classification = STABLE_PASS
    elif passes == 0:
        classification = STABLE_FAIL
    elif transitions == 1 and sequence[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    return TestFlakiness(
        test_id=test_id,
        classification=classification,
        outcomes=tuple(result.outcome for result in history),
        passes=passes,
        failures=failures,
        skips=len(history) - len(executed),
        transitions=transitions,
        pass_rate=Fraction(passes, len(sequence)),
        duration_p95=_p95([result.duration for result in executed]),
    )


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty list."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def _escape_cell(text: str) -> str:
    """Make text safe inside a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ")
