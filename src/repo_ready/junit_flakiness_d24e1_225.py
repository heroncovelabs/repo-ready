"""Classify flaky tests from JUnit XML reports collected over several CI runs.

``parse_junit_run`` turns one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>``) into the per-test results of a single CI run. It uses
:mod:`xml.etree.ElementTree` and fails closed: any document mentioning
``<!DOCTYPE`` or ``<!ENTITY`` is rejected before parsing, so no entity is ever
defined or expanded.

``classify_runs`` aggregates runs ordered oldest to newest. Skipped results
are ignored; tests that were skipped in every run are left out of the report.
Each remaining test gets one classification from its executed outcomes:

- ``stable_pass``: it passed every time;
- ``stable_fail``: it failed every time;
- ``newly_regressed``: it passed, then failed in every run up to the latest;
- ``flaky``: any other mix of passes and failures.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method over executed runs. ``render_json`` and
``render_markdown`` emit the report ranked by flips between consecutive
outcomes, then failure count, then test id, so output is deterministic.
"""

from __future__ import annotations

import json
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

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
# Within one run a repeated test id keeps its worst outcome.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class TestResult:
    """Outcome of one test case in a single run; ``duration`` is in seconds."""

    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across the analysed runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "failures": self.failures,
            "flips": self.flips,
            "pass_rate": round(float(self.pass_rate), 4),
            "pass_rate_exact": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "passes": self.passes,
            "skips": self.skips,
            "test_id": self.test_id,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """All classified tests, already in triage order."""

    run_count: int
    tests: tuple[TestFlakiness, ...]

    def counts(self) -> dict[str, int]:
        counts = dict.fromkeys(CLASSIFICATIONS, 0)
        for test in self.tests:
            counts[test.classification] += 1
        return counts


def parse_junit_run(document: str | bytes) -> tuple[TestResult, ...]:
    """Parse one JUnit XML document into per-test results sorted by test id.

    ``bytes`` must be UTF-8. Raises :class:`JUnitParseError` for DOCTYPE or
    ENTITY declarations, malformed XML, unexpected root elements, unnamed
    test cases and invalid ``time`` attributes.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    if not isinstance(document, str):
        raise TypeError(f"document must be str or bytes, not {type(document).__name__}")
    if _FORBIDDEN_DECLARATION_RE.search(document):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document.lstrip(_BOM))
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, TestResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = results.get(result.test_id)
        if previous is None or (
            _OUTCOME_SEVERITY[result.outcome] > _OUTCOME_SEVERITY[previous.outcome]
        ):
            results[result.test_id] = result
    return tuple(results[test_id] for test_id in sorted(results))


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Classify every executed test across ``runs`` ordered oldest to newest."""
    histories: dict[str, list[TestResult]] = {}
    for run in runs:
        for result in run:
            histories.setdefault(result.test_id, []).append(result)

    tests = []
    for test_id, history in histories.items():
        executed = [result for result in history if result.outcome != SKIPPED]
        if executed:
            tests.append(_summarise(test_id, executed, len(history) - len(executed)))
    tests.sort(key=lambda test: (-test.flips, -test.failures, test.test_id))
    return FlakinessReport(run_count=len(runs), tests=tuple(tests))


def render_json(report: FlakinessReport) -> str:
    """Render the report as indented JSON with sorted keys."""
    payload = {
        "counts": report.counts(),
        "run_count": report.run_count,
        "tests": [test.to_dict() for test in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flips | Skips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        test_id = test.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {test.classification} "
            f"| {float(test.pass_rate):.2%} | {test.failures} | {test.flips} "
            f"| {test.skips} | {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    return "\n".join(lines) + "\n"


def _parse_testcase(case: ET.Element) -> TestResult:
    name = (case.get("name") or "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = (case.get("classname") or "").strip()
    test_id = f"{classname}.{name}" if classname else name

    raw_time = case.get("time", "0") or "0"
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not 0 <= duration < float("inf"):
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestResult(test_id, outcome, duration)


def _summarise(test_id: str, executed: list[TestResult], skips: int) -> TestFlakiness:
    outcomes = [result.outcome for result in executed]
    passes = outcomes.count(PASSED)
    failures = len(outcomes) - passes
    flips = sum(1 for older, newer in zip(outcomes, outcomes[1:]) if older != newer)

    if failures == 0:
        classification = STABLE_PASS
    elif passes == 0:
        classification = STABLE_FAIL
    elif flips == 1 and outcomes[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    durations = sorted(result.duration for result in executed)
    # Nearest-rank percentile: ceil(0.95 * n) computed in integers.
    p95_rank = (95 * len(durations) + 99) // 100
    return TestFlakiness(
        test_id=test_id,
        classification=classification,
        passes=passes,
        failures=failures,
        skips=skips,
        flips=flips,
        pass_rate=Fraction(passes, len(outcomes)),
        duration_p95=durations[p95_rank - 1],
    )
