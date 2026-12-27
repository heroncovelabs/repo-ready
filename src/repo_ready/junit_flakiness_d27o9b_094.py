"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing (fail-closed), so no internal or external entity is ever expanded.

Per test, outcomes are aggregated across the runs in the order given (oldest
first).  Skipped outcomes and runs in which the test is absent do not count
towards the pass rate or the classification:

* ``stable_pass``      -- every executed run passed.
* ``stable_fail``      -- every executed run failed.
* ``newly_regressed``  -- one or more passes followed only by failures,
  i.e. a single pass-to-fail transition ending in the latest run.
* ``flaky``            -- any other mix of passes and failures.

Tests that never executed (skipped or absent in every run) have no outcome to
classify and are left out of the report.

Pass rates and flip rates are exact :class:`fractions.Fraction` values.  The
duration p95 uses the nearest-rank method over executed runs.  The report is
ranked by flip rate, then failure count (both descending), then test id, and
rendered as deterministic JSON or a Markdown triage table.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
MISSING = "missing"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FAILURE_TAGS = frozenset({"failure", "error"})
# Precedence when one test case appears more than once within a single run.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit report is unsafe or malformed."""


@dataclass(frozen=True)
class TestResult:
    """The outcome of one test case in one CI run."""

    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history and classification of one test across runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": round(self.duration_p95, 6),
            "failed": self.failed,
            "flip_rate": _format_fraction(self.flip_rate),
            "history": list(self.history),
            "pass_rate": _format_fraction(self.pass_rate),
            "passed": self.passed,
            "skipped": self.skipped,
            "test_id": self.test_id,
        }


def parse_junit_xml(document: str | bytes) -> list[TestResult]:
    """Parse one JUnit XML report into per-test results sorted by test id.

    Accepts a ``<testsuites>`` or bare ``<testsuite>`` root.  A test id is
    ``classname.name`` (or ``name`` alone without a classname).  A test case
    repeated within the report keeps its most severe outcome and its longest
    duration.
    """
    text = document
    if isinstance(text, bytes):
        # Only UTF-8 is accepted so that the declaration check below sees the
        # same characters the parser does (UTF-16 input would slip past it).
        try:
            text = text.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from None
    if "\x00" in text:
        raise JUnitParseError("NUL characters are not allowed in JUnit XML")
    if _FORBIDDEN_DECL_RE.search(text):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, TestResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = results.get(result.test_id)
        if previous is not None:
            outcome = max(
                previous.outcome, result.outcome, key=_OUTCOME_SEVERITY.__getitem__
            )
            result = TestResult(
                result.test_id, outcome, max(previous.duration, result.duration)
            )
        results[result.test_id] = result
    return [results[test_id] for test_id in sorted(results)]


def _parse_testcase(case: ET.Element) -> TestResult:
    name = (case.get("name") or "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = (case.get("classname") or "").strip()
    test_id = f"{classname}.{name}" if classname else name

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED

    raw_time = (case.get("time") or "0").strip()
    try:
        duration = float(raw_time)
    except ValueError:
        raise JUnitParseError(f"invalid time for {test_id!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time for {test_id!r}")
    return TestResult(test_id, outcome, duration)


def classify_runs(runs: Sequence[Iterable[TestResult]]) -> list[TestFlakiness]:
    """Aggregate ordered runs (oldest first) into a ranked flakiness report."""
    per_run = [{result.test_id: result for result in run} for run in runs]
    test_ids = sorted({test_id for run in per_run for test_id in run})

    report = []
    for test_id in test_ids:
        entry = _classify_test(test_id, [run.get(test_id) for run in per_run])
        if entry is not None:
            report.append(entry)
    report.sort(key=lambda e: (-e.flip_rate, -e.failed, e.test_id))
    return report


def analyze_reports(documents: Sequence[str | bytes]) -> list[TestFlakiness]:
    """Parse ordered JUnit XML reports and classify their tests."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def _classify_test(
    test_id: str, results: Sequence[TestResult | None]
) -> TestFlakiness | None:
    history = tuple(MISSING if r is None else r.outcome for r in results)
    executed = [r for r in results if r is not None and r.outcome != SKIPPED]
    if not executed:
        return None

    outcomes = [r.outcome for r in executed]
    passed = outcomes.count(PASSED)
    failed = outcomes.count(FAILED)
    flips = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
    transitions = len(outcomes) - 1

    if failed == 0:
        classification = STABLE_PASS
    elif passed == 0:
        classification = STABLE_FAIL
    elif flips == 1 and outcomes[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    return TestFlakiness(
        test_id=test_id,
        classification=classification,
        history=history,
        passed=passed,
        failed=failed,
        skipped=history.count(SKIPPED),
        pass_rate=Fraction(passed, len(outcomes)),
        flip_rate=Fraction(flips, transitions) if transitions else Fraction(0),
        duration_p95=_p95([r.duration for r in executed]),
    )


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile, computed with integer rank arithmetic."""
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n)
    return ordered[rank - 1]


def _format_fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def render_json(report: Sequence[TestFlakiness]) -> str:
    """Render the ranked report as deterministic JSON."""
    payload = {"tests": [entry.to_dict() for entry in report]}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: Sequence[TestFlakiness]) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped "
        "| Flip rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, entry in enumerate(report, start=1):
        test_id = entry.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {entry.classification} "
            f"| {float(entry.pass_rate):.2%} | {entry.passed} | {entry.failed} "
            f"| {entry.skipped} | {float(entry.flip_rate):.2f} "
            f"| {entry.duration_p95:.3f} |"
        )
    if not report:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - | - |")
    return "\n".join(lines) + "\n"
