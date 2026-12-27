"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing (fail-closed), so no entities are ever defined or expanded.

Runs are given oldest first.  For every test the executed (non-skipped)
outcomes are classified:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures, i.e.
  a single pass-to-fail transition and the latest executed run failed;
* ``flaky`` -- any other mix of passes and failures.

Skipped runs do not count toward pass rates or durations.  Tests that were
skipped (or absent) in every run are reported separately as ``skipped_only``.
Pass rates are exact fractions; the duration p95 uses the nearest-rank method.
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

_FORBIDDEN_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
_HISTORY_CODES = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "."}


class JUnitParseError(ValueError):
    """Raised when a JUnit report is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    test_id: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    flips: int
    history: str
    duration_p95: float

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed runs that passed."""
        return Fraction(self.passes, self.passes + self.failures)

    def to_dict(self) -> dict[str, object]:
        rate = self.pass_rate
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "failures": self.failures,
            "flips": self.flips,
            "history": self.history,
            "pass_rate": f"{rate.numerator}/{rate.denominator}",
            "pass_rate_percent": round(float(rate) * 100, 2),
            "passes": self.passes,
            "skips": self.skips,
            "test_id": self.test_id,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results plus tests that never executed."""

    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]
    run_count: int


def parse_junit_xml(document: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML report into per-test results.

    Accepts a ``<testsuites>`` or a bare ``<testsuite>`` root.  A test id is
    ``classname.name`` (or ``name`` without a class).  When the same id occurs
    more than once in a report, a failure wins over a pass, a pass wins over a
    skip, and durations are summed.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("report is not valid UTF-8") from exc
    if _FORBIDDEN_RE.search(document):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    merged: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        result = _parse_case(case)
        previous = merged.get(result.test_id)
        if previous is not None:
            result = CaseResult(
                test_id=result.test_id,
                status=_worse(previous.status, result.status),
                duration=previous.duration + result.duration,
            )
        merged[result.test_id] = result
    return list(merged.values())


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}.{name}" if classname else name

    raw_time = case.get("time", "0").strip() or "0"
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time for {test_id!r}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time for {test_id!r}")

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(test_id=test_id, status=status, duration=duration)


def _worse(first: str, second: str) -> str:
    for status in (FAILED, PASSED):
        if status in (first, second):
            return status
    return SKIPPED


def aggregate_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate per-run results (oldest run first) into a ranked report."""
    test_ids = sorted({result.test_id for run in runs for result in run})
    by_run = [{result.test_id: result for result in run} for run in runs]

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        results = [run.get(test_id) for run in by_run]
        executed = [r for r in results if r is not None and r.status != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        statuses = [r.status for r in executed]
        tests.append(
            TestFlakiness(
                test_id=test_id,
                classification=_classify(statuses),
                passes=statuses.count(PASSED),
                failures=statuses.count(FAILED),
                skips=sum(1 for r in results if r is not None and r.status == SKIPPED),
                flips=sum(1 for a, b in zip(statuses, statuses[1:]) if a != b),
                history="".join(
                    _HISTORY_CODES[r.status if r is not None else None] for r in results
                ),
                duration_p95=_p95([r.duration for r in executed]),
            )
        )
    tests.sort(key=lambda t: (-t.flips, -t.failures, t.test_id))
    return FlakinessReport(
        tests=tuple(tests), skipped_only=tuple(skipped_only), run_count=len(runs)
    )


def analyze_reports(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest run first) and aggregate them."""
    return aggregate_runs([parse_junit_xml(document) for document in documents])


def _classify(statuses: Sequence[str]) -> str:
    if FAILED not in statuses:
        return STABLE_PASS
    if PASSED not in statuses:
        return STABLE_FAIL
    first_failure = statuses.index(FAILED)
    if PASSED not in statuses[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile, rounded to microseconds."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100
    return round(ordered[rank - 1], 6)


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [test.to_dict() for test in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flips | History | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        row = test.to_dict()
        lines.append(
            f"| {rank} | `{_escape(test.test_id)}` | {test.classification} "
            f"| {row['pass_rate']} ({row['pass_rate_percent']:.2f}%) "
            f"| {test.failures} | {test.flips} | `{test.history}` "
            f"| {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- `{_escape(test_id)}`" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"


def _escape(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'")
