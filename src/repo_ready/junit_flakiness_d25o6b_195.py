"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree`` parser.
Documents containing a DOCTYPE or ENTITY declaration are rejected before
parsing, and any malformed input raises instead of yielding partial results.

``aggregate_runs`` combines the results of CI runs ordered oldest to newest.
Skipped executions are ignored when classifying; every other execution is a
pass or a failure (``<failure>`` and ``<error>`` both count as failures):

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: the test passed, then failed in every later execution;
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run are listed separately as
``skipped_only``. Pass rates are kept as exact fractions, and ``duration_p95``
uses the nearest-rank percentile over executed (non-skipped) durations.

``render_json`` and ``render_markdown`` emit triage output ranked by
flakiness (number of pass/fail flips), then failure count, then test id.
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

_UNSAFE_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# Within a single run a duplicated test id keeps its worst outcome.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document cannot be parsed."""


class UnsafeXMLError(JUnitParseError):
    """Raised when a document contains a DOCTYPE or ENTITY declaration."""


@dataclass(frozen=True)
class CaseResult:
    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestSummary:
    test_id: str
    status: str
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    duration_p95: float
    history: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "status": self.status,
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "flips": self.flips,
            "pass_rate": round(float(self.pass_rate), 6),
            "pass_rate_exact": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "duration_p95": self.duration_p95,
            "history": list(self.history),
        }


@dataclass(frozen=True)
class FlakinessReport:
    run_count: int
    tests: tuple[TestSummary, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        counts = {status: 0 for status in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)}
        for summary in self.tests:
            counts[summary.status] += 1
        return {
            "run_count": self.run_count,
            "status_counts": counts,
            "tests": [summary.to_dict() for summary in self.tests],
            "skipped_only": list(self.skipped_only),
        }


def parse_junit_xml(document: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML document into test results in document order."""
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    if _UNSAFE_DECLARATION.search(document):
        raise UnsafeXMLError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> CaseResult:
    name = case.get("name")
    if not name:
        raise JUnitParseError("testcase is missing a name")
    classname = case.get("classname")
    test_id = f"{classname}::{name}" if classname else name
    try:
        duration = float(case.get("time", "0") or "0")
    except ValueError as exc:
        raise JUnitParseError(f"invalid time for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time for {test_id}")
    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id, outcome, duration)


def aggregate_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Classify every test across runs ordered oldest to newest."""
    outcomes: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for run in runs:
        per_run: dict[str, CaseResult] = {}
        for result in run:
            previous = per_run.get(result.test_id)
            if previous is None or (
                _OUTCOME_SEVERITY[result.outcome] > _OUTCOME_SEVERITY[previous.outcome]
            ):
                per_run[result.test_id] = result
        for test_id, result in per_run.items():
            outcomes.setdefault(test_id, []).append(result.outcome)
            if result.outcome != SKIPPED:
                durations.setdefault(test_id, []).append(result.duration)

    summaries = []
    skipped_only = []
    for test_id, history in outcomes.items():
        executed = [outcome for outcome in history if outcome != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        passes = executed.count(PASSED)
        summaries.append(
            TestSummary(
                test_id=test_id,
                status=_classify(executed),
                passes=passes,
                failures=len(executed) - passes,
                skips=len(history) - len(executed),
                flips=sum(1 for a, b in zip(executed, executed[1:]) if a != b),
                pass_rate=Fraction(passes, len(executed)),
                duration_p95=_p95(durations[test_id]),
                history=tuple(history),
            )
        )
    summaries.sort(key=lambda s: (-s.flips, -s.failures, s.test_id))
    return FlakinessReport(len(runs), tuple(summaries), tuple(sorted(skipped_only)))


def analyze_junit_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML documents ordered oldest to newest and classify them."""
    return aggregate_runs([parse_junit_xml(document) for document in documents])


def _classify(executed: Sequence[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return round(ordered[rank - 1], 6)


def render_json(report: FlakinessReport) -> str:
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    lines = [
        "| Rank | Test | Status | Pass rate | Failures | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, summary in enumerate(report.tests, start=1):
        rate = f"{summary.passes}/{summary.passes + summary.failures}"
        test_id = summary.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {summary.status} | {rate} | "
            f"{summary.failures} | {summary.flips} | {summary.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    return "\n".join(lines) + "\n"
