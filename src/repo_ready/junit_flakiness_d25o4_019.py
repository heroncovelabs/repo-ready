"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_run`` reads one JUnit XML document (a ``<testsuites>`` or a
single ``<testsuite>`` root) with :mod:`xml.etree.ElementTree`.  Documents
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration are rejected before
parsing, so entities are never defined or expanded.

``aggregate_runs`` combines the parsed runs, given oldest first, and assigns
each test one status from the outcomes of the runs where it executed:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: it passed, then failed in every later execution
  (exactly one pass-to-fail transition);
- ``flaky``: any other mix of passes and failures.

Skipped or absent runs are ignored; tests that never executed are listed
separately as always skipped.  Pass rates are exact :class:`Fraction` values
and the duration p95 uses the nearest-rank method over executed runs.

``render_json`` and ``render_markdown`` emit deterministic triage output,
ranked by flip count (flakiness), then failure count, then test id.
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

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
# Within one run, a duplicated test id keeps its most severe outcome.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """Outcome of one test case in one run."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs."""

    test_id: str
    status: str
    outcomes: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "status": self.status,
            "outcomes": list(self.outcomes),
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "flips": self.flips,
            "pass_rate": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results plus tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    always_skipped: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        counts = {status: 0 for status in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)}
        for test in self.tests:
            counts[test.status] += 1
        return {
            "run_count": self.run_count,
            "status_counts": counts,
            "tests": [test.to_dict() for test in self.tests],
            "always_skipped": list(self.always_skipped),
        }


def parse_junit_run(xml_text: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into case results sorted by test id.

    ``bytes`` must be UTF-8.  DOCTYPE/ENTITY declarations, malformed XML,
    unexpected roots and invalid ``time`` attributes raise
    :class:`JUnitParseError`.
    """
    if isinstance(xml_text, bytes):
        try:
            xml_text = xml_text.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    if not isinstance(xml_text, str):
        raise TypeError(f"xml_text must be str or bytes, not {type(xml_text).__name__}")
    if _FORBIDDEN_DECL_RE.search(xml_text):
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


def aggregate_runs(runs: Sequence[Iterable[CaseResult]]) -> FlakinessReport:
    """Classify every test seen in ``runs``, which are ordered oldest first."""
    history: dict[str, list[CaseResult | None]] = {}
    for index, run in enumerate(runs):
        for result in run:
            slots = history.setdefault(result.test_id, [None] * len(runs))
            slots[index] = result

    tests = []
    always_skipped = []
    for test_id, slots in history.items():
        flakiness = _classify(test_id, slots)
        if flakiness is None:
            always_skipped.append(test_id)
        else:
            tests.append(flakiness)
    tests.sort(key=lambda t: (-t.flips, -t.failed, t.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(sorted(always_skipped)))


def analyze_junit_runs(xml_documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse ordered JUnit XML documents and aggregate them into a report."""
    return aggregate_runs([parse_junit_run(document) for document in xml_documents])


def render_json(report: FlakinessReport) -> str:
    """Return the report as sorted, indented JSON ending with a newline."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Return a Markdown triage table in report rank order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Status | Flips | Failed | Passed | Skipped | Pass rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(test.test_id)}` | {test.status} | {test.flips}"
            f" | {test.failed} | {test.passed} | {test.skipped}"
            f" | {float(test.pass_rate):.2%} | {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - | - |")
    if report.always_skipped:
        lines += ["", "Always skipped:"]
        lines += [f"- `{_escape_cell(test_id)}`" for test_id in report.always_skipped]
    return "\n".join(lines) + "\n"


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}::{name}" if classname else name

    raw_time = case.get("time", "0").strip() or "0"
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id, outcome, duration)


def _classify(test_id: str, slots: Sequence[CaseResult | None]) -> TestFlakiness | None:
    outcomes = tuple(SKIPPED if slot is None else slot.outcome for slot in slots)
    executed = [slot for slot in slots if slot is not None and slot.outcome != SKIPPED]
    if not executed:
        return None

    sequence = [slot.outcome for slot in executed]
    passed = sequence.count(PASSED)
    failed = len(sequence) - passed
    flips = sum(1 for before, after in zip(sequence, sequence[1:]) if before != after)
    if failed == 0:
        status = STABLE_PASS
    elif passed == 0:
        status = STABLE_FAIL
    elif flips == 1 and sequence[-1] == FAILED:
        status = NEWLY_REGRESSED
    else:
        status = FLAKY
    return TestFlakiness(
        test_id=test_id,
        status=status,
        outcomes=outcomes,
        passed=passed,
        failed=failed,
        skipped=len(slots) - len(executed),
        flips=flips,
        pass_rate=Fraction(passed, len(sequence)),
        duration_p95=_p95([slot.duration for slot in executed]),
    )


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile, rounded to microseconds."""
    ordered = sorted(durations)
    rank = math.ceil(0.95 * len(ordered))
    return round(ordered[rank - 1], 6)


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'")
