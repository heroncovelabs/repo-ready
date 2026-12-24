"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML report (a ``<testsuites>`` or a bare
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree`` parser. Any
document that declares a DOCTYPE or ENTITY is rejected before parsing, so
entity-expansion payloads fail closed.

``classify_runs`` aggregates the outcomes of ordered CI runs (oldest first).
Skipped executions and runs a test is missing from are ignored; errors count
as failures. Each test with at least one executed run gets one status:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures up to the
  latest run;
- ``flaky``: any other mix of passes and failures.

Pass rates and flip rates are exact ``Fraction`` values and the duration p95
uses the nearest-rank method, so results never depend on float rounding.
``render_json`` and ``render_markdown`` emit triage reports ranked by flip
rate, then failure count, then test id.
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
ERROR = "error"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
STATUSES = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

# Higher wins when the same test id appears more than once in one report.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2, ERROR: 3}

_UNSAFE_DECLARATION_RE = re.compile(rb"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a report is not well-formed JUnit XML."""


class UnsafeXMLError(JUnitParseError):
    """Raised when a report declares a DOCTYPE or ENTITY."""


@dataclass(frozen=True)
class TestCaseResult:
    """Outcome of one test case in a single report."""

    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across ordered runs.

    ``outcomes`` holds the executed outcomes (``passed``/``failed``) in run
    order; ``pass_rate`` and ``flip_rate`` are exact fractions.
    """

    __test__ = False  # not a pytest test class

    test_id: str
    status: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float

    @property
    def executed(self) -> int:
        return len(self.outcomes)

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "status": self.status,
            "outcomes": list(self.outcomes),
            "executed": self.executed,
            "passes": self.passes,
            "failures": self.failures,
            "skipped": self.skipped,
            "transitions": self.transitions,
            "pass_rate": _fraction_str(self.pass_rate),
            "flip_rate": _fraction_str(self.flip_rate),
            "duration_p95": self.duration_p95,
        }


def parse_junit_xml(document: str | bytes) -> list[TestCaseResult]:
    """Parse one JUnit XML report into test results sorted by test id.

    Test ids are ``classname::name`` (or just ``name`` without a classname).
    If a test id repeats within the report, the most severe outcome is kept
    together with the longest duration. Raises ``UnsafeXMLError`` for
    DOCTYPE/ENTITY declarations and ``JUnitParseError`` for malformed input.
    """
    if isinstance(document, str):
        document = document.encode("utf-8")
    if not isinstance(document, bytes):
        raise TypeError(f"document must be str or bytes, not {type(document).__name__}")
    if b"\x00" in document:
        # UTF-16/32 input would hide declarations from the byte-level scan.
        raise UnsafeXMLError("only ASCII-compatible encodings are supported")
    if _UNSAFE_DECLARATION_RE.search(document):
        raise UnsafeXMLError("DOCTYPE and ENTITY declarations are not allowed")

    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, TestCaseResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = results.get(result.test_id)
        if previous is not None:
            outcome = max(previous.outcome, result.outcome, key=_OUTCOME_SEVERITY.__getitem__)
            duration = max(previous.duration, result.duration)
            result = TestCaseResult(result.test_id, outcome, duration)
        results[result.test_id] = result
    return [results[test_id] for test_id in sorted(results)]


def classify_runs(runs: Sequence[str | bytes]) -> list[TestFlakiness]:
    """Parse ordered JUnit reports (oldest first) and classify every test."""
    return aggregate_results(parse_junit_xml(document) for document in runs)


def aggregate_results(runs: Iterable[Iterable[TestCaseResult]]) -> list[TestFlakiness]:
    """Classify tests from ordered per-run results, ranked for triage.

    Tests that were skipped or missing in every run are left out because
    there is no outcome to classify.
    """
    executions: dict[str, list[TestCaseResult]] = {}
    for run in runs:
        for result in run:
            executions.setdefault(result.test_id, []).append(result)

    report = []
    for test_id, history in executions.items():
        executed = [result for result in history if result.outcome != SKIPPED]
        if executed:
            report.append(_summarise(test_id, executed, len(history) - len(executed)))
    return sorted(report, key=_rank_key)


def render_json(report: Sequence[TestFlakiness]) -> str:
    """Render the triage report as deterministic, key-sorted JSON."""
    counts = {status: 0 for status in STATUSES}
    for entry in report:
        counts[entry.status] += 1
    payload = {
        "summary": {"total": len(report), **counts},
        "tests": [entry.to_dict() for entry in sorted(report, key=_rank_key)],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: Sequence[TestFlakiness]) -> str:
    """Render the triage report as a Markdown table, most flaky first."""
    lines = [
        "| Rank | Test | Status | Pass rate | Failures | Transitions | Runs | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, entry in enumerate(sorted(report, key=_rank_key), start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(entry.test_id)}` | {entry.status} "
            f"| {entry.passes}/{entry.executed} ({float(entry.pass_rate):.1%}) "
            f"| {entry.failures} | {entry.transitions} | {entry.executed} "
            f"| {entry.duration_p95:.3f} |"
        )
    if not report:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    return "\n".join(lines) + "\n"


def duration_p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile, or ``0.0`` for no samples."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def _parse_testcase(case: ET.Element) -> TestCaseResult:
    name = (case.get("name") or "").strip()
    if not name:
        raise JUnitParseError("testcase without a name attribute")
    classname = (case.get("classname") or "").strip()
    test_id = f"{classname}::{name}" if classname else name

    if case.find("error") is not None:
        outcome = ERROR
    elif case.find("failure") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestCaseResult(test_id, outcome, _parse_time(case.get("time"), test_id))


def _parse_time(raw: str | None, test_id: str) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}") from exc
    if not math.isfinite(value) or value < 0:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}")
    return value


def _summarise(test_id: str, executed: list[TestCaseResult], skipped: int) -> TestFlakiness:
    outcomes = tuple(PASSED if r.outcome == PASSED else FAILED for r in executed)
    passes = outcomes.count(PASSED)
    failures = len(outcomes) - passes
    transitions = sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after)

    if failures == 0:
        status = STABLE_PASS
    elif passes == 0:
        status = STABLE_FAIL
    elif outcomes[-1] == FAILED and transitions == 1:
        status = NEWLY_REGRESSED
    else:
        status = FLAKY

    return TestFlakiness(
        test_id=test_id,
        status=status,
        outcomes=outcomes,
        passes=passes,
        failures=failures,
        skipped=skipped,
        transitions=transitions,
        pass_rate=Fraction(passes, len(outcomes)),
        flip_rate=Fraction(transitions, len(outcomes) - 1) if len(outcomes) > 1 else Fraction(0),
        duration_p95=duration_p95([r.duration for r in executed]),
    )


def _rank_key(entry: TestFlakiness) -> tuple[Fraction, int, str]:
    return (-entry.flip_rate, -entry.failures, entry.test_id)


def _fraction_str(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
