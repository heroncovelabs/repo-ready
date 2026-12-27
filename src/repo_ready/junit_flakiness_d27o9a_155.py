"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_xml`` turns one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>``) into :class:`TestResult` records using
:mod:`xml.etree.ElementTree`. Any document containing a ``<!DOCTYPE`` or
``<!ENTITY`` declaration is rejected before parsing, so entities are never
defined or expanded; malformed XML is rejected too. Both raise
:class:`JUnitParseError`.

``classify_runs`` aggregates results from runs ordered oldest to newest.
Skipped outcomes are not counted as executions. Each test gets one status:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures;
- ``skipped``: never executed, so it cannot be classified.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method over executed runs. Results are ranked by
flakiness (number of pass/fail transitions), then failure count, then test
id, and ``render_json`` / ``render_markdown`` emit that ranking verbatim.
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
NEVER_EXECUTED = "skipped"
STATUSES = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS, NEVER_EXECUTED)

_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
# Within one run a test id may repeat (e.g. retries); the worst outcome wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit document is unsafe or malformed."""


@dataclass(frozen=True)
class TestResult:
    """Outcome of one test case in one run."""

    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcome of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    status: str
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction | None
    duration_p95: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "status": self.status,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "transitions": self.transitions,
            "pass_rate": None if self.pass_rate is None else str(self.pass_rate),
            "duration_p95": self.duration_p95,
        }


def parse_junit_xml(document: str | bytes) -> list[TestResult]:
    """Parse a JUnit XML document into per-test results in report order.

    Test ids are ``classname::name`` (or just ``name`` without a classname).
    A ``<failure>`` or ``<error>`` child marks a failure and ``<skipped>``
    a skip. Bytes must be UTF-8.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    if not isinstance(document, str):
        raise TypeError(f"document must be str or bytes, not {type(document).__name__}")
    if _FORBIDDEN_DECL_RE.search(document):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}::{name}" if classname else name

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif SKIPPED in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED

    raw_time = case.get("time", "0").strip() or "0"
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")
    return TestResult(test_id, outcome, duration)


def classify_runs(runs: Sequence[Iterable[TestResult]]) -> list[TestFlakiness]:
    """Aggregate per-run results (oldest first) into a ranked classification."""
    history: dict[str, list[TestResult]] = {}
    for run in runs:
        per_run: dict[str, TestResult] = {}
        for result in run:
            previous = per_run.get(result.test_id)
            if (
                previous is None
                or _OUTCOME_SEVERITY[result.outcome] > _OUTCOME_SEVERITY[previous.outcome]
            ):
                per_run[result.test_id] = result
        for test_id, result in per_run.items():
            history.setdefault(test_id, []).append(result)

    classified = [_classify(test_id, results) for test_id, results in history.items()]
    classified.sort(key=lambda t: (-t.transitions, -t.failed, t.test_id))
    return classified


def analyze_junit_runs(documents: Sequence[str | bytes]) -> list[TestFlakiness]:
    """Parse JUnit XML documents ordered oldest first and classify their tests."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def _classify(test_id: str, results: list[TestResult]) -> TestFlakiness:
    executed = [r for r in results if r.outcome != SKIPPED]
    outcomes = [r.outcome for r in executed]
    passed = outcomes.count(PASSED)
    failed = outcomes.count(FAILED)
    transitions = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)

    if not executed:
        status = NEVER_EXECUTED
    elif failed == 0:
        status = STABLE_PASS
    elif passed == 0:
        status = STABLE_FAIL
    elif transitions == 1 and outcomes[-1] == FAILED:
        status = NEWLY_REGRESSED
    else:
        status = FLAKY

    return TestFlakiness(
        test_id=test_id,
        status=status,
        passed=passed,
        failed=failed,
        skipped=len(results) - len(executed),
        transitions=transitions,
        pass_rate=Fraction(passed, len(executed)) if executed else None,
        duration_p95=_p95([r.duration for r in executed]),
    )


def _p95(durations: list[float]) -> float | None:
    """Nearest-rank 95th percentile; ``None`` for no samples."""
    if not durations:
        return None
    rank = math.ceil(len(durations) * 95 / 100)
    return sorted(durations)[rank - 1]


def render_json(results: Sequence[TestFlakiness]) -> str:
    """Render ranked results and per-status counts as deterministic JSON."""
    summary = {status: 0 for status in STATUSES}
    for result in results:
        summary[result.status] += 1
    payload = {"summary": summary, "tests": [result.to_dict() for result in results]}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(results: Sequence[TestFlakiness]) -> str:
    """Render ranked results as a Markdown triage table."""
    lines = [
        "| Rank | Test | Status | Pass rate | Passed | Failed | Skipped | Transitions | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, r in enumerate(results, start=1):
        pass_rate = "n/a" if r.pass_rate is None else f"{float(r.pass_rate) * 100:.2f}%"
        p95 = "n/a" if r.duration_p95 is None else f"{r.duration_p95:.3f}"
        test_id = r.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {r.status} | {pass_rate} | {r.passed} | {r.failed} "
            f"| {r.skipped} | {r.transitions} | {p95} |"
        )
    return "\n".join(lines) + "\n"
