"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML report (a ``<testsuites>`` or a single
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree``. Documents that
declare a DOCTYPE or ENTITY are rejected before parsing, so entity-expansion
payloads never reach the parser.

``classify_runs`` aggregates results from CI runs ordered oldest to newest.
Skipped results are counted but ignored for classification; tests that never
executed are omitted. Each remaining test receives one status:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: passed, then failed in every run since one transition;
- ``flaky``: any other mix of passes and failures.

Pass rates are exact fractions of passing executed runs, and the duration p95
uses the nearest-rank method over executed runs. ``render_json`` and
``render_markdown`` emit triage reports ranked by flip rate, then failure
count, then test id, so the output is byte-for-byte reproducible.
"""

from __future__ import annotations

import json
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

_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JunitXmlError(ValueError):
    """Raised when a JUnit XML report is malformed or unsafe to parse."""


@dataclass(frozen=True)
class TestResult:
    __test__ = False  # Not a pytest test class despite the name.

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestSummary:
    __test__ = False

    test_id: str
    status: str
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "status": self.status,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "transitions": self.transitions,
            "pass_rate": float(self.pass_rate),
            "flip_rate": float(self.flip_rate),
            "duration_p95": self.duration_p95,
        }


def parse_junit_xml(document: str | bytes) -> list[TestResult]:
    """Parse one JUnit XML report into test results in document order."""
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JunitXmlError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECLARATION.search(document):
        raise JunitXmlError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JunitXmlError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JunitXmlError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name")
    if not name:
        raise JunitXmlError("<testcase> is missing a name attribute")
    classname = case.get("classname")
    test_id = f"{classname}::{name}" if classname else name
    try:
        duration = float(case.get("time", "0") or "0")
    except ValueError as exc:
        raise JunitXmlError(f"invalid time for {test_id!r}") from exc
    if duration < 0 or duration != duration:
        raise JunitXmlError(f"invalid time for {test_id!r}")
    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestResult(test_id=test_id, outcome=outcome, duration=duration)


def classify_runs(runs: Sequence[Iterable[TestResult]]) -> list[TestSummary]:
    """Aggregate results from runs ordered oldest to newest, ranked for triage."""
    history: dict[str, list[TestResult]] = {}
    for run in runs:
        for result in run:
            history.setdefault(result.test_id, []).append(result)
    summaries = [
        summary
        for test_id, results in history.items()
        if (summary := _summarize(test_id, results)) is not None
    ]
    return sorted(summaries, key=lambda s: (-s.flip_rate, -s.failed, s.test_id))


def _summarize(test_id: str, results: list[TestResult]) -> TestSummary | None:
    executed = [r for r in results if r.outcome != SKIPPED]
    if not executed:
        return None
    outcomes = [r.outcome for r in executed]
    passed = outcomes.count(PASSED)
    failed = len(outcomes) - passed
    transitions = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
    if transitions == 0:
        status = STABLE_PASS if outcomes[0] == PASSED else STABLE_FAIL
    elif transitions == 1 and outcomes[-1] == FAILED:
        status = NEWLY_REGRESSED
    else:
        status = FLAKY
    flip_rate = Fraction(transitions, max(len(outcomes) - 1, 1))
    return TestSummary(
        test_id=test_id,
        status=status,
        passed=passed,
        failed=failed,
        skipped=len(results) - len(executed),
        transitions=transitions,
        pass_rate=Fraction(passed, len(outcomes)),
        flip_rate=flip_rate,
        duration_p95=_p95([r.duration for r in executed]),
    )


def _p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile, using integer arithmetic for the rank."""
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def analyze_junit_runs(documents: Sequence[str | bytes]) -> list[TestSummary]:
    """Parse JUnit XML reports ordered oldest to newest and classify them."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def render_json(summaries: Sequence[TestSummary]) -> str:
    payload = {"tests": [summary.to_dict() for summary in summaries]}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(summaries: Sequence[TestSummary]) -> str:
    lines = [
        "| Rank | Test | Status | Pass rate | Passed | Failed | Skipped | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, s in enumerate(summaries, start=1):
        test_id = s.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {s.status} | {float(s.pass_rate) * 100:.1f}% "
            f"| {s.passed} | {s.failed} | {s.skipped} | {s.transitions} "
            f"| {s.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
