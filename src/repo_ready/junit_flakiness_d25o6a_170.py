"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit report (a ``<testsuites>`` or
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree`` parser.
Documents carrying a DOCTYPE or ENTITY declaration are rejected before
parsing, so entity-expansion payloads never reach the parser.

``classify_runs`` aggregates per-test outcomes across CI runs given in
chronological order. Skipped tests and tests absent from a run do not count
as executions. Every test executed at least once gets one classification:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: it passed, then failed in every execution since its
  first failure (a single pass-to-fail transition);
- ``flaky``: any other mix of passes and failures.

``render_json`` and ``render_markdown`` emit triage reports ranked by flip
rate (outcome changes between consecutive executions), then failure count,
then test id, so identical input always yields byte-identical output.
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
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

# Within one run a test reported more than once keeps its worst outcome.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = ("testsuites", "testsuite")


class JUnitParseError(ValueError):
    """Raised when a JUnit report is malformed or carries unsafe declarations."""


@dataclass(frozen=True)
class TestResult:
    """Outcome of one test case in one run; ``test_id`` is ``classname::name``."""

    __test__ = False  # Keep pytest from collecting this class.

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs.

    ``history`` holds one symbol per run: ``P`` passed, ``F`` failed,
    ``S`` skipped and ``-`` absent from that run.
    """

    __test__ = False  # Keep pytest from collecting this class.

    test_id: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flips: int
    duration_p95: float
    history: str

    @property
    def executed(self) -> int:
        return self.passed + self.failed

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executions that passed."""
        return Fraction(self.passed, self.executed)

    @property
    def flip_rate(self) -> Fraction:
        """Exact share of consecutive execution pairs whose outcome changed."""
        if self.executed < 2:
            return Fraction(0)
        return Fraction(self.flips, self.executed - 1)


def parse_junit_xml(xml_text: str | bytes) -> list[TestResult]:
    """Parse one JUnit XML report into test results in document order.

    Raises ``JUnitParseError`` for DOCTYPE/ENTITY declarations, malformed XML,
    unexpected root elements, test cases without a name and invalid times.
    """
    text = xml_text.decode("utf-8", errors="replace") if isinstance(xml_text, bytes) else xml_text
    if not isinstance(text, str):
        raise TypeError(f"xml_text must be str or bytes, not {type(xml_text).__name__}")
    if _FORBIDDEN_DECLARATION_RE.search(text):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in _ROOT_TAGS:
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def classify_runs(runs: Sequence[Iterable[TestResult]]) -> list[TestFlakiness]:
    """Classify every executed test across ``runs`` (oldest first), ranked for triage."""
    per_run: list[dict[str, TestResult]] = []
    for run in runs:
        merged: dict[str, TestResult] = {}
        for result in run:
            previous = merged.get(result.test_id)
            if previous is None or (
                _OUTCOME_SEVERITY[result.outcome] > _OUTCOME_SEVERITY[previous.outcome]
            ):
                merged[result.test_id] = result
        per_run.append(merged)

    test_ids = sorted({test_id for merged in per_run for test_id in merged})
    reports = []
    for test_id in test_ids:
        history = [merged.get(test_id) for merged in per_run]
        report = _aggregate(test_id, history)
        if report is not None:
            reports.append(report)
    return sorted(reports, key=_rank_key)


def analyze_junit_runs(xml_runs: Sequence[str | bytes]) -> list[TestFlakiness]:
    """Parse JUnit reports given oldest first and classify their tests."""
    return classify_runs([parse_junit_xml(xml_text) for xml_text in xml_runs])


def render_json(reports: Sequence[TestFlakiness]) -> str:
    """Render ranked reports as deterministic, key-sorted JSON."""
    summary = {name: 0 for name in CLASSIFICATIONS}
    for report in reports:
        summary[report.classification] += 1
    payload = {
        "summary": summary,
        "tests": [
            {
                "rank": rank,
                "test_id": report.test_id,
                "classification": report.classification,
                "passed": report.passed,
                "failed": report.failed,
                "skipped": report.skipped,
                "executed": report.executed,
                "pass_rate": _fraction_to_float(report.pass_rate),
                "flips": report.flips,
                "flip_rate": _fraction_to_float(report.flip_rate),
                "duration_p95": report.duration_p95,
                "history": report.history,
            }
            for rank, report in enumerate(reports, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(reports: Sequence[TestFlakiness]) -> str:
    """Render ranked reports as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Skipped | Flips | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, report in enumerate(reports, start=1):
        test_id = report.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {report.classification} "
            f"| {report.passed}/{report.executed} ({float(report.pass_rate):.1%}) "
            f"| {report.failed} | {report.skipped} | {report.flips} "
            f"| {report.duration_p95:.3f} | `{report.history}` |"
        )
    if not reports:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - | - |")
    return "\n".join(lines) + "\n"


def duration_p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of ``durations`` (0.0 when empty)."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = math.ceil(len(ordered) * 95 / 100)
    return ordered[rank - 1]


def _parse_testcase(case: ET.Element) -> TestResult:
    name = (case.get("name") or "").strip()
    if not name:
        raise JUnitParseError("testcase without a name attribute")
    classname = (case.get("classname") or "").strip()
    test_id = f"{classname}::{name}" if classname else name

    raw_time = case.get("time", "0") or "0"
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")

    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestResult(test_id, outcome, duration)


def _aggregate(test_id: str, history: list[TestResult | None]) -> TestFlakiness | None:
    """Summarise one test's per-run results; ``None`` if it never executed."""
    executed = [result for result in history if result is not None and result.outcome != SKIPPED]
    if not executed:
        return None
    outcomes = [result.outcome for result in executed]
    passed = outcomes.count(PASSED)
    failed = outcomes.count(FAILED)
    flips = sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after)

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
        passed=passed,
        failed=failed,
        skipped=sum(1 for result in history if result is not None and result.outcome == SKIPPED),
        flips=flips,
        duration_p95=duration_p95([result.duration for result in executed]),
        history="".join(
            _HISTORY_SYMBOLS[result.outcome if result is not None else None] for result in history
        ),
    )


def _rank_key(report: TestFlakiness) -> tuple[Fraction, int, str]:
    return (-report.flip_rate, -report.failed, report.test_id)


def _fraction_to_float(value: Fraction) -> float:
    return round(float(value), 6)
