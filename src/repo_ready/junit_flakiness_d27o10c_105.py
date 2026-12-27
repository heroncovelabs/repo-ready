"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` turns one JUnit XML report (``<testsuites>`` or a bare
``<testsuite>``) into per-test outcomes using the stdlib
``xml.etree.ElementTree``. Documents containing a ``<!DOCTYPE`` or
``<!ENTITY`` declaration are rejected before parsing (fail-closed), which
blocks entity-expansion and external-entity payloads.

``classify_runs`` aggregates outcomes across CI runs ordered oldest to newest.
Skipped or absent results do not count as executions; tests never executed
are left out. Each remaining test gets one status:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

Pass rates are exact fractions and duration p95 uses the nearest-rank method
over executed runs. ``render_json`` and ``render_markdown`` emit triage
reports ranked by flakiness (outcome flips), then failure count, then test id.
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

# History symbols per run; "-" marks a run where the test was absent.
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
# When a test id repeats within one report, the worst outcome wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit report is unsafe or malformed."""


@dataclass(frozen=True)
class TestResult:
    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration_s: float


@dataclass(frozen=True)
class TestFlakiness:
    __test__ = False  # not a pytest test class

    test_id: str
    status: str
    history: str
    executions: int
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    duration_p95_s: float

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "status": self.status,
            "history": self.history,
            "executions": self.executions,
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "flips": self.flips,
            "pass_rate": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "pass_rate_percent": round(float(self.pass_rate) * 100, 2),
            "duration_p95_s": round(self.duration_p95_s, 3),
        }


def parse_junit_xml(document: str | bytes) -> list[TestResult]:
    """Parse one JUnit XML report into results sorted by test id."""
    if isinstance(document, bytes):
        try:
            text = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    else:
        text = document
    if _FORBIDDEN_DECLARATION.search(text):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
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
    return [results[test_id] for test_id in sorted(results)]


def _parse_testcase(case: ET.Element) -> TestResult:
    name = (case.get("name") or "").strip()
    if not name:
        raise JUnitParseError("<testcase> is missing a name")
    classname = (case.get("classname") or "").strip()
    test_id = f"{classname}::{name}" if classname else name

    raw_time = case.get("time", "0") or "0"
    try:
        duration = float(raw_time.replace(",", ""))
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
    return TestResult(test_id=test_id, outcome=outcome, duration_s=duration)


def classify_runs(runs: Sequence[Iterable[TestResult]]) -> list[TestFlakiness]:
    """Classify tests across runs ordered oldest to newest, ranked for triage."""
    by_run = [{result.test_id: result for result in run} for run in runs]
    test_ids = sorted({test_id for run in by_run for test_id in run})
    summaries = []
    for test_id in test_ids:
        summary = _summarize(test_id, [run.get(test_id) for run in by_run])
        if summary is not None:
            summaries.append(summary)
    return sorted(summaries, key=lambda s: (-s.flips, -s.failures, s.test_id))


def analyze_reports(documents: Sequence[str | bytes]) -> list[TestFlakiness]:
    """Parse JUnit reports ordered oldest to newest and classify their tests."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def _summarize(
    test_id: str, timeline: list[TestResult | None]
) -> TestFlakiness | None:
    executed = [r for r in timeline if r is not None and r.outcome != SKIPPED]
    if not executed:
        return None
    outcomes = [r.outcome for r in executed]
    passes = outcomes.count(PASSED)
    failures = outcomes.count(FAILED)
    flips = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)

    if failures == 0:
        status = STABLE_PASS
    elif passes == 0:
        status = STABLE_FAIL
    elif flips == 1 and outcomes[-1] == FAILED:
        status = NEWLY_REGRESSED
    else:
        status = FLAKY

    return TestFlakiness(
        test_id=test_id,
        status=status,
        history="".join(
            _HISTORY_SYMBOLS[r.outcome if r is not None else None] for r in timeline
        ),
        executions=len(executed),
        passes=passes,
        failures=failures,
        skips=sum(1 for r in timeline if r is not None and r.outcome == SKIPPED),
        flips=flips,
        pass_rate=Fraction(passes, len(executed)),
        duration_p95_s=_p95([r.duration_s for r in executed]),
    )


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def render_json(summaries: Sequence[TestFlakiness]) -> str:
    """Render ranked summaries as deterministic JSON."""
    payload = {
        "status_counts": _status_counts(summaries),
        "tests": [summary.to_dict() for summary in summaries],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(summaries: Sequence[TestFlakiness]) -> str:
    """Render ranked summaries as a Markdown triage table."""
    lines = [
        "| Rank | Test | Status | History | Flips | Failures | Pass rate | p95 (s) |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, summary in enumerate(summaries, start=1):
        row = summary.to_dict()
        test_id = summary.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {summary.status} | `{summary.history}` "
            f"| {summary.flips} | {summary.failures} "
            f"| {row['pass_rate']} ({row['pass_rate_percent']:.2f}%) "
            f"| {row['duration_p95_s']:.3f} |"
        )
    if not summaries:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    return "\n".join(lines) + "\n"


def _status_counts(summaries: Sequence[TestFlakiness]) -> dict[str, int]:
    counts = {status: 0 for status in (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)}
    for summary in summaries:
        counts[summary.status] += 1
    return counts
