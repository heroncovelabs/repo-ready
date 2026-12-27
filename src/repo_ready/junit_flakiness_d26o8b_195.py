"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML report (a ``<testsuites>`` or a single
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree``. Documents that
contain a DOCTYPE or ENTITY declaration are rejected before parsing, so entity
expansion payloads fail closed instead of being interpreted.

``classify_runs`` aggregates results from CI runs ordered oldest to newest.
Skipped executions are ignored; the remaining outcomes of each test decide its
status:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures, i.e. a
  single pass-to-fail transition that persists through the latest run;
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run have no outcome to classify and are
listed separately. Pass rates are exact ``Fraction`` values and durations are
summarised with a nearest-rank p95. Results are ranked by flip rate (outcome
changes between consecutive executed runs), then failure count, then test id,
and are emitted as sorted JSON or a Markdown triage table.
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
STATUSES = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# Worst outcome wins when a test case appears more than once in a single run.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class TestCaseResult:
    """Outcome of one test case in one CI run."""

    test_id: str
    outcome: str
    duration_s: float


@dataclass(frozen=True)
class TestSummary:
    """Aggregated outcomes of one test across all runs."""

    test_id: str
    status: str
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95_s: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked test summaries plus tests that never executed."""

    run_count: int
    tests: tuple[TestSummary, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(document: str | bytes) -> list[TestCaseResult]:
    """Parse one JUnit XML report into per-test results sorted by test id."""
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECLARATION.search(document):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, TestCaseResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = results.get(result.test_id)
        if previous is None or _worse(result, previous):
            results[result.test_id] = result
    return [results[test_id] for test_id in sorted(results)]


def _parse_testcase(case: ET.Element) -> TestCaseResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname", "").strip()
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
    return TestCaseResult(test_id, outcome, duration)


def _worse(candidate: TestCaseResult, current: TestCaseResult) -> bool:
    candidate_key = (_OUTCOME_SEVERITY[candidate.outcome], candidate.duration_s)
    current_key = (_OUTCOME_SEVERITY[current.outcome], current.duration_s)
    return candidate_key > current_key


def classify_runs(runs: Sequence[Iterable[TestCaseResult]]) -> FlakinessReport:
    """Aggregate per-run results, ordered oldest to newest, into a report."""
    history: dict[str, list[TestCaseResult]] = {}
    for run in runs:
        for result in run:
            history.setdefault(result.test_id, []).append(result)

    summaries = []
    skipped_only = []
    for test_id in sorted(history):
        summary = _summarise(test_id, history[test_id])
        if summary is None:
            skipped_only.append(test_id)
        else:
            summaries.append(summary)
    summaries.sort(key=lambda s: (-s.flip_rate, -s.failed, s.test_id))
    return FlakinessReport(len(runs), tuple(summaries), tuple(skipped_only))


def analyze_junit_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML documents, ordered oldest to newest, and classify them."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def _summarise(test_id: str, results: list[TestCaseResult]) -> TestSummary | None:
    executed = [r for r in results if r.outcome != SKIPPED]
    if not executed:
        return None
    outcomes = [r.outcome for r in executed]
    passed = outcomes.count(PASSED)
    failed = outcomes.count(FAILED)
    flips = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
    return TestSummary(
        test_id=test_id,
        status=_status(outcomes, flips),
        passed=passed,
        failed=failed,
        skipped=len(results) - len(executed),
        flips=flips,
        pass_rate=Fraction(passed, len(outcomes)),
        flip_rate=Fraction(flips, len(outcomes) - 1) if len(outcomes) > 1 else Fraction(0),
        duration_p95_s=_p95([r.duration_s for r in executed]),
    )


def _status(outcomes: list[str], flips: int) -> str:
    if flips == 0:
        return STABLE_PASS if outcomes[0] == PASSED else STABLE_FAIL
    if flips == 1 and outcomes[0] == PASSED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile."""
    ordered = sorted(durations)
    rank = math.ceil(len(ordered) * 95 / 100)
    return ordered[rank - 1]


def report_to_dict(report: FlakinessReport) -> dict:
    counts = {status: 0 for status in STATUSES}
    for summary in report.tests:
        counts[summary.status] += 1
    return {
        "run_count": report.run_count,
        "status_counts": counts,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "test_id": s.test_id,
                "status": s.status,
                "passed": s.passed,
                "failed": s.failed,
                "skipped": s.skipped,
                "flips": s.flips,
                "pass_rate": str(s.pass_rate),
                "flip_rate": str(s.flip_rate),
                "duration_p95_s": round(s.duration_p95_s, 6),
            }
            for rank, s in enumerate(report.tests, start=1)
        ],
    }


def report_to_json(report: FlakinessReport) -> str:
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def report_to_markdown(report: FlakinessReport) -> str:
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Status | Pass rate | Failures | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, s in enumerate(report.tests, start=1):
        test_id = s.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {s.status} | {s.pass_rate} "
            f"({float(s.pass_rate):.1%}) | {s.failed} | {s.flips} "
            f"| {s.duration_p95_s:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:"])
        lines.extend(f"- `{test_id}`" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"
