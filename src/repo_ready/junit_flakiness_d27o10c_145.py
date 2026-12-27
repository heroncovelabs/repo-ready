"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one CI run's JUnit report (a ``<testsuites>`` or a
bare ``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree``. Reports
that contain a DOCTYPE or ENTITY declaration are rejected before parsing, so
entity-expansion payloads never reach the parser.

``classify_runs`` aggregates parsed runs, given oldest first. Skipped or
absent results are ignored; the remaining executed outcomes, in run order,
decide the classification:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures, i.e. a
  single pass-to-fail transition that is still failing in the latest run;
- ``flaky``: any other mix of passes and failures.

Tests that were never executed (only skipped or absent) are listed apart as
``skipped_only``. Pass rates and flakiness (transitions per consecutive pair
of executed runs) are exact ``Fraction`` values; duration p95 uses the
nearest-rank method over executed runs.

``render_json`` and ``render_markdown`` emit byte-stable triage reports,
ranked by flakiness, then failure count, then test id.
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
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

# When a test id repeats within one run, the most severe outcome wins.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit report is malformed or carries forbidden markup."""


@dataclass(frozen=True)
class TestResult:
    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration_s: float


@dataclass(frozen=True)
class TestSummary:
    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95_s: float
    history: str


@dataclass(frozen=True)
class FlakinessReport:
    run_count: int
    tests: tuple[TestSummary, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(text: str | bytes) -> list[TestResult]:
    """Parse one JUnit report into results sorted by test id."""
    if isinstance(text, bytes):
        # Dropping NUL bytes exposes ASCII markup in UTF-16/UTF-32 payloads too.
        raw = text.replace(b"\x00", b"").decode("utf-8", errors="replace")
    else:
        raw = text
    if _FORBIDDEN_DECLARATION.search(raw):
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
        if previous is None or _SEVERITY[result.outcome] > _SEVERITY[previous.outcome]:
            results[result.test_id] = result
    return [results[test_id] for test_id in sorted(results)]


def _parse_testcase(case: ET.Element) -> TestResult:
    name = (case.get("name") or "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = (case.get("classname") or "").strip()
    test_id = f"{classname}::{name}" if classname else name

    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED

    time_attr = (case.get("time") or "0").strip()
    try:
        duration = float(time_attr)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {time_attr!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {time_attr!r} for {test_id}")
    return TestResult(test_id=test_id, outcome=outcome, duration_s=duration)


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Aggregate runs (oldest first) into a ranked flakiness report."""
    by_run = [{result.test_id: result for result in run} for run in runs]
    test_ids = sorted({test_id for run in by_run for test_id in run})

    summaries: list[TestSummary] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        observed = [run.get(test_id) for run in by_run]
        summary = _summarize(test_id, observed)
        if summary is None:
            skipped_only.append(test_id)
        else:
            summaries.append(summary)

    summaries.sort(key=lambda s: (-s.flakiness, -s.failed, s.test_id))
    return FlakinessReport(
        run_count=len(runs), tests=tuple(summaries), skipped_only=tuple(skipped_only)
    )


def _summarize(test_id: str, observed: list[TestResult | None]) -> TestSummary | None:
    executed = [r for r in observed if r is not None and r.outcome != SKIPPED]
    if not executed:
        return None
    outcomes = [r.outcome for r in executed]
    passed = outcomes.count(PASSED)
    failed = outcomes.count(FAILED)
    skipped = sum(1 for r in observed if r is not None and r.outcome == SKIPPED)
    transitions = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)

    if failed == 0:
        classification = STABLE_PASS
    elif passed == 0:
        classification = STABLE_FAIL
    elif transitions == 1 and outcomes[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    history = "".join(
        _HISTORY_SYMBOLS[r.outcome if r is not None else None] for r in observed
    )
    pairs = len(outcomes) - 1
    return TestSummary(
        test_id=test_id,
        classification=classification,
        passed=passed,
        failed=failed,
        skipped=skipped,
        transitions=transitions,
        pass_rate=Fraction(passed, len(outcomes)),
        flakiness=Fraction(transitions, pairs) if pairs else Fraction(0),
        duration_p95_s=_p95([r.duration_s for r in executed]),
        history=history,
    )


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty list."""
    ordered = sorted(durations)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[rank - 1]


def report_to_dict(report: FlakinessReport) -> dict:
    counts = {name: 0 for name in CLASSIFICATIONS}
    for summary in report.tests:
        counts[summary.classification] += 1
    return {
        "run_count": report.run_count,
        "counts": counts,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "test_id": s.test_id,
                "classification": s.classification,
                "passed": s.passed,
                "failed": s.failed,
                "skipped": s.skipped,
                "transitions": s.transitions,
                "pass_rate": _fraction_str(s.pass_rate),
                "flakiness": _fraction_str(s.flakiness),
                "duration_p95_s": round(s.duration_p95_s, 6),
                "history": s.history,
            }
            for rank, s in enumerate(report.tests, start=1)
        ],
    }


def render_json(report: FlakinessReport) -> str:
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flakiness | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, s in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(s.test_id)}` | {s.classification} "
            f"| {_fraction_str(s.pass_rate)} ({float(s.pass_rate):.1%}) | {s.failed} "
            f"| {_fraction_str(s.flakiness)} | {s.duration_p95_s:.3f} | `{s.history}` |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.skipped_only:
        lines += ["", "Skipped in every run:"]
        lines += [f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_only]
    return "\n".join(lines) + "\n"


def _fraction_str(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
