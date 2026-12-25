"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML document (a ``<testsuites>`` or a
bare ``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree`` parser.
Documents that declare a DOCTYPE or ENTITY are rejected before parsing, so
entity-expansion payloads never reach the parser.

``classify_runs`` aggregates the results of CI runs ordered oldest first.
Skipped results are ignored; a test skipped in every run is left out. Each
remaining test is classified from its sequence of executed outcomes:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

``render_json`` and ``render_markdown`` emit triage tables ranked by
flakiness (outcome flips per possible flip), then failure count, then id.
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

_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)

# When a test repeats within one document, the heavier outcome wins.
_OUTCOME_WEIGHT = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitXMLError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class FlakinessEntry:
    test_id: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float


def parse_junit_xml(text: str) -> list[CaseResult]:
    """Parse one JUnit XML document into results sorted by test id.

    A test id is ``classname::name`` (or ``name`` without a classname). If a
    test appears more than once in a document, a failure outweighs a pass,
    a pass outweighs a skip, and the longest duration is kept.
    """
    if _FORBIDDEN_DECLARATION.search(text):
        raise JUnitXMLError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JUnitXMLError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitXMLError(f"unexpected root element <{root.tag}>")

    results: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = results.get(result.test_id)
        if previous is not None:
            result = CaseResult(
                test_id=result.test_id,
                outcome=max(previous.outcome, result.outcome, key=_OUTCOME_WEIGHT.get),
                duration=max(previous.duration, result.duration),
            )
        results[result.test_id] = result
    return [results[test_id] for test_id in sorted(results)]


def _parse_testcase(case: ET.Element) -> CaseResult:
    name = case.get("name")
    if not name:
        raise JUnitXMLError("testcase without a name attribute")
    classname = case.get("classname")
    test_id = f"{classname}::{name}" if classname else name

    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED

    raw_time = case.get("time", "0")
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitXMLError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitXMLError(f"invalid time {raw_time!r} for {test_id}")
    return CaseResult(test_id=test_id, outcome=outcome, duration=duration)


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> list[FlakinessEntry]:
    """Classify every executed test across runs ordered oldest first."""
    history: dict[str, list[CaseResult]] = {}
    for run in runs:
        for result in run:
            history.setdefault(result.test_id, []).append(result)

    report = []
    for test_id, results in history.items():
        executed = [r for r in results if r.outcome != SKIPPED]
        if not executed:
            continue
        outcomes = [r.outcome for r in executed]
        passed = outcomes.count(PASSED)
        failed = outcomes.count(FAILED)
        flips = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
        report.append(
            FlakinessEntry(
                test_id=test_id,
                classification=_classify(outcomes, flips),
                passed=passed,
                failed=failed,
                skipped=len(results) - len(executed),
                flips=flips,
                pass_rate=Fraction(passed, len(executed)),
                flakiness=Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0),
                duration_p95=_p95([r.duration for r in executed]),
            )
        )
    report.sort(key=lambda t: (-t.flakiness, -t.failed, t.test_id))
    return report


def analyze_junit_runs(documents: Sequence[str]) -> list[FlakinessEntry]:
    """Parse JUnit XML documents ordered oldest first and classify them."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def _classify(outcomes: list[str], flips: int) -> str:
    if flips == 0:
        return STABLE_PASS if outcomes[0] == PASSED else STABLE_FAIL
    if flips == 1 and outcomes[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile."""
    ordered = sorted(durations)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[rank - 1]


def _rate(value: Fraction) -> float:
    return round(float(value), 4)


def render_json(report: Sequence[FlakinessEntry]) -> str:
    """Render the ranked report as deterministic JSON."""
    summary = {
        name: sum(1 for t in report if t.classification == name)
        for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
    }
    tests = [
        {
            "rank": rank,
            "test_id": t.test_id,
            "classification": t.classification,
            "passed": t.passed,
            "failed": t.failed,
            "skipped": t.skipped,
            "flips": t.flips,
            "pass_rate": _rate(t.pass_rate),
            "flakiness": _rate(t.flakiness),
            "duration_p95": t.duration_p95,
        }
        for rank, t in enumerate(report, start=1)
    ]
    return json.dumps({"summary": summary, "tests": tests}, indent=2, sort_keys=True) + "\n"


def render_markdown(report: Sequence[FlakinessEntry]) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, t in enumerate(report, start=1):
        test_id = t.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {t.classification} | {float(t.pass_rate):.2%} "
            f"| {t.failed} | {t.flips} | {t.duration_p95:.3f} |"
        )
    if not report:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    return "\n".join(lines) + "\n"
