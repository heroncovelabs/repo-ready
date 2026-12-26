"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` turns one JUnit XML document (a ``<testsuites>`` or a
single ``<testsuite>`` root) into a mapping of test id to outcome. Documents
containing a DOCTYPE or ENTITY declaration are rejected before parsing, so
entity-expansion and external-entity payloads never reach the XML parser.

``classify_runs`` aggregates the parsed runs, ordered oldest first, and
assigns every test that executed at least once one category:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

Skipped runs, and runs in which a test is absent, count as not executed: they
are excluded from pass rates, durations and transitions. Tests that never
executed are listed separately in ``FlakinessReport.skipped_only``.

``render_json`` and ``render_markdown`` emit the report ranked by flakiness
(the share of consecutive executed runs whose outcome flipped), then by
failure count, then by test id, so output is byte-for-byte reproducible.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

# When a test id repeats within one run, the outcome earlier in this tuple wins.
_OUTCOME_PRIORITY = (FAILED, PASSED, SKIPPED)
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit document is malformed or unsafe to parse."""


@dataclass(frozen=True)
class CaseResult:
    """Outcome and duration in seconds of one test case in one run."""

    outcome: str
    duration: float


@dataclass(frozen=True)
class CaseStats:
    """Aggregated history of one test across all runs."""

    test_id: str
    category: str
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test statistics plus the ids of tests that never executed."""

    run_count: int
    tests: tuple[CaseStats, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(document: str | bytes) -> dict[str, CaseResult]:
    """Parse one JUnit XML document into ``{test_id: CaseResult}``.

    Test ids are ``classname::name`` (just ``name`` without a classname).
    A ``<failure>`` or ``<error>`` child marks a failure and ``<skipped>`` a
    skip. If an id repeats, a failure beats a pass, which beats a skip, and
    durations are summed. Raises ``JUnitParseError`` for DOCTYPE/ENTITY
    declarations, malformed XML, non-JUnit roots or invalid attributes.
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

    results: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        name = case.get("name", "").strip()
        if not name:
            raise JUnitParseError("testcase without a name attribute")
        classname = case.get("classname", "").strip()
        test_id = f"{classname}::{name}" if classname else name
        current = CaseResult(_case_outcome(case), _case_duration(case, test_id))
        previous = results.get(test_id)
        if previous is not None:
            outcome = min(previous.outcome, current.outcome, key=_OUTCOME_PRIORITY.index)
            current = CaseResult(outcome, previous.duration + current.duration)
        results[test_id] = current
    return results


def classify_runs(runs: Sequence[Mapping[str, CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs, ordered oldest first, into a ranked report."""
    test_ids = sorted({test_id for run in runs for test_id in run})
    stats: list[CaseStats] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        executed = [
            run[test_id]
            for run in runs
            if test_id in run and run[test_id].outcome != SKIPPED
        ]
        skipped = sum(1 for run in runs if test_id in run and run[test_id].outcome == SKIPPED)
        if not executed:
            skipped_only.append(test_id)
            continue
        outcomes = [result.outcome for result in executed]
        passed = outcomes.count(PASSED)
        transitions = sum(1 for prev, cur in zip(outcomes, outcomes[1:]) if prev != cur)
        flakiness = Fraction(transitions, len(outcomes) - 1) if len(outcomes) > 1 else Fraction(0)
        stats.append(
            CaseStats(
                test_id=test_id,
                category=_categorise(outcomes),
                passed=passed,
                failed=len(outcomes) - passed,
                skipped=skipped,
                pass_rate=Fraction(passed, len(outcomes)),
                flakiness=flakiness,
                duration_p95=_p95([result.duration for result in executed]),
            )
        )
    stats.sort(key=lambda s: (-s.flakiness, -s.failed, s.test_id))
    return FlakinessReport(len(runs), tuple(stats), tuple(skipped_only))


def analyze_junit_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit documents, ordered oldest first, and classify them."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def render_json(report: FlakinessReport) -> str:
    """Serialise a report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "test_id": s.test_id,
                "category": s.category,
                "passed": s.passed,
                "failed": s.failed,
                "skipped": s.skipped,
                "pass_rate": str(s.pass_rate),
                "flakiness": str(s.flakiness),
                "duration_p95": s.duration_p95,
            }
            for rank, s in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Category | Pass rate | Passed | Failed | Skipped | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, s in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(s.test_id)}` | {s.category} | {float(s.pass_rate):.2%} "
            f"| {s.passed} | {s.failed} | {s.skipped} | {float(s.flakiness):.2f} "
            f"| {s.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("")
        lines.append("_No executed tests._")
    if report.skipped_only:
        lines.append("")
        lines.append("Never executed: " + ", ".join(f"`{_escape_cell(t)}`" for t in report.skipped_only))
    return "\n".join(lines) + "\n"


def _case_outcome(case: ET.Element) -> str:
    if case.find("failure") is not None or case.find("error") is not None:
        return FAILED
    if case.find("skipped") is not None:
        return SKIPPED
    return PASSED


def _case_duration(case: ET.Element, test_id: str) -> float:
    raw = case.get("time", "0").strip() or "0"
    try:
        duration = float(raw)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}")
    return duration


def _categorise(outcomes: list[str]) -> str:
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if PASSED not in outcomes[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    """95th percentile using the nearest-rank method."""
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
