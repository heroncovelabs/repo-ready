"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` turns one JUnit XML report (``<testsuites>`` or a bare
``<testsuite>``) into per-test outcomes using the stdlib
``xml.etree.ElementTree``. Documents containing a DOCTYPE or ENTITY
declaration are rejected before parsing, so entity-expansion payloads never
reach the parser.

``aggregate_runs`` combines the outcomes of several CI runs, ordered oldest
first, and classifies each test from its executed (non-skipped) outcomes:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures;
- ``skipped``: the test was skipped in every run it appeared in.

``render_json`` and ``render_markdown`` emit deterministic triage reports
ranked by flakiness (number of pass/fail flips), then failure count, then
test id.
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
SKIPPED_ONLY = "skipped"

STATUSES = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS, SKIPPED_ONLY)

FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit report is malformed or unsafe to parse."""


@dataclass(frozen=True)
class CaseOutcome:
    """Outcome of one test case within a single run."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class CaseStats:
    """Aggregated history of one test across runs.

    ``outcomes`` lists the test's outcome per run in run order, for the runs
    in which it appeared. ``pass_rate`` is exact: passes over executed
    (passed or failed) runs, or ``None`` when the test never executed.
    """

    test_id: str
    status: str
    outcomes: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction | None
    duration_p95: float


def parse_junit_xml(xml_text: str | bytes) -> list[CaseOutcome]:
    """Parse one JUnit XML report into per-test outcomes, sorted by test id.

    The test id is ``classname::name`` (or ``name`` without a classname). A
    test case with a ``<failure>`` or ``<error>`` child failed, one with a
    ``<skipped>`` child was skipped, and any other passed. Repeated test ids
    within one report are merged: any failure wins over a pass, which wins
    over a skip, and durations are summed.

    ``bytes`` must be UTF-8. Raises :class:`JUnitParseError` for DOCTYPE or
    ENTITY declarations, malformed XML, an unexpected root element or an
    invalid ``time`` attribute.
    """
    if isinstance(xml_text, bytes):
        try:
            xml_text = xml_text.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit report is not valid UTF-8") from exc
    if not isinstance(xml_text, str):
        raise TypeError(f"xml_text must be str or bytes, not {type(xml_text).__name__}")
    if FORBIDDEN_DECL_RE.search(xml_text):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    merged: dict[str, CaseOutcome] = {}
    for case in root.iter("testcase"):
        current = _parse_testcase(case)
        previous = merged.get(current.test_id)
        if previous is not None:
            current = CaseOutcome(
                current.test_id,
                _merge_outcomes(previous.outcome, current.outcome),
                previous.duration + current.duration,
            )
        merged[current.test_id] = current
    return [merged[test_id] for test_id in sorted(merged)]


def aggregate_runs(runs: Sequence[Sequence[CaseOutcome]]) -> list[CaseStats]:
    """Aggregate per-run outcomes, ordered oldest first, into ranked stats.

    Tests missing from a run simply have no outcome for it. The result is
    ranked as described in :func:`rank_key`.
    """
    outcomes: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for run in runs:
        for result in run:
            outcomes.setdefault(result.test_id, []).append(result.outcome)
            if result.outcome != SKIPPED:
                durations.setdefault(result.test_id, []).append(result.duration)

    stats = [
        _build_stats(test_id, history, durations.get(test_id, []))
        for test_id, history in outcomes.items()
    ]
    return sorted(stats, key=rank_key)


def rank_key(stats: CaseStats) -> tuple[int, int, str]:
    """Sort key ranking by most flips, then most failures, then test id."""
    return (-stats.flips, -stats.failed, stats.test_id)


def render_json(stats: Sequence[CaseStats]) -> str:
    """Render ranked stats as deterministic, key-sorted JSON."""
    summary = {status: 0 for status in STATUSES}
    for item in stats:
        summary[item.status] += 1
    tests = [
        {
            "rank": rank,
            "test_id": item.test_id,
            "status": item.status,
            "outcomes": list(item.outcomes),
            "passed": item.passed,
            "failed": item.failed,
            "skipped": item.skipped,
            "flips": item.flips,
            "pass_rate": _format_rate(item.pass_rate),
            "duration_p95": item.duration_p95,
        }
        for rank, item in enumerate(sorted(stats, key=rank_key), start=1)
    ]
    return json.dumps({"summary": summary, "tests": tests}, indent=2, sort_keys=True) + "\n"


def render_markdown(stats: Sequence[CaseStats]) -> str:
    """Render ranked stats as a Markdown triage table."""
    lines = [
        "| Rank | Test | Status | Pass rate | Passed | Failed | Skipped | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, item in enumerate(sorted(stats, key=rank_key), start=1):
        test_id = item.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {item.status} | {_format_rate(item.pass_rate) or '-'} "
            f"| {item.passed} | {item.failed} | {item.skipped} | {item.flips} "
            f"| {item.duration_p95:.3f} |"
        )
    if not stats:
        lines.append("")
        lines.append("_No tests found._")
    return "\n".join(lines) + "\n"


def _parse_testcase(case: ET.Element) -> CaseOutcome:
    name = case.get("name", "")
    classname = case.get("classname", "")
    test_id = f"{classname}::{name}" if classname else name
    if not test_id:
        raise JUnitParseError("testcase without a name")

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
    return CaseOutcome(test_id, outcome, duration)


def _merge_outcomes(first: str, second: str) -> str:
    for outcome in (FAILED, PASSED):
        if outcome in (first, second):
            return outcome
    return SKIPPED


def _build_stats(test_id: str, history: list[str], durations: list[float]) -> CaseStats:
    executed = [outcome for outcome in history if outcome != SKIPPED]
    passed = executed.count(PASSED)
    failed = executed.count(FAILED)
    flips = sum(1 for before, after in zip(executed, executed[1:]) if before != after)
    return CaseStats(
        test_id=test_id,
        status=_classify(executed, passed, failed, flips),
        outcomes=tuple(history),
        passed=passed,
        failed=failed,
        skipped=len(history) - len(executed),
        flips=flips,
        pass_rate=Fraction(passed, len(executed)) if executed else None,
        duration_p95=_p95(durations),
    )


def _classify(executed: list[str], passed: int, failed: int, flips: int) -> str:
    if not executed:
        return SKIPPED_ONLY
    if not failed:
        return STABLE_PASS
    if not passed:
        return STABLE_FAIL
    if flips == 1 and executed[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    """95th percentile using the nearest-rank method; 0.0 when empty."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _format_rate(rate: Fraction | None) -> str | None:
    """Format an exact pass rate as reduced fraction text such as ``"2/3"``."""
    return None if rate is None else str(rate)
