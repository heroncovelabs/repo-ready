"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

``parse_junit_xml`` reads one JUnit XML report (a ``<testsuites>`` or a single
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree``. Documents
containing a ``DOCTYPE`` or ``ENTITY`` declaration are rejected before parsing,
so entity-expansion and external-entity payloads never reach the parser.

``classify_runs`` aggregates the parsed results of CI runs, ordered oldest
first, and assigns every test one status based on its executed (non-skipped)
outcomes:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures;
- ``skipped``: the test never executed (it was skipped in every run).

Tests are ranked by flakiness (outcome flips per consecutive executed pair),
then by failure count, then by test id. ``render_json`` and
``render_markdown`` turn the ranking into deterministic triage reports.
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

FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
SUITE_TAGS = ("testsuites", "testsuite")


class JUnitParseError(ValueError):
    """Raised when a document is not a well-formed JUnit XML report."""


class UnsafeXMLError(JUnitParseError):
    """Raised when a document carries a DOCTYPE or ENTITY declaration."""


@dataclass(frozen=True)
class TestCaseResult:
    """One ``<testcase>`` outcome from a single report."""

    __test__ = False  # Not a pytest test class despite the name.

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcome of one test across the ordered runs."""

    __test__ = False

    test_id: str
    status: str
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float
    outcomes: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "status": self.status,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "flips": self.flips,
            "pass_rate": float(self.pass_rate),
            "flakiness": float(self.flakiness),
            "duration_p95": self.duration_p95,
            "outcomes": list(self.outcomes),
        }


def parse_junit_xml(document: str | bytes) -> tuple[TestCaseResult, ...]:
    """Parse one JUnit XML report into test case results in document order.

    ``bytes`` must be UTF-8. A ``<failure>`` or ``<error>`` child marks a test
    failed, a ``<skipped>`` child marks it skipped, otherwise it passed. The
    test id is ``classname::name`` (or just ``name`` without a classname).
    Raises :class:`UnsafeXMLError` for DOCTYPE/ENTITY declarations and
    :class:`JUnitParseError` for anything else that is not a valid report.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML bytes must be UTF-8") from exc
    if not isinstance(document, str):
        raise TypeError(f"document must be str or bytes, not {type(document).__name__}")
    if FORBIDDEN_DECLARATION_RE.search(document):
        raise UnsafeXMLError("DOCTYPE and ENTITY declarations are not allowed")

    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in SUITE_TAGS:
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    return tuple(_parse_testcase(case) for case in root.iter("testcase"))


def classify_runs(runs: Sequence[Sequence[TestCaseResult]]) -> tuple[TestFlakiness, ...]:
    """Aggregate ordered runs (oldest first) into a ranked flakiness table.

    Within one run, repeated entries for the same test collapse to a single
    outcome: failed beats passed, which beats skipped. Tests missing from a
    run are simply not observed in it. Durations of every executed entry feed
    the nearest-rank p95.
    """
    outcomes: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for run in runs:
        per_run: dict[str, str] = {}
        for result in run:
            per_run[result.test_id] = _merge_outcome(per_run.get(result.test_id), result.outcome)
            if result.outcome != SKIPPED:
                durations.setdefault(result.test_id, []).append(result.duration)
        for test_id, outcome in per_run.items():
            outcomes.setdefault(test_id, []).append(outcome)

    table = [
        _aggregate(test_id, tuple(test_outcomes), durations.get(test_id, []))
        for test_id, test_outcomes in outcomes.items()
    ]
    table.sort(key=lambda row: (-row.flakiness, -row.failed, row.test_id))
    return tuple(table)


def analyze_junit_runs(documents: Sequence[str | bytes]) -> tuple[TestFlakiness, ...]:
    """Parse ordered JUnit XML documents and classify their tests."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def build_report(table: Sequence[TestFlakiness]) -> dict[str, object]:
    """Return a JSON-serialisable report with status counts and ranked tests."""
    summary = {status: 0 for status in STATUSES}
    for row in table:
        summary[row.status] += 1
    return {"summary": summary, "tests": [row.to_dict() for row in table]}


def render_json(table: Sequence[TestFlakiness]) -> str:
    """Render the ranked table as sorted, indented JSON with a trailing newline."""
    return json.dumps(build_report(table), indent=2, sort_keys=True) + "\n"


def render_markdown(table: Sequence[TestFlakiness]) -> str:
    """Render the ranked table as a Markdown triage table."""
    lines = [
        "| Rank | Test | Status | Pass rate | Passed | Failed | Skipped | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, row in enumerate(table, start=1):
        test_id = row.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {row.status} | {float(row.pass_rate):.1%} "
            f"| {row.passed} | {row.failed} | {row.skipped} | {row.flips} "
            f"| {row.duration_p95:.3f} |"
        )
    if not table:
        lines.append("| - | _no tests_ | - | - | - | - | - | - | - |")
    return "\n".join(lines) + "\n"


def _parse_testcase(case: ET.Element) -> TestCaseResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("<testcase> without a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}::{name}" if classname else name

    raw_time = case.get("time", "0").strip() or "0"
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


def _merge_outcome(current: str | None, new: str) -> str:
    precedence = (SKIPPED, PASSED, FAILED)
    if current is None:
        return new
    return max(current, new, key=precedence.index)


def _aggregate(test_id: str, outcomes: tuple[str, ...], durations: list[float]) -> TestFlakiness:
    executed = [outcome for outcome in outcomes if outcome != SKIPPED]
    passed = executed.count(PASSED)
    failed = executed.count(FAILED)
    flips = sum(1 for prev, cur in zip(executed, executed[1:]) if prev != cur)

    if not executed:
        status = SKIPPED_ONLY
    elif failed == 0:
        status = STABLE_PASS
    elif passed == 0:
        status = STABLE_FAIL
    elif flips == 1 and executed[-1] == FAILED:
        status = NEWLY_REGRESSED
    else:
        status = FLAKY

    return TestFlakiness(
        test_id=test_id,
        status=status,
        passed=passed,
        failed=failed,
        skipped=len(outcomes) - len(executed),
        flips=flips,
        pass_rate=Fraction(passed, len(executed)) if executed else Fraction(0),
        flakiness=Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0),
        duration_p95=_p95(durations),
        outcomes=outcomes,
    )


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile; ``0.0`` when there are no durations."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]
