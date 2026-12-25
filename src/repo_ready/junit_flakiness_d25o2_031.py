"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_xml`` turns one JUnit report (``<testsuites>`` or a single
``<testsuite>``, nested suites allowed) into :class:`TestOutcome` records using
:mod:`xml.etree.ElementTree`.  Any document containing a ``<!DOCTYPE`` or
``<!ENTITY`` declaration is rejected before parsing, so entities are never
defined or expanded.

``classify_runs`` aggregates the outcomes of runs given oldest first.  Skipped
outcomes do not count as executions.  Each test executed at least once gets
one status:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: the latest execution failed and all earlier ones passed;
- ``flaky``: any other mix of passes and failures.

Tests that were only ever skipped are reported separately.  ``render_json``
and ``render_markdown`` emit deterministic triage reports ranked by flakiness
(share of consecutive executions that flipped outcome), then failure count,
then test id.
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

_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})


class JUnitParseError(ValueError):
    """Raised when a report is malformed or carries a forbidden declaration."""


@dataclass(frozen=True)
class TestOutcome:
    """One test case result from a single report.

    ``test_id`` is ``classname::name`` (or ``name`` without a class),
    ``outcome`` is :data:`PASSED`, :data:`FAILED` or :data:`SKIPPED` and
    ``duration`` is in seconds.
    """

    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestSummary:
    """Aggregated history of one test across runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    status: str
    passes: int
    failures: int
    skips: int
    transitions: int
    duration_p95: float

    @property
    def executions(self) -> int:
        return self.passes + self.failures

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executions that passed."""
        return Fraction(self.passes, self.executions)

    @property
    def flakiness(self) -> Fraction:
        """Exact share of consecutive executions whose outcome flipped."""
        if self.executions < 2:
            return Fraction(0)
        return Fraction(self.transitions, self.executions - 1)


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked summaries plus the ids of tests that never executed."""

    run_count: int
    tests: tuple[TestSummary, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        counts = {status: 0 for status in STATUSES}
        for summary in self.tests:
            counts[summary.status] += 1
        return {
            "run_count": self.run_count,
            "status_counts": counts,
            "tests": [_summary_to_dict(summary) for summary in self.tests],
            "skipped_only": list(self.skipped_only),
        }


def parse_junit_xml(document: str | bytes) -> list[TestOutcome]:
    """Parse one JUnit XML report into test outcomes in document order.

    Bytes must be UTF-8 so the declaration check sees the same text the parser
    does; other encodings could otherwise hide a DOCTYPE from it.

    Raises :class:`JUnitParseError` for DOCTYPE/ENTITY declarations, non-UTF-8
    bytes, NUL characters, malformed XML or a root element other than ``testsuites``/``testsuite``.
    """
    if isinstance(document, bytes):
        try:
            text = document.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise JUnitParseError("JUnit XML bytes must be UTF-8") from None
    elif isinstance(document, str):
        text = document
    else:
        raise TypeError(f"document must be str or bytes, not {type(document).__name__}")
    if "\x00" in text:
        # Never valid XML; expat would sniff it as UTF-16/32 and bypass the check below.
        raise JUnitParseError("NUL characters are not allowed")
    if _FORBIDDEN_DECLARATION_RE.search(text):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def classify_runs(runs: Sequence[Iterable[TestOutcome]]) -> FlakinessReport:
    """Aggregate outcomes from runs ordered oldest first into a ranked report."""
    history: dict[str, list[TestOutcome]] = {}
    for run in runs:
        for outcome in run:
            history.setdefault(outcome.test_id, []).append(outcome)

    summaries = []
    skipped_only = []
    for test_id, outcomes in history.items():
        executed = [o for o in outcomes if o.outcome != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        results = [o.outcome for o in executed]
        summaries.append(
            TestSummary(
                test_id=test_id,
                status=_classify(results),
                passes=results.count(PASSED),
                failures=results.count(FAILED),
                skips=len(outcomes) - len(executed),
                transitions=sum(a != b for a, b in zip(results, results[1:])),
                duration_p95=_p95([o.duration for o in executed]),
            )
        )
    summaries.sort(key=lambda s: (-s.flakiness, -s.failures, s.test_id))
    return FlakinessReport(len(runs), tuple(summaries), tuple(sorted(skipped_only)))


def render_json(report: FlakinessReport) -> str:
    """Render the report as JSON with sorted keys and a trailing newline."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Status | Pass rate | Passes | Failures | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, summary in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(summary.test_id)}` | {summary.status}"
            f" | {float(summary.pass_rate):.2%} | {summary.passes}/{summary.executions}"
            f" | {summary.failures} | {float(summary.flakiness):.4f}"
            f" | {summary.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_only]
    return "\n".join(lines) + "\n"


def _parse_testcase(case: ET.Element) -> TestOutcome:
    name = case.get("name", "")
    classname = case.get("classname", "")
    test_id = f"{classname}::{name}" if classname else name
    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestOutcome(test_id, outcome, _parse_duration(case.get("time")))


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; missing, invalid or negative values give 0."""
    try:
        value = float(raw) if raw is not None else 0.0
    except ValueError:
        return 0.0
    return value if math.isfinite(value) and value > 0 else 0.0


def _classify(results: list[str]) -> str:
    if FAILED not in results:
        return STABLE_PASS
    if PASSED not in results:
        return STABLE_FAIL
    if results[-1] == FAILED and FAILED not in results[:-1]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    """95th percentile by the nearest-rank method."""
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _summary_to_dict(summary: TestSummary) -> dict[str, object]:
    return {
        "test_id": summary.test_id,
        "status": summary.status,
        "passes": summary.passes,
        "failures": summary.failures,
        "skips": summary.skips,
        "executions": summary.executions,
        "pass_rate": str(summary.pass_rate),
        "flakiness": str(summary.flakiness),
        "duration_p95": summary.duration_p95,
    }


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
