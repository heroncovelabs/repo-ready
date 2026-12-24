"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_run`` turns one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>`` root) into per-test outcomes keyed by ``classname::name``.
Parsing uses :mod:`xml.etree.ElementTree`; any document mentioning a
``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before parsing, so no
entity is ever defined or expanded.  The check is deliberately fail-closed:
a declaration inside a comment or CDATA section is rejected too.

``analyze_runs`` aggregates the runs, oldest first.  Skipped outcomes and runs
where a test is absent do not count as executions.  Each executed test gets:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

Tests that were never executed are listed separately as skipped.  Pass rates
are exact fractions and duration p95 uses the nearest-rank method over the
executed runs.  ``render_json`` and ``render_markdown`` emit deterministic
triage output ranked by flakiness (outcome flips per consecutive pair of
executions), then failure count, then test id.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable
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

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# Outcome precedence when a test id appears more than once in a single run.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """Outcome and duration in seconds of one test in one run."""

    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one executed test across the runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    flips: int
    duration_p95: float

    @property
    def executions(self) -> int:
        return self.passes + self.failures

    @property
    def pass_rate(self) -> Fraction:
        return Fraction(self.passes, self.executions)

    @property
    def flakiness(self) -> Fraction:
        """Share of consecutive executions whose outcome changed."""
        if self.executions < 2:
            return Fraction(0)
        return Fraction(self.flips, self.executions - 1)


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_runs`; ``tests`` is in triage order."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped: tuple[str, ...]

    def counts(self) -> dict[str, int]:
        totals = {name: 0 for name in CLASSIFICATIONS}
        for test in self.tests:
            totals[test.classification] += 1
        return totals


def parse_junit_run(document: str | bytes) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into ``{test_id: CaseResult}``.

    Raises :class:`JUnitParseError` for DOCTYPE/ENTITY declarations,
    malformed XML, an unexpected root element or a non-numeric ``time``.
    """
    if isinstance(document, bytes):
        document = document.decode("utf-8", errors="replace")
    if not isinstance(document, str):
        raise TypeError(f"document must be str or bytes, not {type(document).__name__}")
    if _DECLARATION_RE.search(document):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document.lstrip("\N{ZERO WIDTH NO-BREAK SPACE}"))
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in _ROOT_TAGS:
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        result = CaseResult(_case_outcome(case), _case_duration(case))
        test_id = _case_id(case)
        previous = results.get(test_id)
        if previous is not None:
            result = CaseResult(
                max(previous.outcome, result.outcome, key=_SEVERITY.__getitem__),
                max(previous.duration, result.duration),
            )
        results[test_id] = result
    return results


def analyze_runs(documents: Iterable[str | bytes]) -> FlakinessReport:
    """Parse and aggregate JUnit XML reports ordered from oldest to newest."""
    runs = [parse_junit_run(document) for document in documents]
    histories: dict[str, list[CaseResult]] = {}
    for run in runs:
        for test_id, result in run.items():
            histories.setdefault(test_id, []).append(result)

    tests: list[TestFlakiness] = []
    skipped: list[str] = []
    for test_id, history in histories.items():
        executed = [result for result in history if result.outcome != SKIPPED]
        if executed:
            tests.append(_aggregate(test_id, executed))
        else:
            skipped.append(test_id)
    tests.sort(key=lambda t: (-t.flakiness, -t.failures, t.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(sorted(skipped)))


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "summary": report.counts(),
        "skipped": list(report.skipped),
        "tests": [
            {
                "rank": rank,
                "test_id": test.test_id,
                "classification": test.classification,
                "outcomes": list(test.outcomes),
                "passes": test.passes,
                "failures": test.failures,
                "executions": test.executions,
                "pass_rate": _fraction_text(test.pass_rate),
                "flips": test.flips,
                "flakiness": _fraction_text(test.flakiness),
                "duration_p95": test.duration_p95,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(test.test_id)}` | {test.classification} "
            f"| {test.passes}/{test.executions} ({float(test.pass_rate):.1%}) "
            f"| {test.failures} | {test.flips} | {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.skipped:
        skipped = ", ".join(f"`{_escape_cell(test_id)}`" for test_id in report.skipped)
        lines += ["", f"Skipped in every run: {skipped}"]
    return "\n".join(lines) + "\n"


def _aggregate(test_id: str, executed: list[CaseResult]) -> TestFlakiness:
    outcomes = tuple(result.outcome for result in executed)
    passes = outcomes.count(PASSED)
    failures = len(outcomes) - passes
    flips = sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after)
    if failures == 0:
        classification = STABLE_PASS
    elif passes == 0:
        classification = STABLE_FAIL
    elif flips == 1 and outcomes[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY
    return TestFlakiness(
        test_id=test_id,
        classification=classification,
        outcomes=outcomes,
        passes=passes,
        failures=failures,
        flips=flips,
        duration_p95=_p95([result.duration for result in executed]),
    )


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty list."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def _case_id(case: ET.Element) -> str:
    name = case.get("name", "").strip()
    classname = case.get("classname", "").strip()
    if not name:
        raise JUnitParseError("testcase without a name attribute")
    return f"{classname}::{name}" if classname else name


def _case_outcome(case: ET.Element) -> str:
    tags = {child.tag for child in case}
    if tags & _FAILURE_TAGS:
        return FAILED
    if "skipped" in tags:
        return SKIPPED
    return PASSED


def _case_duration(case: ET.Element) -> float:
    raw = case.get("time", "0").strip() or "0"
    try:
        duration = float(raw)
    except ValueError:
        raise JUnitParseError(f"invalid testcase time {raw!r}") from None
    if not duration >= 0 or duration == float("inf"):
        raise JUnitParseError(f"invalid testcase time {raw!r}")
    return duration


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
