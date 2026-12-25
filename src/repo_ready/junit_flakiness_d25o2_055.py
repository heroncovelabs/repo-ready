"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Documents containing
a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected before
parsing, so no entity is ever defined or expanded; malformed XML and
unexpected root elements are rejected as well (fail-closed).

Runs are given oldest first.  For every test the executed outcomes (passes
and failures; skips are counted but otherwise ignored) are read in run order
and classified as:

* ``stable_pass`` -- every executed outcome passed;
* ``stable_fail`` -- every executed outcome failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures.

Tests that were skipped in every run have no executed outcome and are left
out of the report.  Pass rates and flakiness scores are exact fractions, and
the duration p95 uses the nearest-rank method over executed outcomes.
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

_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})


class JUnitParseError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


@dataclass(frozen=True)
class TestOutcome:
    """The outcome of one test case in one run."""

    __test__ = False  # not a pytest test class

    test_id: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    transitions: int
    duration_p95: float

    @property
    def executed(self) -> int:
        """Number of outcomes that were not skipped."""
        return self.passes + self.failures

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed outcomes that passed."""
        return Fraction(self.passes, self.executed)

    @property
    def flakiness(self) -> Fraction:
        """Share of consecutive executed outcomes that changed status."""
        if self.executed < 2:
            return Fraction(0)
        return Fraction(self.transitions, self.executed - 1)


def parse_junit_xml(document: str | bytes) -> list[TestOutcome]:
    """Parse a JUnit XML report into per-test outcomes in document order."""
    text = document.decode("utf-8") if isinstance(document, bytes) else document
    if _FORBIDDEN_DECLARATION_RE.search(text):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in _ROOT_TAGS:
        raise JUnitParseError(f"unexpected root element: {root.tag!r}")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> TestOutcome:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}.{name}" if classname else name

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return TestOutcome(test_id, status, _parse_duration(case.get("time"), test_id))


def _parse_duration(raw: str | None, test_id: str) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise JUnitParseError(f"invalid time for {test_id!r}: {raw!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time for {test_id!r}: {raw!r}")
    return duration


def classify_runs(runs: Sequence[Iterable[TestOutcome]]) -> list[TestFlakiness]:
    """Aggregate ordered runs (oldest first) into a ranked flakiness report.

    Results are ranked by flakiness, then failure count (both descending),
    then test id.
    """
    history: dict[str, list[TestOutcome]] = {}
    for run in runs:
        for outcome in run:
            history.setdefault(outcome.test_id, []).append(outcome)

    report = []
    for test_id, outcomes in history.items():
        executed = [o for o in outcomes if o.status != SKIPPED]
        if not executed:
            continue
        statuses = [o.status for o in executed]
        report.append(
            TestFlakiness(
                test_id=test_id,
                classification=_classify(statuses),
                passes=statuses.count(PASSED),
                failures=statuses.count(FAILED),
                skips=len(outcomes) - len(executed),
                transitions=sum(a != b for a, b in zip(statuses, statuses[1:])),
                duration_p95=_p95([o.duration for o in executed]),
            )
        )
    report.sort(key=lambda r: (-r.flakiness, -r.failures, r.test_id))
    return report


def _classify(statuses: list[str]) -> str:
    if FAILED not in statuses:
        return STABLE_PASS
    if PASSED not in statuses:
        return STABLE_FAIL
    first_failure = statuses.index(FAILED)
    if first_failure > 0 and PASSED not in statuses[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    ordered = sorted(durations)
    rank = math.ceil(len(ordered) * 95 / 100)
    return ordered[rank - 1]


def render_json(report: Iterable[TestFlakiness]) -> str:
    """Render the report as deterministic JSON with sorted keys."""
    rows = [
        {
            "test_id": r.test_id,
            "classification": r.classification,
            "passes": r.passes,
            "failures": r.failures,
            "skips": r.skips,
            "transitions": r.transitions,
            "pass_rate": str(r.pass_rate),
            "flakiness": str(r.flakiness),
            "duration_p95": r.duration_p95,
        }
        for r in report
    ]
    return json.dumps({"tests": rows}, indent=2, sort_keys=True) + "\n"


def render_markdown(report: Iterable[TestFlakiness]) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        "| Test | Classification | Flakiness | Failures | Pass rate | p95 (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in report:
        test_id = r.test_id.replace("|", "\\|")
        lines.append(
            f"| `{test_id}` | {r.classification} | {float(r.flakiness):.2f} "
            f"| {r.failures} | {float(r.pass_rate):.2%} | {r.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
