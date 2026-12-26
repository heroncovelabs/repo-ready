"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is a JUnit XML document (``<testsuites>`` or a bare ``<testsuite>``)
parsed with :mod:`xml.etree.ElementTree`.  Documents containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected before
parsing, so no entity is ever defined or expanded; malformed XML is rejected
as well.  Both raise :class:`JUnitFlakinessError`.

Runs are aggregated in the order given (oldest first).  Skipped executions do
not count towards pass rates, transitions or durations.  Every test that ran
at least once is classified as:

* ``stable_pass`` -- every execution passed;
* ``stable_fail`` -- every execution failed;
* ``newly_regressed`` -- it passed, then failed in every execution since its
  first failure (exactly one pass-to-fail transition);
* ``flaky`` -- any other mix of passes and failures.

Tests that were skipped in every run are reported as ``skipped``.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method.  The JSON and Markdown reports rank tests by
flakiness (number of outcome transitions), then failure count, then test id,
so identical input always yields byte-identical output.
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

_FAILURE_TAGS = frozenset({"failure", "error"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitFlakinessError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class TestExecution:
    """One execution of a test case within a single CI run."""

    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcome history of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    transitions: int
    pass_rate: Fraction | None
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "failures": self.failures,
            "outcomes": list(self.outcomes),
            "pass_rate": _format_rate(self.pass_rate),
            "passes": self.passes,
            "skips": self.skips,
            "test_id": self.test_id,
            "transitions": self.transitions,
        }


def parse_junit_xml(text: str) -> list[TestExecution]:
    """Return the test executions of one JUnit XML report in document order."""
    if _FORBIDDEN_DECL_RE.search(text):
        raise JUnitFlakinessError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JUnitFlakinessError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitFlakinessError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def classify_runs(runs: Sequence[Sequence[TestExecution]]) -> list[TestFlakiness]:
    """Aggregate ordered runs (oldest first) into ranked per-test results."""
    histories: dict[str, list[TestExecution]] = {}
    for run in runs:
        for execution in run:
            histories.setdefault(execution.test_id, []).append(execution)
    results = [_summarize(test_id, history) for test_id, history in histories.items()]
    return sorted(results, key=lambda r: (-r.transitions, -r.failures, r.test_id))


def render_json(results: Sequence[TestFlakiness]) -> str:
    """Render ranked results and classification counts as sorted JSON."""
    counts = {
        name: 0
        for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED, SKIPPED)
    }
    for result in results:
        counts[result.classification] += 1
    payload = {
        "summary": counts,
        "tests": [result.to_dict() for result in results],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(results: Sequence[TestFlakiness]) -> str:
    """Render ranked results as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Transitions | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, result in enumerate(results, start=1):
        test_id = result.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {result.classification} "
            f"| {_format_rate(result.pass_rate)} | {result.failures} "
            f"| {result.transitions} | {result.duration_p95:.3f} |"
        )
    if not results:
        lines.append("| - | _no tests_ | - | - | - | - | - |")
    return "\n".join(lines) + "\n"


def _parse_testcase(case: ET.Element) -> TestExecution:
    name = case.get("name", "")
    classname = case.get("classname", "")
    test_id = f"{classname}.{name}" if classname else name
    if not test_id:
        raise JUnitFlakinessError("testcase without a name")
    children = {child.tag for child in case}
    if children & _FAILURE_TAGS:
        outcome = FAILED
    elif SKIPPED in children:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestExecution(test_id, outcome, _parse_duration(case.get("time")))


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise JUnitFlakinessError(f"invalid testcase time {raw!r}") from None
    if not math.isfinite(value) or value < 0:
        raise JUnitFlakinessError(f"invalid testcase time {raw!r}")
    return value


def _summarize(test_id: str, history: list[TestExecution]) -> TestFlakiness:
    executed = [e for e in history if e.outcome != SKIPPED]
    outcomes = tuple(e.outcome for e in executed)
    passes = outcomes.count(PASSED)
    failures = outcomes.count(FAILED)
    transitions = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
    return TestFlakiness(
        test_id=test_id,
        classification=_classify(outcomes, transitions),
        outcomes=tuple(e.outcome for e in history),
        passes=passes,
        failures=failures,
        skips=len(history) - len(executed),
        transitions=transitions,
        pass_rate=Fraction(passes, len(executed)) if executed else None,
        duration_p95=_p95([e.duration for e in executed]),
    )


def _classify(outcomes: tuple[str, ...], transitions: int) -> str:
    if not outcomes:
        return SKIPPED
    if transitions == 0:
        return STABLE_PASS if outcomes[0] == PASSED else STABLE_FAIL
    if transitions == 1 and outcomes[0] == PASSED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile; 0.0 when there are no durations."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in exact integers
    return ordered[rank - 1]


def _format_rate(rate: Fraction | None) -> str:
    if rate is None:
        return "n/a"
    return f"{rate.numerator}/{rate.denominator} ({float(rate):.2%})"
