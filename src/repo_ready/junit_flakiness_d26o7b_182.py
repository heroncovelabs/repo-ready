"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_xml`` turns one JUnit XML document into per-test results using
:mod:`xml.etree.ElementTree`.  Documents containing ``<!DOCTYPE`` or
``<!ENTITY`` anywhere are rejected before parsing (fail-closed), so no entity
is ever defined or expanded; byte input must be UTF-8.

``aggregate_runs`` takes the parsed runs ordered oldest to newest and assigns
each test one classification, looking only at runs where it executed
(skipped or absent runs carry no signal):

- ``stable_pass``: passed in every executed run;
- ``stable_fail``: failed in every executed run;
- ``newly_regressed``: passed, then failed in every run since the switch;
- ``flaky``: any other mix of passes and failures.

Tests skipped in every run are omitted.  Pass rates are computed exactly as
fractions; the duration p95 uses the nearest-rank method over executed runs.

``to_json`` and ``to_markdown`` render the statistics ranked by flakiness
(number of pass/fail transitions), then failure count, then test id.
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

_UNSAFE_XML_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})


class JunitParseError(ValueError):
    """Raised when a document is not a usable JUnit XML report."""


class UnsafeXmlError(JunitParseError):
    """Raised when a document carries a DOCTYPE or ENTITY declaration."""


@dataclass(frozen=True)
class TestResult:
    """The outcome of one test case in one run."""

    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float
    history: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "transitions": self.transitions,
            "pass_rate": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "duration_p95": self.duration_p95,
            "history": list(self.history),
        }


def parse_junit_xml(document: str | bytes) -> list[TestResult]:
    """Parse a ``<testsuites>`` or ``<testsuite>`` document into test results."""
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JunitParseError("JUnit XML must be UTF-8 encoded") from exc
    if _UNSAFE_XML_RE.search(document):
        raise UnsafeXmlError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JunitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JunitParseError(f"unexpected root element <{root.tag}>")

    results: list[TestResult] = []
    seen: set[str] = set()
    for case in root.iter("testcase"):
        test_id = _test_id(case)
        if test_id in seen:
            raise JunitParseError(f"duplicate test case {test_id!r}")
        seen.add(test_id)
        results.append(TestResult(test_id, _outcome(case), _duration(case, test_id)))
    return results


def _test_id(case: ET.Element) -> str:
    name = case.get("name", "").strip()
    if not name:
        raise JunitParseError("testcase without a name")
    classname = case.get("classname", "").strip()
    return f"{classname}::{name}" if classname else name


def _outcome(case: ET.Element) -> str:
    tags = {child.tag for child in case}
    if tags & _FAILURE_TAGS:
        return FAILED
    if "skipped" in tags:
        return SKIPPED
    return PASSED


def _duration(case: ET.Element, test_id: str) -> float:
    raw = case.get("time", "0") or "0"
    try:
        duration = float(raw)
    except ValueError as exc:
        raise JunitParseError(f"invalid time {raw!r} for {test_id!r}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JunitParseError(f"invalid time {raw!r} for {test_id!r}")
    return duration


def aggregate_runs(runs: Sequence[Sequence[TestResult]]) -> list[TestStats]:
    """Classify every test across ``runs`` (oldest first), ranked for triage."""
    outcomes: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for run in runs:
        for result in run:
            outcomes.setdefault(result.test_id, []).append(result.outcome)
            if result.outcome != SKIPPED:
                durations.setdefault(result.test_id, []).append(result.duration)

    stats = [
        _stats(test_id, history, durations[test_id])
        for test_id, history in outcomes.items()
        if test_id in durations
    ]
    return sorted(stats, key=lambda s: (-s.transitions, -s.failures, s.test_id))


def _stats(test_id: str, history: list[str], durations: list[float]) -> TestStats:
    executed = [outcome for outcome in history if outcome != SKIPPED]
    passes = executed.count(PASSED)
    failures = executed.count(FAILED)
    transitions = sum(1 for prev, cur in zip(executed, executed[1:]) if prev != cur)
    return TestStats(
        test_id=test_id,
        classification=_classify(executed, transitions),
        passes=passes,
        failures=failures,
        skips=len(history) - len(executed),
        transitions=transitions,
        pass_rate=Fraction(passes, len(executed)),
        duration_p95=_p95(durations),
        history=tuple(history),
    )


def _classify(executed: list[str], transitions: int) -> str:
    if transitions == 0:
        return STABLE_PASS if executed[0] == PASSED else STABLE_FAIL
    if transitions == 1 and executed[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    ordered = sorted(durations)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def to_json(stats: Sequence[TestStats]) -> str:
    """Render ranked statistics as deterministic, key-sorted JSON."""
    return json.dumps([s.to_dict() for s in stats], indent=2, sort_keys=True) + "\n"


def to_markdown(stats: Sequence[TestStats]) -> str:
    """Render ranked statistics as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Transitions | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, s in enumerate(stats, start=1):
        executed = s.passes + s.failures
        test_id = s.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {s.classification} "
            f"| {s.passes}/{executed} ({float(s.pass_rate):.2%}) | {s.failures} "
            f"| {s.transitions} | {s.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
