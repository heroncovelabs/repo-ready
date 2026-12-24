"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML report (a ``<testsuites>`` or a bare
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree``. Documents that
carry a DOCTYPE or ENTITY declaration are rejected before parsing, so entity
expansion attacks never reach the parser; any other malformed input also raises
``JUnitParseError`` rather than yielding partial results.

``classify_runs`` aggregates the parsed results of CI runs given oldest first.
Skipped outcomes are recorded but excluded from pass rates and durations, and a
test that never executed is left out of the report. Each executed test gets:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: it passed, then failed in every run from some point on;
- ``flaky``: any other mix of passes and failures.

Pass rates are exact ``Fraction`` values and the duration p95 uses the
nearest-rank method, so results never depend on float rounding.
``render_json`` and ``render_markdown`` emit triage tables ranked by flakiness
(outcome flips between consecutive executed runs), then failure count, then
test id.
"""

from __future__ import annotations

import json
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

# Matches markup declarations even with odd spacing or casing, e.g. "<!doctype".
_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)

# When one run reports the same test several times, the worst outcome wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


@dataclass(frozen=True)
class TestResult:
    """Outcome of one test case in one run."""

    __test__ = False  # Not a pytest test class despite the name.

    test_id: str
    outcome: str
    duration_s: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcome history of one test across ordered runs."""

    __test__ = False

    test_id: str
    classification: str
    history: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    duration_p95_s: float

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "history": list(self.history),
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "flips": self.flips,
            "pass_rate": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "duration_p95_s": self.duration_p95_s,
        }


def parse_junit_xml(source: str | bytes) -> list[TestResult]:
    """Parse one JUnit XML report into per-test results, failing closed."""
    if isinstance(source, bytes):
        try:
            source = source.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECLARATION.search(source):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(source)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name")
    if not name:
        raise JUnitParseError("testcase without a name attribute")
    classname = case.get("classname")
    test_id = f"{classname}::{name}" if classname else name
    try:
        duration_s = float(case.get("time", "0") or "0")
    except ValueError as exc:
        raise JUnitParseError(f"invalid time for {test_id}") from exc
    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestResult(test_id=test_id, outcome=outcome, duration_s=duration_s)


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> list[TestFlakiness]:
    """Aggregate runs (oldest first) into ranked per-test flakiness records."""
    histories: dict[str, list[tuple[str, float] | None]] = {}
    for index, run in enumerate(runs):
        for result in run:
            history = histories.setdefault(result.test_id, [None] * len(runs))
            previous = history[index]
            if previous is None or (
                _OUTCOME_SEVERITY[result.outcome] > _OUTCOME_SEVERITY[previous[0]]
            ):
                history[index] = (result.outcome, result.duration_s)

    records = []
    for test_id, history in histories.items():
        record = _classify_test(test_id, [entry for entry in history if entry is not None])
        if record is not None:
            records.append(record)
    return sorted(records, key=lambda r: (-r.flips, -r.failures, r.test_id))


def _classify_test(test_id: str, history: list[tuple[str, float]]) -> TestFlakiness | None:
    outcomes = tuple(outcome for outcome, _ in history)
    executed = [outcome for outcome in outcomes if outcome != SKIPPED]
    if not executed:
        return None
    passes = executed.count(PASSED)
    failures = executed.count(FAILED)
    flips = sum(1 for before, after in zip(executed, executed[1:]) if before != after)
    if failures == 0:
        classification = STABLE_PASS
    elif passes == 0:
        classification = STABLE_FAIL
    elif flips == 1 and executed[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY
    durations = [duration for outcome, duration in history if outcome != SKIPPED]
    return TestFlakiness(
        test_id=test_id,
        classification=classification,
        history=outcomes,
        passes=passes,
        failures=failures,
        skips=len(outcomes) - len(executed),
        flips=flips,
        pass_rate=Fraction(passes, len(executed)),
        duration_p95_s=_nearest_rank_p95(durations),
    )


def _nearest_rank_p95(values: list[float]) -> float:
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) in exact integer math
    return ordered[rank - 1]


def render_json(records: Sequence[TestFlakiness]) -> str:
    """Render records as deterministic, key-sorted JSON."""
    payload = {"tests": [record.to_dict() for record in records]}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(records: Sequence[TestFlakiness]) -> str:
    """Render records as a Markdown triage table in ranked order."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, record in enumerate(records, start=1):
        test_id = record.test_id.replace("|", "\\|")
        rate = record.pass_rate
        lines.append(
            f"| {rank} | `{test_id}` | {record.classification} "
            f"| {rate.numerator}/{rate.denominator} ({float(rate):.1%}) "
            f"| {record.failures} | {record.flips} | {record.duration_p95_s:.3f} |"
        )
    if not records:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    return "\n".join(lines) + "\n"
