"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML report (``<testsuites>`` or a single
``<testsuite>``) with the stdlib ``xml.etree.ElementTree``. Documents that
declare a DOCTYPE or ENTITY are rejected before parsing, so entity-expansion
payloads never reach the parser.

``aggregate_runs`` combines the results of CI runs given oldest first. Skipped
executions are ignored for classification; failures and errors both count as
failures. Each executed test is classified as:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: one or more passes followed only by failures, i.e. the
  test was green and has been red ever since;
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run are reported as ``skipped``. Pass rates
are exact fractions and the duration p95 uses the nearest-rank method, so the
same input always yields the same report. ``to_json`` and ``to_markdown``
render triage tables ranked by flakiness (pass/fail flip rate), then failure
count, then test id.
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
ERROR = "error"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
ALL_SKIPPED = "skipped"

_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit report is malformed or contains forbidden markup."""


@dataclass(frozen=True)
class TestResult:
    """Outcome of a single test case within one run."""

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
    flips: int
    duration_p95: float

    @property
    def executions(self) -> int:
        return self.passes + self.failures

    @property
    def pass_rate(self) -> Fraction | None:
        if not self.executions:
            return None
        return Fraction(self.passes, self.executions)

    @property
    def flip_rate(self) -> Fraction:
        if self.executions < 2:
            return Fraction(0)
        return Fraction(self.flips, self.executions - 1)


def parse_junit_xml(document: str | bytes) -> list[TestResult]:
    """Parse one JUnit XML report into per-test results in document order."""
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit report is not valid UTF-8") from exc
    if _FORBIDDEN_DECLARATION.search(document):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name")
    if not name:
        raise JUnitParseError("<testcase> is missing a name")
    classname = case.get("classname")
    test_id = f"{classname}::{name}" if classname else name
    try:
        duration = float(case.get("time") or 0)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time for {test_id!r}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time for {test_id!r}")
    if case.find("failure") is not None:
        outcome = FAILED
    elif case.find("error") is not None:
        outcome = ERROR
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestResult(test_id=test_id, outcome=outcome, duration=duration)


def aggregate_runs(runs: Sequence[Sequence[TestResult]]) -> list[TestStats]:
    """Aggregate results of runs ordered oldest first into ranked stats."""
    history: dict[str, list[TestResult]] = {}
    for run in runs:
        for result in run:
            history.setdefault(result.test_id, []).append(result)
    stats = [_summarise(test_id, results) for test_id, results in history.items()]
    return sorted(stats, key=_rank_key)


def _summarise(test_id: str, results: list[TestResult]) -> TestStats:
    executed = [r for r in results if r.outcome != SKIPPED]
    passed = [r.outcome == PASSED for r in executed]
    passes = sum(passed)
    failures = len(passed) - passes
    flips = sum(1 for prev, cur in zip(passed, passed[1:]) if prev != cur)
    return TestStats(
        test_id=test_id,
        classification=_classify(passed),
        passes=passes,
        failures=failures,
        skips=len(results) - len(executed),
        flips=flips,
        duration_p95=_p95([r.duration for r in executed]),
    )


def _classify(passed: list[bool]) -> str:
    if not passed:
        return ALL_SKIPPED
    if all(passed):
        return STABLE_PASS
    if not any(passed):
        return STABLE_FAIL
    first_failure = passed.index(False)
    if not any(passed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    if not durations:
        return 0.0
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _rank_key(stats: TestStats) -> tuple[Fraction, int, str]:
    return (-stats.flip_rate, -stats.failures, stats.test_id)


def _format_fraction(value: Fraction | None) -> str | None:
    if value is None:
        return None
    return f"{value.numerator}/{value.denominator}"


def to_json(stats: Sequence[TestStats]) -> str:
    """Render ranked stats as deterministic, key-sorted JSON."""
    rows = [
        {
            "test_id": s.test_id,
            "classification": s.classification,
            "passes": s.passes,
            "failures": s.failures,
            "skips": s.skips,
            "pass_rate": _format_fraction(s.pass_rate),
            "flip_rate": _format_fraction(s.flip_rate),
            "duration_p95": s.duration_p95,
        }
        for s in sorted(stats, key=_rank_key)
    ]
    return json.dumps({"tests": rows}, indent=2, sort_keys=True) + "\n"


def to_markdown(stats: Sequence[TestStats]) -> str:
    """Render ranked stats as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Flip rate | Failures | Skips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, s in enumerate(sorted(stats, key=_rank_key), start=1):
        test = s.test_id.replace("|", "\\|")
        pass_rate = _format_fraction(s.pass_rate) or "n/a"
        lines.append(
            f"| {rank} | `{test}` | {s.classification} | {pass_rate} "
            f"| {_format_fraction(s.flip_rate)} | {s.failures} | {s.skips} "
            f"| {s.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
