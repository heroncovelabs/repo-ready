"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_xml`` turns one JUnit XML report into per-test outcomes using
:mod:`xml.etree.ElementTree`.  Any document containing a ``<!DOCTYPE`` or
``<!ENTITY`` declaration is rejected before parsing (fail-closed), so no
internal or external entity is ever defined or expanded.

``classify_runs`` aggregates the outcomes of runs given oldest first.  Skipped
or absent results do not count as executions.  Each test that executed at
least once is classified as:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: one or more passes followed only by failures, i.e. a
  single pass-to-fail transition at the end of the history;
- ``flaky``: any other mix of passes and failures.

Tests that were only ever skipped are listed separately.  Pass and flip rates
are exact :class:`fractions.Fraction` values; ``duration_p95`` uses the
nearest-rank method over executed durations.  ``render_json`` and
``render_markdown`` emit the report ranked by flip rate, then failure count,
then test id, so the output is byte-for-byte deterministic.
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

_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
# When a test is reported more than once in a run (e.g. reruns), the worst
# outcome wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a report is unsafe or not valid JUnit XML."""


@dataclass(frozen=True)
class CaseResult:
    """Outcome of one test case within a single run."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class CaseHistory:
    """Aggregated outcomes of one test across all runs."""

    test_id: str
    classification: str
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float

    @property
    def executed(self) -> int:
        return self.passed + self.failed

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "executed": self.executed,
            "pass_rate": _fraction_str(self.pass_rate),
            "flip_rate": _fraction_str(self.flip_rate),
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked test histories plus the ids of tests that never executed."""

    run_count: int
    tests: tuple[CaseHistory, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        counts = {
            name: 0 for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
        }
        for history in self.tests:
            counts[history.classification] += 1
        return {
            "run_count": self.run_count,
            "summary": counts,
            "tests": [history.to_dict() for history in self.tests],
            "skipped_only": list(self.skipped_only),
        }


def parse_junit_xml(document: str | bytes) -> list[CaseResult]:
    """Parse a JUnit XML report into results sorted by test id."""
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("report is not valid UTF-8") from exc
    if _DECLARATION_RE.search(document):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = results.get(result.test_id)
        if previous is not None:
            result = _merge(previous, result)
        results[result.test_id] = result
    return [results[test_id] for test_id in sorted(results)]


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate per-run results, given oldest run first, into a report."""
    outcomes: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for run in runs:
        for result in run:
            outcomes.setdefault(result.test_id, []).append(result.outcome)
            if result.outcome != SKIPPED:
                durations.setdefault(result.test_id, []).append(result.duration)

    histories = []
    skipped_only = []
    for test_id in sorted(outcomes):
        executed = [o for o in outcomes[test_id] if o != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        histories.append(
            _build_history(
                test_id,
                executed,
                len(outcomes[test_id]) - len(executed),
                durations[test_id],
            )
        )
    histories.sort(key=lambda h: (-h.flip_rate, -h.failed, h.test_id))
    return FlakinessReport(len(runs), tuple(histories), tuple(skipped_only))


def render_json(report: FlakinessReport) -> str:
    """Render the report as sorted, indented JSON."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flip rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, history in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(history.test_id)}` "
            f"| {history.classification} "
            f"| {history.passed}/{history.executed} "
            f"| {history.failed} "
            f"| {_fraction_str(history.flip_rate)} "
            f"| {history.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.skipped_only:
        lines.append("")
        lines.append("Skipped in every run:")
        lines.extend(f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"


def duration_p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of ``durations``."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = math.ceil(len(ordered) * 95 / 100)
    return ordered[rank - 1]


def _parse_testcase(case: ET.Element) -> CaseResult:
    name = case.get("name")
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname")
    test_id = f"{classname}::{name}" if classname else name

    raw_time = case.get("time", "0")
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif SKIPPED in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id, outcome, duration)


def _merge(first: CaseResult, second: CaseResult) -> CaseResult:
    outcome = max(first.outcome, second.outcome, key=_OUTCOME_SEVERITY.__getitem__)
    return CaseResult(first.test_id, outcome, first.duration + second.duration)


def _build_history(
    test_id: str, executed: list[str], skipped: int, durations: list[float]
) -> CaseHistory:
    passed = executed.count(PASSED)
    failed = len(executed) - passed
    flips = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
    flip_rate = Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0)

    if failed == 0:
        classification = STABLE_PASS
    elif passed == 0:
        classification = STABLE_FAIL
    elif flips == 1 and executed[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    return CaseHistory(
        test_id=test_id,
        classification=classification,
        passed=passed,
        failed=failed,
        skipped=skipped,
        pass_rate=Fraction(passed, len(executed)),
        flip_rate=flip_rate,
        duration_p95=duration_p95(durations),
    )


def _fraction_str(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
