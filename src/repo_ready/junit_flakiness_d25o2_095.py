"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_xml`` turns one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>``) into per-test results.  It uses :mod:`xml.etree.ElementTree`
and fails closed: any document containing a ``<!DOCTYPE`` or ``<!ENTITY``
declaration is rejected before parsing, so entities are never defined or
expanded.

``aggregate_runs`` takes those results for runs ordered oldest to newest and
classifies every test from its executed (non-skipped) outcomes:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures, i.e. a
  single pass-to-fail transition ending in the latest executed run;
- ``flaky``: any other mix of passes and failures.

Skipped runs are counted but do not affect the classification or pass rate.
Tests that were skipped in every run are listed separately in
``skipped_only``.  Pass rates are exact fractions and the duration p95 uses
the nearest-rank method, so it is always an observed duration.

``render_json`` and ``render_markdown`` emit the triage report ranked by
flakiness (number of pass/fail flips), then failure count, then test id.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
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

_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
# When a test id repeats within one run, the most severe outcome wins.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is malformed or unsupported."""


class JUnitSecurityError(JUnitParseError):
    """Raised when a JUnit XML document carries DOCTYPE/ENTITY declarations."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in a single run."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class CaseSummary:
    """Aggregated outcomes of one test across ordered runs."""

    test_id: str
    status: str
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "status": self.status,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "flips": self.flips,
            "pass_rate": _format_fraction(self.pass_rate),
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test summaries for a sequence of runs."""

    run_count: int
    tests: tuple[CaseSummary, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        counts = {status: 0 for status in STATUSES}
        for test in self.tests:
            counts[test.status] += 1
        return {
            "run_count": self.run_count,
            "summary": counts,
            "tests": [test.to_dict() for test in self.tests],
            "skipped_only": list(self.skipped_only),
        }


def parse_junit_xml(document: str | bytes) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into results keyed by test id.

    The test id is ``classname::name`` (or ``name`` without a classname).
    Bytes must be UTF-8 so the declaration check sees the real text.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECL_RE.search(document):
        raise JUnitSecurityError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = results.get(result.test_id)
        if previous is not None:
            result = CaseResult(
                test_id=result.test_id,
                outcome=max(previous.outcome, result.outcome, key=_SEVERITY.get),
                duration=max(previous.duration, result.duration),
            )
        results[result.test_id] = result
    return results


def _parse_testcase(case: ET.Element) -> CaseResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}::{name}" if classname else name

    raw_time = case.get("time", "0")
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time for {test_id}: {raw_time!r}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time for {test_id}: {raw_time!r}")

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id=test_id, outcome=outcome, duration=duration)


def aggregate_runs(runs: Sequence[Mapping[str, CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs, ordered oldest to newest, into a ranked report."""
    history: dict[str, list[CaseResult]] = {}
    for run in runs:
        for test_id, result in run.items():
            history.setdefault(test_id, []).append(result)

    tests: list[CaseSummary] = []
    skipped_only: list[str] = []
    for test_id, results in history.items():
        executed = [r for r in results if r.outcome != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        outcomes = [r.outcome for r in executed]
        passed = outcomes.count(PASSED)
        tests.append(
            CaseSummary(
                test_id=test_id,
                status=_classify(outcomes),
                passed=passed,
                failed=len(outcomes) - passed,
                skipped=len(results) - len(executed),
                flips=sum(a != b for a, b in zip(outcomes, outcomes[1:])),
                pass_rate=Fraction(passed, len(outcomes)),
                duration_p95=_p95([r.duration for r in executed]),
            )
        )

    tests.sort(key=lambda t: (-t.flips, -t.failed, t.test_id))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(tests),
        skipped_only=tuple(sorted(skipped_only)),
    )


def _classify(outcomes: Sequence[str]) -> str:
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if all(outcome == FAILED for outcome in outcomes[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float:
    ordered = sorted(durations)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _format_fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Status | Pass rate | Failures | Flips | Skipped | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        rate = test.pass_rate
        lines.append(
            f"| {rank} | `{_escape_cell(test.test_id)}` | {test.status} "
            f"| {_format_fraction(rate)} ({float(rate):.1%}) | {test.failed} "
            f"| {test.flips} | {test.skipped} | {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("")
        lines.append("_No executed tests._")
    if report.skipped_only:
        lines.append("")
        lines.append("Skipped in every run: " + ", ".join(
            f"`{_escape_cell(test_id)}`" for test_id in report.skipped_only
        ))
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
