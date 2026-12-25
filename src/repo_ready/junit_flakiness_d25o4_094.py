"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML report (``<testsuites>`` or a bare
``<testsuite>``, nested suites included) with the stdlib ElementTree parser.
Documents containing a DOCTYPE or ENTITY declaration are rejected before
parsing, so entity-expansion and external-entity payloads fail closed.

``analyze_runs`` aggregates the parsed reports of ordered CI runs (oldest
first). Skipped outcomes and runs where a test is absent are ignored; the
remaining executed outcomes classify each test as:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed (``<failure>`` or ``<error>``);
- ``newly_regressed``: one or more passes followed only by failures, i.e. the
  test was healthy and has failed in every run since it first broke;
- ``flaky``: any other mix of passes and failures.

Tests that never executed are reported separately as ``skipped_only``.

``render_json`` and ``render_markdown`` emit triage output ranked by flakiness
(pass/fail flips between consecutive executed runs), then failure count, then
test id, so identical input always yields byte-identical output.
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

_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# When one run reports the same test id twice, the worst outcome wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}


class JUnitParseError(ValueError):
    """Raised when a JUnit report is malformed or contains forbidden markup."""


@dataclass(frozen=True)
class CaseResult:
    """Outcome of one test case in one CI run."""

    outcome: str
    duration: float


@dataclass(frozen=True)
class TestReport:
    """Aggregated history of one test across ordered CI runs."""

    test_id: str
    classification: str
    history: str
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    duration_p95: float

    @property
    def executed(self) -> int:
        return self.passed + self.failed

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": round(self.duration_p95, 6),
            "executed": self.executed,
            "failed": self.failed,
            "flips": self.flips,
            "history": self.history,
            "pass_rate": round(float(self.pass_rate), 6),
            "pass_rate_exact": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "passed": self.passed,
            "skipped": self.skipped,
            "test_id": self.test_id,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked test reports plus the ids of tests that never executed."""

    tests: tuple[TestReport, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(data: str | bytes) -> dict[str, CaseResult]:
    """Parse one JUnit XML document into ``{test_id: CaseResult}``."""
    if isinstance(data, bytes):
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    else:
        text = data
    if _FORBIDDEN_DECLARATION.search(text):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        test_id = _test_id(case)
        current = CaseResult(_outcome(case), _duration(case, test_id))
        previous = results.get(test_id)
        if previous is not None:
            worst = max(previous.outcome, current.outcome, key=_OUTCOME_SEVERITY.__getitem__)
            current = CaseResult(worst, previous.duration + current.duration)
        results[test_id] = current
    return results


def analyze_runs(runs: Sequence[Mapping[str, CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs, ordered oldest first, into a ranked report."""
    test_ids = sorted({test_id for run in runs for test_id in run})
    reports: list[TestReport] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        results = [run.get(test_id) for run in runs]
        executed = [r for r in results if r is not None and r.outcome != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        outcomes = [r.outcome for r in executed]
        passed = outcomes.count(PASSED)
        reports.append(
            TestReport(
                test_id=test_id,
                classification=classify(outcomes),
                history="".join(
                    _HISTORY_SYMBOLS[r.outcome if r is not None else None] for r in results
                ),
                passed=passed,
                failed=len(outcomes) - passed,
                skipped=sum(1 for r in results if r is not None and r.outcome == SKIPPED),
                flips=sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b),
                pass_rate=Fraction(passed, len(outcomes)),
                duration_p95=percentile_95([r.duration for r in executed]),
            )
        )
    reports.sort(key=lambda r: (-r.flips, -r.failed, r.test_id))
    return FlakinessReport(tuple(reports), tuple(skipped_only))


def classify(outcomes: Sequence[str]) -> str:
    """Classify a non-empty ordered sequence of ``passed``/``failed`` outcomes."""
    if not outcomes:
        raise ValueError("cannot classify a test with no executed runs")
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if first_failure > 0 and PASSED not in outcomes[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def percentile_95(values: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of ``values`` (0.0 when empty)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "skipped_only": list(report.skipped_only),
        "tests": [test.to_dict() for test in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Flips | Failed | Pass rate | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(test.test_id)}` | {test.classification} "
            f"| {test.flips} | {test.failed} | {test.passed}/{test.executed} "
            f"({float(test.pass_rate):.1%}) | {test.duration_p95:.3f} | `{test.history}` |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.skipped_only:
        skipped = ", ".join(f"`{_escape_cell(t)}`" for t in report.skipped_only)
        lines.extend(["", f"Skipped in every run: {skipped}"])
    return "\n".join(lines) + "\n"


def _test_id(case: ET.Element) -> str:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("<testcase> is missing a name attribute")
    classname = case.get("classname", "").strip()
    return f"{classname}::{name}" if classname else name


def _outcome(case: ET.Element) -> str:
    if case.find("failure") is not None or case.find("error") is not None:
        return FAILED
    if case.find("skipped") is not None:
        return SKIPPED
    return PASSED


def _duration(case: ET.Element, test_id: str) -> float:
    raw = case.get("time")
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw.replace(",", ""))
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}")
    return duration


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'")
