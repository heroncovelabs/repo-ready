"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit report (``<testsuites>`` or a single
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree``. Documents
containing a DOCTYPE or ENTITY declaration are rejected before parsing, so
entity-expansion and external-entity payloads fail closed.

``classify_runs`` aggregates per-test outcomes across CI runs given oldest
first. Skipped executions are ignored; the remaining executed outcomes decide
the classification:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run they appeared in are listed separately in
``FlakinessReport.skipped_only``. Pass rates are exact fractions and duration
p95 uses the nearest-rank method over executed runs.

``render_json`` and ``render_markdown`` emit deterministic triage output ranked
by flakiness (outcome flips), then failure count, then test id.
"""

from __future__ import annotations

import json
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

_FORBIDDEN_DECLARATIONS = ("<!doctype", "<!entity")
# When a test appears more than once in a run, the worst outcome wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit document is malformed or unsafe to parse."""


@dataclass(frozen=True)
class CaseResult:
    outcome: str
    duration_s: float


@dataclass(frozen=True)
class TestStats:
    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    duration_p95_s: float

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95_s": self.duration_p95_s,
            "failures": self.failures,
            "flips": self.flips,
            "outcomes": list(self.outcomes),
            "pass_rate": float(self.pass_rate),
            "pass_rate_fraction": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "passes": self.passes,
            "skips": self.skips,
            "test_id": self.test_id,
        }


@dataclass(frozen=True)
class FlakinessReport:
    run_count: int
    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        counts = {name: 0 for name in (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)}
        for stats in self.tests:
            counts[stats.classification] += 1
        return {
            "run_count": self.run_count,
            "skipped_only": list(self.skipped_only),
            "summary": counts,
            "tests": [stats.to_dict() for stats in self.tests],
        }


def parse_junit_xml(document: str | bytes) -> dict[str, CaseResult]:
    """Parse one JUnit XML document into ``{test_id: CaseResult}``."""
    if isinstance(document, bytes):
        try:
            text = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    else:
        text = document
    lowered = text.lower()
    for declaration in _FORBIDDEN_DECLARATIONS:
        if declaration in lowered:
            raise JUnitParseError(f"JUnit XML must not contain {declaration.upper()} declarations")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected JUnit root element <{root.tag}>")

    results: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        name = case.get("name")
        if not name:
            raise JUnitParseError("testcase element is missing a name")
        classname = case.get("classname")
        test_id = f"{classname}::{name}" if classname else name
        result = CaseResult(_case_outcome(case), _case_duration(case, test_id))
        previous = results.get(test_id)
        if previous is None or _OUTCOME_SEVERITY[result.outcome] > _OUTCOME_SEVERITY[previous.outcome]:
            results[test_id] = result
    return results


def _case_outcome(case: ET.Element) -> str:
    if case.find("failure") is not None or case.find("error") is not None:
        return FAILED
    if case.find("skipped") is not None:
        return SKIPPED
    return PASSED


def _case_duration(case: ET.Element, test_id: str) -> float:
    raw = case.get("time")
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}") from exc
    if not duration >= 0.0:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}")
    return duration


def classify_runs(runs: Sequence[Mapping[str, CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked flakiness report."""
    test_ids = sorted({test_id for run in runs for test_id in run})
    tests: list[TestStats] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        results = [run[test_id] for run in runs if test_id in run]
        executed = [result for result in results if result.outcome != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        tests.append(_test_stats(test_id, results, executed))
    tests.sort(key=lambda stats: (-stats.flips, -stats.failures, stats.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(skipped_only))


def _test_stats(test_id: str, results: list[CaseResult], executed: list[CaseResult]) -> TestStats:
    outcomes = [result.outcome for result in executed]
    passes = outcomes.count(PASSED)
    failures = outcomes.count(FAILED)
    flips = sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after)
    return TestStats(
        test_id=test_id,
        classification=_classify(outcomes, passes, failures, flips),
        outcomes=tuple(result.outcome for result in results),
        passes=passes,
        failures=failures,
        skips=len(results) - len(executed),
        flips=flips,
        pass_rate=Fraction(passes, len(executed)),
        duration_p95_s=_p95([result.duration_s for result in executed]),
    )


def _classify(outcomes: list[str], passes: int, failures: int, flips: int) -> str:
    if failures == 0:
        return STABLE_PASS
    if passes == 0:
        return STABLE_FAIL
    if flips == 1 and outcomes[0] == PASSED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) with exact integer math
    return ordered[rank - 1]


def analyze_junit_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit documents (oldest run first) and classify every test."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def render_json(report: FlakinessReport) -> str:
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    lines = [f"# Flaky test triage ({report.run_count} runs)", ""]
    if report.tests:
        lines.append("| Rank | Test | Classification | Flips | Failures | Pass rate | p95 (s) |")
        lines.append("| ---: | --- | --- | ---: | ---: | ---: | ---: |")
        for rank, stats in enumerate(report.tests, start=1):
            lines.append(
                f"| {rank} | `{_escape_cell(stats.test_id)}` | {stats.classification} "
                f"| {stats.flips} | {stats.failures} "
                f"| {stats.passes}/{stats.passes + stats.failures} "
                f"| {stats.duration_p95_s:.3f} |"
            )
    else:
        lines.append("No executed tests.")
    if report.skipped_only:
        lines.extend(["", "## Skipped in every run", ""])
        lines.extend(f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"


def _escape_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("`", "'")
