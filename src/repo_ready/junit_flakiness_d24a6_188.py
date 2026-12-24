"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML report (a ``<testsuites>`` or a single
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree``. Any payload
that declares a DOCTYPE or ENTITY is rejected before parsing, so entity
expansion attacks fail closed with ``JUnitXMLError``.

``aggregate_runs`` takes reports ordered from the oldest CI run to the newest
and classifies every test by its executed (non-skipped) outcomes:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures up to the
  newest run;
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run are listed separately because there is no
outcome to classify. Pass rates are exact fractions and the duration p95 uses
the nearest-rank method, so it is always an observed duration.

``render_json`` and ``render_markdown`` emit triage output ranked by flip count
(flakiness), then failure count, then test id.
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

_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitXMLError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class FlakinessEntry:
    test_id: str
    classification: str
    runs_seen: int
    executed: int
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": round(self.duration_p95, 6),
            "executed": self.executed,
            "failures": self.failures,
            "flips": self.flips,
            "pass_rate": round(float(self.pass_rate), 6),
            "pass_rate_exact": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "passes": self.passes,
            "runs_seen": self.runs_seen,
            "skips": self.skips,
            "test_id": self.test_id,
        }


@dataclass(frozen=True)
class FlakinessReport:
    run_count: int
    tests: tuple[FlakinessEntry, ...]
    skipped_tests: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "run_count": self.run_count,
            "skipped_tests": list(self.skipped_tests),
            "tests": [test.to_dict() for test in self.tests],
        }


# Within one run, a retried test keeps its worst outcome.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


def parse_junit_xml(xml_text: str) -> list[CaseResult]:
    """Parse one JUnit XML report into per-test results sorted by test id."""
    if _FORBIDDEN_DECLARATION.search(xml_text):
        raise JUnitXMLError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise JUnitXMLError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitXMLError(f"unexpected root element <{root.tag}>")

    results: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        result = _parse_case(case)
        previous = results.get(result.test_id)
        if previous is not None:
            outcome = max(previous.outcome, result.outcome, key=_OUTCOME_SEVERITY.__getitem__)
            result = CaseResult(result.test_id, outcome, max(previous.duration, result.duration))
        results[result.test_id] = result
    return [results[test_id] for test_id in sorted(results)]


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitXMLError("testcase without a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}::{name}" if classname else name

    raw_time = case.get("time", "0").strip() or "0"
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitXMLError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitXMLError(f"invalid time {raw_time!r} for {test_id}")

    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id, outcome, duration)


def aggregate_runs(runs: Sequence[str | Iterable[CaseResult]]) -> FlakinessReport:
    """Classify tests across runs ordered from oldest to newest."""
    history: dict[str, list[CaseResult]] = {}
    for run in runs:
        results = parse_junit_xml(run) if isinstance(run, str) else run
        for result in results:
            history.setdefault(result.test_id, []).append(result)

    tests: list[FlakinessEntry] = []
    skipped_tests: list[str] = []
    for test_id in sorted(history):
        flakiness = _summarize(test_id, history[test_id])
        if flakiness is None:
            skipped_tests.append(test_id)
        else:
            tests.append(flakiness)
    tests.sort(key=lambda t: (-t.flips, -t.failures, t.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(skipped_tests))


def _summarize(test_id: str, results: list[CaseResult]) -> FlakinessEntry | None:
    executed = [r for r in results if r.outcome != SKIPPED]
    if not executed:
        return None
    outcomes = [r.outcome for r in executed]
    passes = outcomes.count(PASSED)
    failures = len(outcomes) - passes
    flips = sum(1 for prev, cur in zip(outcomes, outcomes[1:]) if prev != cur)
    return FlakinessEntry(
        test_id=test_id,
        classification=_classify(outcomes, failures, flips),
        runs_seen=len(results),
        executed=len(executed),
        passes=passes,
        failures=failures,
        skips=len(results) - len(executed),
        flips=flips,
        pass_rate=Fraction(passes, len(executed)),
        duration_p95=_p95([r.duration for r in executed]),
    )


def _classify(outcomes: list[str], failures: int, flips: int) -> str:
    if failures == 0:
        return STABLE_PASS
    if failures == len(outcomes):
        return STABLE_FAIL
    if flips == 1 and outcomes[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def render_json(report: FlakinessReport) -> str:
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(test.test_id)}` | {test.classification} "
            f"| {test.passes}/{test.executed} ({float(test.pass_rate):.1%}) "
            f"| {test.failures} | {test.flips} | {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.skipped_tests:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_tests)
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'")
