"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML report (``<testsuites>`` or a bare
``<testsuite>``) with the stdlib ``xml.etree.ElementTree``. Payloads holding a
``DOCTYPE`` or ``ENTITY`` declaration are rejected before parsing, so entity
expansion attacks fail closed instead of being expanded.

``classify_runs`` aggregates parsed reports given in CI run order (oldest
first). Skipped executions are counted but do not affect the pass rate. Each
test receives one classification based on its executed outcomes:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures;
- ``always_skipped``: the test never executed.

Flakiness is the share of consecutive executions whose outcome flipped. Results
are ranked by flakiness, then failure count (both descending), then test id,
and rendered as sorted JSON or a Markdown triage table.
"""

from __future__ import annotations

import json
import math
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
ALWAYS_SKIPPED = "always_skipped"

CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS, ALWAYS_SKIPPED)

_FORBIDDEN_DECLARATIONS = ("<!DOCTYPE", "<!ENTITY")
# When a test id appears several times in one run, the most severe outcome wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitXmlError(ValueError):
    """Raised when a JUnit XML payload is unsafe or malformed."""


@dataclass(frozen=True)
class TestCaseResult:
    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestSummary:
    test_id: str
    classification: str
    runs: int
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction | None
    flakiness: Fraction
    duration_p95: float

    @property
    def executed(self) -> int:
        return self.passes + self.failures

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": round(self.duration_p95, 6),
            "failures": self.failures,
            "flakiness": round(float(self.flakiness), 6),
            "pass_rate": None if self.pass_rate is None else round(float(self.pass_rate), 6),
            "pass_rate_exact": f"{self.passes}/{self.executed}" if self.executed else None,
            "passes": self.passes,
            "runs": self.runs,
            "skips": self.skips,
            "test_id": self.test_id,
        }


def parse_junit_xml(payload: str | bytes) -> tuple[TestCaseResult, ...]:
    """Parse one JUnit XML report into per-test results, in document order."""
    if isinstance(payload, bytes):
        try:
            text = payload.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitXmlError("JUnit XML must be UTF-8 encoded") from exc
    else:
        text = payload
    upper = text.upper()
    for declaration in _FORBIDDEN_DECLARATIONS:
        if declaration in upper:
            raise JUnitXmlError(f"refusing JUnit XML containing a {declaration} declaration")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JUnitXmlError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitXmlError(f"unexpected root element <{root.tag}>")
    return tuple(_parse_testcase(case) for case in root.iter("testcase"))


def _parse_testcase(case: ET.Element) -> TestCaseResult:
    name = (case.get("name") or "").strip()
    if not name:
        raise JUnitXmlError("testcase without a name attribute")
    classname = (case.get("classname") or "").strip()
    test_id = f"{classname}::{name}" if classname else name

    raw_time = case.get("time", "0")
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitXmlError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitXmlError(f"invalid time {raw_time!r} for {test_id}")

    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestCaseResult(test_id, outcome, duration)


def classify_runs(runs: Sequence[Iterable[TestCaseResult]]) -> tuple[TestSummary, ...]:
    """Aggregate results from runs ordered oldest first; return ranked summaries."""
    history: dict[str, list[TestCaseResult]] = {}
    for run in runs:
        per_run: dict[str, TestCaseResult] = {}
        for result in run:
            current = per_run.get(result.test_id)
            if current is None or (
                _OUTCOME_SEVERITY[result.outcome] > _OUTCOME_SEVERITY[current.outcome]
            ):
                per_run[result.test_id] = result
        for test_id, result in per_run.items():
            history.setdefault(test_id, []).append(result)
    return rank(_summarise(test_id, results) for test_id, results in history.items())


def rank(summaries: Iterable[TestSummary]) -> tuple[TestSummary, ...]:
    """Order by flakiness, then failure count (both descending), then test id."""
    return tuple(sorted(summaries, key=lambda s: (-s.flakiness, -s.failures, s.test_id)))


def _summarise(test_id: str, results: Sequence[TestCaseResult]) -> TestSummary:
    executed = [result for result in results if result.outcome != SKIPPED]
    outcomes = tuple(result.outcome for result in executed)
    passes = outcomes.count(PASSED)
    transitions = sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after)
    return TestSummary(
        test_id=test_id,
        classification=_classify(outcomes),
        runs=len(results),
        passes=passes,
        failures=len(outcomes) - passes,
        skips=len(results) - len(executed),
        pass_rate=Fraction(passes, len(outcomes)) if outcomes else None,
        flakiness=Fraction(transitions, len(outcomes) - 1) if len(outcomes) > 1 else Fraction(0),
        duration_p95=_p95([result.duration for result in executed]),
    )


def _classify(outcomes: Sequence[str]) -> str:
    if not outcomes:
        return ALWAYS_SKIPPED
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    if PASSED not in outcomes[outcomes.index(FAILED) :]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; 0.0 when nothing executed."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    nearest_rank = -(-95 * len(ordered) // 100)
    return ordered[nearest_rank - 1]


def to_json(summaries: Iterable[TestSummary]) -> str:
    ranked = rank(summaries)
    totals = {name: 0 for name in CLASSIFICATIONS}
    for summary in ranked:
        totals[summary.classification] += 1
    payload = {"tests": [summary.to_dict() for summary in ranked], "totals": totals}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def to_markdown(summaries: Iterable[TestSummary]) -> str:
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Skips | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    ranked = rank(summaries)
    for position, summary in enumerate(ranked, start=1):
        if summary.pass_rate is None:
            pass_rate = "n/a"
        else:
            pass_rate = f"{summary.passes}/{summary.executed} ({float(summary.pass_rate):.1%})"
        test_id = summary.test_id.replace("|", "\\|")
        lines.append(
            f"| {position} | `{test_id}` | {summary.classification} | {pass_rate} "
            f"| {summary.failures} | {summary.skips} | {float(summary.flakiness):.3f} "
            f"| {summary.duration_p95:.3f} |"
        )
    if not ranked:
        lines.append("")
        lines.append("_No test cases found._")
    return "\n".join(lines) + "\n"
