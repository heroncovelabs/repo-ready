"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

``parse_junit_xml`` reads one JUnit XML report (a ``<testsuites>`` or a single
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree`` parser. Any
document carrying a DOCTYPE or ENTITY declaration is rejected with
``JUnitParseError`` before entities can be expanded: the raw text is scanned
up front and the tree builder also refuses a DOCTYPE if one slips through in
an unusual encoding.

``classify_runs`` aggregates parsed reports, ordered oldest run first. Skipped
or absent results do not count as executions. Each test that ran at least once
is classified from its executed outcomes:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

Tests that never executed are listed separately as skipped. The pass rate is
an exact ``Fraction`` and the duration p95 uses the nearest-rank method over
executed runs. ``render_json`` and ``render_markdown`` emit triage tables
ranked by pass/fail transitions, then failure count, then test id.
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
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_FORBIDDEN_DECLARATION = re.compile(rb"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# When a test appears more than once in a run, the most severe outcome wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is malformed or unsafe to parse."""


@dataclass(frozen=True)
class CaseOutcome:
    outcome: str
    duration: float


@dataclass(frozen=True)
class CaseStats:
    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "failures": self.failures,
            "outcomes": list(self.outcomes),
            "pass_rate": float(self.pass_rate),
            "pass_rate_exact": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "passes": self.passes,
            "test_id": self.test_id,
            "transitions": self.transitions,
        }


@dataclass(frozen=True)
class FlakinessReport:
    run_count: int
    tests: tuple[CaseStats, ...]
    skipped: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        summary = {name: 0 for name in CLASSIFICATIONS}
        for stats in self.tests:
            summary[stats.classification] += 1
        return {
            "run_count": self.run_count,
            "skipped": list(self.skipped),
            "summary": summary,
            "tests": [stats.to_dict() for stats in self.tests],
        }


class _NoDoctypeBuilder(ET.TreeBuilder):
    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise JUnitParseError("DOCTYPE declarations are not allowed in JUnit XML")


def parse_junit_xml(source: str | bytes) -> dict[str, CaseOutcome]:
    """Parse one JUnit XML report into ``{test_id: CaseOutcome}``."""
    data = source.encode("utf-8") if isinstance(source, str) else source
    if _FORBIDDEN_DECLARATION.search(data):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed in JUnit XML")
    parser = ET.XMLParser(target=_NoDoctypeBuilder())
    try:
        parser.feed(data)
        root = parser.close()
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, CaseOutcome] = {}
    for case in root.iter("testcase"):
        name = case.get("name")
        if not name:
            raise JUnitParseError("testcase element without a name")
        classname = case.get("classname")
        test_id = f"{classname}::{name}" if classname else name
        result = CaseOutcome(_case_outcome(case), _case_duration(case, test_id))
        previous = results.get(test_id)
        if previous is None or _more_severe(result, previous):
            results[test_id] = result
    return results


def _case_outcome(case: ET.Element) -> str:
    if case.find("failure") is not None or case.find("error") is not None:
        return FAILED
    if case.find("skipped") is not None:
        return SKIPPED
    return PASSED


def _case_duration(case: ET.Element, test_id: str) -> float:
    raw = case.get("time", "0") or "0"
    try:
        duration = float(raw)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}")
    return duration


def _more_severe(candidate: CaseOutcome, current: CaseOutcome) -> bool:
    return (_OUTCOME_SEVERITY[candidate.outcome], candidate.duration) > (
        _OUTCOME_SEVERITY[current.outcome],
        current.duration,
    )


def classify_runs(runs: Sequence[Mapping[str, CaseOutcome]]) -> FlakinessReport:
    """Aggregate parsed reports, ordered oldest first, into a ranked report."""
    test_ids = sorted({test_id for run in runs for test_id in run})
    tests: list[CaseStats] = []
    skipped: list[str] = []
    for test_id in test_ids:
        executed = [
            run[test_id]
            for run in runs
            if test_id in run and run[test_id].outcome != SKIPPED
        ]
        if executed:
            tests.append(_test_stats(test_id, executed))
        else:
            skipped.append(test_id)
    tests.sort(key=lambda stats: (-stats.transitions, -stats.failures, stats.test_id))
    return FlakinessReport(run_count=len(runs), tests=tuple(tests), skipped=tuple(skipped))


def _test_stats(test_id: str, executed: Sequence[CaseOutcome]) -> CaseStats:
    outcomes = tuple(result.outcome for result in executed)
    passes = outcomes.count(PASSED)
    failures = len(outcomes) - passes
    transitions = sum(1 for prev, cur in zip(outcomes, outcomes[1:]) if prev != cur)
    return CaseStats(
        test_id=test_id,
        classification=_classify(outcomes, passes, failures),
        outcomes=outcomes,
        passes=passes,
        failures=failures,
        transitions=transitions,
        pass_rate=Fraction(passes, len(outcomes)),
        duration_p95=_p95([result.duration for result in executed]),
    )


def _classify(outcomes: tuple[str, ...], passes: int, failures: int) -> str:
    if failures == 0:
        return STABLE_PASS
    if passes == 0:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if PASSED not in outcomes[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float:
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def render_json(report: FlakinessReport) -> str:
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
    ]
    if report.tests:
        lines += [
            "| Rank | Test | Classification | Pass rate | Failures | Transitions | p95 (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for rank, stats in enumerate(report.tests, start=1):
            lines.append(
                f"| {rank} | `{_escape_cell(stats.test_id)}` | {stats.classification} "
                f"| {stats.passes}/{len(stats.outcomes)} ({float(stats.pass_rate):.1%}) "
                f"| {stats.failures} | {stats.transitions} | {stats.duration_p95:.3f} |"
            )
    else:
        lines.append("_No executed tests._")
    if report.skipped:
        lines += ["", "## Skipped in every run", ""]
        lines += [f"- `{_escape_cell(test_id)}`" for test_id in report.skipped]
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'")
