"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

``parse_junit_run`` reads one JUnit XML report (``<testsuites>`` or a bare
``<testsuite>``) with the stdlib ElementTree parser. Any document type
declaration is rejected before expat can process it, so entity-expansion and
external-entity payloads fail closed with :class:`JUnitSecurityError`.

``classify_runs`` takes reports ordered oldest to newest and classifies each
test from its executed (non-skipped) outcomes:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures;
- ``skipped``: the test never executed (skipped or absent in every run).

Pass rates are exact fractions, durations use the nearest-rank p95, and the
JSON and Markdown renderers rank tests by flakiness (number of pass/fail
transitions), then failure count, then test id, so output is reproducible.
"""

from __future__ import annotations

import json
import math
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
NEVER_EXECUTED = "skipped"

# Within one run a duplicated test id keeps its worst outcome.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """The report is not well-formed JUnit XML."""


class JUnitSecurityError(JUnitParseError):
    """The report contains a DOCTYPE or ENTITY declaration."""


@dataclass(frozen=True)
class CaseResult:
    outcome: str
    duration: float


@dataclass(frozen=True)
class FlakinessSummary:
    test_id: str
    classification: str
    outcomes: tuple[str | None, ...]
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction | None
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": round(self.duration_p95, 6),
            "failed": self.failed,
            "outcomes": list(self.outcomes),
            "pass_rate": None if self.pass_rate is None else round(float(self.pass_rate), 6),
            "passed": self.passed,
            "skipped": self.skipped,
            "test_id": self.test_id,
            "transitions": self.transitions,
        }


class _RejectingTreeBuilder(ET.TreeBuilder):
    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise JUnitSecurityError("DOCTYPE/ENTITY declarations are not allowed in JUnit XML")


def parse_junit_run(report: str | bytes) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into ``{test_id: CaseResult}``."""
    parser = ET.XMLParser(target=_RejectingTreeBuilder())
    try:
        parser.feed(report)
        root = parser.close()
    except ET.ParseError as exc:
        raise JUnitParseError(f"invalid JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        name = case.get("name", "")
        classname = case.get("classname", "")
        test_id = f"{classname}::{name}" if classname else name
        result = CaseResult(_case_outcome(case), _case_duration(case))
        previous = results.get(test_id)
        severity = _OUTCOME_SEVERITY[result.outcome]
        if previous is None or severity > _OUTCOME_SEVERITY[previous.outcome]:
            results[test_id] = result
    return results


def _case_outcome(case: ET.Element) -> str:
    if case.find("failure") is not None or case.find("error") is not None:
        return FAILED
    if case.find("skipped") is not None:
        return SKIPPED
    return PASSED


def _case_duration(case: ET.Element) -> float:
    try:
        duration = float(case.get("time", "0"))
    except ValueError:
        return 0.0
    return duration if math.isfinite(duration) and duration >= 0 else 0.0


def percentile_95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; ``0.0`` for no values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    if not executed:
        return NEVER_EXECUTED
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(outcome == FAILED for outcome in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(reports: Sequence[str | bytes]) -> list[FlakinessSummary]:
    """Classify every test seen in ``reports`` (ordered oldest to newest)."""
    runs = [parse_junit_run(report) for report in reports]
    test_ids = sorted({test_id for run in runs for test_id in run})
    summaries = []
    for test_id in test_ids:
        results = [run.get(test_id) for run in runs]
        outcomes = tuple(None if result is None else result.outcome for result in results)
        executed_results = [r for r in results if r is not None and r.outcome != SKIPPED]
        executed = [r.outcome for r in executed_results]
        passed = executed.count(PASSED)
        summaries.append(
            FlakinessSummary(
                test_id=test_id,
                classification=_classify(executed),
                outcomes=outcomes,
                passed=passed,
                failed=executed.count(FAILED),
                skipped=outcomes.count(SKIPPED),
                transitions=sum(1 for a, b in zip(executed, executed[1:]) if a != b),
                pass_rate=Fraction(passed, len(executed)) if executed else None,
                duration_p95=percentile_95([r.duration for r in executed_results]),
            )
        )
    return rank_for_triage(summaries)


def rank_for_triage(summaries: Sequence[FlakinessSummary]) -> list[FlakinessSummary]:
    """Order by transitions, then failures (both descending), then test id."""
    return sorted(summaries, key=lambda s: (-s.transitions, -s.failed, s.test_id))


def render_json(summaries: Sequence[FlakinessSummary]) -> str:
    counts: dict[str, int] = {}
    for summary in summaries:
        counts[summary.classification] = counts.get(summary.classification, 0) + 1
    payload = {
        "counts": counts,
        "tests": [summary.to_dict() for summary in rank_for_triage(summaries)],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(summaries: Sequence[FlakinessSummary]) -> str:
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Transitions | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, summary in enumerate(rank_for_triage(summaries), start=1):
        if summary.pass_rate is None:
            pass_rate = "n/a"
        else:
            executed = summary.passed + summary.failed
            pass_rate = f"{float(summary.pass_rate):.2%} ({summary.passed}/{executed})"
        test_id = summary.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {summary.classification} | {pass_rate} "
            f"| {summary.failed} | {summary.transitions} | {summary.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
