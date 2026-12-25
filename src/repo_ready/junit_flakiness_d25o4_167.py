"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` turns one JUnit XML report (a ``<testsuites>`` or a single
``<testsuite>`` root) into a mapping of test id to outcome. Documents carrying
a DOCTYPE or ENTITY declaration are rejected before ElementTree sees them, so
entity-expansion payloads fail closed.

``classify_runs`` aggregates parsed reports from CI runs ordered oldest first.
Only executed runs (passed or failed) count; skips are tallied but ignored for
classification. Each test gets one class:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures up to the
  latest executed run;
- ``flaky``: any other mix of passes and failures.

Tests skipped in every run have no executed outcome and are listed separately.
``render_json`` and ``render_markdown`` emit byte-for-byte deterministic triage
output ranked by flakiness (outcome flips), then failure count, then test id.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from xml.parsers import expat

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

# Within a single run, a duplicated test id keeps its most severe outcome.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is malformed or unsafe."""


@dataclass(frozen=True)
class TestOutcome:
    test_id: str
    outcome: str
    duration_s: float


@dataclass(frozen=True)
class TestSummary:
    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    duration_p95_s: float

    @property
    def executed(self) -> int:
        return self.passes + self.failures


@dataclass(frozen=True)
class FlakinessReport:
    run_count: int
    tests: tuple[TestSummary, ...]
    skipped_only: tuple[str, ...]


def _reject_declarations(source: str | bytes) -> None:
    def refuse(*_args: object) -> None:
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")

    scanner = expat.ParserCreate()
    scanner.StartDoctypeDeclHandler = refuse
    scanner.EntityDeclHandler = refuse
    try:
        scanner.Parse(source, True)
    except expat.ExpatError as exc:
        raise JUnitParseError(f"malformed XML: {exc}") from exc


def _parse_duration(raw: str | None, test_id: str) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}") from exc
    if not math.isfinite(value) or value < 0:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}")
    return value


def _case_outcome(case: ET.Element) -> str:
    if case.find("failure") is not None or case.find("error") is not None:
        return FAILED
    if case.find("skipped") is not None:
        return SKIPPED
    return PASSED


def parse_junit_xml(source: str | bytes) -> dict[str, TestOutcome]:
    """Parse one JUnit XML report into ``{test_id: TestOutcome}``."""
    _reject_declarations(source)
    try:
        root = ET.fromstring(source)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, TestOutcome] = {}
    for case in root.iter("testcase"):
        name = case.get("name")
        if not name:
            raise JUnitParseError("testcase without a name")
        classname = case.get("classname")
        test_id = f"{classname}::{name}" if classname else name
        current = TestOutcome(
            test_id, _case_outcome(case), _parse_duration(case.get("time"), test_id)
        )
        previous = results.get(test_id)
        if previous is None or _SEVERITY[current.outcome] >= _SEVERITY[previous.outcome]:
            results[test_id] = current
    return results


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; 0.0 when there are no durations."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def _classify(sequence: Sequence[str]) -> str:
    if FAILED not in sequence:
        return STABLE_PASS
    if PASSED not in sequence:
        return STABLE_FAIL
    first_failure = sequence.index(FAILED)
    if all(outcome == FAILED for outcome in sequence[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _rank_key(summary: TestSummary) -> tuple[int, int, str]:
    return (-summary.flips, -summary.failures, summary.test_id)


def classify_runs(runs: Sequence[Mapping[str, TestOutcome]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked flakiness report."""
    test_ids = sorted({test_id for run in runs for test_id in run})
    summaries: list[TestSummary] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        observed = [run[test_id] for run in runs if test_id in run]
        executed = [result for result in observed if result.outcome != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        sequence = [result.outcome for result in executed]
        passes = sequence.count(PASSED)
        summaries.append(
            TestSummary(
                test_id=test_id,
                classification=_classify(sequence),
                passes=passes,
                failures=sequence.count(FAILED),
                skips=len(observed) - len(executed),
                flips=sum(1 for a, b in zip(sequence, sequence[1:]) if a != b),
                pass_rate=Fraction(passes, len(sequence)),
                duration_p95_s=_p95([result.duration_s for result in executed]),
            )
        )
    summaries.sort(key=_rank_key)
    return FlakinessReport(len(runs), tuple(summaries), tuple(skipped_only))


def _class_counts(report: FlakinessReport) -> dict[str, int]:
    counts = dict.fromkeys((STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED), 0)
    for summary in report.tests:
        counts[summary.classification] += 1
    return counts


def render_json(report: FlakinessReport) -> str:
    """Render the report as sorted, indented JSON (pass rates as exact "passes/executed")."""
    payload = {
        "run_count": report.run_count,
        "summary": _class_counts(report),
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "test_id": summary.test_id,
                "classification": summary.classification,
                "passes": summary.passes,
                "failures": summary.failures,
                "skips": summary.skips,
                "flips": summary.flips,
                "pass_rate": f"{summary.passes}/{summary.executed}",
                "duration_p95_s": round(summary.duration_p95_s, 6),
            }
            for rank, summary in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        "| Rank | Test | Class | Flips | Failures | Pass rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, summary in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(summary.test_id)} | {summary.classification} "
            f"| {summary.flips} | {summary.failures} "
            f"| {float(summary.pass_rate) * 100:.2f}% ({summary.passes}/{summary.executed}) "
            f"| {summary.duration_p95_s:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    return "\n".join(lines) + "\n"
