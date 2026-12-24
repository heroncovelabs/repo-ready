"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_xml`` turns one JUnit XML document (a ``<testsuites>`` or a
single ``<testsuite>`` root) into per-test results.  Parsing uses
:mod:`xml.etree.ElementTree`; any document containing ``<!DOCTYPE`` or
``<!ENTITY`` markup is rejected before it reaches the parser, so no entity is
ever defined or expanded.  Undecodable or malformed input is rejected too.

``analyze_runs`` aggregates the results of runs given oldest first.  Skipped
and absent tests do not count as executions.  Over the executed outcomes:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

Tests that were never executed are listed under ``skipped_only``.  Pass rates
are exact fractions, the duration p95 uses the nearest-rank method, and the
flakiness score is the share of consecutive executions whose outcome flipped.
``render_json`` and ``render_markdown`` emit the report deterministically,
ranked by flakiness, then failure count, then test id.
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
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_UNSAFE_MARKUP_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
# Within one run a test reported several times keeps its worst outcome.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is malformed or unsafe to parse."""


@dataclass(frozen=True)
class CaseResult:
    """One test case outcome from one run; ``outcome`` is passed/failed/skipped."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated history of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: str
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "failures": self.failures,
            "flakiness": str(self.flakiness),
            "history": self.history,
            "pass_rate": str(self.pass_rate),
            "passes": self.passes,
            "skips": self.skips,
            "test_id": self.test_id,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test statistics plus tests that never executed."""

    run_count: int
    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        summary = {name: 0 for name in CLASSIFICATIONS}
        for stats in self.tests:
            summary[stats.classification] += 1
        return {
            "run_count": self.run_count,
            "skipped_only": list(self.skipped_only),
            "summary": summary,
            "tests": [stats.to_dict() for stats in self.tests],
        }


def parse_junit_xml(document: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML document into case results in report order."""
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    if _UNSAFE_MARKUP_RE.search(document):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    return [_parse_case(case) for case in root.iter("testcase")]


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}::{name}" if classname else name

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED

    raw_time = case.get("time", "0")
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")
    return CaseResult(test_id=test_id, outcome=outcome, duration=duration)


def analyze_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate case results of runs ordered oldest first."""
    per_run = [_collapse_run(run) for run in runs]
    test_ids = sorted({test_id for run in per_run for test_id in run})

    tests: list[TestStats] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        results = [run.get(test_id) for run in per_run]
        stats = _test_stats(test_id, results)
        if stats is None:
            skipped_only.append(test_id)
        else:
            tests.append(stats)

    tests.sort(key=lambda s: (-s.flakiness, -s.failures, s.test_id))
    return FlakinessReport(
        run_count=len(per_run), tests=tuple(tests), skipped_only=tuple(skipped_only)
    )


def analyze_documents(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML documents of runs ordered oldest first and analyze them."""
    return analyze_runs([parse_junit_xml(document) for document in documents])


def _collapse_run(run: Sequence[CaseResult]) -> dict[str, CaseResult]:
    collapsed: dict[str, CaseResult] = {}
    for case in run:
        previous = collapsed.get(case.test_id)
        if previous is None:
            collapsed[case.test_id] = case
            continue
        worst = max(previous.outcome, case.outcome, key=_OUTCOME_SEVERITY.__getitem__)
        collapsed[case.test_id] = CaseResult(
            test_id=case.test_id,
            outcome=worst,
            duration=previous.duration + case.duration,
        )
    return collapsed


def _test_stats(test_id: str, results: list[CaseResult | None]) -> TestStats | None:
    executed = [r for r in results if r is not None and r.outcome != SKIPPED]
    if not executed:
        return None
    outcomes = [r.outcome for r in executed]
    passes = outcomes.count(PASSED)
    failures = outcomes.count(FAILED)
    flips = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
    history = "".join(_HISTORY_SYMBOLS[r.outcome if r else None] for r in results)
    return TestStats(
        test_id=test_id,
        classification=_classify(outcomes, flips),
        history=history,
        passes=passes,
        failures=failures,
        skips=sum(1 for r in results if r is not None and r.outcome == SKIPPED),
        pass_rate=Fraction(passes, len(outcomes)),
        flakiness=Fraction(flips, len(outcomes) - 1) if len(outcomes) > 1 else Fraction(0),
        duration_p95=_p95([r.duration for r in executed]),
    )


def _classify(outcomes: list[str], flips: int) -> str:
    if flips == 0:
        return STABLE_PASS if outcomes[0] == PASSED else STABLE_FAIL
    if flips == 1 and outcomes[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile: the ceil(0.95 * n)-th smallest value."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Flakiness | Failures | Pass rate"
        " | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(stats.test_id)}` | {stats.classification}"
            f" | {float(stats.flakiness):.2f} | {stats.failures}"
            f" | {float(stats.pass_rate) * 100:.2f}% | {stats.duration_p95:.3f}"
            f" | `{stats.history}` |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_only]
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
