"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before it
reaches the parser, and byte input must be valid UTF-8, so no entities are
ever defined or expanded (fail-closed).

Runs are given oldest first.  For every test the executed (non-skipped)
outcomes are aggregated in run order and classified as:

* ``stable_pass`` - every executed run passed;
* ``stable_fail`` - every executed run failed;
* ``newly_regressed`` - one or more passes followed only by failures;
* ``flaky`` - any other mix of passes and failures.

Tests that were skipped in every run they appeared in have no executed
outcome and are reported separately as ``skipped_only``.

Pass rates and flip rates are exact :class:`fractions.Fraction` values and the
duration p95 uses the nearest-rank method, so results are fully deterministic.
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

_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
# Within one run a duplicated test id keeps its worst outcome.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit report is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated history of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "history": list(self.history),
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "pass_rate": float(self.pass_rate),
            "pass_rate_exact": str(self.pass_rate),
            "flip_rate": float(self.flip_rate),
            "flip_rate_exact": str(self.flip_rate),
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked test statistics plus tests that never executed."""

    run_count: int
    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "run_count": self.run_count,
            "tests": [stats.to_dict() for stats in self.tests],
            "skipped_only": list(self.skipped_only),
        }


def parse_junit_xml(document: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML report into per-test results, in report order."""
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit report must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECL_RE.search(document):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in _ROOT_TAGS:
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    return [_parse_case(case) for case in root.iter("testcase")]


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name")
    if not name:
        raise JUnitParseError("testcase without a name attribute")
    classname = case.get("classname")
    test_id = f"{classname}.{name}" if classname else name

    raw_time = case.get("time", "0") or "0"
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


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate results of runs ordered oldest first into a ranked report."""
    histories: dict[str, list[CaseResult]] = {}
    for run in runs:
        per_run: dict[str, CaseResult] = {}
        for result in run:
            previous = per_run.get(result.test_id)
            if previous is None or (
                _OUTCOME_SEVERITY[result.outcome]
                > _OUTCOME_SEVERITY[previous.outcome]
            ):
                per_run[result.test_id] = result
        for test_id, result in per_run.items():
            histories.setdefault(test_id, []).append(result)

    tests = []
    skipped_only = []
    for test_id, results in histories.items():
        stats = _aggregate(test_id, results)
        if stats is None:
            skipped_only.append(test_id)
        else:
            tests.append(stats)

    tests.sort(key=lambda s: (-s.flip_rate, -s.failures, s.test_id))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(tests),
        skipped_only=tuple(sorted(skipped_only)),
    )


def analyze_reports(documents: Iterable[str | bytes]) -> FlakinessReport:
    """Parse JUnit reports ordered oldest first and classify their tests."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def _aggregate(test_id: str, results: list[CaseResult]) -> TestStats | None:
    executed = [r for r in results if r.outcome != SKIPPED]
    if not executed:
        return None
    history = tuple(r.outcome for r in executed)
    passes = history.count(PASSED)
    failures = history.count(FAILED)
    flips = sum(1 for a, b in zip(history, history[1:]) if a != b)
    flip_rate = Fraction(flips, len(history) - 1) if len(history) > 1 else Fraction(0)
    return TestStats(
        test_id=test_id,
        classification=_classify(history, flips),
        history=history,
        passes=passes,
        failures=failures,
        skips=len(results) - len(executed),
        pass_rate=Fraction(passes, len(history)),
        flip_rate=flip_rate,
        duration_p95=_p95([r.duration for r in executed]),
    )


def _classify(history: tuple[str, ...], flips: int) -> str:
    if flips == 0:
        return STABLE_PASS if history[0] == PASSED else STABLE_FAIL
    if flips == 1 and history[0] == PASSED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile."""
    ordered = sorted(durations)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table, most flaky first."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flip rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(stats.test_id)}` | {stats.classification} "
            f"| {float(stats.pass_rate):.2%} ({stats.passes}/{stats.passes + stats.failures}) "
            f"| {stats.failures} | {float(stats.flip_rate):.2f} "
            f"| {stats.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
