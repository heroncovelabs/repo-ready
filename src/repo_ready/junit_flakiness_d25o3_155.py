"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing, so entities are never defined or expanded (fail-closed).

Runs are given oldest first.  Skipped executions are ignored for
classification; a test is classified from its executed (passed/failed)
outcomes in run order:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures.

Tests that were skipped in every run are listed separately as
``skipped_only``.  Pass rates are exact :class:`fractions.Fraction` values and
the duration p95 uses the nearest-rank method over executed runs.
"""

from __future__ import annotations

import json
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

_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """One test case outcome within a single run."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "flips": self.flips,
            "pass_rate": str(self.pass_rate),
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked flakiness results for a sequence of runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]

    def summary(self) -> dict[str, int]:
        counts = dict.fromkeys(CLASSIFICATIONS, 0)
        for test in self.tests:
            counts[test.classification] += 1
        return counts

    def to_dict(self) -> dict[str, object]:
        return {
            "run_count": self.run_count,
            "summary": self.summary(),
            "tests": [test.to_dict() for test in self.tests],
            "skipped_only": list(self.skipped_only),
        }


def parse_junit_xml(document: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML report into case results in document order."""
    if isinstance(document, bytes):
        # Decode strictly so the declaration check sees exactly what is parsed.
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from None
    if _FORBIDDEN_DECLARATION_RE.search(document):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError(f"invalid JUnit XML: {exc}") from None
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    return [_parse_case(case) for case in root.iter("testcase")]


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name")
    if not name:
        raise JUnitParseError("testcase is missing a name")
    classname = case.get("classname")
    test_id = f"{classname}.{name}" if classname else name

    raw_time = case.get("time", "0")
    try:
        duration = float(raw_time)
    except ValueError:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from None
    if not duration >= 0 or duration == float("inf"):
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")

    child_tags = {child.tag for child in case}
    if child_tags & {"failure", "error"}:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id, outcome, duration)


def aggregate_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate per-run case results (oldest run first) into a report.

    A test reported more than once in the same run keeps its most severe
    outcome (failed over passed over skipped) and longest duration.
    """
    history: dict[str, list[CaseResult]] = {}
    for run in runs:
        merged: dict[str, CaseResult] = {}
        for case in run:
            previous = merged.get(case.test_id)
            if previous is None:
                merged[case.test_id] = case
            else:
                outcome = max(previous.outcome, case.outcome, key=_OUTCOME_SEVERITY.__getitem__)
                duration = max(previous.duration, case.duration)
                merged[case.test_id] = CaseResult(case.test_id, outcome, duration)
        for test_id, case in merged.items():
            history.setdefault(test_id, []).append(case)

    tests = []
    skipped_only = []
    for test_id, cases in history.items():
        executed = [case for case in cases if case.outcome != SKIPPED]
        if executed:
            tests.append(_summarize(test_id, executed, len(cases) - len(executed)))
        else:
            skipped_only.append(test_id)

    tests.sort(key=lambda t: (-t.flips, -t.failures, t.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(sorted(skipped_only)))


def analyze_junit_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest run first) and aggregate them."""
    return aggregate_runs([parse_junit_xml(document) for document in documents])


def _summarize(test_id: str, executed: list[CaseResult], skips: int) -> TestFlakiness:
    outcomes = [case.outcome for case in executed]
    passes = outcomes.count(PASSED)
    failures = len(outcomes) - passes
    flips = sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after)
    return TestFlakiness(
        test_id=test_id,
        classification=_classify(outcomes, passes, failures, flips),
        passes=passes,
        failures=failures,
        skips=skips,
        flips=flips,
        pass_rate=Fraction(passes, len(outcomes)),
        duration_p95=_nearest_rank_p95([case.duration for case in executed]),
    )


def _classify(outcomes: list[str], passes: int, failures: int, flips: int) -> str:
    if failures == 0:
        return STABLE_PASS
    if passes == 0:
        return STABLE_FAIL
    if flips == 1 and outcomes[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _nearest_rank_p95(durations: list[float]) -> float:
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in exact integer math
    return ordered[rank - 1]


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranked order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        percent = f"{float(test.pass_rate) * 100:.2f}%"
        lines.append(
            f"| {rank} | `{_escape_cell(test.test_id)}` | {test.classification} "
            f"| {test.pass_rate} ({percent}) | {test.failures} | {test.flips} "
            f"| {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"


def _escape_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("`", "'").replace("\n", " ")
