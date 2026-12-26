"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Documents that
contain a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing (fail-closed), so no entity is ever defined or expanded.

Runs are supplied oldest first.  For every test the executed outcomes
(passed or failed; skipped and absent runs are ignored) are classified as:

* ``stable_pass`` - every executed run passed;
* ``stable_fail`` - every executed run failed;
* ``newly_regressed`` - one or more passes followed only by failures, i.e. a
  single pass-to-fail transition that is still failing in the latest run;
* ``flaky`` - any other mix of passes and failures.

Pass rates are exact :class:`fractions.Fraction` values and duration p95 uses
the nearest-rank method over executed runs.  Tests that never executed are
listed separately as ``skipped_only``.  Reports are ranked by flakiness (the
number of outcome transitions), then failure count, then test identifier.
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
ABSENT = "absent"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
# Severity used when the same test id appears more than once in one run.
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
class RunResult:
    """All test case outcomes of one CI run, sorted by test id."""

    run_id: str
    cases: tuple[CaseResult, ...]


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked flakiness results for an ordered sequence of runs."""

    run_ids: tuple[str, ...]
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(source: str | bytes, run_id: str) -> RunResult:
    """Parse one JUnit XML report into a :class:`RunResult`."""
    if isinstance(source, bytes):
        try:
            source = source.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECL_RE.search(source):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(source)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in _ROOT_TAGS:
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    cases: dict[str, CaseResult] = {}
    for element in root.iter("testcase"):
        case = _parse_case(element)
        previous = cases.get(case.test_id)
        if previous is None or (
            _OUTCOME_SEVERITY[case.outcome] > _OUTCOME_SEVERITY[previous.outcome]
        ):
            cases[case.test_id] = case
    return RunResult(run_id=run_id, cases=tuple(cases[key] for key in sorted(cases)))


def _parse_case(element: ET.Element) -> CaseResult:
    name = element.get("name")
    if not name:
        raise JUnitParseError("testcase is missing a name attribute")
    classname = element.get("classname")
    test_id = f"{classname}.{name}" if classname else name

    raw_time = element.get("time", "0")
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time for {test_id}: {raw_time!r}") from exc
    if not duration >= 0 or duration == float("inf"):
        raise JUnitParseError(f"invalid time for {test_id}: {raw_time!r}")

    child_tags = {child.tag for child in element}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id=test_id, outcome=outcome, duration=duration)


def classify_runs(runs: Sequence[RunResult]) -> FlakinessReport:
    """Aggregate ordered runs (oldest first) into a ranked report."""
    run_ids = tuple(run.run_id for run in runs)
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("run ids must be unique")

    by_run = [{case.test_id: case for case in run.cases} for run in runs]
    test_ids = sorted({test_id for cases in by_run for test_id in cases})

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        entry = _aggregate(test_id, [cases.get(test_id) for cases in by_run])
        if entry is None:
            skipped_only.append(test_id)
        else:
            tests.append(entry)
    tests.sort(key=lambda t: (-t.flips, -t.failures, t.test_id))
    return FlakinessReport(
        run_ids=run_ids, tests=tuple(tests), skipped_only=tuple(skipped_only)
    )


def _aggregate(
    test_id: str, per_run: list[CaseResult | None]
) -> TestFlakiness | None:
    history = tuple(case.outcome if case else ABSENT for case in per_run)
    executed = [case for case in per_run if case and case.outcome != SKIPPED]
    if not executed:
        return None

    outcomes = [case.outcome for case in executed]
    passes = outcomes.count(PASSED)
    failures = outcomes.count(FAILED)
    flips = sum(1 for prev, cur in zip(outcomes, outcomes[1:]) if prev != cur)
    return TestFlakiness(
        test_id=test_id,
        classification=_classify(outcomes, flips),
        history=history,
        passes=passes,
        failures=failures,
        skips=history.count(SKIPPED),
        flips=flips,
        pass_rate=Fraction(passes, len(executed)),
        duration_p95=_p95([case.duration for case in executed]),
    )


def _classify(outcomes: list[str], flips: int) -> str:
    if flips == 0:
        return STABLE_PASS if outcomes[0] == PASSED else STABLE_FAIL
    if flips == 1 and outcomes[0] == PASSED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile: the ceil(0.95 * n)-th smallest value."""
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)
    return ordered[rank - 1]


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-serialisable view of ``report``."""
    summary = {
        name: 0 for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
    }
    for test in report.tests:
        summary[test.classification] += 1
    return {
        "runs": list(report.run_ids),
        "summary": summary,
        "tests": [
            {
                "rank": rank,
                "test_id": test.test_id,
                "classification": test.classification,
                "history": list(test.history),
                "passes": test.passes,
                "failures": test.failures,
                "skips": test.skips,
                "flips": test.flips,
                "pass_rate": _format_fraction(test.pass_rate),
                "duration_p95": test.duration_p95,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
        "skipped_only": list(report.skipped_only),
    }


def render_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic, key-sorted JSON."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table."""
    lines = ["# Flaky test triage", "", f"Runs analysed: {len(report.run_ids)}", ""]
    if report.tests:
        lines.append(
            "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |"
        )
        lines.append("| ---: | --- | --- | ---: | ---: | ---: | ---: |")
        for rank, test in enumerate(report.tests, start=1):
            lines.append(
                f"| {rank} | {_escape_cell(test.test_id)} | {test.classification} "
                f"| {_format_fraction(test.pass_rate)} | {test.failures} "
                f"| {test.flips} | {test.duration_p95:.3f} |"
            )
    else:
        lines.append("_No executed tests._")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- {_escape_cell(test_id)}" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"


def _format_fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")
