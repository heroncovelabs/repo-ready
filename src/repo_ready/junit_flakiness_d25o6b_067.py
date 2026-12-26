"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>``) parsed with :mod:`xml.etree.ElementTree`.  Documents that
contain a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing, so no entity is ever defined or expanded (fail-closed).

Runs are given oldest first.  For every test the executed (non-skipped)
outcomes are compared in run order and the test is classified as:

* ``stable_pass`` - every executed run passed;
* ``stable_fail`` - every executed run failed;
* ``newly_regressed`` - one or more passes followed only by failures;
* ``flaky`` - any other mix of passes and failures;
* ``skipped`` - never executed (skipped or absent in every run).

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method over executed runs.  Reports are ranked by flip
count (pass/fail transitions), then failure count, then test identifier, so
the JSON and Markdown renderings are fully deterministic.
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
NEVER_RUN = "skipped"

CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS, NEVER_RUN)

_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
# When a test case appears several times in one run, the worst outcome wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class UnsafeJUnitXMLError(ValueError):
    """Raised when a JUnit document carries a DOCTYPE or ENTITY declaration."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction | None
    duration_p95: float | None
    history: tuple[str | None, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable mapping; the pass rate is a fraction string."""
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "flips": self.flips,
            "pass_rate": None if self.pass_rate is None else str(self.pass_rate),
            "duration_p95": self.duration_p95,
            "history": list(self.history),
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test flakiness for a sequence of runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]

    def counts(self) -> dict[str, int]:
        """Number of tests per classification, including empty categories."""
        totals = dict.fromkeys(CLASSIFICATIONS, 0)
        for test in self.tests:
            totals[test.classification] += 1
        return totals


def _parse_duration(raw: str | None, test_id: str) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid time for test case {test_id!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid time for test case {test_id!r}")
    return value


def _case_outcome(case: ET.Element) -> str:
    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        return FAILED
    if SKIPPED in child_tags:
        return SKIPPED
    return PASSED


def parse_junit_xml(document: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into case results in document order.

    Raises :class:`UnsafeJUnitXMLError` for DOCTYPE/ENTITY payloads and
    :class:`ValueError` for malformed or non-JUnit documents.
    """
    if isinstance(document, bytes):
        try:
            text = document.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("JUnit XML must be UTF-8 encoded") from None
    else:
        text = document
    if _FORBIDDEN_DECLARATION_RE.search(text):
        raise UnsafeJUnitXMLError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in {"testsuites", "testsuite"}:
        raise ValueError(f"unexpected JUnit root element {root.tag!r}")

    results = []
    for case in root.iter("testcase"):
        name = case.get("name")
        if not name:
            raise ValueError("test case without a name")
        classname = case.get("classname")
        test_id = f"{classname}.{name}" if classname else name
        results.append(
            CaseResult(
                test_id=test_id,
                outcome=_case_outcome(case),
                duration=_parse_duration(case.get("time"), test_id),
            )
        )
    return tuple(results)


def _merge_run(cases: Iterable[CaseResult]) -> dict[str, CaseResult]:
    """Collapse repeated test ids within one run to their worst outcome."""
    merged: dict[str, CaseResult] = {}
    for case in cases:
        previous = merged.get(case.test_id)
        if previous is None:
            merged[case.test_id] = case
            continue
        worst = max(previous.outcome, case.outcome, key=_OUTCOME_SEVERITY.__getitem__)
        merged[case.test_id] = CaseResult(
            case.test_id, worst, max(previous.duration, case.duration)
        )
    return merged


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` without samples."""
    if not durations:
        return None
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    if not executed:
        return NEVER_RUN
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Sequence[Iterable[CaseResult]]) -> FlakinessReport:
    """Aggregate ordered runs (oldest first) into a ranked flakiness report."""
    merged_runs = [_merge_run(run) for run in runs]
    test_ids = sorted({test_id for run in merged_runs for test_id in run})

    tests = []
    for test_id in test_ids:
        cases = [run.get(test_id) for run in merged_runs]
        history = tuple(None if case is None else case.outcome for case in cases)
        executed_cases = [
            case for case in cases if case is not None and case.outcome != SKIPPED
        ]
        executed = [case.outcome for case in executed_cases]
        passed = executed.count(PASSED)
        tests.append(
            TestFlakiness(
                test_id=test_id,
                classification=_classify(executed),
                passed=passed,
                failed=executed.count(FAILED),
                skipped=history.count(SKIPPED),
                flips=sum(1 for a, b in zip(executed, executed[1:]) if a != b),
                pass_rate=Fraction(passed, len(executed)) if executed else None,
                duration_p95=_p95([case.duration for case in executed_cases]),
                history=history,
            )
        )
    tests.sort(key=lambda t: (-t.flips, -t.failed, t.test_id))
    return FlakinessReport(run_count=len(merged_runs), tests=tuple(tests))


def analyze_junit_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML documents (oldest run first) and classify their tests."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "summary": report.counts(),
        "tests": [test.to_dict() for test in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _markdown_cell(value: str) -> str:
    return value.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a ranked Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Passed | Failed "
        "| Skipped | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        pass_rate = "n/a" if test.pass_rate is None else str(test.pass_rate)
        p95 = "n/a" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_markdown_cell(test.test_id)} | {test.classification} "
            f"| {pass_rate} | {test.passed} | {test.failed} | {test.skipped} "
            f"| {test.flips} | {p95} |"
        )
    if not report.tests:
        lines.append("")
        lines.append("_No test cases found._")
    return "\n".join(lines) + "\n"
