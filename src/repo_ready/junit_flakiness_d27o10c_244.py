"""Classify flaky tests from JUnit XML reports collected over ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing (fail-closed), so no internal or external entities are ever defined
or expanded.  Failure messages and captured output are dropped.

Runs are given oldest first.  For every test the executed (passed or failed)
outcomes are aggregated in run order; skipped outcomes are counted but never
affect the classification, pass rate or duration percentile:

* ``stable_pass`` -- every executed outcome passed.
* ``stable_fail`` -- every executed outcome failed.
* ``newly_regressed`` -- the test passed, then failed in every later run
  (exactly one pass-to-fail transition with failures at the end).
* ``flaky`` -- any other mix of passes and failures.

Tests that were only ever skipped have no executed outcome and are listed
separately instead of being classified.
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

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one ``<testcase>`` in one run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    transitions: int
    duration_p95: float

    @property
    def executed(self) -> int:
        """Number of outcomes that passed or failed."""
        return self.passed + self.failed

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed outcomes that passed."""
        return Fraction(self.passed, self.executed)


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results plus the tests that were only ever skipped."""

    runs: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; a missing value counts as zero."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("invalid testcase time attribute")
    return duration


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case results in report order.

    The root must be ``<testsuites>`` or ``<testsuite>``; suites without test
    cases yield an empty tuple.  A case with a ``<failure>`` or ``<error>``
    child failed, one with a ``<skipped>`` child was skipped, any other case
    passed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document is empty, declares a DOCTYPE or ENTITY,
            is not well-formed, has an unexpected root or an invalid ``time``.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if not xml_text.strip():
        raise ValueError("empty JUnit XML report")
    if _DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> tuple[str, int]:
    """Return the classification and transition count of executed outcomes."""
    transitions = sum(
        1 for before, after in zip(outcomes, outcomes[1:]) if before != after
    )
    if transitions == 0:
        return (STABLE_PASS if outcomes[0] == PASSED else STABLE_FAIL), 0
    if transitions == 1 and outcomes[-1] == FAILED:
        return NEWLY_REGRESSED, 1
    return FLAKY, transitions


def _rank_key(test: TestFlakiness) -> tuple[int, int, str]:
    return (-test.transitions, -test.failed, test.identifier)


def classify_runs(runs: Sequence[Iterable[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked flakiness report.

    Tests are ranked by transition count (flakiness), then failure count,
    both descending, then identifier.  A test missing from a run simply has
    no outcome for that run.
    """
    history: dict[str, list[CaseResult]] = {}
    for run in runs:
        for case in run:
            history.setdefault(case.identifier, []).append(case)

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier, cases in history.items():
        executed = [case for case in cases if case.status != SKIPPED]
        if not executed:
            skipped_only.append(identifier)
            continue
        outcomes = [case.status for case in executed]
        classification, transitions = _classify(outcomes)
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=classification,
                passed=outcomes.count(PASSED),
                failed=outcomes.count(FAILED),
                skipped=len(cases) - len(executed),
                transitions=transitions,
                duration_p95=_p95([case.duration for case in executed]),
            )
        )
    return FlakinessReport(
        runs=len(runs),
        tests=tuple(sorted(tests, key=_rank_key)),
        skipped_only=tuple(sorted(skipped_only)),
    )


def analyze_junit_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports from ordered CI runs and classify every test."""
    return classify_runs([parse_junit_run(text) for text in xml_texts])


def _test_dict(test: TestFlakiness) -> dict[str, object]:
    return {
        "classification": test.classification,
        "duration_p95": test.duration_p95,
        "executed": test.executed,
        "failed": test.failed,
        "identifier": test.identifier,
        "pass_rate": str(test.pass_rate),
        "passed": test.passed,
        "skipped": test.skipped,
        "transitions": test.transitions,
    }


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON.

    ``pass_rate`` is the exact reduced fraction, e.g. ``"2/3"`` or ``"1"``.
    """
    payload = {
        "runs": report.runs,
        "skipped_only": list(report.skipped_only),
        "tests": [_test_dict(test) for test in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.runs} runs)",
        "",
        "| Test | Classification | Pass rate | Passed | Failed | Skipped "
        "| Transitions | p95 duration (s) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for test in report.tests:
        rate = test.pass_rate
        lines.append(
            f"| {_md_cell(test.identifier)} | {test.classification} "
            f"| {rate} ({float(rate) * 100:.2f}%) | {test.passed} | {test.failed} "
            f"| {test.skipped} | {test.transitions} | {test.duration_p95:.3f} |"
        )
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- {_md_cell(name)}" for name in report.skipped_only)
    return "\n".join(lines) + "\n"
