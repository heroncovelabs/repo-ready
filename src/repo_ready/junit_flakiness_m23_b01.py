"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is one JUnit XML document (``<testsuites>`` or ``<testsuite>``
root).  Documents are parsed with :mod:`xml.etree.ElementTree`; any document
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing, so no entities are ever defined or expanded.  The check is a
case-insensitive scan of the raw text and therefore fail-closed: it also rejects documents that
merely mention those markers inside text or CDATA.

Across runs, every test is classified from its executed (passed or failed)
outcomes in run order; skipped outcomes count towards ``skipped`` only:

* ``stable_pass``: every executed outcome passed.
* ``stable_fail``: every executed outcome failed.
* ``newly_regressed``: one or more passes followed only by failures.
* ``flaky``: any other mix of passes and failures.

Tests that were never executed (absent or skipped in every run) are listed
separately as ``never_executed``.  Pass rates are exact fractions and the
duration p95 uses the nearest-rank method over executed outcomes.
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

_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
_FORBIDDEN_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# Worse outcomes win when a test appears more than once in a single run.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` outcome from a single run."""

    test_id: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcome history of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passed: int
    failed: int
    skipped: int
    transitions: int
    duration_p95: float
    history: tuple[str, ...]

    @property
    def executed(self) -> int:
        return self.passed + self.failed

    @property
    def pass_rate(self) -> Fraction:
        return Fraction(self.passed, self.executed)

    @property
    def flip_rate(self) -> Fraction:
        """Share of consecutive executed outcomes whose status changed."""
        if self.executed < 2:
            return Fraction(0)
        return Fraction(self.transitions, self.executed - 1)


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of every executed test across ``run_count`` runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    never_executed: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("testcase time attribute is not a number") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("testcase time attribute must be finite and non-negative")
    return value


def _case_result(testcase: ET.Element) -> CaseResult:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = "::".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(test_id, status, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case results, sorted by id.

    A test reported more than once in the same run keeps its worst outcome
    (failed over passed over skipped) and its longest duration.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, is not
            well-formed, has a non-JUnit root, or carries an invalid ``time``.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    merged: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        case = _case_result(element)
        previous = merged.get(case.test_id)
        if previous is not None:
            status = max(previous.status, case.status, key=_SEVERITY.__getitem__)
            case = CaseResult(case.test_id, status, max(previous.duration, case.duration))
        merged[case.test_id] = case
    return tuple(merged[test_id] for test_id in sorted(merged))


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; ``0.0`` for no samples."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(status == FAILED for status in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _rank_key(test: TestFlakiness) -> tuple[Fraction, int, str]:
    return (-test.flip_rate, -test.failed, test.test_id)


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked :class:`FlakinessReport`.

    Tests are ranked by flip rate, then failure count (both descending), then
    test id, so the most unstable tests come first.
    """
    histories: dict[str, list[CaseResult]] = {}
    for run in runs:
        for case in run:
            histories.setdefault(case.test_id, []).append(case)

    tests: list[TestFlakiness] = []
    never_executed: list[str] = []
    for test_id in sorted(histories):
        cases = histories[test_id]
        ran = [case for case in cases if case.status != SKIPPED]
        if not ran:
            never_executed.append(test_id)
            continue
        executed = [case.status for case in ran]
        tests.append(
            TestFlakiness(
                test_id=test_id,
                classification=_classify(executed),
                passed=executed.count(PASSED),
                failed=executed.count(FAILED),
                skipped=len(cases) - len(ran),
                transitions=sum(a != b for a, b in zip(executed, executed[1:])),
                duration_p95=_p95([case.duration for case in ran]),
                history=tuple(case.status for case in cases),
            )
        )
    tests.sort(key=_rank_key)
    return FlakinessReport(len(runs), tuple(tests), tuple(never_executed))


def analyze_junit_runs(xml_runs: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest run first) and classify their tests."""
    return classify_runs([parse_junit_run(text) for text in xml_runs])


def report_to_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic JSON with sorted keys."""
    payload = {
        "never_executed": list(report.never_executed),
        "run_count": report.run_count,
        "tests": [
            {
                "rank": rank,
                "test_id": test.test_id,
                "classification": test.classification,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": f"{test.passed}/{test.executed}",
                "transitions": test.transitions,
                "duration_p95": test.duration_p95,
                "history": list(test.history),
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table in ranked order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failed | Skipped | Transitions | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_md_cell(test.test_id)}` | {test.classification} "
            f"| {test.passed}/{test.executed} | {test.failed} | {test.skipped} "
            f"| {test.transitions} | {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.never_executed:
        names = ", ".join(f"`{_md_cell(test_id)}`" for test_id in report.never_executed)
        lines += ["", f"Never executed: {names}"]
    return "\n".join(lines) + "\n"
