"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is one JUnit XML document (``<testsuites>`` or ``<testsuite>`` root),
parsed with :mod:`xml.etree.ElementTree`.  Documents containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected before
parsing, fail-closed, so no entity is ever defined or expanded.

Runs are given oldest first.  For every test the executed (non-skipped)
outcomes are aggregated across runs and the test is classified as:

* ``stable_pass``: every executed outcome passed;
* ``stable_fail``: every executed outcome failed;
* ``newly_regressed``: it passed in every executed run up to some point and
  failed in every executed run since, including the latest;
* ``flaky``: any other mix of passes and failures;
* ``skipped``: it was never executed (only skipped) in any run.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method over the durations of executed outcomes.
Reports are ranked by flakiness (number of pass/fail flips between
consecutive executed runs), then failure count, then test identifier.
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

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# Worst outcome wins when a test appears more than once in a single run.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_CODES = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: tuple[str | None, ...]
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction | None
    duration_p95: float | None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view; the pass rate is ``"n/d"``."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "history": "".join(_HISTORY_CODES[status] for status in self.history),
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "flips": self.flips,
            "pass_rate": _format_fraction(self.pass_rate),
            "duration_p95": self.duration_p95,
        }


def _format_fraction(value: Fraction | None) -> str | None:
    if value is None:
        return None
    return f"{value.numerator}/{value.denominator}"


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
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case results, in report order.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has a root other than ``<testsuites>`` or
            ``<testsuite>``, or carries an invalid ``time`` attribute.  The
            message never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECL_RE.search(xml_text):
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


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` for no samples."""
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


def _aggregate(
    identifier: str, results: Sequence[CaseResult | None]
) -> TestFlakiness:
    history = tuple(None if result is None else result.status for result in results)
    executed_results = [
        result for result in results if result is not None and result.status != SKIPPED
    ]
    executed = [result.status for result in executed_results]
    passed = executed.count(PASSED)
    failed = executed.count(FAILED)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(executed),
        history=history,
        passed=passed,
        failed=failed,
        skipped=history.count(SKIPPED),
        flips=sum(1 for before, after in zip(executed, executed[1:]) if before != after),
        pass_rate=Fraction(passed, len(executed)) if executed else None,
        duration_p95=_p95([result.duration for result in executed_results]),
    )


def _merge(existing: CaseResult | None, new: CaseResult) -> CaseResult:
    """Combine repeated cases within one run: worst status, longest duration."""
    if existing is None:
        return new
    status = max(existing.status, new.status, key=_SEVERITY.__getitem__)
    return CaseResult(new.identifier, status, max(existing.duration, new.duration))


def _rank_key(test: TestFlakiness) -> tuple[int, int, str]:
    return (-test.flips, -test.failed, test.identifier)


def classify_runs(runs: Iterable[Sequence[CaseResult]]) -> tuple[TestFlakiness, ...]:
    """Aggregate parsed runs (oldest first) into ranked per-test results."""
    per_run: list[dict[str, CaseResult]] = []
    for run in runs:
        merged: dict[str, CaseResult] = {}
        for case in run:
            merged[case.identifier] = _merge(merged.get(case.identifier), case)
        per_run.append(merged)

    identifiers = sorted({identifier for run in per_run for identifier in run})
    tests = (
        _aggregate(identifier, [run.get(identifier) for run in per_run])
        for identifier in identifiers
    )
    return tuple(sorted(tests, key=_rank_key))


def analyze_junit_runs(xml_runs: Iterable[str]) -> tuple[TestFlakiness, ...]:
    """Parse JUnit XML reports (oldest first) and classify every test."""
    return classify_runs([parse_junit_run(xml_text) for xml_text in xml_runs])


def build_report(tests: Sequence[TestFlakiness], run_count: int) -> dict[str, object]:
    """Return the JSON-serialisable triage report for ranked ``tests``."""
    summary = {name: 0 for name in CLASSIFICATIONS}
    for test in tests:
        summary[test.classification] += 1
    return {
        "run_count": run_count,
        "summary": summary,
        "tests": [test.to_dict() for test in tests],
    }


def render_json(tests: Sequence[TestFlakiness], run_count: int) -> str:
    """Render the triage report as deterministic, key-sorted JSON."""
    return json.dumps(build_report(tests, run_count), indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(tests: Sequence[TestFlakiness], run_count: int) -> str:
    """Render the ranked triage table as Markdown."""
    lines = [
        f"# Flaky test triage ({run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(tests, start=1):
        row = test.to_dict()
        pass_rate = (
            "n/a"
            if test.pass_rate is None
            else f"{row['pass_rate']} ({float(test.pass_rate) * 100:.2f}%)"
        )
        p95 = "n/a" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_escape_cell(test.identifier)} | {test.classification} "
            f"| {pass_rate} | {test.failed} | {test.flips} | {p95} | {row['history']} |"
        )
    if not tests:
        lines.append("| - | _no tests found_ | - | - | - | - | - | - |")
    return "\n".join(lines) + "\n"
