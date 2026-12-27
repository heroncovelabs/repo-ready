"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree`.  Any document
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing (fail-closed), so no entities are ever defined or expanded.

Runs are aggregated in the order given (oldest first).  Skipped outcomes, and
runs in which a test does not appear, are not counted as executions.  From the
executed outcomes each test is classified as:

* ``stable_pass`` - every execution passed;
* ``stable_fail`` - every execution failed;
* ``newly_regressed`` - one or more passes followed only by failures, i.e. the
  test broke once and has stayed broken up to the latest run;
* ``flaky`` - any other mix of passes and failures.

Tests that were never executed (skipped in every run) are left out of the
report.  Pass rates are exact :class:`fractions.Fraction` values and the
duration p95 uses the nearest-rank method over executed runs.  Reports are
ranked by flip count (pass/fail transitions between consecutive executions),
then failure count, then test identifier.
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

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_STATUS_PRECEDENCE = {SKIPPED: 0, PASSED: 1, FAILED: 2}


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one ``<testcase>`` in a single run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcome history of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passes: int
    failures: int
    skipped: int
    flips: int
    duration_p95: float

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passes + self.failures

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed runs that passed."""
        return Fraction(self.passes, self.executed)


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; missing means zero, invalid is an error."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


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
    """Parse one JUnit XML report into its test case results, in report order.

    The root element must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected and XML namespaces are ignored.  A case with a
    ``<failure>`` or ``<error>`` child failed, one with a ``<skipped>`` child
    was skipped, and any other case passed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has an unexpected root, or carries an invalid
            ``time`` attribute.  Messages never include document content.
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


def _merge_run(cases: Sequence[CaseResult]) -> dict[str, CaseResult]:
    """Collapse repeated cases within one run: failure beats pass beats skip."""
    merged: dict[str, CaseResult] = {}
    for case in cases:
        previous = merged.get(case.identifier)
        if previous is None or (
            _STATUS_PRECEDENCE[case.status] > _STATUS_PRECEDENCE[previous.status]
        ):
            merged[case.identifier] = case
    return merged


def _classify(statuses: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed (pass/fail) outcomes."""
    if FAILED not in statuses:
        return STABLE_PASS
    if PASSED not in statuses:
        return STABLE_FAIL
    first_failure = statuses.index(FAILED)
    if first_failure > 0 and PASSED not in statuses[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> list[TestFlakiness]:
    """Aggregate ordered runs (oldest first) into a ranked flakiness report.

    The result is sorted by flips (descending), failures (descending) and
    identifier, so identical input always yields identical output.
    """
    merged_runs = [_merge_run(run) for run in runs]
    identifiers = sorted({ident for run in merged_runs for ident in run})

    report: list[TestFlakiness] = []
    for identifier in identifiers:
        history = [run[identifier] for run in merged_runs if identifier in run]
        executed = [case for case in history if case.status != SKIPPED]
        if not executed:
            continue
        statuses = [case.status for case in executed]
        report.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(statuses),
                passes=statuses.count(PASSED),
                failures=statuses.count(FAILED),
                skipped=len(history) - len(executed),
                flips=sum(a != b for a, b in zip(statuses, statuses[1:])),
                duration_p95=_p95([case.duration for case in executed]),
            )
        )
    report.sort(key=lambda item: (-item.flips, -item.failures, item.identifier))
    return report


def analyze_reports(xml_reports: Sequence[str]) -> list[TestFlakiness]:
    """Parse ordered JUnit XML reports and classify their tests."""
    return classify_runs([parse_junit_run(text) for text in xml_reports])


def render_json(report: Sequence[TestFlakiness]) -> str:
    """Render the ranked report as deterministic JSON with sorted keys.

    ``pass_rate`` is the exact fraction ``"passes/executed"``.
    """
    tests = [
        {
            "rank": rank,
            "test": item.identifier,
            "classification": item.classification,
            "passes": item.passes,
            "failures": item.failures,
            "skipped": item.skipped,
            "executed": item.executed,
            "flips": item.flips,
            "pass_rate": f"{item.passes}/{item.executed}",
            "duration_p95": item.duration_p95,
        }
        for rank, item in enumerate(report, start=1)
    ]
    return json.dumps({"tests": tests}, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    """Make text safe inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: Sequence[TestFlakiness]) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flips | Skipped | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, item in enumerate(report, start=1):
        percent = float(item.pass_rate * 100)
        lines.append(
            f"| {rank} | {_escape_cell(item.identifier)} | {item.classification} "
            f"| {item.passes}/{item.executed} ({percent:.2f}%) | {item.failures} "
            f"| {item.flips} | {item.skipped} | {item.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
