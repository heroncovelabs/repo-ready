"""Classify flaky tests from the JUnit XML reports of several ordered CI runs.

Each run is one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>``), parsed with :mod:`xml.etree.ElementTree`.  Documents that
contain a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing, so no entity is ever defined or expanded; malformed XML is
rejected too.  Free text from the reports (failure messages, captured output)
is dropped and never echoed in errors.

Runs are given oldest first.  For every test, only runs in which it executed
(passed or failed) count towards its classification:

* ``stable_pass`` -- it never failed;
* ``stable_fail`` -- it never passed;
* ``newly_regressed`` -- it both passed and failed, and every pass precedes
  every failure (it broke and has not recovered);
* ``flaky`` -- any other mix of passes and failures.

Tests that were skipped or absent in every run are listed separately as never
executed.  Pass rates are exact fractions of executed runs and ``duration_p95``
is the nearest-rank 95th percentile of the executed runs' ``time`` values.
Reports are ranked by outcome flips (most first), then failure count (most
first), then test identifier.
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
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
# When a test appears several times in one run, the most severe outcome wins.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_CODES = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one ``<testcase>`` in a single run."""

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestStats:
    """Aggregated outcomes of one test across all runs.

    ``history`` holds the test's status in each run, oldest first, with
    ``None`` for runs that did not report it.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: tuple[str | None, ...]
    passed: int
    failed: int
    skipped: int
    flips: int
    duration_p95: float | None

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passed + self.failed

    @property
    def pass_rate(self) -> Fraction:
        """Exact fraction of executed runs that passed."""
        return Fraction(self.passed, self.executed)


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test statistics for a sequence of runs."""

    run_count: int
    tests: tuple[TestStats, ...]
    never_executed: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    """Parse a ``time`` attribute; missing or blank values yield ``None``."""
    if raw is None or not raw.strip():
        return None
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError("testcase time is not a number") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("testcase time must be a finite, non-negative number")
    return duration


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one run's JUnit XML report into case results in document order.

    Every ``<testcase>`` under the ``<testsuites>``/``<testsuite>`` root is
    returned, whatever its nesting; namespaces are ignored.  A case with a
    ``<failure>`` or ``<error>`` child failed, one with a ``<skipped>`` child
    was skipped, and any other case passed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document is empty, declares a DOCTYPE or ENTITY,
            is malformed, has another root element, or carries an invalid
            ``time``.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if not xml_text.strip():
        raise ValueError("JUnit XML report is empty")
    if _FORBIDDEN_DECLARATION_RE.search(xml_text):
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


def _classify(executed: Sequence[str]) -> str:
    """Classify a test from its executed outcomes, oldest first."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    if PASSED not in executed[executed.index(FAILED):]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile, or ``None`` when empty."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) in integers
    return ordered[rank - 1]


def aggregate_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate per-run case results (oldest run first) into a ranked report."""
    histories: dict[str, list[str | None]] = {}
    durations: dict[str, list[float | None]] = {}
    for index, run in enumerate(runs):
        for case in run:
            history = histories.setdefault(case.identifier, [None] * len(runs))
            timings = durations.setdefault(case.identifier, [None] * len(runs))
            previous = history[index]
            if previous is None or _SEVERITY[case.status] > _SEVERITY[previous]:
                history[index] = case.status
            if case.duration is not None:
                timings[index] = max(case.duration, timings[index] or 0.0)

    tests: list[TestStats] = []
    never_executed: list[str] = []
    for identifier, history in histories.items():
        executed = [status for status in history if status in (PASSED, FAILED)]
        if not executed:
            never_executed.append(identifier)
            continue
        executed_timings = [
            timing
            for status, timing in zip(history, durations[identifier])
            if status in (PASSED, FAILED) and timing is not None
        ]
        tests.append(
            TestStats(
                identifier=identifier,
                classification=_classify(executed),
                history=tuple(history),
                passed=executed.count(PASSED),
                failed=executed.count(FAILED),
                skipped=history.count(SKIPPED),
                flips=sum(a != b for a, b in zip(executed, executed[1:])),
                duration_p95=_p95(executed_timings),
            )
        )

    tests.sort(key=lambda stats: (-stats.flips, -stats.failed, stats.identifier))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(tests),
        never_executed=tuple(sorted(never_executed)),
    )


def analyze_runs(xml_runs: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports of ordered runs (oldest first) and aggregate them."""
    return aggregate_runs([parse_junit_run(xml_text) for xml_text in xml_runs])


def _history_code(history: Sequence[str | None]) -> str:
    """Render a run history as one letter per run (P, F, S, or - when absent)."""
    return "".join(_HISTORY_CODES[status] for status in history)


def _pass_rate_text(stats: TestStats) -> str:
    rate = stats.pass_rate
    return f"{rate.numerator}/{rate.denominator}"


def report_to_json(report: FlakinessReport) -> str:
    """Serialize a report as deterministic JSON with sorted keys."""
    summary = {classification: 0 for classification in CLASSIFICATIONS}
    for stats in report.tests:
        summary[stats.classification] += 1
    payload = {
        "run_count": report.run_count,
        "summary": summary,
        "never_executed": list(report.never_executed),
        "tests": [
            {
                "rank": rank,
                "identifier": stats.identifier,
                "classification": stats.classification,
                "pass_rate": _pass_rate_text(stats),
                "pass_rate_percent": round(float(stats.pass_rate * 100), 2),
                "passed": stats.passed,
                "failed": stats.failed,
                "skipped": stats.skipped,
                "flips": stats.flips,
                "duration_p95": stats.duration_p95,
                "history": _history_code(stats.history),
            }
            for rank, stats in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render a report as a Markdown triage table in ranked order."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Pass rate | Failed | Flips | p95 (s) | History |",
        "|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        p95 = "n/a" if stats.duration_p95 is None else f"{stats.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_markdown_cell(stats.identifier)} | {stats.classification}"
            f" | {_pass_rate_text(stats)} ({float(stats.pass_rate * 100):.2f}%)"
            f" | {stats.failed} | {stats.flips} | {p95}"
            f" | {_history_code(stats.history)} |"
        )
    if report.never_executed:
        names = ", ".join(_markdown_cell(name) for name in report.never_executed)
        lines.extend(["", f"Never executed: {names}"])
    return "\n".join(lines) + "\n"
