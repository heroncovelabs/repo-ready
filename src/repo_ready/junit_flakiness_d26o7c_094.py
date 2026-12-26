"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's JUnit XML is parsed with :mod:`xml.etree.ElementTree`.  Documents
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing (fail-closed), so no entities are ever defined or expanded.

Outcomes of a test are aggregated across runs in the order given (oldest
first).  Skipped attempts are ignored for classification; only passed and
failed attempts count as executed:

* ``stable_pass`` - every executed attempt passed.
* ``stable_fail`` - every executed attempt failed.
* ``newly_regressed`` - one or more passes followed only by failures, i.e. the
  test broke and has not recovered.
* ``flaky`` - any other mix, i.e. a failure was later followed by a pass.

Tests that were skipped in every run have no executed attempts and are left
out of the report.  Pass rates are exact :class:`fractions.Fraction` values
and the duration p95 uses the nearest-rank method over executed attempts.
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
_SKIPPED_TAGS = frozenset({"skipped"})
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_P95 = Fraction(95, 100)


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` attempt from a single run."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcome history of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    transitions: int
    duration_p95: float

    @property
    def executed(self) -> int:
        """Number of attempts that passed or failed."""
        return self.passed + self.failed

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed attempts that passed."""
        return Fraction(self.passed, self.executed)


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; a missing value counts as zero seconds."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("testcase time must be a number") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("testcase time must be a finite, non-negative number")
    return value


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif child_tags & _SKIPPED_TAGS:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id, outcome, _parse_duration(testcase.get("time")))


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case results, in report order.

    Every ``<testcase>`` under ``<testsuites>``/``<testsuite>`` is returned,
    whatever its nesting; namespaces are ignored.  A case with a ``<failure>``
    or ``<error>`` child failed, one with a ``<skipped>`` child was skipped and
    any other case passed.  Empty input or empty suites yield no results.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, or has an invalid ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    if not xml_text.strip():
        return ()
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _classify(executed: Sequence[str]) -> str:
    """Classify a non-empty, ordered sequence of passed/failed outcomes."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; zero when there are no durations."""
    if not durations:
        return 0.0
    rank = math.ceil(_P95 * len(durations))
    return sorted(durations)[rank - 1]


def classify_runs(runs: Iterable[Sequence[CaseResult]]) -> tuple[TestFlakiness, ...]:
    """Aggregate parsed runs (oldest first) into a ranked flakiness report.

    A test appearing several times in one run (e.g. retries) contributes each
    attempt in report order.  The result is ranked by outcome transitions,
    then failure count (both descending), then test id.
    """
    attempts: dict[str, list[CaseResult]] = {}
    for run in runs:
        for result in run:
            attempts.setdefault(result.test_id, []).append(result)

    report = []
    for test_id, results in attempts.items():
        history = tuple(result.outcome for result in results)
        executed = [outcome for outcome in history if outcome != SKIPPED]
        if not executed:
            continue
        report.append(
            TestFlakiness(
                test_id=test_id,
                classification=_classify(executed),
                history=history,
                passed=executed.count(PASSED),
                failed=executed.count(FAILED),
                skipped=len(history) - len(executed),
                transitions=sum(a != b for a, b in zip(executed, executed[1:])),
                duration_p95=_p95(
                    [result.duration for result in results if result.outcome != SKIPPED]
                ),
            )
        )
    report.sort(key=lambda item: (-item.transitions, -item.failed, item.test_id))
    return tuple(report)


def classify_junit_runs(xml_runs: Iterable[str]) -> tuple[TestFlakiness, ...]:
    """Parse JUnit XML reports of ordered runs and classify their tests."""
    return classify_runs(parse_junit_xml(xml_text) for xml_text in xml_runs)


def _format_pass_rate(rate: Fraction) -> str:
    return f"{rate.numerator}/{rate.denominator}"


def render_json(report: Sequence[TestFlakiness]) -> str:
    """Render the ranked report as deterministic JSON with sorted keys."""
    payload = [
        {
            "test_id": item.test_id,
            "classification": item.classification,
            "history": list(item.history),
            "passed": item.passed,
            "failed": item.failed,
            "skipped": item.skipped,
            "executed": item.executed,
            "transitions": item.transitions,
            "pass_rate": _format_pass_rate(item.pass_rate),
            "duration_p95": item.duration_p95,
        }
        for item in report
    ]
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def render_markdown(report: Sequence[TestFlakiness]) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Transitions | Failed | Pass rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, item in enumerate(report, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(item.test_id)} | {item.classification} "
            f"| {item.transitions} | {item.failed} "
            f"| {_format_pass_rate(item.pass_rate)} | {item.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
