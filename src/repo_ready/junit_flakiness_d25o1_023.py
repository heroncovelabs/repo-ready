"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing (fail-closed), so no entity is ever defined or expanded.  Failure
messages and captured output are dropped so secrets printed by tests never
reach the report.

Across runs (oldest first), every test is classified from its executed
outcomes; skipped runs and runs where the test is absent are ignored:

* ``stable_pass`` -- every executed run passed.
* ``stable_fail`` -- every executed run failed.
* ``newly_regressed`` -- one or more passes followed only by failures, i.e.
  a single pass-to-fail transition ending in the latest executed run.
* ``flaky`` -- any other mix of passes and failures.

Tests that never executed (skipped or absent in every run) are omitted.
Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method over executed runs, so results are reproducible.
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
MISSING = "missing"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
# Worst status wins when a test appears more than once in one run (reruns).
_STATUS_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one ``<testcase>`` in a single run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable mapping of this result."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "history": list(self.history),
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "transitions": self.transitions,
            "pass_rate": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "duration_p95": self.duration_p95,
        }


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
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case results, in report order.

    The root may be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected and namespaces are ignored.  A case with a
    ``<failure>`` or ``<error>`` child failed, one with ``<skipped>`` was
    skipped, and any other case passed.  An empty suite yields ``()``.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the text is empty, contains a DOCTYPE or ENTITY
            declaration anywhere, is not well-formed XML, or has an invalid
            ``time`` attribute.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if not xml_text.strip():
        raise ValueError("JUnit XML report is empty")
    if _DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in {"testsuites", "testsuite"}:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge_run(cases: Sequence[CaseResult]) -> dict[str, CaseResult]:
    """Index one run by identifier, keeping the worst status and longest time."""
    merged: dict[str, CaseResult] = {}
    for case in cases:
        previous = merged.get(case.identifier)
        if previous is None:
            merged[case.identifier] = case
            continue
        status = max(previous.status, case.status, key=_STATUS_SEVERITY.__getitem__)
        merged[case.identifier] = CaseResult(
            case.identifier, status, max(previous.duration, case.duration)
        )
    return merged


def _p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of non-empty ``durations``."""
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a test from its executed (pass/fail) outcomes in run order."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(status == FAILED for status in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> tuple[TestFlakiness, ...]:
    """Aggregate ordered runs (oldest first) and rank the tests for triage.

    Results are ordered by transitions (most flips first), then failure
    count (most first), then identifier, so the output is deterministic.
    """
    indexed = [_merge_run(run) for run in runs]
    identifiers = sorted({identifier for run in indexed for identifier in run})

    results: list[TestFlakiness] = []
    for identifier in identifiers:
        history = tuple(
            run[identifier].status if identifier in run else MISSING for run in indexed
        )
        executed = [status for status in history if status in (PASSED, FAILED)]
        if not executed:
            continue
        durations = [
            run[identifier].duration
            for run in indexed
            if identifier in run and run[identifier].status != SKIPPED
        ]
        passed = executed.count(PASSED)
        results.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(executed),
                history=history,
                passed=passed,
                failed=executed.count(FAILED),
                skipped=history.count(SKIPPED),
                transitions=sum(a != b for a, b in zip(executed, executed[1:])),
                pass_rate=Fraction(passed, len(executed)),
                duration_p95=_p95(durations),
            )
        )

    results.sort(key=lambda result: (-result.transitions, -result.failed, result.identifier))
    return tuple(results)


def render_json(results: Sequence[TestFlakiness]) -> str:
    """Render ranked results as deterministic, key-sorted JSON."""
    payload = {"tests": [result.to_dict() for result in results]}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    """Escape characters that would break a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(results: Sequence[TestFlakiness]) -> str:
    """Render ranked results as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped "
        "| Transitions | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, result in enumerate(results, start=1):
        rate = result.pass_rate
        lines.append(
            f"| {rank} | {_escape_cell(result.identifier)} | {result.classification} "
            f"| {rate.numerator}/{rate.denominator} ({float(rate):.2%}) "
            f"| {result.passed} | {result.failed} | {result.skipped} "
            f"| {result.transitions} | {result.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
