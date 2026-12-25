"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree`.  Any document
mentioning ``<!DOCTYPE`` or ``<!ENTITY`` is rejected before parsing, so no
entity is ever defined or expanded (fail-closed against billion-laughs and
external-entity payloads).

Runs are given oldest first.  Per test, skipped and absent runs are ignored
and the remaining *executed* outcomes are classified:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures
  (a single pass-to-fail transition ending in the latest executed run);
* ``flaky`` -- any other mix of passes and failures.

Tests that never executed (skipped or absent in every run) are reported as
``skipped`` so they stay visible without a pass rate.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method over executed runs.  Results are ranked by
flakiness (number of pass/fail transitions), then failure count, then test
identifier, and render to deterministic JSON and Markdown.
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
MISSING = "missing"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
NEVER_EXECUTED = "skipped"

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# Within one run, a duplicated test case keeps its worst outcome.
_STATUS_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs.

    ``outcomes`` holds one status per run in run order, using
    :data:`MISSING` where the test did not appear in that run.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    outcomes: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction | None
    duration_p95: float | None

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passed + self.failed

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable mapping; ``pass_rate`` is a fraction string."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "outcomes": list(self.outcomes),
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "executed": self.executed,
            "transitions": self.transitions,
            "pass_rate": None if self.pass_rate is None else str(self.pass_rate),
            "duration_p95": self.duration_p95,
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float:
    """Parse a ``time`` attribute; a missing value counts as zero seconds."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError(f"invalid time for test case {identifier!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid time for test case {identifier!r}")
    return duration


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    if not name:
        raise ValueError("JUnit test case without a name")
    classname = (testcase.get("classname") or "").strip()
    identifier = f"{classname}.{name}" if classname else name

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    duration = _parse_duration(testcase.get("time"), identifier)
    return CaseResult(identifier=identifier, status=status, duration=duration)


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into case results sorted by identifier.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected and namespaces are ignored.  A case with a
    ``<failure>`` or ``<error>`` child failed, one with ``<skipped>`` was
    skipped, any other passed.  A case reported more than once keeps its
    worst outcome and longest duration.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the input is blank, contains a DOCTYPE or ENTITY
            declaration, is malformed, or is not a JUnit document.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if not xml_text.strip():
        raise ValueError("empty JUnit XML document")
    if _FORBIDDEN_DECL_RE.search(xml_text):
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
        previous = merged.get(case.identifier)
        if previous is not None:
            status = max(previous.status, case.status, key=_STATUS_SEVERITY.__getitem__)
            case = CaseResult(
                identifier=case.identifier,
                status=status,
                duration=max(previous.duration, case.duration),
            )
        merged[case.identifier] = case
    return tuple(merged[identifier] for identifier in sorted(merged))


def _p95(durations: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile, or ``None`` when empty."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in exact integer math
    return ordered[rank - 1]


def _classify(executed: Sequence[str], transitions: int) -> str:
    """Classify the ordered pass/fail outcomes of one test."""
    if not executed:
        return NEVER_EXECUTED
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    if transitions == 1 and executed[0] == PASSED:
        return NEWLY_REGRESSED
    return FLAKY


def _summarize_test(identifier: str, history: Sequence[CaseResult | None]) -> TestFlakiness:
    """Aggregate one test's per-run results (``None`` where absent)."""
    outcomes = tuple(MISSING if case is None else case.status for case in history)
    executed_cases = [
        case for case in history if case is not None and case.status != SKIPPED
    ]
    executed = [case.status for case in executed_cases]
    transitions = sum(1 for before, after in zip(executed, executed[1:]) if before != after)
    passed = executed.count(PASSED)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(executed, transitions),
        outcomes=outcomes,
        passed=passed,
        failed=executed.count(FAILED),
        skipped=outcomes.count(SKIPPED),
        transitions=transitions,
        pass_rate=Fraction(passed, len(executed)) if executed else None,
        duration_p95=_p95([case.duration for case in executed_cases]),
    )


def aggregate_runs(runs: Sequence[Iterable[CaseResult]]) -> tuple[TestFlakiness, ...]:
    """Aggregate parsed runs (oldest first) into ranked per-test results.

    Results are ordered by transitions (descending), failures (descending)
    and identifier, so the most flaky and most failing tests come first.
    """
    per_run = [{case.identifier: case for case in run} for run in runs]
    identifiers = sorted({identifier for run in per_run for identifier in run})
    results = [
        _summarize_test(identifier, [run.get(identifier) for run in per_run])
        for identifier in identifiers
    ]
    results.sort(key=lambda result: (-result.transitions, -result.failed, result.identifier))
    return tuple(results)


def analyze_junit_runs(xml_texts: Sequence[str]) -> tuple[TestFlakiness, ...]:
    """Parse JUnit XML reports of ordered runs (oldest first) and aggregate them."""
    return aggregate_runs([parse_junit_xml(text) for text in xml_texts])


def render_json(results: Iterable[TestFlakiness]) -> str:
    """Render results as deterministic JSON, preserving their ranking."""
    payload = {"tests": [result.to_dict() for result in results]}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    """Escape characters that would break a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(results: Iterable[TestFlakiness]) -> str:
    """Render results as a Markdown triage table, preserving their ranking."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Transitions | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, result in enumerate(results, start=1):
        pass_rate = (
            "n/a"
            if result.pass_rate is None
            else f"{result.passed}/{result.executed} ({float(result.pass_rate):.1%})"
        )
        p95 = "n/a" if result.duration_p95 is None else f"{result.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_markdown_cell(result.identifier)} | {result.classification} "
            f"| {pass_rate} | {result.failed} | {result.transitions} | {p95} |"
        )
    return "\n".join(lines) + "\n"
