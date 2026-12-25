"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree`.  Documents
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing (fail-closed), so no entity is ever defined or expanded.

Runs are given oldest first.  For every test, only runs where it actually
executed (passed or failed) count; skipped or absent runs are ignored.  The
executed outcomes are classified as:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures.

Tests that never executed are listed separately as ``skipped_only``.  Pass
rates are exact :class:`fractions.Fraction` values and the duration p95 uses
the nearest-rank method over executed runs.  Reports are ranked by flakiness
(number of pass/fail transitions), then failure count, then test identifier.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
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
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
# Outcome precedence when one run reports the same test more than once.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float
    history: tuple[str, ...]


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results plus tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError(f"invalid time for test {identifier!r}") from None
    if not duration >= 0.0 or duration == float("inf"):
        raise ValueError(f"invalid time for test {identifier!r}")
    return duration


def _case_result(testcase: ET.Element) -> tuple[str, CaseResult]:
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
    return identifier, CaseResult(status, _parse_duration(testcase.get("time"), identifier))


def parse_junit_run(xml_text: str) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into ``{test identifier: CaseResult}``.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected.  When a test appears more than once, the
    most severe outcome wins (failed > passed > skipped) with the longest
    duration.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, is not
            well-formed, has an unexpected root, or has an invalid ``time``.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    results: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        identifier, result = _case_result(element)
        previous = results.get(identifier)
        if previous is not None:
            status = max(previous.status, result.status, key=_SEVERITY.__getitem__)
            result = CaseResult(status, max(previous.duration, result.duration))
        results[identifier] = result
    return results


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; ``0.0`` for no samples."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) in exact integers
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _summarize(identifier: str, history: Sequence[CaseResult | None]) -> TestFlakiness:
    statuses = tuple(SKIPPED if result is None else result.status for result in history)
    executed = [result for result in history if result is not None and result.status != SKIPPED]
    outcomes = [result.status for result in executed]
    passed = outcomes.count(PASSED)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(outcomes),
        passed=passed,
        failed=outcomes.count(FAILED),
        skipped=len(statuses) - len(outcomes),
        transitions=sum(1 for prev, cur in zip(outcomes, outcomes[1:]) if prev != cur),
        pass_rate=Fraction(passed, len(outcomes)),
        duration_p95=_p95([result.duration for result in executed]),
        history=statuses,
    )


def analyze_runs(runs: Sequence[Mapping[str, CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked report.

    A test missing from a run is treated as not executed in that run.
    """
    identifiers = sorted({identifier for run in runs for identifier in run})
    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier in identifiers:
        history = [run.get(identifier) for run in runs]
        if all(result is None or result.status == SKIPPED for result in history):
            skipped_only.append(identifier)
        else:
            tests.append(_summarize(identifier, history))
    tests.sort(key=lambda test: (-test.transitions, -test.failed, test.identifier))
    return FlakinessReport(len(runs), tuple(tests), tuple(skipped_only))


def analyze_junit_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest run first) and analyze them."""
    return analyze_runs([parse_junit_run(text) for text in xml_texts])


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "identifier": test.identifier,
                "classification": test.classification,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "transitions": test.transitions,
                "pass_rate": f"{test.pass_rate.numerator}/{test.pass_rate.denominator}",
                "duration_p95": test.duration_p95,
                "history": list(test.history),
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Transitions | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(test.identifier)} | {test.classification} "
            f"| {test.passed}/{test.passed + test.failed} ({float(test.pass_rate):.1%}) "
            f"| {test.failed} | {test.transitions} | {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.skipped_only:
        names = ", ".join(f"`{identifier}`" for identifier in report.skipped_only)
        lines += ["", f"Skipped in every run: {names}"]
    return "\n".join(lines) + "\n"
