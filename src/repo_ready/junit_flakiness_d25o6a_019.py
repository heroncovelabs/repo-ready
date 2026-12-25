"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_run`` turns one JUnit XML report into per-test results using
:mod:`xml.etree.ElementTree`.  Reports containing a ``<!DOCTYPE`` or
``<!ENTITY`` declaration anywhere in the text are rejected before parsing
(fail-closed), so no entity is ever defined or expanded.

``analyze_runs`` aggregates the reports, given oldest run first, and assigns
each test that executed at least once one classification:

- ``stable_pass``: passed in every run it executed;
- ``stable_fail``: failed in every run it executed;
- ``newly_regressed``: passed in one or more runs, then failed in every later
  run up to and including the latest one (a single pass-to-fail transition);
- ``flaky``: any other mix of passes and failures.

Skipped runs and runs where a test is absent do not count as executions.
Tests skipped in every run are listed separately.  Pass rates are exact
:class:`fractions.Fraction` values and the duration p95 uses the
nearest-rank method over the durations of executed runs.

``to_json`` and ``to_markdown`` render a report deterministically, ranking
tests by flakiness (number of pass/fail transitions), then failure count,
then identifier.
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
_SKIPPED_TAGS = frozenset({"skipped"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
# When a test appears more than once in a run, the worst outcome wins.
_STATUS_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_UNSAFE_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class UnsafeXMLError(ValueError):
    """Raised when a report declares a DOCTYPE or ENTITY."""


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
    passes: int
    failures: int
    skips: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float
    history: tuple[str, ...]

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passes + self.failures


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results for a sequence of runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float:
    """Parse a ``time`` attribute; a missing value counts as zero."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError(f"invalid time for test {identifier!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid time for test {identifier!r}")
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
    duration = _parse_duration(testcase.get("time"), identifier)
    return CaseResult(identifier=identifier, status=status, duration=duration)


def parse_junit_run(xml_text: str) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into results keyed by test identifier.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected.  A test repeated within the run keeps its
    worst outcome (failed over passed over skipped) and its summed duration.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        UnsafeXMLError: if the text contains a DOCTYPE or ENTITY declaration.
        ValueError: if the XML is malformed, has an unexpected root, or holds
            an invalid ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _UNSAFE_DECLARATION_RE.search(xml_text):
        raise UnsafeXMLError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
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
        case = _case_result(element)
        previous = results.get(case.identifier)
        if previous is not None:
            status = max(previous.status, case.status, key=_STATUS_SEVERITY.__getitem__)
            case = CaseResult(case.identifier, status, previous.duration + case.duration)
        results[case.identifier] = case
    return results


def _p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of ``durations``."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a test from its pass/fail statuses, oldest run first."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(identifier: str, cases: Sequence[CaseResult | None]) -> TestFlakiness:
    """Aggregate one test's results; ``None`` marks runs it was absent from."""
    history = tuple(case.status if case else "absent" for case in cases)
    ran = [case for case in cases if case and case.status != SKIPPED]
    executed = [case.status for case in ran]
    passes = executed.count(PASSED)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(executed),
        passes=passes,
        failures=executed.count(FAILED),
        skips=history.count(SKIPPED),
        transitions=sum(a != b for a, b in zip(executed, executed[1:])),
        pass_rate=Fraction(passes, len(executed)),
        duration_p95=_p95([case.duration for case in ran]),
        history=history,
    )


def _rank_key(test: TestFlakiness) -> tuple[int, int, str]:
    return (-test.transitions, -test.failures, test.identifier)


def analyze_runs(reports: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports, oldest run first, and classify every test."""
    runs = [parse_junit_run(report) for report in reports]
    identifiers = sorted({identifier for run in runs for identifier in run})

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier in identifiers:
        cases = [run.get(identifier) for run in runs]
        if all(case is None or case.status == SKIPPED for case in cases):
            skipped_only.append(identifier)
        else:
            tests.append(_aggregate(identifier, cases))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(sorted(tests, key=_rank_key)),
        skipped_only=tuple(skipped_only),
    )


def to_json(report: FlakinessReport) -> str:
    """Render a report as JSON with sorted keys; pass rates are exact fractions."""
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "classification": test.classification,
                "duration_p95": test.duration_p95,
                "failures": test.failures,
                "history": list(test.history),
                "identifier": test.identifier,
                "pass_rate": str(test.pass_rate),
                "passes": test.passes,
                "skips": test.skips,
                "transitions": test.transitions,
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2)


def _markdown_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render a report as a Markdown triage table in ranked order."""
    lines = [
        "| Rank | Test | Classification | Transitions | Failures | Pass rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_markdown_cell(test.identifier)} | {test.classification}"
            f" | {test.transitions} | {test.failures}"
            f" | {test.passes}/{test.executed} | {test.duration_p95:.3f} |"
        )
    if report.skipped_only:
        lines.append("")
        lines.append(
            "Skipped in every run: "
            + ", ".join(_markdown_cell(identifier) for identifier in report.skipped_only)
        )
    return "\n".join(lines) + "\n"
