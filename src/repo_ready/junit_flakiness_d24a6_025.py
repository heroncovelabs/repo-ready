"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree`.  Parsing is
fail-closed: any document containing a ``<!DOCTYPE`` or ``<!ENTITY``
declaration is rejected before it reaches the XML parser, so no entity is
ever defined or expanded.  Error messages never include document content.

Runs are given oldest first.  For every test, only runs in which it was
executed (passed or failed) count; skipped or absent runs are ignored.  A
test is classified from its executed outcomes in run order as:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures
  (a single pass-to-fail transition ending in the latest executed run);
* ``flaky`` -- any other mix of passes and failures.

Tests that were never executed are listed separately as skipped.  Pass rates
are exact :class:`fractions.Fraction` values and the duration p95 uses the
nearest-rank method, so it is always an observed duration.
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
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
# When a test appears more than once in one run, the higher rank wins.
_STATUS_RANK = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JunitXmlError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


@dataclass(frozen=True)
class TestCaseResult:
    """The outcome of one ``<testcase>`` element."""

    __test__ = False  # not a pytest test class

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
    pass_rate: Fraction
    duration_p95: float
    outcomes: tuple[str | None, ...]


@dataclass(frozen=True)
class FlakinessReport:
    """Classified tests ranked for triage plus never-executed tests."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_tests: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute as non-negative seconds (missing is 0)."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise JunitXmlError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise JunitXmlError("invalid testcase time attribute")
    return value


def _testcase_result(testcase: ET.Element) -> TestCaseResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & {"failure", "error"}:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return TestCaseResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_xml(source: str | bytes) -> tuple[TestCaseResult, ...]:
    """Parse one JUnit XML report into test case results in document order.

    ``bytes`` input must be UTF-8.  The root must be ``<testsuites>`` or
    ``<testsuite>``; every nested ``<testcase>`` is collected.

    Raises:
        TypeError: if ``source`` is neither ``str`` nor ``bytes``.
        JunitXmlError: if the report declares a DOCTYPE or ENTITY, is not
            well-formed, has an unexpected root or an invalid ``time``.
    """
    if isinstance(source, bytes):
        try:
            text = source.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise JunitXmlError("JUnit XML bytes must be UTF-8") from None
    elif isinstance(source, str):
        text = source
    else:
        raise TypeError("source must be str or bytes")

    # A str is always fed to expat as UTF-8, so this scan sees exactly what
    # the parser would see.
    if _FORBIDDEN_DECLARATION_RE.search(text):
        raise JunitXmlError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise JunitXmlError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise JunitXmlError("JUnit XML root must be <testsuites> or <testsuite>")

    return tuple(
        _testcase_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge_run(results: Sequence[TestCaseResult]) -> dict[str, TestCaseResult]:
    """Collapse duplicate identifiers within one run (failed > passed > skipped)."""
    merged: dict[str, TestCaseResult] = {}
    for result in results:
        current = merged.get(result.identifier)
        if current is None or _STATUS_RANK[result.status] > _STATUS_RANK[current.status]:
            merged[result.identifier] = result
    return merged


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; 0.0 for no durations."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed outcomes in run order."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def aggregate_runs(runs: Sequence[Sequence[TestCaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked :class:`FlakinessReport`.

    Tests are ranked by outcome transitions (flakiness), then failure count,
    both descending, then identifier.
    """
    merged_runs = [_merge_run(run) for run in runs]
    identifiers = sorted({identifier for run in merged_runs for identifier in run})

    tests: list[TestFlakiness] = []
    skipped_tests: list[str] = []
    for identifier in identifiers:
        results = [run.get(identifier) for run in merged_runs]
        outcomes = tuple(result.status if result else None for result in results)
        executed_results = [r for r in results if r is not None and r.status != SKIPPED]
        if not executed_results:
            skipped_tests.append(identifier)
            continue
        executed = [result.status for result in executed_results]
        passed = executed.count(PASSED)
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(executed),
                passed=passed,
                failed=executed.count(FAILED),
                skipped=outcomes.count(SKIPPED),
                transitions=sum(a != b for a, b in zip(executed, executed[1:])),
                pass_rate=Fraction(passed, len(executed)),
                duration_p95=_p95([result.duration for result in executed_results]),
                outcomes=outcomes,
            )
        )

    tests.sort(key=lambda t: (-t.transitions, -t.failed, t.identifier))
    return FlakinessReport(
        run_count=len(merged_runs),
        tests=tuple(tests),
        skipped_tests=tuple(skipped_tests),
    )


def classify_reports(reports: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML reports of ordered CI runs (oldest first) and classify them."""
    return aggregate_runs([parse_junit_xml(report) for report in reports])


def _format_rate(test: TestFlakiness) -> str:
    """Render the exact pass rate unreduced, as ``passed/executed``."""
    return f"{test.passed}/{test.passed + test.failed}"


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "summary": {
            name: sum(t.classification == name for t in report.tests)
            for name in CLASSIFICATIONS
        },
        "skipped_tests": list(report.skipped_tests),
        "tests": [
            {
                "rank": rank,
                "identifier": t.identifier,
                "classification": t.classification,
                "passed": t.passed,
                "failed": t.failed,
                "skipped": t.skipped,
                "transitions": t.transitions,
                "pass_rate": _format_rate(t),
                "duration_p95": t.duration_p95,
                "outcomes": list(t.outcomes),
            }
            for rank, t in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    """Escape characters that would break a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in rank order."""
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
    ]
    if report.tests:
        lines += [
            "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped "
            "| Transitions | p95 (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        lines += [
            f"| {rank} | {_escape_cell(t.identifier)} | {t.classification} "
            f"| {_format_rate(t)} | {t.passed} | {t.failed} | {t.skipped} "
            f"| {t.transitions} | {t.duration_p95:.3f} |"
            for rank, t in enumerate(report.tests, start=1)
        ]
    else:
        lines.append("_No executed tests._")
    if report.skipped_tests:
        never_executed = ", ".join(f"`{name}`" for name in report.skipped_tests)
        lines += ["", f"Never executed: {never_executed}"]
    return "\n".join(lines) + "\n"
