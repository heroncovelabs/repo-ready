"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``classify_runs`` takes JUnit XML reports from ordered CI runs (oldest first)
and classifies every executed test as one of:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: passed for a while, then failed in every later run;
- ``flaky``: any other mix of passes and failures.

Skipped runs are not executed, so they are left out of pass rates and
classification. Tests skipped in every run are listed separately.

JUnit XML is parsed with :mod:`xml.etree.ElementTree`. Documents containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration are rejected before parsing, so no
entities are ever defined or expanded (fail-closed).

``report_to_json`` and ``report_to_markdown`` render the report with a fixed
key order and a fixed ranking (flakiness, then failure count, then identifier),
so the same input always produces byte-identical output.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import asdict, dataclass

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_DTD_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` from a single JUnit report."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestTriage:
    """Aggregated history and classification of one test across runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flakiness: float
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked triage result for a sequence of CI runs."""

    run_count: int
    tests: tuple[TestTriage, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_time(value: str | None) -> float:
    """Return a ``time`` attribute in seconds; a missing value counts as 0."""
    if value is None or not value.strip():
        return 0.0
    try:
        seconds = float(value)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("invalid testcase time attribute")
    return seconds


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
    return CaseResult(
        identifier=identifier,
        status=status,
        duration=_parse_time(testcase.get("time")),
    )


def parse_junit_cases(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test cases, in document order.

    Every ``<testcase>`` element is read, whatever its nesting under
    ``<testsuites>``/``<testsuite>``; XML namespaces are ignored. A case with a
    ``<failure>`` or ``<error>`` child failed, one with a ``<skipped>`` child is
    skipped, and any other case passed. Empty or whitespace-only input and
    suites without test cases yield an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, is not
            well-formed XML, or has an invalid ``time`` attribute. Messages
            never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _DTD_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _run_outcomes(xml_text: str) -> dict[str, tuple[str, float]]:
    """Map each identifier in one run to its status and total duration.

    Repeated identifiers within a run are merged: failed if any instance
    failed, otherwise passed if any instance passed, otherwise skipped.
    """
    grouped: dict[str, list[CaseResult]] = {}
    for case in parse_junit_cases(xml_text):
        grouped.setdefault(case.identifier, []).append(case)

    outcomes: dict[str, tuple[str, float]] = {}
    for identifier, cases in grouped.items():
        statuses = {case.status for case in cases}
        if FAILED in statuses:
            status = FAILED
        elif PASSED in statuses:
            status = PASSED
        else:
            status = SKIPPED
        outcomes[identifier] = (status, sum(case.duration for case in cases))
    return outcomes


def _classify(executed: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed statuses in run order."""
    if all(status == PASSED for status in executed):
        return STABLE_PASS
    if all(status == FAILED for status in executed):
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(status == FAILED for status in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _p95(values: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n), in integer maths
    return ordered[rank - 1]


def _triage(identifier: str, history: Sequence[tuple[str, float]]) -> TestTriage:
    """Build the triage record for one test from its ordered run history."""
    statuses = [status for status, _ in history]
    executed = [status for status in statuses if status != SKIPPED]
    count = len(executed)
    passed = executed.count(PASSED)
    flips = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
    return TestTriage(
        identifier=identifier,
        classification=_classify(executed),
        executed=count,
        passed=passed,
        failed=count - passed,
        skipped=statuses.count(SKIPPED),
        pass_rate=passed / count,
        flakiness=flips / (count - 1) if count > 1 else 0.0,
        duration_p95=_p95([duration for _, duration in history]),
    )


def classify_runs(runs: Sequence[str]) -> FlakinessReport:
    """Classify tests across JUnit XML reports from ordered CI runs.

    ``runs`` holds one JUnit XML document per CI run, oldest first. A test
    missing from a run is simply absent from that run's history. Tests are
    ranked by flakiness (descending), then failure count (descending), then
    identifier (ascending). Tests with no executed run are listed in
    ``skipped_only`` and not ranked.

    Raises:
        TypeError: if ``runs`` is not a sequence, or a run is not a string.
        ValueError: if any run is rejected by :func:`parse_junit_cases`.
    """
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of JUnit XML strings")

    history: dict[str, list[tuple[str, float]]] = {}
    for xml_text in runs:
        for identifier, outcome in _run_outcomes(xml_text).items():
            history.setdefault(identifier, []).append(outcome)

    triaged: list[TestTriage] = []
    skipped_only: list[str] = []
    for identifier, records in history.items():
        if all(status == SKIPPED for status, _ in records):
            skipped_only.append(identifier)
        else:
            triaged.append(_triage(identifier, records))

    triaged.sort(key=lambda t: (-t.flakiness, -t.failed, t.identifier))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(triaged),
        skipped_only=tuple(sorted(skipped_only)),
    )


def report_to_json(report: FlakinessReport) -> str:
    """Render a report as JSON with sorted keys and the ranked test order."""
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [asdict(test) for test in report.tests],
    }
    return json.dumps(payload, sort_keys=True, indent=2)


def _cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render a report as a Markdown triage table ranked like the JSON output."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Executed | Passed | Failed | Skipped "
        "| Pass rate | Flakiness | Duration p95 (s) |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if not report.tests:
        lines.append("| - | _no executed tests_ | | | | | | | | |")
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_cell(test.identifier)} | {test.classification} "
            f"| {test.executed} | {test.passed} | {test.failed} | {test.skipped} "
            f"| {test.pass_rate:.4f} | {test.flakiness:.4f} "
            f"| {test.duration_p95:.3f} |"
        )
    if report.skipped_only:
        lines += ["", "## Skipped in every run", ""]
        lines += [f"- {_cell(identifier)}" for identifier in report.skipped_only]
    return "\n".join(lines) + "\n"
