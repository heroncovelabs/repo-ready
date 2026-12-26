"""Aggregate JUnit XML reports from ordered CI runs into flakiness triage.

``analyze_runs`` takes the JUnit XML documents of successive CI runs, oldest
first, and classifies every executed test as one of:

- ``stable_pass``: never failed in any executed run;
- ``stable_fail``: never passed in any executed run;
- ``newly_regressed``: passed in earlier runs, then failed in every run since
  (a single pass-to-fail transition that persists);
- ``flaky``: any other mix of passes and failures.

Tests that were only ever skipped are not classified; they are listed in
``skipped_only``.  Skipped runs are excluded from pass rates and classification.

JUnit XML is parsed with :mod:`xml.etree.ElementTree`.  Any document containing
a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before parsing (fail
closed), so no entities are ever defined or expanded.  The whole analysis fails
if any run is rejected; no partial results are returned.

``report_to_json`` and ``report_to_markdown`` render the report deterministically
with tests ranked by flakiness, then failure count, then identifier.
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
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` outcome from a single run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcome history of one test across the ordered runs.

    ``pass_rate`` is ``passed / executed`` where ``executed`` excludes skipped
    runs.  ``flakiness`` is the share of adjacent executed runs whose status
    differs (0.0 when fewer than two runs executed).  ``duration_p95`` is the
    nearest-rank 95th percentile of durations over executed runs, in seconds.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    duration_p95: float
    flakiness: float


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_runs`; ``tests`` is already ranked."""

    runs: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; a missing value counts as zero seconds."""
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
    """Build the outcome of one ``<testcase>`` element."""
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
        duration=_duration(testcase.get("time")),
    )


def parse_junit_cases(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its ``<testcase>`` outcomes, in order.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed XML, or has an invalid ``time`` attribute.  The
            message never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _FORBIDDEN_DECLARATION_RE.search(text):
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


def _is_regression(statuses: list[str]) -> bool:
    """True when the statuses are passes followed only by failures."""
    first_fail = statuses.index(FAILED)
    return (
        first_fail > 0
        and all(status == PASSED for status in statuses[:first_fail])
        and all(status == FAILED for status in statuses[first_fail:])
    )


def _classify(identifier: str, cases: list[CaseResult]) -> TestFlakiness | None:
    """Classify one test from its ordered outcomes; None if never executed."""
    executed = [case for case in cases if case.status != SKIPPED]
    if not executed:
        return None
    statuses = [case.status for case in executed]
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)

    if failed == 0:
        classification = STABLE_PASS
    elif passed == 0:
        classification = STABLE_FAIL
    elif _is_regression(statuses):
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    flakiness = round(transitions / (len(executed) - 1), 4) if len(executed) > 1 else 0.0

    durations = sorted(case.duration for case in executed)
    rank = -(-95 * len(durations) // 100)  # nearest-rank: ceil(0.95 * n)
    return TestFlakiness(
        identifier=identifier,
        classification=classification,
        executed=len(executed),
        passed=passed,
        failed=failed,
        skipped=len(cases) - len(executed),
        pass_rate=round(passed / len(executed), 4),
        duration_p95=round(durations[rank - 1], 3),
        flakiness=flakiness,
    )


def analyze_runs(xml_documents: Sequence[str]) -> FlakinessReport:
    """Classify tests across JUnit XML reports from ordered CI runs.

    ``xml_documents`` must be ordered oldest run first.  An empty sequence
    yields an empty report.  Errors from :func:`parse_junit_cases` propagate.
    """
    runs = [parse_junit_cases(document) for document in xml_documents]
    outcomes: dict[str, list[CaseResult]] = {}
    for run in runs:
        for case in run:
            outcomes.setdefault(case.identifier, []).append(case)

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier, cases in outcomes.items():
        classified = _classify(identifier, cases)
        if classified is None:
            skipped_only.append(identifier)
        else:
            tests.append(classified)

    tests.sort(key=lambda test: (-test.flakiness, -test.failed, test.identifier))
    return FlakinessReport(
        runs=len(runs),
        tests=tuple(tests),
        skipped_only=tuple(sorted(skipped_only)),
    )


def report_to_json(report: FlakinessReport) -> str:
    """Render the report as JSON with sorted keys and ranked tests."""
    payload = {
        "runs": report.runs,
        "skipped_only": list(report.skipped_only),
        "tests": [asdict(test) for test in report.tests],
    }
    return json.dumps(payload, sort_keys=True, indent=2)


def _markdown_cell(value: object) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table, ranked like the JSON."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.runs}",
        "",
        "| Rank | Test | Classification | Executed | Failed | Pass rate "
        "| Flakiness | p95 duration (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for rank, test in enumerate(report.tests, start=1):
        cells = (
            rank,
            test.identifier,
            test.classification,
            test.executed,
            test.failed,
            f"{test.pass_rate:.4f}",
            f"{test.flakiness:.4f}",
            f"{test.duration_p95:.3f}",
        )
        lines.append("| " + " | ".join(_markdown_cell(cell) for cell in cells) + " |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- {_markdown_cell(name)}" for name in report.skipped_only)
    return "\n".join(lines) + "\n"
