"""Aggregate JUnit XML reports from ordered CI runs into a flakiness triage.

``parse_junit_xml`` turns one JUnit ``<testsuites>``/``<testsuite>`` document
into :class:`TestCaseRecord` values using :mod:`xml.etree.ElementTree`.
Documents containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration are rejected
before parsing (fail-closed), so no entity is ever defined or expanded.

``classify_runs`` takes the reports of several CI runs, in chronological
order, and assigns every executed test one classification:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: the test passed for a while and then failed in every
  run since, with no recovery;
- ``flaky``: any other mix of passes and failures.

Skipped outcomes are not executed and are excluded from pass rates, flakiness
and duration statistics; tests that were only ever skipped are listed
separately in ``skipped_only``.

``to_json`` and ``to_markdown`` render the report deterministically, with tests
ranked by flakiness and then failure count.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_DTD_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


@dataclass(frozen=True)
class TestCaseRecord:
    """One ``<testcase>`` outcome from a single run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestClassification:
    """Aggregated history and classification of one executed test."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executed: int
    passed: int
    failed: int
    pass_rate: float
    transitions: int
    flakiness: float
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Classifications for all executed tests, ranked by flakiness."""

    run_count: int
    tests: tuple[TestClassification, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a JUnit ``time`` attribute (seconds); missing means zero."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


def _testcase_record(testcase: ET.Element) -> TestCaseRecord:
    """Build a :class:`TestCaseRecord` from one ``<testcase>`` element."""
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
    return TestCaseRecord(
        identifier=identifier,
        status=status,
        duration=_parse_duration(testcase.get("time")),
    )


def parse_junit_xml(xml_text: str) -> tuple[TestCaseRecord, ...]:
    """Parse one JUnit XML report into test case records in report order.

    Every ``<testcase>`` under the root is returned, whatever its nesting; XML
    namespaces are ignored.  Empty or whitespace-only input and suites without
    test cases yield an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY (rejected
            fail-closed), is not well-formed XML, has an unexpected root
            element, or has an invalid ``time`` attribute.  Messages never
            include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _DTD_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    return tuple(
        _testcase_record(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge_statuses(statuses: Sequence[str]) -> str:
    """Combine duplicate outcomes of one test in one run: fail > pass > skip."""
    if FAILED in statuses:
        return FAILED
    if PASSED in statuses:
        return PASSED
    return SKIPPED


def _nearest_rank_p95(values: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n), in integers
    return ordered[rank - 1]


def _classify_statuses(statuses: Sequence[str]) -> str:
    """Classify an ordered, non-empty history of executed statuses."""
    if FAILED not in statuses:
        return STABLE_PASS
    if PASSED not in statuses:
        return STABLE_FAIL
    first_failure = statuses.index(FAILED)
    if statuses[0] == PASSED and PASSED not in statuses[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _classify_test(
    identifier: str, history: Sequence[tuple[str, float]]
) -> TestClassification:
    """Aggregate the executed history ``(status, duration)`` of one test."""
    statuses = [status for status, _ in history]
    executed = len(statuses)
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)
    transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    flakiness = transitions / (executed - 1) if executed > 1 else 0.0
    return TestClassification(
        identifier=identifier,
        classification=_classify_statuses(statuses),
        executed=executed,
        passed=passed,
        failed=failed,
        pass_rate=passed / executed,
        transitions=transitions,
        flakiness=flakiness,
        duration_p95=_nearest_rank_p95([duration for _, duration in history]),
    )


def classify_runs(
    runs: Iterable[Iterable[TestCaseRecord]],
) -> FlakinessReport:
    """Classify tests across ordered CI runs (oldest run first).

    A test absent from a run contributes nothing to that run.  Duplicate
    identifiers within one run are merged: failed if any copy failed, else
    passed if any copy passed, else skipped; their durations are summed.
    """
    per_run: list[dict[str, tuple[str, float]]] = []
    for run in runs:
        grouped: dict[str, list[TestCaseRecord]] = {}
        for record in run:
            grouped.setdefault(record.identifier, []).append(record)
        per_run.append(
            {
                identifier: (
                    _merge_statuses([record.status for record in records]),
                    sum(record.duration for record in records),
                )
                for identifier, records in grouped.items()
            }
        )

    histories: dict[str, list[tuple[str, float]]] = {}
    seen: set[str] = set()
    for run in per_run:
        for identifier, (status, duration) in run.items():
            seen.add(identifier)
            if status != SKIPPED:
                histories.setdefault(identifier, []).append((status, duration))

    tests = [
        _classify_test(identifier, history)
        for identifier, history in histories.items()
    ]
    tests.sort(key=lambda t: (-t.flakiness, -t.failed, t.identifier))
    return FlakinessReport(
        run_count=len(per_run),
        tests=tuple(tests),
        skipped_only=tuple(sorted(seen - histories.keys())),
    )


def analyze_junit_runs(xml_documents: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML documents given in CI-run order and classify them.

    Raises:
        ValueError: if any document is rejected by :func:`parse_junit_xml`.
    """
    return classify_runs(parse_junit_xml(document) for document in xml_documents)


def to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON (sorted keys, ranked tests)."""
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "identifier": test.identifier,
                "classification": test.classification,
                "executed": test.executed,
                "passed": test.passed,
                "failed": test.failed,
                "pass_rate": test.pass_rate,
                "transitions": test.transitions,
                "flakiness": test.flakiness,
                "duration_p95": test.duration_p95,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(value: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return " ".join(value.split()).replace("|", "\\|")


def to_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table ranked by flakiness."""
    lines = [
        "# Flaky-test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Executed | Passed | Failed | "
        "Pass rate | Flakiness | Transitions | p95 (s) |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} | "
            f"{test.executed} | {test.passed} | {test.failed} | "
            f"{test.pass_rate:.4f} | {test.flakiness:.4f} | {test.transitions} | "
            f"{test.duration_p95:.3f} |"
        )
    if report.skipped_only:
        lines.extend(["", "## Skipped only", ""])
        lines.extend(f"- {_md_cell(name)}" for name in report.skipped_only)
    return "\n".join(lines) + "\n"
