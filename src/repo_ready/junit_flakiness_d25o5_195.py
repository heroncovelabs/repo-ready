"""Aggregate JUnit XML across ordered CI runs and classify flaky tests.

Each run is a ``(run_id, junit_xml)`` pair.  Runs are processed in the order
given.  Per run, a test is ``passed`` if any of its ``<testcase>`` entries
passed, ``failed`` if any failed (failure wins), and ``skipped`` if all of its
entries were skipped.  Skipped runs are left out of the classification; a test
with no executed run is listed in ``skipped_only`` instead.

Classification of the executed outcome sequence (oldest run first):

* ``stable_pass``: every executed run passed.
* ``stable_fail``: every executed run failed.
* ``newly_regressed``: one or more passes followed by only failures, i.e. the
  test started failing and kept failing.
* ``flaky``: any other mix of passes and failures.

Pass rate is ``passed / executed`` rounded to 4 decimals.  Duration p95 is the
nearest-rank 95th percentile of the per-run durations (sum of ``time``
attributes of the executed entries of that run).

JUnit XML is parsed with :mod:`xml.etree.ElementTree`.  Any document containing
a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before parsing
(fail-closed), so no entities are defined or expanded.  Error messages never
include document content.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_UNSAFE_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b")
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_RATE_DIGITS = 4


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` entry from a single JUnit report."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestHistory:
    """Aggregated history of one test across the executed runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    statuses: tuple[str, ...]
    executed: int
    passed: int
    failed: int
    pass_rate: float
    transitions: int
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Classified tests ranked by flakiness, then failure count, then name."""

    __test__ = False  # not a pytest test class

    runs: tuple[str, ...]
    tests: tuple[TestHistory, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a JUnit ``time`` attribute; missing means zero seconds."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("testcase time attribute must be finite and non-negative")
    return value


def _case_outcome(testcase: ET.Element) -> CaseResult:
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
    duration = _parse_duration(testcase.get("time"))
    return CaseResult(identifier=identifier, status=status, duration=duration)


def parse_junit_cases(xml_text: str) -> tuple[CaseResult, ...]:
    """Return every ``<testcase>`` of a JUnit XML report in document order.

    Namespaces are ignored and nesting under suites does not matter.  Empty or
    whitespace-only input yields no cases.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, or has an invalid ``time`` attribute.  The
            message never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _UNSAFE_DECL_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return tuple(
        _case_outcome(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _run_status(cases: Sequence[CaseResult]) -> str:
    """Collapse one test's entries within a single run into one status."""
    statuses = {case.status for case in cases}
    if FAILED in statuses:
        return FAILED
    if PASSED in statuses:
        return PASSED
    return SKIPPED


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return round(ordered[rank - 1], 6)


def _classify(statuses: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed statuses, oldest first."""
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    if transitions == 1 and statuses[0] == PASSED and statuses[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _validate_runs(runs: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    """Check the ordered ``(run_id, junit_xml)`` pairs and return a list."""
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of (run_id, junit_xml) pairs")
    checked: list[tuple[str, str]] = []
    seen: set[str] = set()
    for pair in runs:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise TypeError("each run must be a (run_id, junit_xml) tuple")
        run_id, xml_text = pair
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if run_id in seen:
            raise ValueError(f"duplicate run_id: {run_id!r}")
        seen.add(run_id)
        checked.append((run_id, xml_text))
    return checked


def aggregate_runs(runs: Sequence[tuple[str, str]]) -> FlakinessReport:
    """Aggregate ordered CI runs and classify every test.

    Args:
        runs: ``(run_id, junit_xml)`` pairs, oldest run first.  Run ids must be
            unique non-empty strings.

    Returns:
        A :class:`FlakinessReport`.  Tests whose entries were all skipped in
        every run appear only in ``skipped_only``.  No runs yields an empty
        report.

    Raises:
        TypeError: for a non-sequence ``runs`` or a malformed pair.
        ValueError: for an empty/duplicate run id, or malformed JUnit XML.
    """
    checked = _validate_runs(runs)
    run_ids = tuple(run_id for run_id, _ in checked)

    # identifier -> list of per-run (status, duration) for executed runs
    per_test: dict[str, list[tuple[str, float]]] = {}
    skipped_names: set[str] = set()
    for _, xml_text in checked:
        grouped: dict[str, list[CaseResult]] = {}
        for case in parse_junit_cases(xml_text):
            grouped.setdefault(case.identifier, []).append(case)
        for identifier, cases in grouped.items():
            status = _run_status(cases)
            if status == SKIPPED:
                skipped_names.add(identifier)
                continue
            duration = sum(case.duration for case in cases)
            per_test.setdefault(identifier, []).append((status, duration))

    histories: list[TestHistory] = []
    for identifier, entries in per_test.items():
        statuses = tuple(status for status, _ in entries)
        executed = len(statuses)
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
        histories.append(
            TestHistory(
                identifier=identifier,
                classification=_classify(statuses),
                statuses=statuses,
                executed=executed,
                passed=passed,
                failed=failed,
                pass_rate=round(passed / executed, _RATE_DIGITS),
                transitions=transitions,
                duration_p95=_p95([duration for _, duration in entries]),
            )
        )

    histories.sort(key=lambda h: (-h.transitions, -h.failed, h.identifier))
    skipped_only = tuple(sorted(skipped_names - per_test.keys()))
    return FlakinessReport(
        runs=run_ids, tests=tuple(histories), skipped_only=skipped_only
    )


def to_json(report: FlakinessReport) -> str:
    """Serialize a report to deterministic, key-sorted JSON."""
    payload = {
        "runs": list(report.runs),
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "statuses": list(test.statuses),
                "executed": test.executed,
                "passed": test.passed,
                "failed": test.failed,
                "pass_rate": test.pass_rate,
                "transitions": test.transitions,
                "duration_p95": test.duration_p95,
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render a triage table ranked like :attr:`FlakinessReport.tests`."""
    lines = [
        "| # | Test | Classification | Pass rate | Failed | Executed | p95 (s) |",
        "|---|------|----------------|-----------|--------|----------|---------|",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} | "
            f"{test.pass_rate:.4f} | {test.failed} | {test.executed} | "
            f"{test.duration_p95:.6f} |"
        )
    if report.skipped_only:
        lines.append("")
        lines.append("Skipped only: " + ", ".join(_md_cell(n) for n in report.skipped_only))
    return "\n".join(lines) + "\n"
