"""Aggregate JUnit XML from ordered CI runs into a deterministic flakiness report.

``analyze_runs`` takes JUnit XML documents in chronological order (oldest
first) and classifies every test that was executed at least once as:

- ``stable_pass``: executed and passed in every run where it ran;
- ``stable_fail``: executed and failed in every run where it ran;
- ``newly_regressed``: passed in one or more earlier runs, then failed in
  every run since (a pass-to-fail transition that did not recover);
- ``flaky``: any other mix of passes and failures.

Tests that were only ever skipped carry no evidence and are left out of the
report.  Skipped occurrences are counted but do not affect pass rates.

JUnit XML is parsed with :mod:`xml.etree.ElementTree`.  Documents containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration are rejected before parsing, so no
entities are defined or expanded.  Error messages never include document
content.

``to_json`` and ``to_markdown`` render the report deterministically; tests are
ranked by flakiness, then failure count, then identifier.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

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
# Fail closed: any DTD declaration that could define or reference entities.
_UNSAFE_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_STATUS_SEVERITY = {PASSED: 0, SKIPPED: 1, FAILED: 2}


@dataclass(frozen=True)
class RunCase:
    """One test case from one run: its identifier, status and duration in seconds."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes and classification for one test across runs."""

    identifier: str
    category: str
    runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flakiness: float
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Classified tests, ranked by flakiness then failure count."""

    run_count: int
    tests: tuple[TestFlakiness, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; missing means zero, invalid is an error."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


def _case_from_element(testcase: ET.Element) -> RunCase:
    """Build a :class:`RunCase` from one ``<testcase>`` element."""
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
    return RunCase(identifier, status, _duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> tuple[RunCase, ...]:
    """Parse one JUnit XML document into its test cases, in report order.

    Empty or whitespace-only input and suites without test cases yield an
    empty tuple.  Cases repeated under the same identifier within one run are
    merged: the worst status wins and durations are summed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, is not
            well-formed XML, or has a non-numeric or negative ``time``.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _UNSAFE_DECLARATION_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    merged: dict[str, RunCase] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        case = _case_from_element(element)
        previous = merged.get(case.identifier)
        if previous is None:
            merged[case.identifier] = case
        else:
            status = max(previous.status, case.status, key=_STATUS_SEVERITY.__getitem__)
            merged[case.identifier] = RunCase(
                case.identifier, status, previous.duration + case.duration
            )
    return tuple(merged.values())


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; zero for an empty sequence."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) with integers
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify chronological pass/fail statuses (skipped already removed)."""
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    first_fail = statuses.index(FAILED)
    if first_fail > 0 and all(status == FAILED for status in statuses[first_fail:]):
        return NEWLY_REGRESSED
    return FLAKY


def aggregate_runs(runs: Sequence[Iterable[RunCase]]) -> FlakinessReport:
    """Aggregate ordered runs of :class:`RunCase` into a :class:`FlakinessReport`.

    ``runs`` is chronological: index 0 is the oldest run.
    """
    history: dict[str, list[RunCase]] = {}
    skipped_counts: dict[str, int] = {}
    for run in runs:
        for case in run:
            if case.status == SKIPPED:
                skipped_counts[case.identifier] = skipped_counts.get(case.identifier, 0) + 1
                history.setdefault(case.identifier, [])
            else:
                history.setdefault(case.identifier, []).append(case)

    results: list[TestFlakiness] = []
    for identifier, cases in history.items():
        if not cases:
            continue  # only ever skipped: no evidence either way
        statuses = [case.status for case in cases]
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        executed = len(statuses)
        transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
        flakiness = transitions / (executed - 1) if executed > 1 else 0.0
        results.append(
            TestFlakiness(
                identifier=identifier,
                category=_classify(statuses),
                runs=executed,
                passed=passed,
                failed=failed,
                skipped=skipped_counts.get(identifier, 0),
                pass_rate=passed / executed,
                flakiness=flakiness,
                duration_p95=_p95([case.duration for case in cases]),
            )
        )

    results.sort(key=lambda t: (-t.flakiness, -t.failed, t.identifier))
    return FlakinessReport(run_count=len(runs), tests=tuple(results))


def analyze_runs(xml_documents: Sequence[str]) -> FlakinessReport:
    """Parse chronological JUnit XML documents (oldest first) and classify tests.

    Raises:
        TypeError: if ``xml_documents`` is a string or contains a non-string.
        ValueError: as for :func:`parse_junit_run`.
    """
    if isinstance(xml_documents, str):
        raise TypeError("xml_documents must be a sequence of str, not str")
    return aggregate_runs([parse_junit_run(doc) for doc in xml_documents])


def to_json(report: FlakinessReport) -> str:
    """Render the report as JSON with sorted keys and ranked test order."""
    payload = {
        "run_count": report.run_count,
        "tests": [
            {
                "category": test.category,
                "duration_p95": test.duration_p95,
                "failed": test.failed,
                "flakiness": test.flakiness,
                "identifier": test.identifier,
                "pass_rate": test.pass_rate,
                "passed": test.passed,
                "runs": test.runs,
                "skipped": test.skipped,
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2)


def _cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranked order."""
    lines = [
        f"Runs analyzed: {report.run_count}",
        "",
        "| Rank | Test | Category | Runs | Pass rate | Failures | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_cell(test.identifier)} | {test.category} | {test.runs} "
            f"| {test.pass_rate * 100:.2f}% | {test.failed} "
            f"| {test.flakiness:.2f} | {test.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
