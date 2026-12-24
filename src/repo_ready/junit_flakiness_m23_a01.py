"""Aggregate JUnit XML reports across ordered CI runs and classify flakiness.

``analyze_runs`` takes JUnit XML reports ordered oldest to newest and assigns
each test one classification from the executed (passed or failed) outcomes:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: passed in every run up to a single transition, then
  failed in every run after it;
- ``flaky``: any other mix of passes and failures.

Skipped outcomes are not evidence either way: they are counted but excluded
from the pass rate and the classification.  Tests with no executed outcome
are left out of the report.

XML is parsed with :mod:`xml.etree.ElementTree`.  Any ``<!DOCTYPE`` or
``<!ENTITY`` declaration is rejected before parsing (fail-closed).

``to_json`` and ``to_markdown`` render the report deterministically: tests are
ranked by flip count (how often the outcome changes between consecutive
executed runs), then by failure count, then by identifier.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_PASSED = "passed"
_FAILED = "failed"
_SKIPPED = "skipped"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_UNSAFE_DECL_RE = re.compile(r"<!(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` element: identifier, normalized status and seconds."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history and classification of one test across runs.

    ``runs`` counts executed runs (passed or failed); ``pass_rate`` is
    ``passed / runs`` rounded to four decimals; ``duration_p95`` is the
    nearest-rank 95th percentile of the test's durations in executed runs.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flips: int
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results for an ordered series of CI runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _duration(testcase: ET.Element) -> float:
    """Return the ``time`` attribute of a ``<testcase>``; missing means 0.0."""
    raw = testcase.get("time")
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("JUnit testcase time must be a number") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("JUnit testcase time must be finite and non-negative")
    return value


def parse_junit_cases(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse every ``<testcase>`` in a JUnit XML report, in document order.

    A case with a ``<failure>`` or ``<error>`` child is failed, one with a
    ``<skipped>`` child is skipped, and any other case passed.  Empty or
    whitespace-only input yields no cases.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, is not
            well-formed XML, or has an invalid ``time`` attribute.  Messages
            never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _UNSAFE_DECL_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    cases: list[CaseResult] = []
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        name = (element.get("name") or "").strip()
        classname = (element.get("classname") or "").strip()
        identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"
        child_tags = {_local_name(child.tag) for child in element}
        if child_tags & _FAILURE_TAGS:
            status = _FAILED
        elif child_tags & _SKIPPED_TAGS:
            status = _SKIPPED
        else:
            status = _PASSED
        cases.append(CaseResult(identifier, status, _duration(element)))
    return tuple(cases)


def _combine(cases: Iterable[CaseResult]) -> tuple[str, float]:
    """Merge duplicate identifiers within one run: failed beats passed beats skipped."""
    cases = list(cases)
    statuses = {case.status for case in cases}
    if _FAILED in statuses:
        status = _FAILED
    elif _PASSED in statuses:
        status = _PASSED
    else:
        status = _SKIPPED
    return status, sum(case.duration for case in cases)


def _p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty list."""
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) in integers
    return ordered[rank - 1]


def _classify(statuses: list[str]) -> str:
    """Classify executed statuses (passed/failed) given in run order."""
    if all(status == _PASSED for status in statuses):
        return STABLE_PASS
    if all(status == _FAILED for status in statuses):
        return STABLE_FAIL
    flips = _flips(statuses)
    if flips == 1 and statuses[0] == _PASSED:
        return NEWLY_REGRESSED
    return FLAKY


def _flips(statuses: list[str]) -> int:
    """Count changes of outcome between consecutive executed runs."""
    return sum(1 for before, after in zip(statuses, statuses[1:]) if before != after)


def analyze_runs(runs: Iterable[str]) -> FlakinessReport:
    """Aggregate JUnit XML reports given oldest to newest and classify each test.

    Each run is parsed with :func:`parse_junit_cases`.  A test that appears in
    some runs only contributes the runs it appears in.  Tests whose outcomes
    are all skipped are omitted from the report.

    Raises:
        TypeError: if ``runs`` is not iterable of strings.
        ValueError: if any report is rejected by :func:`parse_junit_cases`.
    """
    history: dict[str, list[tuple[str, float]]] = {}
    run_count = 0
    for xml_text in runs:
        run_count += 1
        per_test: dict[str, list[CaseResult]] = {}
        for case in parse_junit_cases(xml_text):
            per_test.setdefault(case.identifier, []).append(case)
        for identifier, cases in per_test.items():
            history.setdefault(identifier, []).append(_combine(cases))

    tests: list[TestFlakiness] = []
    for identifier, outcomes in history.items():
        executed = [(status, duration) for status, duration in outcomes if status != _SKIPPED]
        if not executed:
            continue
        statuses = [status for status, _ in executed]
        passed = statuses.count(_PASSED)
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(statuses),
                runs=len(executed),
                passed=passed,
                failed=statuses.count(_FAILED),
                skipped=len(outcomes) - len(executed),
                pass_rate=round(passed / len(executed), 4),
                flips=_flips(statuses),
                duration_p95=_p95([duration for _, duration in executed]),
            )
        )

    tests.sort(key=lambda test: (-test.flips, -test.failed, test.identifier))
    return FlakinessReport(run_count=run_count, tests=tuple(tests))


def to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON (sorted keys, ranked tests)."""
    payload = {
        "run_count": report.run_count,
        "tests": [
            {
                "classification": test.classification,
                "duration_p95": test.duration_p95,
                "failed": test.failed,
                "flips": test.flips,
                "identifier": test.identifier,
                "pass_rate": test.pass_rate,
                "passed": test.passed,
                "runs": test.runs,
                "skipped": test.skipped,
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    """Escape a value for a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table, ranked like :func:`to_json`."""
    lines = [
        "# Flaky-test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Pass rate | Failed | Flips | p95 (s) |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_cell(test.identifier)} | {test.classification} "
            f"| {test.pass_rate:.4f} | {test.failed} | {test.flips} "
            f"| {test.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
