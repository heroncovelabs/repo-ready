"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

:func:`parse_junit_testsuites` turns one JUnit XML report (``<testsuites>`` or
a bare ``<testsuite>``) into a tuple of :class:`TestCase` outcomes, using only
:mod:`xml.etree.ElementTree`.  Any document containing a ``<!DOCTYPE`` or
``<!ENTITY`` marker is rejected fail-closed *before* parsing, so no entity is
ever declared or expanded.  Error messages never echo document content.

:func:`analyze_runs` takes the outcomes of several CI runs, given oldest first,
and classifies every executed test as one of:

``stable_pass``
    executed and passed in every run that executed it.
``stable_fail``
    executed and failed in every run that executed it.
``newly_regressed``
    passed in the earlier executed runs, then failed in every later one
    (exactly one pass-to-fail transition).
``flaky``
    any other mixed history, i.e. the status changed more than once or
    recovered from a failure.

Skipped runs are not executed: they are excluded from pass rates and from the
transition history.  A test that was only ever skipped is not classified and
is listed separately as ``skipped_only``.

Pass rates are exact fractions ``passed / executed`` rounded to four decimals.
``flakiness_score`` is ``transitions / (executed - 1)`` (0 for a single
execution), also rounded to four decimals.  ``duration_p95`` is the
nearest-rank 95th percentile of the recorded durations of executed attempts.

:func:`to_json` and :func:`to_markdown` render a report deterministically:
tests are ranked by flakiness score, then failing run count, then identifier.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_UNSAFE_MARKER_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_PERCENTILE = 95
_DIGITS = 4


class JUnitRejectedError(ValueError):
    """Raised for JUnit payloads that are unsafe or not well-formed XML."""


@dataclass(frozen=True)
class TestCase:
    """One ``<testcase>`` outcome from a single run.

    ``identifier`` is ``classname.name`` (or ``name`` alone when there is no
    class).  ``duration`` is the ``time`` attribute in seconds, or ``None``
    when it is absent or not a number.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float | None = None


@dataclass(frozen=True)
class TestResult:
    """Aggregated history of one executed test across the ordered runs."""

    identifier: str
    classification: str
    executed_runs: int
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    pass_rate: float
    transitions: int
    flakiness_score: float
    duration_p95: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results plus run-level counts."""

    total_runs: int
    tests: tuple[TestResult, ...]
    skipped_only: tuple[str, ...]

    def counts(self) -> dict[str, int]:
        """Number of tests per classification, including zero counts."""
        tally = Counter(test.classification for test in self.tests)
        return {name: tally.get(name, 0) for name in CLASSIFICATIONS}


def parse_junit_testsuites(xml_text: str) -> tuple[TestCase, ...]:
    """Parse one JUnit XML report into its test case outcomes, in document order.

    Namespaces are ignored and ``<testcase>`` elements are counted at any
    nesting depth.  A case with a ``<failure>`` or ``<error>`` child fails, a
    case with a ``<skipped>`` child is skipped, and any other case passes.
    Empty or whitespace-only input, and documents with no test cases, yield an
    empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a ``str``.
        JUnitRejectedError: if the document contains a DOCTYPE or ENTITY
            declaration, or is not well-formed XML.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if not xml_text.strip():
        return ()
    if _UNSAFE_MARKER_RE.search(xml_text):
        raise JUnitRejectedError(
            "JUnit XML with a DOCTYPE or ENTITY declaration is rejected"
        )
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise JUnitRejectedError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return tuple(
        _testcase_outcome(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _testcase_outcome(element: ET.Element) -> TestCase:
    name = (element.get("name") or "").strip()
    classname = (element.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in element}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED

    duration: float | None
    try:
        duration = float(element.get("time"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        duration = None
    else:
        if not math.isfinite(duration) or duration < 0:
            duration = None
    return TestCase(identifier=identifier, status=status, duration=duration)


def _run_status(cases: Iterable[TestCase]) -> dict[str, tuple[str, list[float]]]:
    """Collapse one run to ``identifier -> (status, executed durations)``.

    A test that appears several times in one run (for example retries) is
    failed if any attempt failed, else passed if any attempt passed, else
    skipped.  Durations of all executed attempts are kept.
    """
    merged: dict[str, tuple[str, list[float]]] = {}
    for case in cases:
        status, durations = merged.get(case.identifier, (SKIPPED, []))
        if case.status == FAILED or status == FAILED:
            status = FAILED
        elif case.status == PASSED:
            status = PASSED
        if case.status != SKIPPED and case.duration is not None:
            durations = [*durations, case.duration]
        merged[case.identifier] = (status, durations)
    return merged


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = -(-_PERCENTILE * len(ordered) // 100)  # ceil(0.95 * n), exact
    return ordered[rank - 1]


def _classify(outcomes: Sequence[bool]) -> tuple[str, int]:
    """Classify an executed history (True = passed) and count its transitions."""
    transitions = sum(1 for prev, cur in zip(outcomes, outcomes[1:]) if prev != cur)
    if all(outcomes):
        return STABLE_PASS, transitions
    if not any(outcomes):
        return STABLE_FAIL, transitions
    if transitions == 1 and outcomes[0] and not outcomes[-1]:
        return NEWLY_REGRESSED, transitions
    return FLAKY, transitions


def analyze_runs(runs: Iterable[Iterable[TestCase]]) -> FlakinessReport:
    """Aggregate ordered CI runs (oldest first) into a :class:`FlakinessReport`.

    Each run is an iterable of :class:`TestCase`.  Runs are not reordered; a
    test absent from a run is simply not executed in that run.  Empty runs
    count towards ``total_runs`` but contribute no test history.
    """
    history: dict[str, list[tuple[str, list[float]]]] = {}
    total_runs = 0
    for run in runs:
        total_runs += 1
        for identifier, entry in _run_status(run).items():
            history.setdefault(identifier, []).append(entry)

    results: list[TestResult] = []
    skipped_only: list[str] = []
    for identifier in sorted(history):
        entries = history[identifier]
        executed = [entry for entry in entries if entry[0] != SKIPPED]
        if not executed:
            skipped_only.append(identifier)
            continue
        outcomes = [status == PASSED for status, _ in executed]
        classification, transitions = _classify(outcomes)
        passed = sum(outcomes)
        failed = len(outcomes) - passed
        durations = [value for _, values in executed for value in values]
        p95 = _p95(durations)
        results.append(
            TestResult(
                identifier=identifier,
                classification=classification,
                executed_runs=len(outcomes),
                passed_runs=passed,
                failed_runs=failed,
                skipped_runs=len(entries) - len(outcomes),
                pass_rate=_round(Fraction(passed, len(outcomes))),
                transitions=transitions,
                flakiness_score=_round(
                    Fraction(transitions, len(outcomes) - 1)
                    if len(outcomes) > 1
                    else Fraction(0)
                ),
                duration_p95=None if p95 is None else round(p95, 6),
            )
        )

    results.sort(key=lambda t: (-t.flakiness_score, -t.failed_runs, t.identifier))
    return FlakinessReport(
        total_runs=total_runs,
        tests=tuple(results),
        skipped_only=tuple(skipped_only),
    )


def _round(value: Fraction) -> float:
    return float(round(value, _DIGITS))


def to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON (sorted keys, 2-space indent)."""
    payload = {
        "total_runs": report.total_runs,
        "classification_counts": report.counts(),
        "tests": [
            {
                "rank": rank,
                "identifier": test.identifier,
                "classification": test.classification,
                "executed_runs": test.executed_runs,
                "passed_runs": test.passed_runs,
                "failed_runs": test.failed_runs,
                "skipped_runs": test.skipped_runs,
                "pass_rate": test.pass_rate,
                "transitions": test.transitions,
                "flakiness_score": test.flakiness_score,
                "duration_p95": test.duration_p95,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
        "skipped_only": list(report.skipped_only),
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render a triage table ranked like :func:`to_json`."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.total_runs}",
        "",
        "## Classification counts",
        "",
        "| Classification | Tests |",
        "| --- | ---: |",
    ]
    for name, count in report.counts().items():
        lines.append(f"| {name} | {count} |")

    lines += [
        "",
        "## Ranked tests",
        "",
        "| Rank | Test | Classification | Executed | Passed | Failed | Skipped "
        "| Pass rate | Transitions | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        p95 = "" if test.duration_p95 is None else f"{test.duration_p95:.6f}"
        lines.append(
            f"| {rank} | {_cell(test.identifier)} | {test.classification} "
            f"| {test.executed_runs} | {test.passed_runs} | {test.failed_runs} "
            f"| {test.skipped_runs} | {test.pass_rate:.4f} | {test.transitions} "
            f"| {test.flakiness_score:.4f} | {p95} |"
        )
    if not report.tests:
        lines.append("| - | (no executed tests) |  |  |  |  |  |  |  |  |  |")

    if report.skipped_only:
        lines += ["", "## Skipped only (not classified)", ""]
        lines += [f"- {_cell(identifier)}" for identifier in report.skipped_only]
    return "\n".join(lines) + "\n"
