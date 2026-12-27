"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is one JUnit XML document (``str`` or ``bytes``).  Runs are passed
in chronological order, oldest first.  Every ``<testcase>`` is reduced to one
outcome per run: ``passed``, ``failed`` or ``skipped``.

Classification of a test uses only its executed outcomes (passed or failed),
so skipped runs neither count towards the pass rate nor break a streak:

* ``stable_pass``: executed at least once and never failed.
* ``stable_fail``: executed at least once and never passed.
* ``newly_regressed``: passed for a while, then failed in every later
  executed run (exactly one pass-to-fail transition).
* ``flaky``: any other mixed history, including recoveries.

Tests whose every run was skipped have no executed outcome to classify; they
are listed separately as ``skipped_only``.

XML is parsed with :mod:`xml.etree.ElementTree` through an ``XMLParser`` whose
target rejects the ``doctype`` event.  The parser emits that event itself when
it meets ``<!DOCTYPE``, whatever the encoding (UTF-8, UTF-16 with or without a
byte order mark, or text), so entity declarations are refused before any
entity can be defined.  The check does not depend on scanning the bytes or the
decoded text.  Error messages never echo document content.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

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
_P95_NUMERATOR = 95
_P95_DENOMINATOR = 100


class JUnitReportError(ValueError):
    """A JUnit document was rejected.  The message never includes its content."""


class _RejectDoctypeBuilder(ET.TreeBuilder):
    """Tree builder that refuses the DOCTYPE event, the only place entities are declared."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise JUnitReportError("JUnit XML with a DOCTYPE declaration is not supported")


@dataclass(frozen=True)
class TestCase:
    """One ``<testcase>`` element of a single run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration_s: float


@dataclass(frozen=True)
class TestHistory:
    """Aggregated history of one test across ordered runs.

    ``pass_rate`` is ``passed / executed``; tests with no executed run are
    reported as ``skipped_only`` instead.  ``flakiness`` is the
    fraction of consecutive executed outcome pairs that differ, as an exact
    fraction.  ``duration_p95_s`` is the nearest-rank 95th percentile of the
    per-run durations of executed runs.
    """

    identifier: str
    classification: str
    runs: int
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    transitions: int
    flakiness: Fraction
    duration_p95_s: float


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_junit_runs`.

    ``tests`` is ranked by flakiness (highest first), then failure count
    (highest first), then identifier.  ``skipped_only`` is sorted.
    """

    run_count: int
    tests: tuple[TestHistory, ...]
    skipped_only: tuple[str, ...]

    def class_counts(self) -> dict[str, int]:
        """Number of tests per classification, for every classification."""
        counts = dict.fromkeys(CLASSIFICATIONS, 0)
        for test in self.tests:
            counts[test.classification] += 1
        return counts


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise JUnitReportError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise JUnitReportError("invalid testcase time attribute")
    return value


def _case_from_element(element: ET.Element) -> TestCase:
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
    return TestCase(
        identifier=identifier,
        status=status,
        duration_s=_parse_duration(element.get("time")),
    )


def parse_junit_report(document: str | bytes) -> tuple[TestCase, ...]:
    """Parse one JUnit XML document into its test cases, in document order.

    Every ``<testcase>`` at any depth is included; namespaces are ignored.  A
    case with a ``<failure>`` or ``<error>`` child fails, one with a
    ``<skipped>`` child is skipped, and any other case passed.  A blank
    document or a suite with no test cases yields an empty tuple.

    Raises:
        TypeError: if ``document`` is neither ``str`` nor ``bytes``.
        JUnitReportError: if the document declares a DOCTYPE (including
            entity declarations), is not well-formed, or has an invalid
            ``time`` attribute.  It is a ``ValueError`` subclass.
    """
    if isinstance(document, str):
        data: str | bytes = document
        blank = not document.strip()
    elif isinstance(document, (bytes, bytearray)):
        data = bytes(document)
        blank = not data.strip()
    else:
        raise TypeError("document must be str or bytes")
    if blank:
        return ()

    parser = ET.XMLParser(target=_RejectDoctypeBuilder())
    try:
        parser.feed(data)
        root = parser.close()
    except JUnitReportError:
        raise
    except ET.ParseError as exc:
        line, column = exc.position
        raise JUnitReportError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    return tuple(
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _run_outcomes(cases: Iterable[TestCase]) -> dict[str, tuple[str, float]]:
    """Collapse one run's cases per identifier into (status, total duration).

    A test failing in any of its cases fails; otherwise it passes if any case
    passed; otherwise it is skipped.  Durations are summed.
    """
    grouped: dict[str, list[TestCase]] = {}
    for case in cases:
        grouped.setdefault(case.identifier, []).append(case)

    outcomes: dict[str, tuple[str, float]] = {}
    for identifier, group in grouped.items():
        statuses = {case.status for case in group}
        if FAILED in statuses:
            status = FAILED
        elif PASSED in statuses:
            status = PASSED
        else:
            status = SKIPPED
        duration = math.fsum(case.duration_s for case in group)
        outcomes[identifier] = (status, duration)
    return outcomes


def _nearest_rank_p95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    rank = (_P95_NUMERATOR * len(ordered) + _P95_DENOMINATOR - 1) // _P95_DENOMINATOR
    return ordered[rank - 1]


def _classify(
    identifier: str,
    statuses: Sequence[str],
    durations: Sequence[float],
) -> TestHistory:
    """Build the history of one test from its per-run statuses, oldest first."""
    executed_statuses = [status for status in statuses if status != SKIPPED]
    executed_durations = [
        duration for status, duration in zip(statuses, durations) if status != SKIPPED
    ]
    executed = len(executed_statuses)
    passed = executed_statuses.count(PASSED)
    failed = executed_statuses.count(FAILED)
    transitions = sum(
        1 for prev, cur in zip(executed_statuses, executed_statuses[1:]) if prev != cur
    )
    flakiness = Fraction(transitions, executed - 1) if executed > 1 else Fraction(0)

    if failed == 0:
        classification = STABLE_PASS
    elif passed == 0:
        classification = STABLE_FAIL
    elif transitions == 1 and executed_statuses[0] == PASSED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    return TestHistory(
        identifier=identifier,
        classification=classification,
        runs=len(statuses),
        executed=executed,
        passed=passed,
        failed=failed,
        skipped=len(statuses) - executed,
        pass_rate=passed / executed,
        transitions=transitions,
        flakiness=flakiness,
        duration_p95_s=_nearest_rank_p95(executed_durations),
    )


def analyze_junit_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Aggregate JUnit XML documents from ordered CI runs and classify each test.

    ``documents`` is ordered oldest first; transitions are taken in that order.
    Output does not depend on the order of test cases within a document.

    Raises:
        TypeError: if ``documents`` is a ``str``/``bytes`` value rather than a
            sequence of documents, or an element is neither.
        JUnitReportError: if any document is rejected (see
            :func:`parse_junit_report`).  No partial result is returned.
    """
    if isinstance(documents, (str, bytes, bytearray)):
        raise TypeError("documents must be a sequence of JUnit documents")

    per_run = [_run_outcomes(parse_junit_report(doc)) for doc in documents]

    identifiers = sorted({identifier for run in per_run for identifier in run})
    tests: list[TestHistory] = []
    skipped_only: list[str] = []
    for identifier in identifiers:
        seen = [run[identifier] for run in per_run if identifier in run]
        statuses = [status for status, _ in seen]
        if all(status == SKIPPED for status in statuses):
            skipped_only.append(identifier)
            continue
        durations = [duration for _, duration in seen]
        tests.append(_classify(identifier, statuses, durations))

    tests.sort(key=lambda t: (-t.flakiness, -t.failed, t.identifier))
    return FlakinessReport(
        run_count=len(per_run),
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )


def report_to_dict(report: FlakinessReport) -> dict[str, Any]:
    """Return a JSON-ready mapping with ranked tests and per-class counts."""
    return {
        "run_count": report.run_count,
        "class_counts": report.class_counts(),
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "runs": test.runs,
                "executed": test.executed,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": test.pass_rate,
                "transitions": test.transitions,
                "flakiness": float(test.flakiness),
                "duration_p95_s": test.duration_p95_s,
            }
            for test in report.tests
        ],
        "skipped_only": list(report.skipped_only),
    }


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON (sorted keys, two-space indent)."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(value: str) -> str:
    return value.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render a triage table ranked like :attr:`FlakinessReport.tests`."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.run_count}",
        "",
    ]
    if not report.tests:
        lines.append("No tests with an executed outcome.")
    else:
        lines.extend(
            [
                "| Rank | Test | Classification | Executed | Passed | Failed "
                "| Pass rate | Transitions | Flakiness | p95 (s) |",
                "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for rank, test in enumerate(report.tests, start=1):
            lines.append(
                f"| {rank} | {_md_cell(test.identifier)} | {test.classification} "
                f"| {test.executed} | {test.passed} | {test.failed} "
                f"| {test.pass_rate:.6f} | {test.transitions} "
                f"| {float(test.flakiness):.6f} | {test.duration_p95_s:.6f} |"
            )
    if report.skipped_only:
        lines.extend(["", "## Skipped in every run", ""])
        lines.extend(f"- {_md_cell(identifier)}" for identifier in report.skipped_only)
    return "\n".join(lines) + "\n"


__all__ = [
    "CLASSIFICATIONS",
    "FLAKY",
    "NEWLY_REGRESSED",
    "STABLE_FAIL",
    "STABLE_PASS",
    "FlakinessReport",
    "JUnitReportError",
    "TestCase",
    "TestHistory",
    "analyze_junit_runs",
    "parse_junit_report",
    "render_json",
    "render_markdown",
    "report_to_dict",
]
