"""Parse ordered JUnit XML runs and classify tests as stable or flaky.

``parse_junit_xml`` reads one JUnit XML document with :mod:`xml.etree.ElementTree`
and returns one :class:`CaseResult` per ``<testcase>``.  Any document containing
a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before parsing, so no
internal or external entities are defined or expanded (fail-closed).

``analyze_runs`` takes CI runs in chronological order and folds them into a
:class:`FlakinessReport`.  Skipped outcomes are ignored for classification and
pass rates.  Each test is classified as:

- ``stable_pass``: every executed outcome passed;
- ``stable_fail``: every executed outcome failed;
- ``newly_regressed``: passed in some earlier runs, then failed in every
  run since the first failure (a one-way pass-to-fail transition);
- ``flaky``: any other mix of passes and failures.

Tests that were only ever skipped are listed separately and not classified.

``to_json`` and ``to_markdown`` render the report deterministically.  Tests are
ranked by flakiness, then failure count, then identifier.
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
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_UNSAFE_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` from a single JUnit document.

    ``identifier`` is ``classname.name`` (or ``name`` alone, or ``<unnamed>``).
    ``duration`` is the ``time`` attribute in seconds (0.0 when absent).
    """

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestSummary:
    """Aggregated history of one test across the analysed runs.

    ``pass_rate`` is ``passed / (passed + failed)`` over executed runs.
    ``p95_duration`` is the nearest-rank 95th percentile of executed durations.
    ``transitions`` counts status changes between consecutive executed runs and
    ``flakiness`` is ``transitions / (executed_runs - 1)`` (0.0 for one run).
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executed_runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    p95_duration: float
    transitions: int
    flakiness: float


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_runs`.

    ``tests`` is ranked by flakiness, then failure count, then identifier.
    ``skipped_only`` holds sorted identifiers never executed in any run.
    """

    __test__ = False  # not a pytest test class

    run_ids: tuple[str, ...]
    tests: tuple[TestSummary, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a JUnit ``time`` attribute; missing or blank means 0.0."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


def _case_from_element(testcase: ET.Element) -> CaseResult:
    """Build a :class:`CaseResult` from one ``<testcase>`` element."""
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
    return CaseResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document (``<testsuites>`` or ``<testsuite>``).

    Every ``<testcase>`` in the document is returned in report order, whatever
    its nesting; XML namespaces are ignored.  A case with a ``<failure>`` or
    ``<error>`` child is failed, one with a ``<skipped>`` child is skipped, and
    any other case passed.  Empty or whitespace-only input and suites without
    cases yield an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, or has an invalid ``time`` attribute.  Messages
            never include document content.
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
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _fold_run(cases: Iterable[CaseResult]) -> dict[str, tuple[str, float]]:
    """Collapse duplicate identifiers within one run.

    Status precedence is failed > passed > skipped; durations are summed.
    """
    grouped: dict[str, list[CaseResult]] = {}
    for case in cases:
        grouped.setdefault(case.identifier, []).append(case)

    folded: dict[str, tuple[str, float]] = {}
    for identifier, group in grouped.items():
        statuses = {case.status for case in group}
        if FAILED in statuses:
            status = FAILED
        elif PASSED in statuses:
            status = PASSED
        else:
            status = SKIPPED
        folded[identifier] = (status, math.fsum(case.duration for case in group))
    return folded


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile: the value at rank ceil(0.95 * n)."""
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # exact integer ceiling
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify a test from its executed statuses in run order."""
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    first_failure = statuses.index(FAILED)
    if (
        first_failure > 0
        and all(status == PASSED for status in statuses[:first_failure])
        and all(status == FAILED for status in statuses[first_failure:])
    ):
        return NEWLY_REGRESSED
    return FLAKY


def _summarize(identifier: str, history: Sequence[tuple[str, float]]) -> TestSummary:
    """Build a :class:`TestSummary` from the outcomes of one test, in run order.

    ``history`` holds one ``(status, duration)`` pair per run the test appeared
    in, skipped runs included.
    """
    skipped = sum(1 for status, _ in history if status == SKIPPED)
    executed = [(status, duration) for status, duration in history if status != SKIPPED]
    statuses = [status for status, _ in executed]
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)
    transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    flakiness = transitions / (len(statuses) - 1) if len(statuses) > 1 else 0.0
    return TestSummary(
        identifier=identifier,
        classification=_classify(statuses),
        executed_runs=len(statuses),
        passed=passed,
        failed=failed,
        skipped=skipped,
        pass_rate=passed / (passed + failed),
        p95_duration=_p95([duration for _, duration in executed]),
        transitions=transitions,
        flakiness=flakiness,
    )


def analyze_runs(runs: Sequence[tuple[str, str]]) -> FlakinessReport:
    """Analyse ``(run_id, junit_xml)`` pairs given in chronological order.

    A test absent from a run contributes no outcome for that run.  Any parse
    error from :func:`parse_junit_xml` propagates unchanged.
    """
    run_ids: list[str] = []
    history: dict[str, list[tuple[str, float]]] = {}
    for run_id, xml_text in runs:
        run_ids.append(run_id)
        for identifier, outcome in _fold_run(parse_junit_xml(xml_text)).items():
            history.setdefault(identifier, []).append(outcome)

    summaries: list[TestSummary] = []
    skipped_only: list[str] = []
    for identifier in sorted(history):
        outcomes = history[identifier]
        if all(status == SKIPPED for status, _ in outcomes):
            skipped_only.append(identifier)
        else:
            summaries.append(_summarize(identifier, outcomes))

    ranked = sorted(summaries, key=lambda t: (-t.flakiness, -t.failed, t.identifier))
    return FlakinessReport(
        run_ids=tuple(run_ids),
        tests=tuple(ranked),
        skipped_only=tuple(skipped_only),
    )


def to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON (sorted keys, trailing newline)."""
    counts = {name: 0 for name in CLASSIFICATIONS}
    for test in report.tests:
        counts[test.classification] += 1
    payload = {
        "runs": list(report.run_ids),
        "summary": {
            "classified": len(report.tests),
            "counts": counts,
            "skipped_only": len(report.skipped_only),
        },
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "executed_runs": test.executed_runs,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": test.pass_rate,
                "p95_duration_seconds": test.p95_duration,
                "transitions": test.transitions,
                "flakiness": test.flakiness,
            }
            for test in report.tests
        ],
        "skipped_only": list(report.skipped_only),
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    """Make text safe for a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table ranked by flakiness."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {len(report.run_ids)}",
        "",
    ]
    if not report.tests:
        lines.append("_No executed tests._")
    else:
        lines += [
            "| Rank | Test | Classification | Runs | Passed | Failed | Skipped "
            "| Pass rate | p95 (s) | Flakiness |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for rank, test in enumerate(report.tests, start=1):
            lines.append(
                f"| {rank} | {_cell(test.identifier)} | {test.classification} "
                f"| {test.executed_runs} | {test.passed} | {test.failed} "
                f"| {test.skipped} | {test.pass_rate * 100:.2f}% "
                f"| {test.p95_duration:.3f} | {test.flakiness:.3f} |"
            )
    if report.skipped_only:
        lines += ["", "## Skipped only", ""]
        lines += [f"- {_cell(identifier)}" for identifier in report.skipped_only]
    return "\n".join(lines) + "\n"
