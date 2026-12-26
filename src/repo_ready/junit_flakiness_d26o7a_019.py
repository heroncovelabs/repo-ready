"""Multi-run JUnit XML aggregation with a deterministic flaky-test classifier.

:func:`parse_junit_xml` reads one JUnit XML report with the standard library
:mod:`xml.etree.ElementTree`.  Any document that mentions a ``<!DOCTYPE`` or
``<!ENTITY`` declaration is rejected *before* parsing (fail-closed), so no
entity is ever defined or expanded.

:func:`aggregate_runs` takes the reports of an ordered list of CI runs
(oldest first) and classifies every test that executed at least once:

``stable_pass``
    every executed outcome passed.
``stable_fail``
    every executed outcome failed.
``newly_regressed``
    the test passed in every earlier executed run and fails in the latest one.
``flaky``
    any other mix of passes and failures.

Skipped outcomes are excluded from pass rates and classification; a test that
was only ever skipped is listed under ``skipped_only`` instead.

:func:`to_json` and :func:`to_markdown` render the report deterministically:
tests are ranked by flakiness score (descending), then failure count
(descending), then identifier (ascending).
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

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_UNSAFE_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


class JUnitFlakinessError(ValueError):
    """Raised for unsafe, malformed or unsupported JUnit input."""


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` outcome from a single report."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestAggregate:
    """Cross-run statistics and classification for one test identifier."""

    identifier: str
    classification: str
    executions: int
    passes: int
    failures: int
    skipped: int
    pass_rate: float
    flakiness_score: float
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Result of aggregating an ordered series of CI runs."""

    run_count: int
    tests: tuple[TestAggregate, ...]
    skipped_only: tuple[str, ...]

    def by_classification(self) -> dict[str, tuple[str, ...]]:
        """Return sorted identifiers grouped by classification."""
        groups: dict[str, list[str]] = {
            STABLE_PASS: [],
            STABLE_FAIL: [],
            FLAKY: [],
            NEWLY_REGRESSED: [],
        }
        for test in self.tests:
            groups[test.classification].append(test.identifier)
        return {key: tuple(sorted(value)) for key, value in groups.items()}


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
        raise JUnitFlakinessError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise JUnitFlakinessError("testcase time must be a finite non-negative number")
    return value


def _case_from_element(element: ET.Element) -> CaseResult:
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
    return CaseResult(
        identifier=identifier,
        status=status,
        duration=_parse_duration(element.get("time")),
    )


def parse_junit_xml(xml_text: str) -> list[CaseResult]:
    """Parse one JUnit XML report into its ``<testcase>`` outcomes.

    The root element must be ``<testsuites>`` or ``<testsuite>``; namespaces
    are ignored.  Empty suites (or an empty ``<testsuites/>``) yield ``[]``.
    Duplicate identifiers within one report are merged by
    :func:`aggregate_runs`.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        JUnitFlakinessError: on DOCTYPE/ENTITY declarations, malformed XML,
            an unexpected root element, or an invalid ``time`` attribute.
            Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if _UNSAFE_DECL_RE.search(text):
        raise JUnitFlakinessError("JUnit XML with DOCTYPE or ENTITY is rejected")
    if not text.strip():
        raise JUnitFlakinessError("JUnit XML document is empty")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise JUnitFlakinessError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    if _local_name(root.tag) not in {"testsuites", "testsuite"}:
        raise JUnitFlakinessError("JUnit root element must be testsuites or testsuite")

    return [
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    ]


def _merge_run(cases: Iterable[CaseResult]) -> dict[str, tuple[str, float]]:
    """Collapse one run's cases to identifier -> (status, total duration).

    A failure anywhere wins, then a pass, else the test is skipped.
    """
    merged: dict[str, tuple[str, float]] = {}
    for case in cases:
        status, duration = merged.get(case.identifier, (SKIPPED, 0.0))
        rank = {SKIPPED: 0, PASSED: 1, FAILED: 2}
        if rank[case.status] > rank[status]:
            status = case.status
        merged[case.identifier] = (status, duration + case.duration)
    return merged


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; 0.0 for an empty sequence."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(outcomes: Sequence[bool]) -> str:
    """Classify an ordered sequence of executed outcomes (True = pass)."""
    if all(outcomes):
        return STABLE_PASS
    if not any(outcomes):
        return STABLE_FAIL
    if outcomes[-1] is False and all(outcomes[:-1]):
        return NEWLY_REGRESSED
    return FLAKY


def aggregate_runs(runs: Sequence[Iterable[CaseResult]]) -> FlakinessReport:
    """Aggregate ordered CI runs (oldest first) into a :class:`FlakinessReport`.

    Each element of ``runs`` is the list of :class:`CaseResult` values of one
    run, as returned by :func:`parse_junit_xml`.  A test absent from a run
    contributes no outcome to that run.
    """
    run_list = [_merge_run(run) for run in runs]

    history: dict[str, list[tuple[bool, float]]] = {}
    skipped_counts: dict[str, int] = {}
    seen: set[str] = set()
    for run in run_list:
        for identifier, (status, duration) in run.items():
            seen.add(identifier)
            if status == SKIPPED:
                skipped_counts[identifier] = skipped_counts.get(identifier, 0) + 1
            else:
                history.setdefault(identifier, []).append(
                    (status == PASSED, duration)
                )

    tests: list[TestAggregate] = []
    for identifier in sorted(history):
        events = history[identifier]
        outcomes = [passed for passed, _ in events]
        executions = len(outcomes)
        passes = sum(outcomes)
        failures = executions - passes
        transitions = sum(
            1 for before, after in zip(outcomes, outcomes[1:]) if before != after
        )
        flakiness = transitions / (executions - 1) if executions > 1 else 0.0
        tests.append(
            TestAggregate(
                identifier=identifier,
                classification=_classify(outcomes),
                executions=executions,
                passes=passes,
                failures=failures,
                skipped=skipped_counts.get(identifier, 0),
                pass_rate=passes / executions,
                flakiness_score=flakiness,
                duration_p95=_p95([duration for _, duration in events]),
            )
        )

    tests.sort(key=lambda t: (-t.flakiness_score, -t.failures, t.identifier))
    skipped_only = tuple(sorted(seen - set(history)))
    return FlakinessReport(
        run_count=len(run_list), tests=tuple(tests), skipped_only=skipped_only
    )


def aggregate_xml_reports(reports: Sequence[str]) -> FlakinessReport:
    """Parse each JUnit XML string (oldest run first) and aggregate them."""
    return aggregate_runs([parse_junit_xml(text) for text in reports])


def to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-serialisable mapping with stable key ordering."""
    return {
        "run_count": report.run_count,
        "classifications": {
            key: list(value) for key, value in report.by_classification().items()
        },
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "identifier": t.identifier,
                "classification": t.classification,
                "executions": t.executions,
                "passes": t.passes,
                "failures": t.failures,
                "skipped": t.skipped,
                "pass_rate": t.pass_rate,
                "flakiness_score": t.flakiness_score,
                "duration_p95": t.duration_p95,
            }
            for t in report.tests
        ],
    }


def to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render a triage table ranked by flakiness, then failure count."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Runs | Passes | Failures | Skipped "
        "| Pass rate | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, t in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(t.identifier)} | {t.classification} "
            f"| {t.executions} | {t.passes} | {t.failures} | {t.skipped} "
            f"| {t.pass_rate:.4f} | {t.flakiness_score:.4f} | {t.duration_p95:.3f} |"
        )
    if report.skipped_only:
        lines += ["", "Skipped in every run: " + ", ".join(
            _md_cell(name) for name in report.skipped_only
        )]
    return "\n".join(lines) + "\n"
