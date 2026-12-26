"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

:func:`parse_junit_xml` reads one JUnit XML report (``<testsuites>`` or a bare
``<testsuite>``) with :mod:`xml.etree.ElementTree`.  Any document containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before parsing, so no
entity is ever defined or expanded (fail-closed).

:func:`analyze_runs` aggregates an ordered sequence of such reports (oldest
first) and classifies each executed test as:

* ``stable_pass``      - every executed run passed;
* ``stable_fail``      - every executed run failed;
* ``newly_regressed``  - all earlier executed runs passed and the latest
  executed run failed;
* ``flaky``            - any other mix of passed and failed executed runs.

Skipped runs are excluded from pass-rate denominators and from classification.
Tests that were only ever skipped are reported in ``not_executed`` rather than
classified.  Output is deterministic: tests are sorted, JSON keys are sorted,
and Markdown rows are ranked by flakiness, then failure count, then identifier.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field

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
_UNSAFE_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


@dataclass(frozen=True)
class JUnitCase:
    """One ``<testcase>`` from a single report."""

    identifier: str
    status: str
    duration: float | None


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _case_from_element(element: ET.Element) -> JUnitCase:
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

    raw_time = element.get("time")
    duration: float | None = None
    if raw_time is not None and raw_time.strip():
        try:
            duration = float(raw_time)
        except ValueError:
            raise ValueError(f"invalid time attribute on test {identifier!r}") from None
        if not math.isfinite(duration) or duration < 0:
            raise ValueError(f"invalid time attribute on test {identifier!r}")
    return JUnitCase(identifier=identifier, status=status, duration=duration)


def parse_junit_xml(xml_text: str) -> tuple[JUnitCase, ...]:
    """Parse one JUnit XML report into its test cases, in document order.

    Empty or whitespace-only input and empty suites yield no cases.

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
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    return tuple(
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated multi-run statistics and classification for one test."""

    identifier: str
    classification: str
    runs: int
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flip_count: int
    flakiness: float
    duration_p95: float | None

    @property
    def sort_key(self) -> tuple[float, int, str]:
        return (-self.flakiness, -self.failed, self.identifier)


@dataclass(frozen=True)
class FlakinessReport:
    """Result of analyzing an ordered series of JUnit runs."""

    runs: int
    tests: tuple[TestFlakiness, ...]
    not_executed: tuple[str, ...] = field(default=())

    def by_classification(self, classification: str) -> tuple[TestFlakiness, ...]:
        return tuple(t for t in self.tests if t.classification == classification)


def _fold_run(cases: Sequence[JUnitCase]) -> dict[str, tuple[str, float | None]]:
    """Collapse duplicate identifiers within one run.

    A failure in any copy wins over passed, which wins over skipped.  Durations
    of duplicate copies are summed when all copies report a time.
    """
    rank = {SKIPPED: 0, PASSED: 1, FAILED: 2}
    folded: dict[str, tuple[str, float | None]] = {}
    for case in cases:
        if case.identifier in folded:
            status, duration = folded[case.identifier]
            if rank[case.status] > rank[status]:
                status = case.status
            if duration is not None and case.duration is not None:
                duration += case.duration
            else:
                duration = None
            folded[case.identifier] = (status, duration)
        else:
            folded[case.identifier] = (case.status, case.duration)
    return folded


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile; ``None`` when there are no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def analyze_runs(xml_runs: Sequence[str]) -> FlakinessReport:
    """Aggregate ordered JUnit XML reports (oldest first) and classify tests.

    Raises whatever :func:`parse_junit_xml` raises for any report.
    """
    if isinstance(xml_runs, str):
        raise TypeError("xml_runs must be a sequence of XML strings, not a str")
    per_run = [_fold_run(parse_junit_xml(text)) for text in xml_runs]

    history: dict[str, list[tuple[str, float | None]]] = {}
    seen_runs: dict[str, int] = {}
    for run in per_run:
        for identifier, outcome in run.items():
            history.setdefault(identifier, []).append(outcome)
            seen_runs[identifier] = seen_runs.get(identifier, 0) + 1

    tests: list[TestFlakiness] = []
    not_executed: list[str] = []
    for identifier in sorted(history):
        outcomes = history[identifier]
        executed_statuses = [s for s, _ in outcomes if s != SKIPPED]
        if not executed_statuses:
            not_executed.append(identifier)
            continue
        executed = len(executed_statuses)
        passed = executed_statuses.count(PASSED)
        failed = executed - passed
        skipped = sum(1 for s, _ in outcomes if s == SKIPPED)
        flips = sum(
            1 for a, b in zip(executed_statuses, executed_statuses[1:]) if a != b
        )
        if failed == 0:
            classification = STABLE_PASS
        elif passed == 0:
            classification = STABLE_FAIL
        elif executed_statuses[-1] == FAILED and all(
            s == PASSED for s in executed_statuses[:-1]
        ):
            classification = NEWLY_REGRESSED
        else:
            classification = FLAKY
        durations = [d for s, d in outcomes if s != SKIPPED and d is not None]
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=classification,
                runs=seen_runs[identifier],
                executed=executed,
                passed=passed,
                failed=failed,
                skipped=skipped,
                pass_rate=passed / executed,
                flip_count=flips,
                flakiness=flips / (executed - 1) if executed > 1 else 0.0,
                duration_p95=_p95(durations),
            )
        )

    tests.sort(key=lambda t: t.sort_key)
    return FlakinessReport(
        runs=len(per_run), tests=tuple(tests), not_executed=tuple(not_executed)
    )


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-ready dict; tests are in ranked order."""
    return {
        "runs": report.runs,
        "not_executed": list(report.not_executed),
        "tests": [
            {
                "identifier": t.identifier,
                "classification": t.classification,
                "runs": t.runs,
                "executed": t.executed,
                "passed": t.passed,
                "failed": t.failed,
                "skipped": t.skipped,
                "pass_rate": t.pass_rate,
                "flip_count": t.flip_count,
                "flakiness": t.flakiness,
                "duration_p95": t.duration_p95,
            }
            for t in report.tests
        ],
    }


def render_json(report: FlakinessReport) -> str:
    """Deterministic JSON: sorted keys, two-space indent, trailing newline."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Markdown triage table ranked by flakiness, then failures, then name."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.runs}",
        "",
        "| Rank | Test | Classification | Passed/Executed | Failed | Skipped "
        "| Pass rate | Flakiness | Flips | p95 duration (s) |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, t in enumerate(report.tests, start=1):
        p95 = "n/a" if t.duration_p95 is None else repr(t.duration_p95)
        lines.append(
            f"| {rank} | {_md_cell(t.identifier)} | {t.classification} "
            f"| {t.passed}/{t.executed} | {t.failed} | {t.skipped} "
            f"| {t.pass_rate!r} | {t.flakiness!r} | {t.flip_count} | {p95} |"
        )
    if report.not_executed:
        lines += ["", "Not executed in any run (skipped only): "
                  + ", ".join(_md_cell(n) for n in report.not_executed)]
    return "\n".join(lines) + "\n"
