"""Parse JUnit XML from several ordered CI runs and classify flaky tests.

Each run is a JUnit XML document (``<testsuites>`` or ``<testsuite>`` root).
Runs must be supplied oldest first.  Every test identifier is then classified
from its executed outcomes (``passed`` or ``failed``; skipped runs are ignored):

* ``stable_pass``      – every executed run passed.
* ``stable_fail``      – every executed run failed.
* ``newly_regressed``  – the history is passes followed by failures only, so
  the test began failing and still fails in the latest run.
* ``flaky``            – any other mix of passes and failures.

Tests that were only ever skipped are not classified; they are listed in
``FlakinessReport.never_executed``.

XML is parsed with :mod:`xml.etree.ElementTree`.  Any document containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before parsing (fail
closed), so no entity is defined or expanded.  Error messages never include
document content.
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
_UNSAFE_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_STATUS_RANK = {FAILED: 2, PASSED: 1, SKIPPED: 0}


@dataclass(frozen=True)
class JUnitCase:
    """One ``<testcase>`` outcome within a single run."""

    identifier: str
    status: str  # PASSED, FAILED or SKIPPED
    duration: float  # seconds, 0.0 when the report omits ``time``


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated multi-run statistics and classification for one test."""

    identifier: str
    classification: str
    runs_seen: int  # runs in which the test appeared at all
    executed_runs: int  # runs where it passed or failed
    passed_runs: int
    failed_runs: int
    pass_rate: float  # passed_runs / executed_runs
    flip_count: int  # outcome changes between consecutive executed runs
    flakiness: float  # flip_count / (executed_runs - 1), 0.0 if < 2 executions
    duration_p95: float  # nearest-rank p95 over executed-run durations


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every executed test across the analysed runs."""

    runs_analyzed: int
    tests: tuple[TestFlakiness, ...]  # ranked: flakiness, failures, identifier
    never_executed: tuple[str, ...]  # identifiers only ever skipped


def parse_junit_xml(xml_text: str) -> tuple[JUnitCase, ...]:
    """Return the ``<testcase>`` outcomes of one JUnit XML run, in report order.

    Duplicate identifiers within one run are merged: the worst status wins
    (failed > passed > skipped) and durations are summed.  Empty or
    whitespace-only input, and suites without test cases, yield ``()``.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, or is not
            well-formed XML.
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

    merged: dict[str, tuple[str, float]] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        case = _junit_case(element)
        if case.identifier in merged:
            status, duration = merged[case.identifier]
            if _STATUS_RANK[case.status] > _STATUS_RANK[status]:
                status = case.status
            merged[case.identifier] = (status, duration + case.duration)
        else:
            merged[case.identifier] = (case.status, case.duration)
    return tuple(
        JUnitCase(identifier=ident, status=status, duration=duration)
        for ident, (status, duration) in merged.items()
    )


def analyze_runs(runs: Sequence[str]) -> FlakinessReport:
    """Parse ordered JUnit XML runs (oldest first) and classify every test."""
    parsed = [parse_junit_xml(text) for text in runs]
    return classify_runs(parsed)


def classify_runs(runs: Sequence[Iterable[JUnitCase]]) -> FlakinessReport:
    """Classify tests from already-parsed runs, ordered oldest first."""
    histories: dict[str, list[tuple[str, float]]] = {}
    seen: dict[str, int] = {}
    order: list[str] = []
    for run in runs:
        for case in run:
            if case.identifier not in histories:
                histories[case.identifier] = []
                seen[case.identifier] = 0
                order.append(case.identifier)
            seen[case.identifier] += 1
            if case.status in (PASSED, FAILED):
                histories[case.identifier].append((case.status, case.duration))

    tests: list[TestFlakiness] = []
    never_executed: list[str] = []
    for ident in sorted(order):
        history = histories[ident]
        if not history:
            never_executed.append(ident)
            continue
        statuses = [status for status, _ in history]
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        flips = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
        executed = len(statuses)
        tests.append(
            TestFlakiness(
                identifier=ident,
                classification=_classify(statuses),
                runs_seen=seen[ident],
                executed_runs=executed,
                passed_runs=passed,
                failed_runs=failed,
                pass_rate=passed / executed,
                flip_count=flips,
                flakiness=flips / (executed - 1) if executed > 1 else 0.0,
                duration_p95=_p95([duration for _, duration in history]),
            )
        )

    tests.sort(key=lambda t: (-t.flakiness, -t.failed_runs, t.identifier))
    return FlakinessReport(
        runs_analyzed=len(runs),
        tests=tuple(tests),
        never_executed=tuple(never_executed),
    )


def to_json(report: FlakinessReport) -> str:
    """Serialize a report to deterministic, key-sorted JSON."""
    payload = {
        "runs_analyzed": report.runs_analyzed,
        "never_executed": list(report.never_executed),
        "tests": [_test_dict(test) for test in report.tests],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def to_markdown(report: FlakinessReport) -> str:
    """Render a ranked Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.runs_analyzed} runs)",
        "",
        "| Rank | Test | Classification | Passed | Failed | Pass rate "
        "| Flips | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            "| {rank} | {ident} | {cls} | {passed}/{executed} | {failed} "
            "| {rate:.6f} | {flips} | {flak:.6f} | {p95:.6f} |".format(
                rank=rank,
                ident=_escape_cell(test.identifier),
                cls=test.classification,
                passed=test.passed_runs,
                executed=test.executed_runs,
                failed=test.failed_runs,
                rate=test.pass_rate,
                flips=test.flip_count,
                flak=test.flakiness,
                p95=test.duration_p95,
            )
        )
    if report.never_executed:
        lines += ["", "Never executed (skipped in every run):", ""]
        lines += [f"- {_escape_cell(ident)}" for ident in report.never_executed]
    return "\n".join(lines) + "\n"


def _test_dict(test: TestFlakiness) -> dict[str, object]:
    return {
        "identifier": test.identifier,
        "classification": test.classification,
        "runs_seen": test.runs_seen,
        "executed_runs": test.executed_runs,
        "passed_runs": test.passed_runs,
        "failed_runs": test.failed_runs,
        "pass_rate": test.pass_rate,
        "flip_count": test.flip_count,
        "flakiness": test.flakiness,
        "duration_p95": test.duration_p95,
    }


def _classify(statuses: Sequence[str]) -> str:
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    # Newly regressed: passes only, then failures only up to the latest run.
    first_fail = statuses.index(FAILED)
    if first_fail > 0 and all(s == PASSED for s in statuses[:first_fail]) and all(
        s == FAILED for s in statuses[first_fail:]
    ):
        return NEWLY_REGRESSED
    return FLAKY


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; 0.0 for an empty sequence."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[max(rank, 1) - 1]


def _junit_case(element: ET.Element) -> JUnitCase:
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
    return JUnitCase(identifier=identifier, status=status, duration=_duration(element))


def _duration(element: ET.Element) -> float:
    raw = element.get("time")
    if raw is None:
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        return 0.0
    return value if math.isfinite(value) and value >= 0 else 0.0


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")
