"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

``parse_junit_xml`` reads one JUnit XML report with :mod:`xml.etree.ElementTree`.
Any payload containing a ``<!DOCTYPE`` or ``<!ENTITY`` marker is rejected before
parsing (fail-closed), so no entity is ever declared or expanded.

``analyze_runs`` takes the parsed results of ordered CI runs (oldest first) and
classifies every test that was executed at least once:

* ``stable_pass``      – every executed run passed.
* ``stable_fail``      – every executed run failed.
* ``newly_regressed``  – passed in every executed run up to a single transition,
  after which it failed in every executed run (ends failing, one transition).
* ``flaky``            – any other mix of passed and failed executed runs.

Skipped runs are excluded from pass rates and classification. A test whose
runs were all skipped is listed under ``not_executed`` instead. Inside one run,
a test reported several times fails if any report failed, else passes if any
passed, else is skipped.

Output is deterministic: :func:`report_to_json` emits sorted keys and entries
sorted by identifier; :func:`report_to_markdown` ranks entries by flakiness
score, then failed-run count, then identifier.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_FORBIDDEN_MARKER_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


@dataclass(frozen=True)
class CaseResult:
    """Normalized result of one test case within one run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float | None = None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history and classification of one test across runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executed_runs: int
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    transitions: int
    pass_rate: float
    pass_rate_fraction: str
    flakiness_score: float
    duration_p95: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Aggregated classification across an ordered list of CI runs."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestFlakiness, ...] = field(default_factory=tuple)
    not_executed: tuple[str, ...] = field(default_factory=tuple)


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return number


def _case_result(testcase: ET.Element) -> CaseResult:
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
    return CaseResult(
        identifier=identifier,
        status=status,
        duration=_parse_duration(testcase.get("time")),
    )


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into per-case results in document order.

    Every ``<testcase>`` at any depth counts; namespaces are ignored. An empty
    or whitespace-only document, or a suite with no cases, yields ``()``.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            or is malformed. Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _FORBIDDEN_MARKER_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _run_status(results: Iterable[CaseResult]) -> dict[str, str]:
    """Collapse one run's results to one status per identifier (fail-closed)."""
    statuses: dict[str, set[str]] = {}
    for result in results:
        statuses.setdefault(result.identifier, set()).add(result.status)
    collapsed: dict[str, str] = {}
    for identifier, seen in statuses.items():
        if FAILED in seen:
            collapsed[identifier] = FAILED
        elif PASSED in seen:
            collapsed[identifier] = PASSED
        else:
            collapsed[identifier] = SKIPPED
    return collapsed


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify an ordered sequence of executed (passed/failed) statuses."""
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    if transitions == 1 and statuses[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Classify every test across ordered CI runs (oldest first)."""
    collapsed_runs = [_run_status(run) for run in runs]
    durations: dict[str, list[float]] = {}
    for run in runs:
        for result in run:
            if result.status != SKIPPED and result.duration is not None:
                durations.setdefault(result.identifier, []).append(result.duration)

    identifiers = sorted({ident for run in collapsed_runs for ident in run})
    tests: list[TestFlakiness] = []
    not_executed: list[str] = []
    for identifier in identifiers:
        history = [run[identifier] for run in collapsed_runs if identifier in run]
        executed = [status for status in history if status != SKIPPED]
        if not executed:
            not_executed.append(identifier)
            continue
        passed = executed.count(PASSED)
        failed = executed.count(FAILED)
        transitions = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
        pairs = len(executed) - 1
        flakiness = Fraction(transitions, pairs) if pairs > 0 else Fraction(0)
        rate = Fraction(passed, len(executed))
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(executed),
                executed_runs=len(executed),
                passed_runs=passed,
                failed_runs=failed,
                skipped_runs=history.count(SKIPPED),
                transitions=transitions,
                pass_rate=float(rate),
                pass_rate_fraction=f"{rate.numerator}/{rate.denominator}",
                flakiness_score=float(flakiness),
                duration_p95=_p95(durations.get(identifier, [])),
            )
        )
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(tests),
        not_executed=tuple(not_executed),
    )


def analyze_junit_reports(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse each JUnit XML report (oldest first) and classify across runs."""
    return analyze_runs([parse_junit_xml(text) for text in xml_texts])


def _entry_dict(entry: TestFlakiness) -> dict[str, object]:
    return {
        "identifier": entry.identifier,
        "classification": entry.classification,
        "executed_runs": entry.executed_runs,
        "passed_runs": entry.passed_runs,
        "failed_runs": entry.failed_runs,
        "skipped_runs": entry.skipped_runs,
        "transitions": entry.transitions,
        "pass_rate": entry.pass_rate,
        "pass_rate_fraction": entry.pass_rate_fraction,
        "flakiness_score": entry.flakiness_score,
        "duration_p95": entry.duration_p95,
    }


def report_to_json(report: FlakinessReport) -> str:
    """Deterministic JSON: sorted keys, entries sorted by identifier."""
    payload = {
        "run_count": report.run_count,
        "tests": [
            _entry_dict(entry)
            for entry in sorted(report.tests, key=lambda e: e.identifier)
        ],
        "not_executed": sorted(report.not_executed),
    }
    return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n"


def _ranked(report: FlakinessReport) -> list[TestFlakiness]:
    return sorted(
        report.tests,
        key=lambda e: (-e.flakiness_score, -e.failed_runs, e.identifier),
    )


def report_to_markdown(report: FlakinessReport) -> str:
    """Markdown triage table ranked by flakiness score, then failure count."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
    ]
    if not report.tests:
        lines.append("No executed tests.")
    else:
        lines += [
            "| Rank | Test | Classification | Pass rate | Passed/Executed | "
            "Failed runs | Flakiness | Duration p95 (s) |",
            "| ---: | --- | --- | ---: | --- | ---: | ---: | ---: |",
        ]
        for rank, entry in enumerate(_ranked(report), start=1):
            p95 = "" if entry.duration_p95 is None else f"{entry.duration_p95:.6g}"
            lines.append(
                f"| {rank} | {_md_escape(entry.identifier)} | {entry.classification} "
                f"| {entry.pass_rate:.4f} | {entry.pass_rate_fraction} "
                f"| {entry.failed_runs} | {entry.flakiness_score:.4f} | {p95} |"
            )
    if report.not_executed:
        lines += ["", "Not executed (skipped in every run):"]
        lines += [f"- {_md_escape(name)}" for name in sorted(report.not_executed)]
    return "\n".join(lines) + "\n"


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")
