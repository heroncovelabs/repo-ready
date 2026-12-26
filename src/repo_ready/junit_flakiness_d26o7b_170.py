"""Multi-run JUnit XML aggregation with a deterministic flaky-test classifier.

Each CI run is one JUnit XML document.  Runs are supplied oldest first; the
last run is the most recent.  For every test identifier the outcomes across
runs are classified as:

``stable_pass``
    every executed run passed.
``stable_fail``
    every executed run failed.
``newly_regressed``
    there is at least one earlier executed run, every earlier executed run
    passed, and the most recent executed run failed.
``flaky``
    the executed outcomes mix passes and failures in any other way.

Skipped outcomes are not executions and are excluded from classification and
pass rates.  A test that was only ever skipped is listed under
``not_executed`` instead of being classified.

Parsing uses :mod:`xml.etree.ElementTree`.  Any document containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before parsing
(fail-closed), so no entity is defined or expanded.  Error messages never
echo document content.

All output is deterministic: identifiers are sorted, tables are ranked with
explicit tie-breakers, and JSON is serialised with sorted keys.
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
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` from one run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestHistory:
    """Aggregated outcomes of one test identifier across ordered runs."""

    identifier: str
    classification: str
    runs_seen: int
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flips: int
    flakiness: Fraction
    duration_p95: float
    statuses: tuple[str, ...] = field(repr=False, default=())

    @property
    def failure_count(self) -> int:
        return self.failed


@dataclass(frozen=True)
class FlakinessReport:
    """Result of aggregating several runs."""

    run_count: int
    tests: tuple[TestHistory, ...]
    not_executed: tuple[str, ...]

    def classification_counts(self) -> dict[str, int]:
        counts = {name: 0 for name in CLASSIFICATIONS}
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
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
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


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Return every ``<testcase>`` in one JUnit XML document, in report order.

    Empty or whitespace-only input and suites without test cases yield an
    empty tuple.  If the same identifier appears more than once in a single
    run, the run's outcome is ``failed`` if any occurrence failed, otherwise
    ``passed`` if any occurrence passed, otherwise ``skipped``.

    Raises:
        TypeError: ``xml_text`` is not a string.
        ValueError: the document declares a DOCTYPE or ENTITY, is not
            well-formed, or has an invalid ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _FORBIDDEN_DECL_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    cases = [
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    ]
    return tuple(_merge_duplicates(cases))


def _merge_duplicates(cases: Sequence[CaseResult]) -> list[CaseResult]:
    grouped: dict[str, list[CaseResult]] = {}
    for case in cases:
        grouped.setdefault(case.identifier, []).append(case)
    merged: list[CaseResult] = []
    for identifier, group in grouped.items():
        if len(group) == 1:
            merged.append(group[0])
            continue
        statuses = {case.status for case in group}
        if FAILED in statuses:
            status = FAILED
        elif PASSED in statuses:
            status = PASSED
        else:
            status = SKIPPED
        duration = max(case.duration for case in group)
        merged.append(CaseResult(identifier, status, duration))
    return merged


def classify_statuses(statuses: Sequence[str]) -> str:
    """Classify executed outcomes (oldest first) of one test.

    ``statuses`` holds only :data:`PASSED` and :data:`FAILED` values; skipped
    runs must be removed beforehand.

    Raises:
        ValueError: if ``statuses`` is empty or holds another value.
    """
    if not statuses:
        raise ValueError("no executed outcomes to classify")
    if any(status not in (PASSED, FAILED) for status in statuses):
        raise ValueError("statuses must be 'passed' or 'failed'")
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    earlier, latest = statuses[:-1], statuses[-1]
    if latest == FAILED and earlier and all(status == PASSED for status in earlier):
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; 0.0 when there are no durations."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without floats
    return round(ordered[rank - 1], 6)


def aggregate_runs(xml_documents: Iterable[str]) -> FlakinessReport:
    """Aggregate JUnit XML documents given oldest first.

    Raises:
        TypeError / ValueError: propagated from :func:`parse_junit_xml`.
    """
    runs = [parse_junit_xml(document) for document in xml_documents]

    # identifier -> list of (status, duration) for each run where it appeared
    seen: dict[str, list[CaseResult]] = {}
    for run in runs:
        for case in run:
            seen.setdefault(case.identifier, []).append(case)

    tests: list[TestHistory] = []
    not_executed: list[str] = []
    for identifier in sorted(seen):
        observations = seen[identifier]
        executed = [c for c in observations if c.status != SKIPPED]
        if not executed:
            not_executed.append(identifier)
            continue
        statuses = tuple(c.status for c in executed)
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        flips = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
        tests.append(
            TestHistory(
                identifier=identifier,
                classification=classify_statuses(statuses),
                runs_seen=len(observations),
                executed=len(executed),
                passed=passed,
                failed=failed,
                skipped=len(observations) - len(executed),
                pass_rate=Fraction(passed, len(executed)),
                flips=flips,
                flakiness=Fraction(flips, max(1, len(executed) - 1)),
                duration_p95=_p95([c.duration for c in executed]),
                statuses=statuses,
            )
        )

    ranked = tuple(sorted(tests, key=_rank_key))
    return FlakinessReport(
        run_count=len(runs),
        tests=ranked,
        not_executed=tuple(not_executed),
    )


def _rank_key(test: TestHistory) -> tuple:
    # Most flaky first, then most failures, then identifier for ties.
    return (-test.flakiness, -test.failed, test.identifier)


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _ratio(value: Fraction) -> float:
    return round(float(value), 6)


def report_to_dict(report: FlakinessReport) -> dict:
    """Plain-data form of ``report`` with stable ordering."""
    return {
        "run_count": report.run_count,
        "classification_counts": report.classification_counts(),
        "not_executed": list(report.not_executed),
        "tests": [
            {
                "rank": index,
                "identifier": test.identifier,
                "classification": test.classification,
                "runs_seen": test.runs_seen,
                "executed": test.executed,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": _fraction_text(test.pass_rate),
                "pass_rate_decimal": _ratio(test.pass_rate),
                "flips": test.flips,
                "flakiness": _fraction_text(test.flakiness),
                "flakiness_decimal": _ratio(test.flakiness),
                "duration_p95": test.duration_p95,
            }
            for index, test in enumerate(report.tests, start=1)
        ],
    }


def to_json(report: FlakinessReport) -> str:
    """Deterministic JSON (sorted keys, trailing newline)."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Deterministic Markdown triage tables."""
    counts = report.classification_counts()
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
        "## Classification summary",
        "",
        "| Classification | Tests |",
        "| --- | ---: |",
    ]
    for name in CLASSIFICATIONS:
        lines.append(f"| {name} | {counts[name]} |")
    lines += [
        "",
        "## Ranked tests",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flakiness | Flips | p95 (s) |",
        "| ---: | --- | --- | --- | ---: | --- | ---: | ---: |",
    ]
    for index, test in enumerate(report.tests, start=1):
        lines.append(
            "| {rank} | {test} | {cls} | {rate} | {fails} | {flk} | {flips} | {p95:.6f} |".format(
                rank=index,
                test=_md_cell(test.identifier),
                cls=test.classification,
                rate=_fraction_text(test.pass_rate),
                fails=test.failed,
                flk=_fraction_text(test.flakiness),
                flips=test.flips,
                p95=test.duration_p95,
            )
        )
    if report.not_executed:
        lines += ["", "## Not executed (skipped in every run)", ""]
        lines += [f"- {_md_cell(name)}" for name in report.not_executed]
    return "\n".join(lines) + "\n"
