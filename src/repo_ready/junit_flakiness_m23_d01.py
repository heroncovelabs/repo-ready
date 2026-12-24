"""Aggregate JUnit XML from ordered CI runs into a deterministic flakiness triage.

``aggregate_runs`` takes the JUnit XML of several CI runs, oldest first, and
classifies every test identifier as one of:

- ``stable_pass``: every executed run passed (or the test was only skipped);
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: passed in a leading run of executed runs, then failed
  in every run since (a clean ``P+ F+`` transition that persists);
- ``flaky``: any other mix of passes and failures.

Skipped outcomes are excluded from pass rates and duration statistics.
Each record carries the exact pass rate (``passed / executed``, rounded to
four decimals), a flakiness score (status changes between consecutive
executed runs divided by the number of gaps) and the nearest-rank p95 of the
``time`` attribute of the executed runs.

Each run is parsed with :mod:`xml.etree.ElementTree`.  Any ``<!DOCTYPE`` or
``<!ENTITY`` declaration makes the whole run fail closed with ``ValueError``.

Records are ranked by flakiness, then failure count, then identifier, and
the JSON and Markdown renderings are deterministic.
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
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FORBIDDEN_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_STATUS_PRECEDENCE = {FAILED: 2, PASSED: 1, SKIPPED: 0}
_P95 = 0.95


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` from a single run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class CaseRecord:
    """Aggregated history of one test identifier across ordered runs.

    ``pass_rate`` and ``p95_duration`` are ``None`` when the test was never
    executed (skipped in every run it appeared in).
    """

    identifier: str
    classification: str
    runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float | None
    flakiness: float
    p95_duration: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked records for all tests seen across ``run_count`` runs."""

    run_count: int
    records: tuple[CaseRecord, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable dict; records keep their ranked order."""
        counts = {name: 0 for name in CLASSIFICATIONS}
        for record in self.records:
            counts[record.classification] += 1
        return {
            "run_count": self.run_count,
            "classification_counts": counts,
            "tests": [
                {
                    "identifier": record.identifier,
                    "classification": record.classification,
                    "runs": record.runs,
                    "passed": record.passed,
                    "failed": record.failed,
                    "skipped": record.skipped,
                    "pass_rate": record.pass_rate,
                    "flakiness": record.flakiness,
                    "p95_duration": record.p95_duration,
                }
                for record in self.records
            ],
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; missing values count as zero."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0:
        raise ValueError("testcase time must be a non-negative number")
    return value


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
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
    return CaseResult(identifier, status, _duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its ``<testcase>`` results, in order.

    Empty or whitespace-only input yields no results.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed XML, or has an invalid ``time`` attribute.
            Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _FORBIDDEN_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is not supported")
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


def _merge_run(results: tuple[CaseResult, ...]) -> dict[str, CaseResult]:
    """Collapse duplicate identifiers within one run.

    The worst status wins (failed > passed > skipped) and durations add up.
    """
    merged: dict[str, CaseResult] = {}
    for case in results:
        previous = merged.get(case.identifier)
        if previous is None:
            merged[case.identifier] = case
            continue
        status = max(previous.status, case.status, key=_STATUS_PRECEDENCE.__getitem__)
        merged[case.identifier] = CaseResult(
            case.identifier, status, previous.duration + case.duration
        )
    return merged


def _classify(statuses: list[str]) -> str:
    """Classify the executed outcomes of one test, oldest first."""
    if FAILED not in statuses:
        return STABLE_PASS
    if PASSED not in statuses:
        return STABLE_FAIL
    first_fail = statuses.index(FAILED)
    if first_fail > 0 and all(s == PASSED for s in statuses[:first_fail]) and all(
        s == FAILED for s in statuses[first_fail:]
    ):
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty list."""
    ordered = sorted(durations)
    index = max(0, math.ceil(_P95 * len(ordered)) - 1)
    return ordered[index]


def _record(identifier: str, history: list[tuple[str, float]], skipped: int) -> CaseRecord:
    """Build the record for one test from its executed ``(status, duration)`` history."""
    statuses = [status for status, _ in history]
    executed = len(statuses)
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)
    if executed == 0:
        pass_rate = None
        p95_duration = None
        flakiness = 0.0
    else:
        pass_rate = round(passed / executed, 4)
        p95_duration = _p95([duration for _, duration in history])
        transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
        flakiness = round(transitions / (executed - 1), 4) if executed > 1 else 0.0
    return CaseRecord(
        identifier=identifier,
        classification=_classify(statuses),
        runs=executed,
        passed=passed,
        failed=failed,
        skipped=skipped,
        pass_rate=pass_rate,
        flakiness=flakiness,
        p95_duration=p95_duration,
    )


def aggregate_runs(runs: Iterable[str]) -> FlakinessReport:
    """Aggregate JUnit XML reports from ordered CI runs (oldest first).

    Tests absent from a run are not counted for that run.  The returned
    records are ranked by flakiness (descending), failure count (descending)
    and identifier (ascending).

    Raises:
        TypeError: if any run is not a string.
        ValueError: as raised by :func:`parse_junit_run`.
    """
    run_list = list(runs)
    history: dict[str, list[tuple[str, float]]] = {}
    skipped: dict[str, int] = {}
    for xml_text in run_list:
        if not isinstance(xml_text, str):
            raise TypeError("each run must be a str")
        for identifier, case in _merge_run(parse_junit_run(xml_text)).items():
            if case.status == SKIPPED:
                skipped[identifier] = skipped.get(identifier, 0) + 1
                history.setdefault(identifier, [])
            else:
                history.setdefault(identifier, []).append((case.status, case.duration))
                skipped.setdefault(identifier, 0)

    records = [
        _record(identifier, history[identifier], skipped[identifier])
        for identifier in history
    ]
    records.sort(key=lambda r: (-r.flakiness, -r.failed, r.identifier))
    return FlakinessReport(run_count=len(run_list), records=tuple(records))


def report_to_json(report: FlakinessReport) -> str:
    """Render the report as sorted, indented JSON with a trailing newline."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def _cell(value: object) -> str:
    """Escape one Markdown table cell."""
    return str(value).replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render the ranked triage table as Markdown."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
    ]
    if not report.records:
        lines.append("_No test results found._")
        return "\n".join(lines) + "\n"
    lines += [
        "| Rank | Test | Classification | Runs | Passed | Failed | Skipped "
        "| Pass rate | Flakiness | p95 (s) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for rank, record in enumerate(report.records, start=1):
        pass_rate = "n/a" if record.pass_rate is None else f"{record.pass_rate:.4f}"
        p95 = "n/a" if record.p95_duration is None else f"{record.p95_duration:.3f}"
        lines.append(
            "| "
            + " | ".join(
                _cell(v)
                for v in (
                    rank,
                    record.identifier,
                    record.classification,
                    record.runs,
                    record.passed,
                    record.failed,
                    record.skipped,
                    pass_rate,
                    f"{record.flakiness:.4f}",
                    p95,
                )
            )
            + " |"
        )
    return "\n".join(lines) + "\n"
