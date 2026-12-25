"""Aggregate JUnit XML reports from ordered CI runs into a flakiness triage.

Each run is a ``(run_id, junit_xml)`` pair, supplied in CI order.  Every
``<testcase>`` outcome is collected per test identifier, and each test whose
outcome was executed (passed or failed; skipped cases are not executed) is
classified as:

* ``stable_pass``: executed at least once and never failed.
* ``stable_fail``: executed at least once and never passed.
* ``newly_regressed``: passed in every earlier executed run and failed in the
  latest executed run.
* ``flaky``: any other mix of passes and failures.

Tests that were only ever skipped are not classified; they are listed in
``skipped_only``.  Pass rates are ``passed / executed`` rounded to four
decimal places.  ``duration_p95`` is the nearest-rank 95th percentile of the
``time`` attribute over executed cases (missing ``time`` counts as 0.0).
Flakiness is ``min(passed, failed) / executed`` rounded to four decimals.

JUnit XML is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` marker is rejected before parsing
(fail-closed), so no entities are defined or expanded.  Failure messages and
other free text are dropped, so they never reach the report or error text.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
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
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_UNSAFE_RE = re.compile(r"<!(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseRecord:
    """One ``<testcase>`` outcome: identifier, status and duration in seconds."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestTrend:
    """Aggregated history of one test across the ordered CI runs."""

    identifier: str
    classification: str
    runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    duration_p95: float
    flakiness: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable mapping of this trend."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "runs": self.runs,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "pass_rate": self.pass_rate,
            "duration_p95": self.duration_p95,
            "flakiness": self.flakiness,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked triage of all runs: trends sorted most flaky first."""

    run_count: int
    trends: tuple[TestTrend, ...]
    skipped_only: tuple[str, ...]

    def classification_counts(self) -> dict[str, int]:
        """Count classified tests per classification, in canonical order."""
        return {
            name: sum(1 for trend in self.trends if trend.classification == name)
            for name in CLASSIFICATIONS
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Convert a testcase ``time`` attribute to seconds, rejecting bad values."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


def _record(testcase: ET.Element) -> CaseRecord:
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
    return CaseRecord(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_records(xml_text: str) -> tuple[CaseRecord, ...]:
    """Parse one JUnit XML report into case records in document order.

    Every ``<testcase>`` at any nesting depth is returned; XML namespaces are
    ignored.  A case with a ``<failure>`` or ``<error>`` child is failed, one
    with a ``<skipped>`` child is skipped, and any other case passed.  Empty or
    whitespace-only input yields no records.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed XML, or has an invalid ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM).lstrip()
    if not text:
        return ()
    if _UNSAFE_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return tuple(
        _record(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def duration_p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of ``durations`` (0.0 if empty)."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # integer ceil(0.95 * n)
    return ordered[rank - 1]


def classify_statuses(statuses: Sequence[str]) -> str | None:
    """Classify one test from its executed statuses in run order.

    ``statuses`` holds the outcomes of the runs that executed the test, in
    CI order, each :data:`PASSED` or :data:`FAILED`.  Returns ``None`` when
    the list is empty (never executed).

    Raises:
        ValueError: if a status is neither passed nor failed.
    """
    for status in statuses:
        if status not in (PASSED, FAILED):
            raise ValueError(f"unexpected executed status: {status!r}")
    if not statuses:
        return None
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    earlier, latest = statuses[:-1], statuses[-1]
    if (
        earlier
        and latest == FAILED
        and all(status == PASSED for status in earlier)
    ):
        return NEWLY_REGRESSED
    return FLAKY


def _build_trend(identifier: str, records: Sequence[CaseRecord]) -> TestTrend:
    """Aggregate every record of one test identifier across runs."""
    executed = [record for record in records if record.status != SKIPPED]
    statuses = [record.status for record in executed]
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)
    total = len(executed)
    classification = classify_statuses(statuses)
    if classification is None:
        classification = STABLE_PASS  # unreachable for trends built from skips
    return TestTrend(
        identifier=identifier,
        classification=classification,
        runs=len(records),
        passed=passed,
        failed=failed,
        skipped=len(records) - total,
        pass_rate=round(passed / total, 4) if total else 0.0,
        duration_p95=duration_p95([record.duration for record in executed]),
        flakiness=round(min(passed, failed) / total, 4) if total else 0.0,
    )


def analyze_runs(runs: Sequence[tuple[str, str]]) -> FlakinessReport:
    """Aggregate JUnit XML reports from ordered CI runs.

    Args:
        runs: ``(run_id, junit_xml)`` pairs in CI order (oldest first).

    Returns:
        A :class:`FlakinessReport` whose trends are sorted by flakiness
        (descending), then failure count (descending), then identifier.
        Tests that were only ever skipped appear in ``skipped_only``.

    Raises:
        TypeError: if ``runs`` is not a sequence of ``(str, str)`` pairs.
        ValueError: if ``runs`` is empty, a run id is blank, or a report is
            malformed (see :func:`parse_junit_records`).
    """
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of (run_id, junit_xml) pairs")
    if not runs:
        raise ValueError("at least one CI run is required")

    by_test: dict[str, list[CaseRecord]] = {}
    for entry in runs:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise TypeError("each run must be a (run_id, junit_xml) tuple")
        run_id, xml_text = entry
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-blank string")
        for record in parse_junit_records(xml_text):
            by_test.setdefault(record.identifier, []).append(record)

    trends: list[TestTrend] = []
    skipped_only: list[str] = []
    for identifier, records in by_test.items():
        if all(record.status == SKIPPED for record in records):
            skipped_only.append(identifier)
        else:
            trends.append(_build_trend(identifier, records))

    trends.sort(key=lambda t: (-t.flakiness, -t.failed, t.identifier))
    return FlakinessReport(
        run_count=len(runs),
        trends=tuple(trends),
        skipped_only=tuple(sorted(skipped_only)),
    )


def to_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "classification_counts": report.classification_counts(),
        "skipped_only": list(report.skipped_only),
        "trends": [trend.to_dict() for trend in report.trends],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table ranked by flakiness."""
    lines = [
        f"# Flaky-test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Runs | Passed | Failed | Skipped "
        "| Pass rate | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, trend in enumerate(report.trends, start=1):
        lines.append(
            f"| {rank} | {_cell(trend.identifier)} | {trend.classification} "
            f"| {trend.runs} | {trend.passed} | {trend.failed} | {trend.skipped} "
            f"| {trend.pass_rate:.4f} | {trend.flakiness:.4f} "
            f"| {trend.duration_p95:.3f} |"
        )
    if report.skipped_only:
        lines += ["", "Skipped in every run: " + ", ".join(
            _cell(name) for name in report.skipped_only
        )]
    return "\n".join(lines) + "\n"
