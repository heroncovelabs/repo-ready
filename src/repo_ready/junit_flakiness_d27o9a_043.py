"""Parse ordered JUnit XML runs and classify tests as stable or flaky.

Each CI run is a JUnit XML document.  :func:`parse_junit_run` turns one
document into :class:`CaseRecord` values (identifier, status, duration) using
:mod:`xml.etree.ElementTree`.  Documents carrying a ``<!DOCTYPE>`` declaration
are rejected before parsing, so no entities are defined or expanded.

:func:`analyze_runs` aggregates outcomes across runs given in CI order and
classifies every test that executed at least once:

* ``stable_pass``: every executed run passed.
* ``stable_fail``: every executed run failed.
* ``newly_regressed``: passed in one or more leading runs, then failed in
  every later executed run (at least one pass and one failure).
* ``flaky``: any other mix of passes and failures.

Skipped runs are not executed and are left out of the pass rate.  A test that
was only ever skipped is not classified.

Tests are ranked by flakiness (descending), then failure count (descending),
then identifier (ascending), so the output is deterministic.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

UNNAMED = "<unnamed>"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_DOCTYPE_RE = re.compile(
    r"\A\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!DOCTYPE", re.DOTALL
)


@dataclass(frozen=True)
class CaseRecord:
    """One test case from one run.

    ``duration`` is the ``time`` attribute in seconds, or ``None`` when absent.
    """

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestClassification:
    """Aggregated multi-run result for one test.

    ``pass_rate`` is ``passed / (passed + failed)``.  ``flakiness`` is the
    share of consecutive executed runs whose outcome changed (0.0 when fewer
    than two runs executed).  ``duration_p95`` is the nearest-rank 95th
    percentile of the recorded durations, or ``None`` if none were recorded.
    """

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flakiness: float
    duration_p95: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classifications for a sequence of CI runs."""

    run_count: int
    tests: tuple[TestClassification, ...]

    def to_dict(self) -> dict:
        """Return a plain, JSON-serialisable mapping of the report."""
        return {
            "run_count": self.run_count,
            "tests": [
                {
                    "identifier": test.identifier,
                    "classification": test.classification,
                    "passed": test.passed,
                    "failed": test.failed,
                    "skipped": test.skipped,
                    "pass_rate": test.pass_rate,
                    "flakiness": test.flakiness,
                    "duration_p95": test.duration_p95,
                }
                for test in self.tests
            ],
        }

    def to_json(self) -> str:
        """Return the report as JSON with sorted keys and a trailing newline."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=2) + "\n"

    def to_markdown(self) -> str:
        """Return a Markdown triage table in ranked order."""
        lines = [
            f"# Flaky test triage ({self.run_count} runs)",
            "",
            "| Rank | Test | Classification | Pass rate | Flakiness "
            "| Failures | Skipped | p95 (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rank, test in enumerate(self.tests, start=1):
            p95 = "n/a" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
            lines.append(
                f"| {rank} | {_escape_cell(test.identifier)} | "
                f"{test.classification} | {test.pass_rate:.4f} | "
                f"{test.flakiness:.4f} | {test.failed} | {test.skipped} | {p95} |"
            )
        return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    """Escape characters that would break a Markdown table cell."""
    return text.replace("|", "\\|")


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    """Parse a JUnit ``time`` attribute; ``None`` when absent."""
    if raw is None:
        return None
    text = raw.strip()
    try:
        value = float(text)
    except ValueError:
        raise ValueError("invalid test case time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("test case time attribute must be a finite non-negative number")
    return value


def _case_record(testcase: ET.Element) -> CaseRecord:
    """Build a :class:`CaseRecord` from one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or UNNAMED

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED
    return CaseRecord(
        identifier=identifier,
        status=status,
        duration=_parse_duration(testcase.get("time")),
    )


def parse_junit_run(xml_text: str) -> tuple[CaseRecord, ...]:
    """Parse one JUnit XML document into case records in report order.

    Every ``<testcase>`` element is included regardless of nesting; XML
    namespaces are ignored.  Empty or whitespace-only input yields ``()``.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE, is malformed, or has a
            non-numeric or negative ``time`` attribute.  Messages never include
            document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _DOCTYPE_RE.match(text):
        raise ValueError("JUnit XML with a DOCTYPE declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return tuple(
        _case_record(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _nearest_rank_p95(durations: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile, or ``None`` if empty."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in exact integers
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed outcomes (PASSED/FAILED)."""
    if all(status == PASSED for status in outcomes):
        return STABLE_PASS
    if all(status == FAILED for status in outcomes):
        return STABLE_FAIL
    transitions = sum(
        1 for before, after in zip(outcomes, outcomes[1:]) if before != after
    )
    # Exactly one pass-to-fail transition, with passes first, means the test
    # regressed and stayed broken.
    if transitions == 1 and outcomes[0] == PASSED:
        return NEWLY_REGRESSED
    return FLAKY


def _run_outcome(records: Sequence[CaseRecord]) -> str:
    """Collapse one run's records for a test: failed beats passed beats skipped."""
    statuses = {record.status for record in records}
    if FAILED in statuses:
        return FAILED
    if PASSED in statuses:
        return PASSED
    return SKIPPED


def analyze_runs(runs: Sequence[Sequence[CaseRecord]]) -> FlakinessReport:
    """Classify every executed test across ordered CI runs.

    ``runs`` is ordered oldest first.  Within one run, a test that appears
    more than once is failed if any entry failed, otherwise passed if any
    entry passed, otherwise skipped.  Skipped runs are not counted towards
    the pass rate or classification; tests never executed are omitted.

    Raises:
        TypeError: if ``runs`` is not a sequence of sequences of
            :class:`CaseRecord`.
    """
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of runs")

    outcomes: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for run in runs:
        if isinstance(run, (str, bytes)) or not isinstance(run, Sequence):
            raise TypeError("each run must be a sequence of CaseRecord")
        grouped: dict[str, list[CaseRecord]] = {}
        for record in run:
            if not isinstance(record, CaseRecord):
                raise TypeError("each run must contain only CaseRecord values")
            grouped.setdefault(record.identifier, []).append(record)
            if record.duration is not None:
                durations.setdefault(record.identifier, []).append(record.duration)
        for identifier, records in grouped.items():
            outcomes.setdefault(identifier, []).append(_run_outcome(records))

    classified: list[TestClassification] = []
    for identifier, statuses in outcomes.items():
        executed = [status for status in statuses if status != SKIPPED]
        if not executed:
            continue
        passed = executed.count(PASSED)
        failed = executed.count(FAILED)
        transitions = sum(
            1 for before, after in zip(executed, executed[1:]) if before != after
        )
        flakiness = transitions / (len(executed) - 1) if len(executed) > 1 else 0.0
        classified.append(
            TestClassification(
                identifier=identifier,
                classification=_classify(executed),
                passed=passed,
                failed=failed,
                skipped=statuses.count(SKIPPED),
                pass_rate=passed / (passed + failed),
                flakiness=flakiness,
                duration_p95=_nearest_rank_p95(durations.get(identifier, [])),
            )
        )

    classified.sort(key=lambda test: (-test.flakiness, -test.failed, test.identifier))
    return FlakinessReport(run_count=len(runs), tests=tuple(classified))
