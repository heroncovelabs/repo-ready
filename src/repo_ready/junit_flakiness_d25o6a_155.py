"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

:func:`parse_junit_run` turns one JUnit XML report into per-test results
(status and duration).  :func:`classify_runs` aggregates an ordered sequence
of such reports (oldest first) and classifies every test that was executed at
least once as:

* ``stable_pass`` - every executed attempt passed;
* ``stable_fail`` - every executed attempt failed;
* ``newly_regressed`` - the test passed in every earlier executed run and
  failed in the latest one (at least two executed runs);
* ``flaky`` - any other mix of passed and failed attempts.

Tests that were only ever skipped are listed separately and not classified.
Skipped attempts are excluded from pass rates and durations.

Documents containing a ``<!DOCTYPE`` or ``<!ENTITY`` marker are rejected
before parsing (fail-closed), so no entities are defined or expanded.
Error messages never include document content.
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
_FORBIDDEN_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class TestResult:
    """One test case from one run: identifier, status and duration in seconds."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestHistory:
    """Aggregated multi-run statistics for one test identifier.

    ``runs_executed`` counts runs where the test passed or failed (skips are
    excluded); ``flips`` counts adjacent executed attempts whose status differs.
    ``p95_duration`` is the nearest-rank 95th percentile of executed durations.
    """

    identifier: str
    classification: str
    runs_executed: int
    passed: int
    failed: int
    skipped_runs: int
    pass_rate: float
    flips: int
    p95_duration: float


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every executed test across ordered runs.

    ``tests`` is ranked by flips (descending), then failed count (descending),
    then identifier.  ``skipped_only`` holds sorted identifiers that were never
    executed in any run.
    """

    runs: int
    tests: tuple[TestHistory, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid testcase time attribute: {raw.strip()!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("testcase time attribute must be a finite, non-negative number")
    return value


def _status(testcase: ET.Element) -> str:
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        return FAILED
    if child_tags & _SKIPPED_TAGS:
        return SKIPPED
    return PASSED


def parse_junit_run(xml_text: str) -> tuple[TestResult, ...]:
    """Parse one JUnit XML report into its test results, in document order.

    Every ``<testcase>`` element is counted regardless of nesting; XML
    namespaces are ignored.  A ``<failure>`` or ``<error>`` child means failed,
    a ``<skipped>`` child means skipped, otherwise passed.  The identifier is
    ``classname.name`` (or the name alone, or ``<unnamed>``).  A missing ``time``
    attribute counts as 0.0 seconds.  Empty or whitespace-only input yields ``()``.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, or has a non-numeric, negative or non-finite
            ``time`` attribute.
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
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None

    results: list[TestResult] = []
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        name = (element.get("name") or "").strip()
        classname = (element.get("classname") or "").strip()
        identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"
        results.append(
            TestResult(identifier, _status(element), _duration(element.get("time")))
        )
    return tuple(results)


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(durations)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify the executed (passed/failed) statuses of one test, oldest first."""
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    if (
        len(statuses) >= 2
        and all(status == PASSED for status in statuses[:-1])
        and statuses[-1] == FAILED
    ):
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Sequence[str]) -> FlakinessReport:
    """Aggregate ordered JUnit XML runs (oldest first) and classify each test.

    Each element of ``runs`` is one JUnit XML report.  Skipped attempts are
    excluded from pass rates, durations and classification; a test skipped in
    every run is listed in ``skipped_only``.  Tests are ranked by flips
    (descending), failed attempts (descending), then identifier.

    Raises:
        TypeError: if ``runs`` is not a sequence of strings (a bare string is
            rejected too).
        ValueError: if ``runs`` is empty, or any report is malformed (see
            :func:`parse_junit_run`).
    """
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of JUnit XML strings")
    if not runs:
        raise ValueError("at least one run is required")
    if not all(isinstance(run, str) for run in runs):
        raise TypeError("every run must be a JUnit XML str")

    attempts: dict[str, list[TestResult]] = {}
    skipped: dict[str, int] = {}
    seen: set[str] = set()
    for run in runs:
        for result in parse_junit_run(run):
            seen.add(result.identifier)
            if result.status == SKIPPED:
                skipped[result.identifier] = skipped.get(result.identifier, 0) + 1
            else:
                attempts.setdefault(result.identifier, []).append(result)

    histories: list[TestHistory] = []
    for identifier in attempts:
        executed = attempts[identifier]
        statuses = [result.status for result in executed]
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        histories.append(
            TestHistory(
                identifier=identifier,
                classification=_classify(statuses),
                runs_executed=len(executed),
                passed=passed,
                failed=failed,
                skipped_runs=skipped.get(identifier, 0),
                pass_rate=passed / len(executed),
                flips=sum(1 for a, b in zip(statuses, statuses[1:]) if a != b),
                p95_duration=_p95([result.duration for result in executed]),
            )
        )
    histories.sort(key=lambda h: (-h.flips, -h.failed, h.identifier))
    skipped_only = tuple(sorted(seen - set(attempts)))
    return FlakinessReport(runs=len(runs), tests=tuple(histories), skipped_only=skipped_only)


def report_to_json(report: FlakinessReport) -> str:
    """Serialize a :class:`FlakinessReport` to deterministic, sorted JSON."""
    payload = {
        "runs": report.runs,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "runs_executed": test.runs_executed,
                "passed": test.passed,
                "failed": test.failed,
                "skipped_runs": test.skipped_runs,
                "pass_rate": test.pass_rate,
                "flips": test.flips,
                "p95_duration": test.p95_duration,
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render a :class:`FlakinessReport` as a Markdown triage table.

    Rows follow the report order (flips, then failed count, then identifier).
    Tests never executed are listed under a separate heading when present.
    """
    lines = [
        f"# Flakiness triage ({report.runs} runs)",
        "",
        "| Rank | Test | Classification | Executed | Passed | Failed | Pass rate | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} "
            f"| {test.runs_executed} | {test.passed} | {test.failed} "
            f"| {test.pass_rate:.4f} | {test.flips} | {test.p95_duration:.3f} |"
        )
    if report.skipped_only:
        lines += ["", "## Skipped in every run", ""]
        lines += [f"- {_md_cell(identifier)}" for identifier in report.skipped_only]
    return "\n".join(lines) + "\n"
