"""Aggregate ordered JUnit XML runs and classify flaky tests deterministically.

Each CI run is a JUnit XML document.  :func:`parse_run` turns one document into
per-``<testcase>`` outcomes (status and ``time`` duration).  :func:`analyze_runs`
folds an ordered list of runs into one :class:`FlakinessReport` in which every
executed test is classified as:

* ``stable_pass``: passed in every run that executed it;
* ``stable_fail``: failed in every run that executed it;
* ``newly_regressed``: passed in every executed run except the latest, which failed;
* ``flaky``: any other mix of passes and failures.

A test that was only ever skipped has no executed run; it is listed in
``never_executed`` and not classified.  Skipped runs never count toward the
pass rate or the classification.

XML is parsed with :mod:`xml.etree.ElementTree`; documents carrying a
``<!DOCTYPE>`` declaration are rejected before parsing, so no entities are
defined or expanded.  Failure messages and other free text are dropped.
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
_DOCTYPE_RE = re.compile(
    r"\A\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!DOCTYPE", re.DOTALL
)


@dataclass(frozen=True)
class TestOutcome:
    """One ``<testcase>`` element from a single run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestHistory:
    """Aggregated history and classification of one test across ordered runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executed_runs: int
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    pass_rate: float
    duration_p95: float
    flakiness: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of every executed test across all runs.

    ``tests`` is ordered by flakiness (descending), then failed runs
    (descending), then identifier (ascending).  ``never_executed`` holds the
    sorted identifiers that were only ever skipped.
    """

    run_count: int
    tests: tuple[TestHistory, ...]
    never_executed: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _identifier(testcase: ET.Element) -> str:
    """Return ``classname.name`` (or the non-empty part) or ``<unnamed>``."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    return ".".join(part for part in (classname, name) if part) or "<unnamed>"


def _status(testcase: ET.Element) -> str:
    """Return failed, skipped or passed from the ``<testcase>`` children."""
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        return FAILED
    if "skipped" in child_tags:
        return SKIPPED
    return PASSED


def _duration(testcase: ET.Element) -> float:
    """Return the ``time`` attribute in seconds (0.0 when absent).

    Raises:
        ValueError: if the value is not a finite, non-negative number.
    """
    raw = testcase.get("time")
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid testcase time {raw!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"testcase time must be finite and >= 0, got {raw!r}")
    return value


def parse_run(xml_text: str) -> tuple[TestOutcome, ...]:
    """Parse one JUnit XML report into outcomes in report order.

    Empty or whitespace-only input yields no outcomes.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document has a DOCTYPE, is malformed, or has an
            invalid ``time`` attribute.  Messages never include document content.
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
        TestOutcome(
            identifier=_identifier(element),
            status=_status(element),
            duration=_duration(element),
        )
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


_PRECEDENCE = {FAILED: 2, PASSED: 1, SKIPPED: 0}


def _p95(values: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[max(rank, 1) - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify a test from its executed (passed/failed) statuses in run order."""
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    if all(status == PASSED for status in statuses[:-1]) and statuses[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _flakiness(statuses: Sequence[str]) -> float:
    """Return status changes between consecutive executed runs, normalised.

    The value is ``transitions / (executed - 1)``, or ``0.0`` for fewer than
    two executed runs.
    """
    if len(statuses) < 2:
        return 0.0
    transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    return transitions / (len(statuses) - 1)


def analyze_runs(runs: Sequence[str]) -> FlakinessReport:
    """Aggregate ordered JUnit XML runs (oldest first) into a :class:`FlakinessReport`.

    Within one run, a test that appears more than once is failed if any
    occurrence failed, otherwise passed if any occurrence passed, otherwise
    skipped.  Skipped runs are excluded from pass rates and classification.
    A test absent from a run is not counted for that run.

    Raises:
        TypeError: if ``runs`` is not a sequence of strings.
        ValueError: if ``runs`` is empty, or any run is malformed (see
            :func:`parse_run`).
    """
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of JUnit XML strings")
    if not runs:
        raise ValueError("at least one run is required")

    per_test: dict[str, list[tuple[str, float]]] = {}
    for xml_text in runs:
        worst: dict[str, str] = {}
        durations: dict[str, float] = {}
        for outcome in parse_run(xml_text):
            current = worst.get(outcome.identifier)
            if current is None or _PRECEDENCE[outcome.status] > _PRECEDENCE[current]:
                worst[outcome.identifier] = outcome.status
            durations[outcome.identifier] = max(
                durations.get(outcome.identifier, 0.0), outcome.duration
            )
        for identifier, status in worst.items():
            per_test.setdefault(identifier, []).append((status, durations[identifier]))

    tests: list[TestHistory] = []
    never_executed: list[str] = []
    for identifier in sorted(per_test):
        entries = per_test[identifier]
        executed = [(s, d) for s, d in entries if s != SKIPPED]
        if not executed:
            never_executed.append(identifier)
            continue
        statuses = [s for s, _ in executed]
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        tests.append(
            TestHistory(
                identifier=identifier,
                classification=_classify(statuses),
                executed_runs=len(executed),
                passed_runs=passed,
                failed_runs=failed,
                skipped_runs=len(entries) - len(executed),
                pass_rate=passed / len(executed),
                duration_p95=_p95([d for _, d in executed]),
                flakiness=_flakiness(statuses),
            )
        )

    tests.sort(key=lambda t: (-t.flakiness, -t.failed_runs, t.identifier))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(tests),
        never_executed=tuple(never_executed),
    )


def to_json(report: FlakinessReport) -> str:
    """Render a report as deterministic, sorted, indented JSON."""
    payload = {
        "run_count": report.run_count,
        "never_executed": list(report.never_executed),
        "tests": [
            {
                "identifier": t.identifier,
                "classification": t.classification,
                "executed_runs": t.executed_runs,
                "passed_runs": t.passed_runs,
                "failed_runs": t.failed_runs,
                "skipped_runs": t.skipped_runs,
                "pass_rate": t.pass_rate,
                "duration_p95": t.duration_p95,
                "flakiness": t.flakiness,
            }
            for t in report.tests
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def to_markdown(report: FlakinessReport) -> str:
    """Render a ranked Markdown triage table, one row per executed test."""
    lines = [
        f"# Flakiness triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Failed runs | Executed runs | Pass rate | p95 (s) | Flakiness |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, t in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {t.identifier} | {t.classification} | {t.failed_runs} | "
            f"{t.executed_runs} | {t.pass_rate:.4f} | {t.duration_p95:.3f} | "
            f"{t.flakiness:.4f} |"
        )
    if report.never_executed:
        lines += ["", "Never executed (skipped only): " + ", ".join(report.never_executed)]
    return "\n".join(lines) + "\n"
