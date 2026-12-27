"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

``analyze_runs`` takes the JUnit XML reports of ordered CI runs (oldest first)
and classifies every test that executed at least once:

``stable_pass``
    every executed outcome is a pass.
``stable_fail``
    every executed outcome is a failure.
``newly_regressed``
    the test passed in one or more earlier runs, then failed in every run from
    that point on, including the most recent run.
``flaky``
    any other mix of passes and failures.

Skipped outcomes are excluded from pass rates, flip counts and duration
statistics.  A test whose outcomes are all skipped has nothing to classify and
is counted in ``skipped_only_tests`` instead of being listed.  Within a single
run, a test that appears several times fails if any occurrence failed, passes
if any occurrence passed, and is skipped otherwise.

``duration_p95_s`` is the nearest-rank 95th percentile of the executed
durations.  Output ordering is deterministic: tests are ranked by flakiness
(descending), then failure count (descending), then identifier.

XML is parsed with :mod:`xml.etree.ElementTree`.  The parser itself refuses
DOCTYPE declarations (the only place entities can be declared): the
``TreeBuilder`` target raises from ``doctype()``, which expat calls whenever it
meets a DOCTYPE, regardless of the document's encoding (UTF-8, UTF-16 with or
without a byte order mark, text or bytes).  Errors never echo input values.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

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


class JUnitXMLError(ValueError):
    """Raised for malformed, unsupported (DOCTYPE/ENTITY) or invalid reports."""


class _RejectDoctypeBuilder(ET.TreeBuilder):
    """Tree builder that makes the parser itself refuse any DOCTYPE."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise JUnitXMLError("JUnit XML with a DOCTYPE declaration is not supported")


@dataclass(frozen=True)
class TestOutcome:
    """The outcome of one test case inside one run."""

    classname: str
    name: str
    status: str
    duration_s: float

    @property
    def identifier(self) -> str:
        return f"{self.classname}::{self.name}" if self.classname else self.name


@dataclass(frozen=True)
class TestClassification:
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
    duration_p95_s: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of every executed test across the given runs."""

    runs: int
    tests: tuple[TestClassification, ...]
    skipped_only_tests: int = 0
    counts: dict[str, int] = field(default_factory=dict)


def parse_junit_xml(payload: bytes | str) -> list[TestOutcome]:
    """Return the per-testcase outcomes of one JUnit XML report, in document order.

    Accepts a ``testsuites`` or ``testsuite`` root.  ``error`` and ``failure``
    children count as failed, ``skipped`` children as skipped, anything else as
    passed.  A missing ``time`` attribute counts as 0.0 seconds.

    Raises:
        JUnitXMLError: on DOCTYPE/ENTITY declarations, malformed XML, an
            unexpected root element, or an invalid ``time`` attribute.
    """
    if not isinstance(payload, (bytes, str)):
        raise JUnitXMLError("JUnit payload must be bytes or str")
    parser = ET.XMLParser(target=_RejectDoctypeBuilder())
    try:
        parser.feed(payload)
        root = parser.close()
    except JUnitXMLError:
        raise
    except ET.ParseError:
        raise JUnitXMLError("JUnit XML is not well-formed") from None
    except (ValueError, TypeError, UnicodeError):
        raise JUnitXMLError("JUnit XML could not be decoded") from None

    if root is None or root.tag not in ("testsuites", "testsuite"):
        raise JUnitXMLError("JUnit XML root must be testsuites or testsuite")

    outcomes: list[TestOutcome] = []
    for case in root.iter("testcase"):
        tags = {child.tag for child in case}
        if tags & _FAILURE_TAGS:
            status = FAILED
        elif tags & _SKIPPED_TAGS:
            status = SKIPPED
        else:
            status = PASSED
        outcomes.append(
            TestOutcome(
                classname=case.get("classname", "") or "",
                name=case.get("name", "") or "",
                status=status,
                duration_s=_parse_duration(case.get("time")),
            )
        )
    return outcomes


def _parse_duration(value: str | None) -> float:
    if value is None:
        return 0.0
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        raise JUnitXMLError("testcase time must be a number") from None
    if not math.isfinite(seconds) or seconds < 0:
        raise JUnitXMLError("testcase time must be finite and non-negative")
    return seconds


def _run_outcomes(outcomes: Iterable[TestOutcome]) -> dict[str, tuple[str, float]]:
    """Collapse one run's outcomes per identifier into (status, duration).

    The duration is the slowest executed occurrence; skipped occurrences do not
    contribute a duration.
    """
    merged: dict[str, tuple[str, float]] = {}
    for outcome in outcomes:
        ident = outcome.identifier
        status, duration = merged.get(ident, (SKIPPED, 0.0))
        if outcome.status == FAILED or status == FAILED:
            new_status = FAILED
        elif outcome.status == PASSED or status == PASSED:
            new_status = PASSED
        else:
            new_status = SKIPPED
        if outcome.status != SKIPPED:
            duration = max(duration, outcome.duration_s)
        merged[ident] = (new_status, duration)
    return merged


def _nearest_rank_p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) with integers
    return ordered[rank - 1]


def _classify(statuses: Sequence[bool]) -> str:
    """Classify a sequence of executed outcomes (True = passed), oldest first."""
    if all(statuses):
        return STABLE_PASS
    if not any(statuses):
        return STABLE_FAIL
    # Newly regressed: some passes, then only failures through the latest run.
    first_fail = statuses.index(False)
    if first_fail > 0 and not any(statuses[first_fail:]):
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(payloads: Sequence[bytes | str]) -> FlakinessReport:
    """Aggregate ordered JUnit XML runs (oldest first) into a flakiness report.

    Raises:
        JUnitXMLError: if any run fails to parse (see :func:`parse_junit_xml`).
    """
    per_run = [_run_outcomes(parse_junit_xml(payload)) for payload in payloads]

    history: dict[str, list[tuple[str, float]]] = {}
    for run in per_run:
        for ident, value in run.items():
            history.setdefault(ident, []).append(value)

    # A test's history holds one entry per run in which it appears, oldest first.
    tests: list[TestClassification] = []
    skipped_only = 0
    for ident in sorted(history):
        entries = history[ident]
        executed = [(status, dur) for status, dur in entries if status != SKIPPED]
        if not executed:
            skipped_only += 1
            continue
        statuses = [status == PASSED for status, _ in executed]
        passed = sum(statuses)
        failed = len(statuses) - passed
        skipped = sum(1 for status, _ in entries if status == SKIPPED)
        flips = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
        flakiness = Fraction(flips, len(statuses) - 1) if len(statuses) > 1 else Fraction(0)
        tests.append(
            TestClassification(
                identifier=ident,
                classification=_classify(statuses),
                runs=len(entries),
                executed=len(statuses),
                passed=passed,
                failed=failed,
                skipped=skipped,
                pass_rate=round(float(Fraction(passed, len(statuses))), 6),
                flip_count=flips,
                flakiness=round(float(flakiness), 6),
                duration_p95_s=_nearest_rank_p95([dur for _, dur in executed]),
            )
        )

    tests.sort(key=lambda t: (-t.flakiness, -t.failed, t.identifier))
    counts = {name: 0 for name in CLASSIFICATIONS}
    for test in tests:
        counts[test.classification] += 1
    return FlakinessReport(
        runs=len(payloads),
        tests=tuple(tests),
        skipped_only_tests=skipped_only,
        counts=counts,
    )


def report_to_dict(report: FlakinessReport) -> dict[str, Any]:
    """Return a JSON-serialisable dictionary for ``report``."""
    return {
        "runs": report.runs,
        "skipped_only_tests": report.skipped_only_tests,
        "counts": {name: report.counts.get(name, 0) for name in CLASSIFICATIONS},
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
                "duration_p95_s": t.duration_p95_s,
            }
            for t in report.tests
        ],
    }


def to_json(report: FlakinessReport) -> str:
    """Deterministic JSON: sorted keys, fixed indentation, trailing newline."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Markdown triage table, ranked by flakiness then failure count."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.runs}",
        "",
        "| Rank | Test | Classification | Pass rate | Flakiness | Failed | Executed | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, t in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(t.identifier)} | {t.classification} | "
            f"{t.pass_rate:.6f} | {t.flakiness:.6f} | {t.failed} | {t.executed} | "
            f"{t.duration_p95_s:.6f} |"
        )
    lines.append("")
    lines.append(
        "Counts: " + ", ".join(f"{name}={report.counts.get(name, 0)}" for name in CLASSIFICATIONS)
    )
    lines.append(f"Skipped-only tests (not classified): {report.skipped_only_tests}")
    return "\n".join(lines) + "\n"
