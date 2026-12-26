"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is one JUnit XML report.  :func:`parse_junit_xml` turns a report
into per-case outcomes with durations; :func:`aggregate_runs` folds an ordered
sequence of runs into one classification per test identifier:

* ``stable_pass``      - every executed run passed.
* ``stable_fail``      - every executed run failed.
* ``newly_regressed``  - the test passed earlier, and the most recent
  ``REGRESSION_STREAK`` or more executed runs all failed.
* ``flaky``            - the test both passed and failed, and is not a
  newly regressed test.

Skipped outcomes never count as a pass or a failure.  A test whose runs were
all skipped is listed under ``skipped_only`` and is not classified.

XML is parsed with :mod:`xml.etree.ElementTree`.  Any ``<!DOCTYPE`` or
``<!ENTITY`` marker in the document is rejected before parsing (fail-closed),
so no entity is ever defined or expanded.  Error messages never echo the
document content.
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

REGRESSION_STREAK = 2

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_UNSAFE_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """One test case outcome from one run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestClassification:
    """Aggregated history of one test identifier across ordered runs."""

    identifier: str
    classification: str
    runs: int
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`aggregate_runs`."""

    run_count: int
    tests: tuple[TestClassification, ...]
    skipped_only: tuple[str, ...] = field(default_factory=tuple)

    def counts(self) -> dict[str, int]:
        """Number of tests in each classification, always listing all four."""
        result = {name: 0 for name in CLASSIFICATIONS}
        for test in self.tests:
            result[test.classification] += 1
        return result


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _case_status(testcase: ET.Element) -> str:
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        return FAILED
    if child_tags & _SKIPPED_TAGS:
        return SKIPPED
    return PASSED


def _case_duration(testcase: ET.Element, identifier: str) -> float:
    raw = testcase.get("time")
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid time attribute on test {identifier!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid time attribute on test {identifier!r}")
    return value


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into case results in document order.

    Every ``<testcase>`` element is counted at any nesting depth; namespaces
    are ignored.  Empty or whitespace-only input and suites without test cases
    yield an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, is malformed,
            or has an invalid ``time`` attribute.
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
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None

    results: list[CaseResult] = []
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        name = (element.get("name") or "").strip()
        classname = (element.get("classname") or "").strip()
        identifier = ".".join(p for p in (classname, name) if p) or "<unnamed>"
        results.append(
            CaseResult(
                identifier=identifier,
                status=_case_status(element),
                duration=_case_duration(element, identifier),
            )
        )
    return tuple(results)


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; 0.0 for an empty sequence."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return round(ordered[max(rank, 1) - 1], 6)


def _classify(statuses: Sequence[str]) -> str:
    """Classify an ordered sequence of executed (passed/failed) statuses."""
    if all(s == PASSED for s in statuses):
        return STABLE_PASS
    if all(s == FAILED for s in statuses):
        return STABLE_FAIL
    tail = 0
    for status in reversed(statuses):
        if status != FAILED:
            break
        tail += 1
    if tail >= REGRESSION_STREAK and PASSED in statuses[: len(statuses) - tail]:
        return NEWLY_REGRESSED
    return FLAKY


def aggregate_runs(runs: Iterable[Iterable[CaseResult]]) -> FlakinessReport:
    """Classify every test across ordered runs (oldest first).

    ``runs`` is an ordered iterable of runs, each an iterable of
    :class:`CaseResult`.  Tests absent from a run contribute nothing for that
    run.  Output tests are sorted by identifier; use :func:`rank_tests` for
    triage order.
    """
    ordered_runs = [list(run) for run in runs]
    history: dict[str, list[CaseResult]] = {}
    for run in ordered_runs:
        for case in run:
            history.setdefault(case.identifier, []).append(case)

    tests: list[TestClassification] = []
    skipped_only: list[str] = []
    for identifier in sorted(history):
        cases = history[identifier]
        executed = [c for c in cases if c.status != SKIPPED]
        if not executed:
            skipped_only.append(identifier)
            continue
        statuses = [c.status for c in executed]
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        total = len(executed)
        tests.append(
            TestClassification(
                identifier=identifier,
                classification=_classify(statuses),
                runs=len(cases),
                executed=total,
                passed=passed,
                failed=failed,
                skipped=len(cases) - total,
                pass_rate=Fraction(passed, total),
                flakiness=Fraction(min(passed, failed), total),
                duration_p95=_p95([c.duration for c in executed]),
            )
        )
    return FlakinessReport(
        run_count=len(ordered_runs),
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )


def rank_tests(report: FlakinessReport) -> tuple[TestClassification, ...]:
    """Order tests for triage: most flaky first, then most failures, then name."""
    return tuple(
        sorted(
            report.tests,
            key=lambda t: (-t.flakiness, -t.failed, t.identifier),
        )
    )


def _rate_text(value: Fraction) -> float:
    return round(float(value), 4)


def to_dict(report: FlakinessReport) -> dict[str, object]:
    """Plain, JSON-ready representation with deterministic ordering."""
    return {
        "run_count": report.run_count,
        "counts": report.counts(),
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "identifier": t.identifier,
                "classification": t.classification,
                "runs": t.runs,
                "executed": t.executed,
                "passed": t.passed,
                "failed": t.failed,
                "skipped": t.skipped,
                "pass_rate": _rate_text(t.pass_rate),
                "flakiness": _rate_text(t.flakiness),
                "duration_p95": t.duration_p95,
            }
            for t in rank_tests(report)
        ],
    }


def to_json(report: FlakinessReport) -> str:
    """Deterministic JSON (sorted keys, fixed indentation, trailing newline)."""
    return json.dumps(to_dict(report), sort_keys=True, indent=2) + "\n"


def to_markdown(report: FlakinessReport) -> str:
    """Markdown triage table ranked by flakiness, then failure count."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Flakiness | Failed | Executed | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, t in enumerate(rank_tests(report), start=1):
        lines.append(
            f"| {rank} | {t.identifier} | {t.classification} "
            f"| {_rate_text(t.pass_rate):.4f} | {_rate_text(t.flakiness):.4f} "
            f"| {t.failed} | {t.executed} | {t.duration_p95:.6f} |"
        )
    if not report.tests:
        lines.append("| - | (no classified tests) | - | - | - | - | - | - |")
    if report.skipped_only:
        lines += ["", "Skipped in every run (not classified): " + ", ".join(report.skipped_only)]
    return "\n".join(lines) + "\n"
