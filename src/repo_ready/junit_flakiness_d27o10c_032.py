"""Multi-run JUnit XML aggregation with a deterministic flaky-test classifier.

Pipeline:

1. :func:`parse_junit_xml` turns one JUnit XML report (``str`` or ``bytes``)
   into a tuple of :class:`TestResult` values.  Parsing uses the stdlib
   :mod:`xml.etree.ElementTree` with a parser whose target rejects the
   ``<!DOCTYPE>`` event.  Entities can only be declared inside a DOCTYPE, so
   refusing that event by the parser itself (instead of searching the bytes or
   the text) is fail-closed for every encoding the parser understands, UTF-16
   with or without a byte order mark included.
2. :func:`analyze_runs` aggregates the parsed runs, given in CI order, and
   classifies every test that executed at least once:

   ``stable_pass``
       executed and passed in every run where it executed;
   ``stable_fail``
       failed in every run where it executed;
   ``newly_regressed``
       passed in every run before a single trailing failure streak, and
       failed in the latest run where it executed (one pass-to-fail regression);
   ``flaky``
       any other mix of passes and failures.

   Skipped runs are not executed and do not count toward pass rates.  A test
   with no executed run is not classified; it is listed in
   :attr:`TriageReport.skipped_only`.

3. :func:`to_json` and :func:`to_markdown` render the report.  Both are
   deterministic: rows are ranked by flakiness (flip rate), then failure count,
   then test identifier.

Pass rates are exact :class:`fractions.Fraction` values.  Duration p95 uses the
nearest-rank method on the durations of the executed runs.  Error messages
never echo document content.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})


class UnsafeJUnitError(ValueError):
    """The JUnit document declares a DOCTYPE, so it is refused outright."""


class MalformedJUnitError(ValueError):
    """The JUnit document is not well-formed XML."""


@dataclass(frozen=True)
class TestResult:
    """The outcome of one test case in one run.

    ``identifier`` is ``classname.name`` (or ``name`` alone when there is no
    classname).  ``duration_s`` is ``None`` when the report gives no usable
    ``time`` attribute.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration_s: float | None = None


@dataclass(frozen=True)
class TestTriage:
    """Aggregated history of one test across the ordered runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executed_runs: int
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    pass_rate: Fraction
    flip_rate: Fraction
    p95_duration_s: float | None


@dataclass(frozen=True)
class TriageReport:
    """Result of :func:`analyze_runs`.

    ``tests`` is ranked from most to least flaky, then by failure count, then by
    identifier.  ``skipped_only`` lists identifiers that were never executed.
    """

    run_count: int
    tests: tuple[TestTriage, ...]
    skipped_only: tuple[str, ...] = ()
    counts: Mapping[str, int] = field(default_factory=dict)


class _NoDoctypeBuilder(ET.TreeBuilder):
    """Tree builder that refuses the DOCTYPE event the parser reports."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise UnsafeJUnitError("JUnit XML with a DOCTYPE declaration is refused")


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    if raw is None:
        return None
    try:
        value = float(raw.strip())
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def _case_result(element: ET.Element) -> TestResult:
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
    return TestResult(
        identifier=identifier,
        status=status,
        duration_s=_parse_duration(element.get("time")),
    )


def parse_junit_xml(payload: str | bytes) -> tuple[TestResult, ...]:
    """Parse one JUnit XML report into test results in document order.

    Accepts ``testsuites`` or ``testsuite`` roots; namespaces are ignored and
    every ``<testcase>`` element is counted.  An empty report, or one with no
    test cases, yields an empty tuple.

    Raises:
        TypeError: if ``payload`` is neither ``str`` nor ``bytes``.
        UnsafeJUnitError: if the document contains a DOCTYPE, at any position
            the XML parser reports one, in any encoding it detects.
        MalformedJUnitError: if the document is not well-formed XML.
    """
    if not isinstance(payload, (str, bytes)):
        raise TypeError("payload must be str or bytes")
    if not payload.strip():
        return ()

    parser = ET.XMLParser(target=_NoDoctypeBuilder())
    try:
        parser.feed(payload)
        root = parser.close()
    except UnsafeJUnitError:
        raise
    except ET.ParseError as exc:
        line, column = exc.position
        raise MalformedJUnitError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile; ``None`` when there are no samples."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[max(rank, 1) - 1]


def _run_outcome(results: Sequence[TestResult]) -> tuple[str | None, list[float]]:
    """Collapse one run's results for a test: failed > passed > skipped."""
    statuses = {result.status for result in results}
    durations = [
        result.duration_s
        for result in results
        if result.status != SKIPPED and result.duration_s is not None
    ]
    if FAILED in statuses:
        return FAILED, durations
    if PASSED in statuses:
        return PASSED, durations
    return None, durations


def _classify(outcomes: Sequence[str]) -> str:
    """Classify the executed outcomes of one test, in run order."""
    if all(outcome == PASSED for outcome in outcomes):
        return STABLE_PASS
    if all(outcome == FAILED for outcome in outcomes):
        return STABLE_FAIL
    streak_start = len(outcomes)
    while streak_start > 0 and outcomes[streak_start - 1] == FAILED:
        streak_start -= 1
    before = outcomes[:streak_start]
    if (
        outcomes[-1] == FAILED
        and before
        and all(outcome == PASSED for outcome in before)
    ):
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(runs: Sequence[Sequence[TestResult]]) -> TriageReport:
    """Aggregate ordered CI runs and classify every executed test.

    ``runs`` is ordered oldest first; each run is a sequence of
    :class:`TestResult`.  Repeated identifiers inside one run collapse to a
    single outcome: failed if any repetition failed, else passed if any
    repetition passed, else skipped.  An empty ``runs`` sequence, or runs
    without test cases, produce an empty report.
    """
    outcomes: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    skipped: dict[str, int] = {}
    seen: set[str] = set()

    for run in runs:
        grouped: dict[str, list[TestResult]] = {}
        for result in run:
            grouped.setdefault(result.identifier, []).append(result)
        for identifier, results in grouped.items():
            seen.add(identifier)
            outcome, samples = _run_outcome(results)
            if outcome is None:
                skipped[identifier] = skipped.get(identifier, 0) + 1
                continue
            outcomes.setdefault(identifier, []).append(outcome)
            durations.setdefault(identifier, []).extend(samples)

    rows: list[TestTriage] = []
    for identifier in sorted(outcomes):
        history = outcomes[identifier]
        executed = len(history)
        passed = history.count(PASSED)
        failed = executed - passed
        flips = sum(1 for a, b in zip(history, history[1:]) if a != b)
        flip_rate = Fraction(flips, executed - 1) if executed > 1 else Fraction(0)
        rows.append(
            TestTriage(
                identifier=identifier,
                classification=_classify(history),
                executed_runs=executed,
                passed_runs=passed,
                failed_runs=failed,
                skipped_runs=skipped.get(identifier, 0),
                pass_rate=Fraction(passed, executed),
                flip_rate=flip_rate,
                p95_duration_s=_p95(durations.get(identifier, [])),
            )
        )

    rows.sort(key=lambda row: (-row.flip_rate, -row.failed_runs, row.identifier))
    counts = {name: 0 for name in CLASSIFICATIONS}
    for row in rows:
        counts[row.classification] += 1
    return TriageReport(
        run_count=len(runs),
        tests=tuple(rows),
        skipped_only=tuple(sorted(seen - set(outcomes))),
        counts=counts,
    )


def _rate_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _row_dict(row: TestTriage) -> dict[str, Any]:
    return {
        "identifier": row.identifier,
        "classification": row.classification,
        "executed_runs": row.executed_runs,
        "passed_runs": row.passed_runs,
        "failed_runs": row.failed_runs,
        "skipped_runs": row.skipped_runs,
        "pass_rate": _rate_text(row.pass_rate),
        "pass_rate_float": round(float(row.pass_rate), 6),
        "flip_rate": _rate_text(row.flip_rate),
        "flip_rate_float": round(float(row.flip_rate), 6),
        "p95_duration_s": row.p95_duration_s,
    }


def to_json(report: TriageReport) -> str:
    """Render the report as deterministic JSON (sorted keys, fixed layout)."""
    document = {
        "run_count": report.run_count,
        "counts": {name: report.counts.get(name, 0) for name in CLASSIFICATIONS},
        "skipped_only": list(report.skipped_only),
        "tests": [_row_dict(row) for row in report.tests],
    }
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(report: TriageReport) -> str:
    """Render the ranked triage table as deterministic Markdown."""
    lines = [
        "# Flaky-test triage",
        "",
        f"Runs analyzed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Executed | Passed | Failed | Pass rate "
        "| Flip rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, row in enumerate(report.tests, start=1):
        p95 = "-" if row.p95_duration_s is None else f"{row.p95_duration_s:.3f}"
        lines.append(
            f"| {rank} | {_md_cell(row.identifier)} | {row.classification} "
            f"| {row.executed_runs} | {row.passed_runs} | {row.failed_runs} "
            f"| {_rate_text(row.pass_rate)} | {_rate_text(row.flip_rate)} | {p95} |"
        )
    if report.skipped_only:
        lines += ["", "Never executed (skipped in every run):", ""]
        lines += [f"- {_md_cell(identifier)}" for identifier in report.skipped_only]
    return "\n".join(lines) + "\n"


__all__ = [
    "CLASSIFICATIONS",
    "FLAKY",
    "NEWLY_REGRESSED",
    "STABLE_FAIL",
    "STABLE_PASS",
    "MalformedJUnitError",
    "TestResult",
    "TestTriage",
    "TriageReport",
    "UnsafeJUnitError",
    "analyze_runs",
    "parse_junit_xml",
    "to_json",
    "to_markdown",
]
