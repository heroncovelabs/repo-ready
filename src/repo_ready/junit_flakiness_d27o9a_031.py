"""Multi-run JUnit XML aggregation with a deterministic flaky-test classifier.

Each CI run's JUnit XML report is parsed into a list of :class:`CaseResult`
values.  :func:`analyze_runs` then aggregates the ordered runs (oldest first)
and classifies every test that executed at least once:

``stable_pass``
    every executed run passed.
``stable_fail``
    every executed run failed.
``newly_regressed``
    the history is a run of passes followed by a run of failures (at least
    one of each): the test broke and has stayed broken since.
``flaky``
    any other mix of passes and failures.

Skipped runs are ignored for classification and pass rates.  Tests that were
only ever skipped are not classified; they are listed under
``unexecuted_tests``.

Parsing uses :mod:`xml.etree.ElementTree`.  Documents containing a ``DOCTYPE``
or ``ENTITY`` declaration anywhere are rejected before parsing (fail-closed),
so no entity is ever defined or expanded.  Error messages never echo document
content.

Output is deterministic: JSON uses sorted keys and the Markdown triage table
is ranked by flakiness score, then failure count, then test identifier.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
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
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """One test case's outcome within a single run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float = 0.0


@dataclass(frozen=True)
class TestStats:
    """Aggregated multi-run statistics for one test."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executed_runs: int
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    pass_rate: Fraction
    flakiness: float
    duration_p95: float

    @property
    def failure_count(self) -> int:
        return self.failed_runs


@dataclass(frozen=True)
class FlakinessReport:
    """Result of analysing an ordered series of CI runs."""

    run_count: int
    tests: tuple[TestStats, ...]
    unexecuted_tests: tuple[str, ...] = field(default_factory=tuple)

    def ranked(self) -> tuple[TestStats, ...]:
        """Tests ranked by flakiness, then failure count, then identifier."""
        return tuple(
            sorted(
                self.tests,
                key=lambda t: (-t.flakiness, -t.failure_count, t.identifier),
            )
        )


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into case results in document order.

    Every ``<testcase>`` element is counted regardless of nesting; namespaces
    are ignored.  A ``<failure>``/``<error>`` child means failed, a
    ``<skipped>`` child means skipped, otherwise passed.  The ``time``
    attribute gives the duration in seconds (default ``0``).

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: on DOCTYPE/ENTITY declarations, malformed XML, or a
            non-finite or negative ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _FORBIDDEN_DECL_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    results = []
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        results.append(_case_from_element(element))
    return tuple(results)


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _case_from_element(testcase: ET.Element) -> CaseResult:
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

    raw_time = testcase.get("time")
    duration = 0.0
    if raw_time is not None and raw_time.strip():
        try:
            duration = float(raw_time)
        except ValueError:
            raise ValueError(f"invalid time for test {identifier!r}") from None
        if not math.isfinite(duration) or duration < 0:
            raise ValueError(f"invalid time for test {identifier!r}")
    return CaseResult(identifier=identifier, status=status, duration=duration)


def _run_status(results: Sequence[CaseResult]) -> dict[str, str]:
    """Collapse one run's results to a status per identifier.

    A test appearing more than once in a run is failed if any occurrence
    failed, otherwise passed if any occurrence passed, otherwise skipped.
    """
    merged: dict[str, str] = {}
    for result in results:
        if result.status not in (PASSED, FAILED, SKIPPED):
            raise ValueError(f"unknown status {result.status!r}")
        previous = merged.get(result.identifier)
        if previous is None or _rank(result.status) > _rank(previous):
            merged[result.identifier] = result.status
    return merged


def _rank(status: str) -> int:
    return {SKIPPED: 0, PASSED: 1, FAILED: 2}[status]


def _classify(statuses: Sequence[str]) -> str:
    """Classify an ordered sequence of executed (passed/failed) statuses."""
    if all(s == PASSED for s in statuses):
        return STABLE_PASS
    if all(s == FAILED for s in statuses):
        return STABLE_FAIL
    # Monotone pass* then fail+ with at least one of each: a regression.
    split = statuses.index(FAILED)
    if split > 0 and all(s == PASSED for s in statuses[:split]) and all(
        s == FAILED for s in statuses[split:]
    ):
        return NEWLY_REGRESSED
    return FLAKY


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; 0.0 for an empty sequence."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def analyze_runs(
    runs: Sequence[Sequence[CaseResult]],
) -> FlakinessReport:
    """Aggregate ordered CI runs (oldest first) and classify each test.

    Args:
        runs: one sequence of :class:`CaseResult` per CI run, in run order.

    Returns:
        A :class:`FlakinessReport`.  An empty ``runs`` sequence, or runs with
        no cases, yield a report with no tests.
    """
    per_test_statuses: dict[str, list[str]] = {}
    per_test_durations: dict[str, list[float]] = {}
    per_test_skipped: dict[str, int] = {}
    order: list[str] = []

    for run in runs:
        merged = _run_status(run)
        for identifier, status in merged.items():
            if identifier not in per_test_statuses:
                per_test_statuses[identifier] = []
                per_test_durations[identifier] = []
                per_test_skipped[identifier] = 0
                order.append(identifier)
            if status == SKIPPED:
                per_test_skipped[identifier] += 1
            else:
                per_test_statuses[identifier].append(status)
        for result in run:
            if merged[result.identifier] != SKIPPED:
                per_test_durations[result.identifier].append(result.duration)

    tests: list[TestStats] = []
    unexecuted: list[str] = []
    for identifier in sorted(order):
        statuses = per_test_statuses[identifier]
        if not statuses:
            unexecuted.append(identifier)
            continue
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
        flakiness = transitions / (len(statuses) - 1) if len(statuses) > 1 else 0.0
        tests.append(
            TestStats(
                identifier=identifier,
                classification=_classify(statuses),
                executed_runs=len(statuses),
                passed_runs=passed,
                failed_runs=failed,
                skipped_runs=per_test_skipped[identifier],
                pass_rate=Fraction(passed, len(statuses)),
                flakiness=flakiness,
                duration_p95=_p95(per_test_durations[identifier]),
            )
        )

    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(tests),
        unexecuted_tests=tuple(unexecuted),
    )


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Convert a report to plain JSON-compatible data (ranked order)."""
    return {
        "run_count": report.run_count,
        "unexecuted_tests": list(report.unexecuted_tests),
        "tests": [
            {
                "identifier": t.identifier,
                "classification": t.classification,
                "executed_runs": t.executed_runs,
                "passed_runs": t.passed_runs,
                "failed_runs": t.failed_runs,
                "skipped_runs": t.skipped_runs,
                "pass_rate": f"{t.pass_rate.numerator}/{t.pass_rate.denominator}",
                "pass_rate_value": round(float(t.pass_rate), 6),
                "flakiness": round(t.flakiness, 6),
                "duration_p95": round(t.duration_p95, 6),
            }
            for t in report.ranked()
        ],
    }


def to_json(report: FlakinessReport) -> str:
    """Deterministic JSON: sorted keys, two-space indent, trailing newline."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Markdown triage table ranked by flakiness, then failure count."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Pass rate | Flakiness | Failures | Duration p95 (s) |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for rank, t in enumerate(report.ranked(), start=1):
        lines.append(
            f"| {rank} | {_md_cell(t.identifier)} | {t.classification} | "
            f"{t.pass_rate.numerator}/{t.pass_rate.denominator} | "
            f"{t.flakiness:.4f} | {t.failed_runs} | {t.duration_p95:.3f} |"
        )
    if report.unexecuted_tests:
        lines.extend(["", "Never executed (skipped in every run):", ""])
        lines.extend(f"- {_md_cell(name)}" for name in report.unexecuted_tests)
    return "\n".join(lines) + "\n"
