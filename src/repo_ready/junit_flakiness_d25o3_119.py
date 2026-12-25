"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before it
reaches the parser, so entities are never defined or expanded (fail-closed).

Runs are supplied oldest first.  For every test the executed (non-skipped)
outcomes are classified as:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures, i.e. a
  single pass-to-fail transition ending in the latest executed run;
* ``flaky`` -- any other mix of passes and failures.

Tests that were skipped in every run they appear in have no executed outcome
and are listed separately as ``skipped_only``.  Pass rates are exact
fractions of executed runs; duration p95 uses the nearest-rank method.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
# Within one run a repeated test keeps its most severe outcome.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one ``<testcase>`` in a single run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestHistory:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skipped: int
    flips: int
    duration_p95: float

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passes + self.failures

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed runs that passed."""
        return Fraction(self.passes, self.executed)

    @property
    def flakiness(self) -> Fraction:
        """Share of consecutive executed runs whose outcome changed."""
        if self.executed < 2:
            return Fraction(0)
        return Fraction(self.flips, self.executed - 1)


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked histories plus the tests that never executed."""

    run_count: int
    tests: tuple[TestHistory, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute, treating missing or invalid values as 0."""
    try:
        value = float(raw or 0)
    except ValueError:
        return 0.0
    return value if math.isfinite(value) and value >= 0 else 0.0


def _case_result(testcase: ET.Element) -> CaseResult:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case results.

    Every ``<testcase>`` is collected regardless of ``<testsuites>`` /
    ``<testsuite>`` nesting.  A suite without test cases yields ``()``.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, or is not
            well-formed XML.  The message never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECL_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile, or 0.0 for no samples."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(status == FAILED for status in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _ranking_key(history: TestHistory) -> tuple[Fraction, int, str]:
    return (-history.flakiness, -history.failures, history.identifier)


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate ordered runs (oldest first) into a ranked report.

    Tests are ranked by flakiness, then failure count (both descending), then
    identifier.  Runs in which a test is absent are ignored for that test.
    """
    per_test: dict[str, dict[int, CaseResult]] = {}
    for run_index, run in enumerate(runs):
        for case in run:
            seen = per_test.setdefault(case.identifier, {})
            previous = seen.get(run_index)
            if previous is None or _SEVERITY[case.status] > _SEVERITY[previous.status]:
                seen[run_index] = case

    histories: list[TestHistory] = []
    skipped_only: list[str] = []
    for identifier, by_run in per_test.items():
        ordered = [by_run[index] for index in sorted(by_run)]
        executed = [case for case in ordered if case.status != SKIPPED]
        if not executed:
            skipped_only.append(identifier)
            continue
        statuses = [case.status for case in executed]
        histories.append(
            TestHistory(
                identifier=identifier,
                classification=_classify(statuses),
                outcomes=tuple(case.status for case in ordered),
                passes=statuses.count(PASSED),
                failures=statuses.count(FAILED),
                skipped=len(ordered) - len(executed),
                flips=sum(a != b for a, b in zip(statuses, statuses[1:])),
                duration_p95=_p95([case.duration for case in executed]),
            )
        )

    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(sorted(histories, key=_ranking_key)),
        skipped_only=tuple(sorted(skipped_only)),
    )


def analyze_reports(xml_reports: Sequence[str]) -> FlakinessReport:
    """Parse ordered JUnit XML reports (oldest first) and classify them."""
    return classify_runs([parse_junit_run(text) for text in xml_reports])


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "classification": history.classification,
                "duration_p95": round(history.duration_p95, 6),
                "failures": history.failures,
                "flakiness": _fraction_text(history.flakiness),
                "flips": history.flips,
                "identifier": history.identifier,
                "outcomes": list(history.outcomes),
                "pass_rate": _fraction_text(history.pass_rate),
                "passes": history.passes,
                "rank": rank,
                "skipped": history.skipped,
            }
            for rank, history in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranked order."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, history in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(history.identifier)} | {history.classification} "
            f"| {history.passes}/{history.executed} ({float(history.pass_rate):.2%}) "
            f"| {history.failures} | {history.flips} | {history.duration_p95:.3f} |"
        )
    if report.skipped_only:
        lines.append("")
        lines.append(
            "Skipped in every run: "
            + ", ".join(_md_cell(name) for name in report.skipped_only)
        )
    return "\n".join(lines) + "\n"
