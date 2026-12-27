"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree`.  Documents
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing (fail-closed), so no entity is ever defined or expanded.

Outcomes are aggregated per test identifier (``classname.name``) across the
runs in the order given, oldest first.  Skipped outcomes carry no pass/fail
evidence and are excluded from pass rates, transitions and durations.  A test
with executed outcomes is classified as:

* ``stable_pass`` -- every executed outcome passed;
* ``stable_fail`` -- every executed outcome failed;
* ``newly_regressed`` -- one or more passes followed only by failures, i.e. a
  single pass-to-fail transition with the test still failing;
* ``flaky`` -- any other mix of passes and failures.

A test that was skipped in every run it appeared in is classified ``skipped``.

Reports are ranked by flakiness (the share of consecutive executed outcomes
that flip between pass and fail), then failure count, then identifier, and
rendered as deterministic JSON or a Markdown triage table.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
NEVER_EXECUTED = "skipped"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_P95 = Fraction(95, 100)


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one ``<testcase>`` element in a single run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable view; rates are rounded to 4 places."""
        return {
            "classification": self.classification,
            "duration_p95": round(self.duration_p95, 6),
            "failed": self.failed,
            "flakiness": round(float(self.flakiness), 4),
            "flips": self.flips,
            "identifier": self.identifier,
            "pass_rate": round(float(self.pass_rate), 4),
            "passed": self.passed,
            "skipped": self.skipped,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test statistics for a sequence of runs."""

    run_count: int
    tests: tuple[TestStats, ...]

    def counts(self) -> dict[str, int]:
        """Number of tests per classification, keyed in sorted order."""
        counts: dict[str, int] = {}
        for stats in self.tests:
            counts[stats.classification] = counts.get(stats.classification, 0) + 1
        return dict(sorted(counts.items()))


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _duration(testcase: ET.Element, identifier: str) -> float:
    """Return the ``time`` attribute in seconds (0.0 when absent)."""
    raw = (testcase.get("time") or "").strip()
    if not raw:
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid time for test {identifier!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid time for test {identifier!r}")
    return value


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(identifier, status, _duration(testcase, identifier))


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one run's JUnit XML report into case results in report order.

    The root element must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected.  Empty input or an empty suite yields ``()``.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has an unexpected root or an invalid ``time``.
            The message never includes document content.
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
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; 0.0 for no samples."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = math.ceil(_P95 * len(ordered))
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify a test from its executed (passed/failed) outcomes in run order."""
    if not outcomes:
        return NEVER_EXECUTED
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if first_failure > 0 and PASSED not in outcomes[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _stats(identifier: str, results: Sequence[CaseResult]) -> TestStats:
    """Aggregate one test's results, given in run order."""
    executed = [result for result in results if result.status != SKIPPED]
    outcomes = [result.status for result in executed]
    flips = sum(1 for prev, cur in zip(outcomes, outcomes[1:]) if prev != cur)
    passed = outcomes.count(PASSED)
    return TestStats(
        identifier=identifier,
        classification=_classify(outcomes),
        passed=passed,
        failed=outcomes.count(FAILED),
        skipped=len(results) - len(executed),
        flips=flips,
        pass_rate=Fraction(passed, len(outcomes)) if outcomes else Fraction(0),
        flakiness=Fraction(flips, len(outcomes) - 1) if len(outcomes) > 1 else Fraction(0),
        duration_p95=_p95([result.duration for result in executed]),
    )


def classify_runs(runs: Sequence[Iterable[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked report.

    Tests are ranked by flakiness descending, then failure count descending,
    then identifier ascending, so the order is fully deterministic.
    """
    by_test: dict[str, list[CaseResult]] = {}
    for run in runs:
        for result in run:
            by_test.setdefault(result.identifier, []).append(result)
    tests = sorted(
        (_stats(identifier, results) for identifier, results in by_test.items()),
        key=lambda stats: (-stats.flakiness, -stats.failed, stats.identifier),
    )
    return FlakinessReport(run_count=len(runs), tests=tuple(tests))


def classify_junit_reports(xml_reports: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports of ordered runs (oldest first) and classify them."""
    return classify_runs([parse_junit_run(text) for text in xml_reports])


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "counts": report.counts(),
        "run_count": report.run_count,
        "tests": [stats.to_dict() for stats in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    """Escape text for a single Markdown table cell."""
    return " ".join(text.split()).replace("\\", "\\\\").replace("|", "\\|")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a ranked Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped "
        "| Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(stats.identifier)} | {stats.classification} "
            f"| {float(stats.pass_rate):.1%} | {stats.passed} | {stats.failed} "
            f"| {stats.skipped} | {stats.flips} | {stats.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no tests_ | - | - | - | - | - | - | - |")
    return "\n".join(lines) + "\n"
