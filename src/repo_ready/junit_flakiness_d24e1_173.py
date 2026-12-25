"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is one JUnit XML document (``<testsuites>`` or a single
``<testsuite>``), parsed with :mod:`xml.etree.ElementTree`.  Documents that
contain a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing, so no entity is ever defined or expanded.  Failure messages
and captured output are dropped; only identifiers, outcomes and durations are
kept.

Runs are given oldest first.  For every test the executed (non-skipped)
outcomes are classified as:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures, i.e. a
  single pass-to-fail transition that has not recovered;
* ``flaky`` -- any other mix of passes and failures.

Tests that were skipped in every run carry no signal and are listed
separately.  Pass rates are exact :class:`fractions.Fraction` values and the
duration p95 uses the nearest-rank method over executed runs.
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

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one ``<testcase>`` in one run."""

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
    transitions: int
    pass_rate: Fraction
    duration_p95: float
    history: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable mapping of the statistics."""
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "failed": self.failed,
            "history": list(self.history),
            "identifier": self.identifier,
            "pass_rate": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "passed": self.passed,
            "skipped": self.skipped,
            "transitions": self.transitions,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked statistics for every executed test plus always-skipped tests."""

    run_count: int
    tests: tuple[TestStats, ...]
    skipped_tests: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(value: str | None, identifier: str) -> float:
    """Parse a ``time`` attribute; a missing value counts as zero seconds."""
    if value is None or not value.strip():
        return 0.0
    try:
        duration = float(value)
    except ValueError:
        raise ValueError(f"invalid time attribute for test {identifier!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid time attribute for test {identifier!r}")
    return duration


def _case_result(testcase: ET.Element) -> CaseResult:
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
    duration = _parse_duration(testcase.get("time"), identifier)
    return CaseResult(identifier=identifier, status=status, duration=duration)


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case results, in report order.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has a root other than ``<testsuites>`` or
            ``<testsuite>``, or carries an invalid ``time`` attribute.  The
            message never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if _DECLARATION_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of ``durations``."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) in exact arithmetic
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify the ordered executed (pass/fail) outcomes of one test."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _stats(identifier: str, results: Sequence[CaseResult]) -> TestStats:
    """Aggregate the ordered results of one test, which ran at least once."""
    executed = [result for result in results if result.status != SKIPPED]
    statuses = [result.status for result in executed]
    passed = statuses.count(PASSED)
    transitions = sum(1 for prev, cur in zip(statuses, statuses[1:]) if prev != cur)
    return TestStats(
        identifier=identifier,
        classification=_classify(statuses),
        passed=passed,
        failed=statuses.count(FAILED),
        skipped=len(results) - len(executed),
        transitions=transitions,
        pass_rate=Fraction(passed, len(executed)),
        duration_p95=_p95([result.duration for result in executed]),
        history=tuple(result.status for result in results),
    )


def _rank_key(stats: TestStats) -> tuple[int, int, str]:
    """Most transitions first, then most failures, then by identifier."""
    return (-stats.transitions, -stats.failed, stats.identifier)


def aggregate_runs(runs: Iterable[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs, given oldest first, into a ranked report.

    A test reported several times within one run contributes each occurrence
    in report order.  Tests that are absent from a run simply have no outcome
    for it.
    """
    by_test: dict[str, list[CaseResult]] = {}
    run_count = 0
    for run in runs:
        run_count += 1
        for result in run:
            by_test.setdefault(result.identifier, []).append(result)

    tests: list[TestStats] = []
    skipped_tests: list[str] = []
    for identifier, results in by_test.items():
        if all(result.status == SKIPPED for result in results):
            skipped_tests.append(identifier)
        else:
            tests.append(_stats(identifier, results))
    return FlakinessReport(
        run_count=run_count,
        tests=tuple(sorted(tests, key=_rank_key)),
        skipped_tests=tuple(sorted(skipped_tests)),
    )


def analyze_junit_runs(xml_runs: Iterable[str]) -> FlakinessReport:
    """Parse JUnit XML reports, given oldest first, and aggregate them."""
    return aggregate_runs(parse_junit_run(xml_text) for xml_text in xml_runs)


def render_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "skipped_tests": list(report.skipped_tests),
        "tests": [stats.to_dict() for stats in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    """Escape characters that would break a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table in ranked order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped"
        " | Transitions | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_markdown_cell(stats.identifier)} | {stats.classification}"
            f" | {float(stats.pass_rate):.2%} | {stats.passed} | {stats.failed}"
            f" | {stats.skipped} | {stats.transitions} | {stats.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - | - |")
    if report.skipped_tests:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- {_markdown_cell(name)}" for name in report.skipped_tests]
    return "\n".join(lines) + "\n"
