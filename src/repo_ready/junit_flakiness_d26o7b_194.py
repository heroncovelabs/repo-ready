"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>``) parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing, so no entity is ever defined or expanded.  The check is a plain
case-insensitive substring search and therefore fail-closed: such a marker
inside CDATA or a comment is rejected as well.

Runs are aggregated oldest first.  Skipped executions and runs in which a test
is absent are ignored; the remaining executed outcomes, in run order, decide
the classification:

* ``stable_pass`` -- every executed outcome passed;
* ``stable_fail`` -- every executed outcome failed (``<error>`` counts as a
  failure);
* ``newly_regressed`` -- one or more passes followed only by failures, i.e. a
  single pass-to-fail transition that is still failing in the latest run;
* ``flaky`` -- any other mix of passes and failures.

Tests that were skipped in every run have no executed outcome and are listed
separately as ``skipped_only``.

Pass rates are exact :class:`fractions.Fraction` values.  The duration p95 uses
the nearest-rank method over executed (non-skipped) durations, so it is always
one of the observed values.
"""

from __future__ import annotations

import json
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

_FORBIDDEN_MARKERS = ("<!doctype", "<!entity")
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
# When one run reports the same test twice, the worst outcome wins.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


@dataclass(frozen=True)
class TestResult:
    """The outcome of one test case in one run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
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

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passed + self.failed


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test statistics for a sequence of CI runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float:
    """Parse a ``time`` attribute; a missing value counts as zero seconds."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError(f"invalid time for test {identifier!r}") from None
    if not duration >= 0.0 or duration == float("inf"):
        raise ValueError(f"invalid time for test {identifier!r}")
    return duration


def _testcase_result(testcase: ET.Element) -> TestResult:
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
    return TestResult(
        identifier=identifier,
        status=status,
        duration=_parse_duration(testcase.get("time"), identifier),
    )


def parse_junit_run(xml_text: str) -> tuple[TestResult, ...]:
    """Parse one JUnit XML report into its test results in document order.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has a root other than ``<testsuites>`` or
            ``<testsuite>``, or carries an invalid ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    lowered = xml_text.lower()
    if any(marker in lowered for marker in _FORBIDDEN_MARKERS):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    return tuple(
        _testcase_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge_run(results: Iterable[TestResult]) -> dict[str, TestResult]:
    """Index one run by identifier, keeping the worst outcome of duplicates."""
    merged: dict[str, TestResult] = {}
    for result in results:
        previous = merged.get(result.identifier)
        if previous is None or _SEVERITY[result.status] > _SEVERITY[previous.status]:
            merged[result.identifier] = result
    return merged


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in exact arithmetic
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed outcomes in run order."""
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if first_failure > 0 and PASSED not in outcomes[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _rank_key(stats: TestFlakiness) -> tuple[int, int, str]:
    """Most transitions first, then most failures, then by identifier."""
    return (-stats.transitions, -stats.failed, stats.identifier)


def analyze_runs(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Aggregate parsed runs, ordered oldest first, into a ranked report."""
    indexed = [_merge_run(run) for run in runs]
    identifiers = sorted({identifier for run in indexed for identifier in run})

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier in identifiers:
        results = [run[identifier] for run in indexed if identifier in run]
        executed = [result for result in results if result.status != SKIPPED]
        if not executed:
            skipped_only.append(identifier)
            continue
        outcomes = [result.status for result in executed]
        passed = outcomes.count(PASSED)
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(outcomes),
                passed=passed,
                failed=outcomes.count(FAILED),
                skipped=len(results) - len(executed),
                transitions=sum(
                    1 for before, after in zip(outcomes, outcomes[1:]) if before != after
                ),
                pass_rate=Fraction(passed, len(outcomes)),
                duration_p95=_p95([result.duration for result in executed]),
            )
        )

    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(sorted(tests, key=_rank_key)),
        skipped_only=tuple(skipped_only),
    )


def analyze_junit_runs(xml_runs: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports, ordered oldest first, and analyze them."""
    return analyze_runs([parse_junit_run(xml_text) for xml_text in xml_runs])


def report_to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON with sorted keys.

    ``pass_rate`` is the exact fraction as a ``"passed/executed"`` string;
    ``pass_rate_percent`` is the same value rounded to two decimals.
    """
    summary = {
        name: sum(1 for stats in report.tests if stats.classification == name)
        for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
    }
    payload = {
        "run_count": report.run_count,
        "summary": summary,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "identifier": stats.identifier,
                "classification": stats.classification,
                "passed": stats.passed,
                "failed": stats.failed,
                "skipped": stats.skipped,
                "executed": stats.executed,
                "transitions": stats.transitions,
                "pass_rate": f"{stats.passed}/{stats.executed}",
                "pass_rate_percent": round(float(stats.pass_rate * 100), 2),
                "duration_p95": stats.duration_p95,
            }
            for rank, stats in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render the ranked triage table as Markdown."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
    ]
    if report.tests:
        lines += [
            "| Rank | Test | Classification | Pass rate | Failed | Transitions"
            " | Skipped | p95 (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rank, stats in enumerate(report.tests, start=1):
            lines.append(
                f"| {rank} | {_md_cell(stats.identifier)} | {stats.classification}"
                f" | {stats.passed}/{stats.executed}"
                f" ({float(stats.pass_rate * 100):.2f}%)"
                f" | {stats.failed} | {stats.transitions} | {stats.skipped}"
                f" | {stats.duration_p95:.3f} |"
            )
    else:
        lines.append("No executed tests.")
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- {_md_cell(identifier)}" for identifier in report.skipped_only]
    return "\n".join(lines) + "\n"
