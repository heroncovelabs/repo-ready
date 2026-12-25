"""Classify tests as stable, flaky or regressed from several JUnit XML runs.

``parse_junit_run`` reads one report, ``analyze_runs`` aggregates runs given
oldest first, and ``render_json``/``render_markdown`` emit triage tables.

Classification looks only at executed outcomes; skipped or absent tests say
nothing about stability:

* ``stable_pass``: every execution passed;
* ``stable_fail``: every execution failed;
* ``newly_regressed``: passes followed only by failures, i.e. one pass-to-fail
  transition that falls between two runs;
* ``flaky``: any other mix, including a test that recovered after failing and
  one that both passed and failed within a single run (a retry).

Tests that never executed are listed separately in ``never_executed`` rather
than being given a misleading classification.

The flakiness of a flaky test is the share of consecutive executions whose
outcome flipped; it is zero for every other classification.  Tests are ranked
by descending flakiness, then descending failure count, then identifier.

Any DOCTYPE, and therefore any entity declaration, is rejected.  Failure
messages and captured output are dropped so secrets do not reach the reports.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_SUITE_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
# Maven Surefire records each additional failed attempt of a retried test here.
_RETRY_TAGS = frozenset({"flakyFailure", "flakyError", "rerunFailure", "rerunError"})
_PLAIN_SECONDS_RE = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
# Some reporters write thousands separators, for example "1,234.5".
_GROUPED_SECONDS_RE = re.compile(r"[1-9][0-9]{0,2}(?:,[0-9]{3})+(?:\.[0-9]+)?")
_BACKTICKS_RE = re.compile(r"`+")


class JUnitReportError(ValueError):
    """A report is unsafe, malformed or not JUnit XML."""


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>``; ``duration_s`` is ``None`` when not reported."""

    identifier: str
    status: str
    duration_s: float | None = None


@dataclass(frozen=True)
class JUnitRun:
    """The test cases of one CI run, in report order."""

    run_id: str
    cases: tuple[CaseResult, ...]


@dataclass(frozen=True)
class TestStability:
    """Aggregated history of one test that executed at least once.

    ``outcomes`` holds every recorded status, skips included, oldest first.
    ``p95_duration_s`` is the nearest-rank 95th percentile, always an observed
    duration, or ``None`` when no execution reported one.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flakiness: Fraction
    p95_duration_s: float | None
    outcomes: tuple[str, ...]

    @property
    def executed(self) -> int:
        """Number of executions, excluding skips."""
        return self.passed + self.failed

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executions that passed."""
        return Fraction(self.passed, self.executed)


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked tests plus the sorted identifiers that never executed."""

    run_ids: tuple[str, ...]
    tests: tuple[TestStability, ...]
    never_executed: tuple[str, ...]

    def counts(self) -> dict[str, int]:
        """Return the number of tests in each classification."""
        found = [test.classification for test in self.tests]
        return {name: found.count(name) for name in CLASSIFICATIONS}


class _SafeTreeBuilder(ET.TreeBuilder):
    """Tree builder that refuses documents carrying a DOCTYPE."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise JUnitReportError("JUnit XML with a DOCTYPE or ENTITY declaration is not allowed")


def _parse_xml(xml_data: str | bytes) -> ET.Element:
    """Parse a document, never echoing its content in error messages."""
    try:
        return ET.fromstring(xml_data, parser=ET.XMLParser(target=_SafeTreeBuilder()))
    except JUnitReportError:
        raise
    except ET.ParseError as exc:
        line, column = exc.position
        raise JUnitReportError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    except (LookupError, ValueError):
        raise JUnitReportError("JUnit XML has an unsupported encoding") from None


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    """Convert a ``time`` attribute to seconds; absent or blank is ``None``."""
    text = (raw or "").strip()
    if not text:
        return None
    if _GROUPED_SECONDS_RE.fullmatch(text):
        text = text.replace(",", "")
    elif not _PLAIN_SECONDS_RE.fullmatch(text):
        raise JUnitReportError("testcase has an invalid time attribute")
    seconds = float(text)
    if not math.isfinite(seconds):
        raise JUnitReportError("testcase has an invalid time attribute")
    return seconds


def _parse_case(element: ET.Element) -> list[CaseResult]:
    """Normalize one ``<testcase>`` into its executions, final outcome last."""
    classname = (element.get("classname") or "").strip()
    name = (element.get("name") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part)
    if not identifier:
        raise JUnitReportError("testcase has neither a name nor a classname")

    child_tags = [_local_name(child.tag) for child in element]
    retries = [CaseResult(identifier, FAILED) for tag in child_tags if tag in _RETRY_TAGS]
    if not _FAILURE_TAGS.isdisjoint(child_tags):
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return [*retries, CaseResult(identifier, status, _parse_duration(element.get("time")))]


def parse_junit_run(run_id: str, xml_data: str | bytes) -> JUnitRun:
    """Parse one JUnit XML report rooted at ``<testsuites>`` or ``<testsuite>``.

    Test cases are collected at any suite nesting depth and XML namespaces are
    ignored.  Suites without test cases yield a run with no cases.  Surefire
    retry elements such as ``<flakyFailure>`` add one failed execution each,
    without a duration, before the final outcome of their test case.

    Raises:
        TypeError: if ``run_id`` is not a string or ``xml_data`` is neither a
            string nor bytes.
        JUnitReportError: (a ``ValueError``) if the document declares a DOCTYPE
            or entities, is empty or malformed, has another root element, or
            contains a test case with no identity or an invalid duration.
    """
    if not isinstance(run_id, str):
        raise TypeError("run_id must be a str")
    if not isinstance(xml_data, (str, bytes)):
        raise TypeError("xml_data must be str or bytes")
    root = _parse_xml(xml_data)
    if _local_name(root.tag) not in _SUITE_TAGS:
        raise JUnitReportError("JUnit XML root must be <testsuites> or <testsuite>")
    return JUnitRun(
        run_id,
        tuple(
            case
            for element in root.iter()
            if _local_name(element.tag) == "testcase"
            for case in _parse_case(element)
        ),
    )


def _p95(durations: list[float]) -> float | None:
    """Nearest-rank 95th percentile, using integer arithmetic for the rank."""
    if not durations:
        return None
    rank = (95 * len(durations) + 99) // 100
    return sorted(durations)[rank - 1]


def _classify(executions: list[tuple[int, str]]) -> tuple[str, Fraction]:
    """Classify non-empty ``(run index, status)`` pairs and score flakiness."""
    statuses = [status for _, status in executions]
    if FAILED not in statuses:
        return STABLE_PASS, Fraction(0)
    if PASSED not in statuses:
        return STABLE_FAIL, Fraction(0)

    flips = [
        (before, after)
        for before, after in zip(executions, executions[1:])
        if before[1] != after[1]
    ]
    (before_run, before_status), (after_run, _) = flips[0]
    if len(flips) == 1 and before_status == PASSED and before_run != after_run:
        return NEWLY_REGRESSED, Fraction(0)
    return FLAKY, Fraction(len(flips), len(executions) - 1)


def _aggregate(identifier: str, results: list[tuple[int, CaseResult]]) -> TestStability:
    """Aggregate the ordered results of one test that executed at least once."""
    executed = [(run, case) for run, case in results if case.status != SKIPPED]
    classification, flakiness = _classify([(run, case.status) for run, case in executed])
    outcomes = tuple(case.status for _, case in results)
    return TestStability(
        identifier=identifier,
        classification=classification,
        passed=outcomes.count(PASSED),
        failed=outcomes.count(FAILED),
        skipped=outcomes.count(SKIPPED),
        flakiness=flakiness,
        p95_duration_s=_p95(
            [case.duration_s for _, case in executed if case.duration_s is not None]
        ),
        outcomes=outcomes,
    )


def analyze_runs(runs: Iterable[JUnitRun]) -> FlakinessReport:
    """Aggregate runs, ordered oldest first, into a ranked report.

    Repeated entries for a test within one run count as separate executions.

    Raises:
        ValueError: if two runs share a ``run_id``.
    """
    ordered = tuple(runs)
    run_ids = tuple(run.run_id for run in ordered)
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("run ids must be unique")

    history: dict[str, list[tuple[int, CaseResult]]] = {}
    for index, run in enumerate(ordered):
        for case in run.cases:
            history.setdefault(case.identifier, []).append((index, case))

    tests: list[TestStability] = []
    never_executed: list[str] = []
    for identifier, results in history.items():
        if all(case.status == SKIPPED for _, case in results):
            never_executed.append(identifier)
        else:
            tests.append(_aggregate(identifier, results))
    tests.sort(key=lambda test: (-test.flakiness, -test.failed, test.identifier))
    return FlakinessReport(run_ids, tuple(tests), tuple(sorted(never_executed)))


def render_json(report: FlakinessReport) -> str:
    """Render the report as JSON with sorted keys and ranked tests.

    Ratios appear both as floats and, under ``*_exact``, as exact fractions.
    """
    payload = {
        "counts": report.counts(),
        "never_executed": list(report.never_executed),
        "runs": list(report.run_ids),
        "tests": [
            {
                "classification": test.classification,
                "executed": test.executed,
                "failed": test.failed,
                "flakiness": float(test.flakiness),
                "flakiness_exact": str(test.flakiness),
                "id": test.identifier,
                "outcomes": list(test.outcomes),
                "p95_duration_s": test.p95_duration_s,
                "pass_rate": float(test.pass_rate),
                "pass_rate_exact": str(test.pass_rate),
                "passed": test.passed,
                "rank": rank,
                "skipped": test.skipped,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _code(text: str) -> str:
    """Render untrusted text as a one-line code span safe in a table cell."""
    text = " ".join(text.split()).replace("|", "\\|")
    longest = max((len(ticks) for ticks in _BACKTICKS_RE.findall(text)), default=0)
    if not longest:
        return f"`{text}`"
    fence = "`" * (longest + 1)
    return f"{fence} {text} {fence}"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in rank order."""
    counts = ", ".join(f"{name}: {count}" for name, count in report.counts().items())
    lines = ["# Test flakiness triage", "", f"Runs: {len(report.run_ids)}; {counts}", ""]
    if report.tests:
        lines += [
            "| Rank | Test | Classification | Flakiness | Failures | Skipped | Pass rate | p95 (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rank, test in enumerate(report.tests, start=1):
            p95 = "-" if test.p95_duration_s is None else f"{test.p95_duration_s:.3f}"
            lines.append(
                f"| {rank} | {_code(test.identifier)} | {test.classification} "
                f"| {float(test.flakiness):.2%} | {test.failed} | {test.skipped} "
                f"| {test.passed}/{test.executed} ({float(test.pass_rate):.2%}) | {p95} |"
            )
    else:
        lines.append("No executed tests.")
    if report.never_executed:
        lines += ["", "## Never executed", ""]
        lines += [f"- {_code(identifier)}" for identifier in report.never_executed]
    return "\n".join(lines) + "\n"
