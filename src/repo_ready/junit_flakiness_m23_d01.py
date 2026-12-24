"""Classify test flakiness across several ordered CI runs of JUnit XML reports.

``parse_junit_xml`` turns one JUnit report into per-test results using
:mod:`xml.etree.ElementTree`.  Any document containing a ``<!DOCTYPE`` or
``<!ENTITY`` declaration is rejected before parsing (fail-closed), so no
entities are ever defined or expanded.

``classify_runs`` aggregates results from runs ordered oldest to newest.  Runs
in which a test was skipped or absent are ignored for that test; the remaining
executed outcomes decide its category:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

Tests that were never executed are listed separately as ``never_executed``.
Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method, so it is always an observed duration.

``render_json`` and ``render_markdown`` emit a triage report ranked by
flakiness (number of pass/fail flips), then failure count, then identifier.
"""

from __future__ import annotations

import json
import math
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

_FORBIDDEN_DECLARATIONS = ("<!DOCTYPE", "<!ENTITY")
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})


@dataclass(frozen=True)
class TestResult:
    """The outcome of one ``<testcase>`` in a single run.

    ``duration`` is the ``time`` attribute in seconds, or ``None`` if absent.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcome history of one test across ordered runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    duration_p95: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classifications plus tests that never executed."""

    tests: tuple[TestFlakiness, ...]
    never_executed: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError(f"invalid time for test {identifier!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid time for test {identifier!r}")
    return duration


def _test_result(testcase: ET.Element) -> TestResult:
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


def parse_junit_xml(xml_text: str) -> tuple[TestResult, ...]:
    """Parse one JUnit XML report into its test results in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; an empty suite yields
    an empty tuple.  A case with ``<failure>`` or ``<error>`` failed, one with
    ``<skipped>`` was skipped, and any other case passed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the text contains a DOCTYPE or ENTITY declaration, is
            not well-formed XML, has an unexpected root, or has an invalid
            ``time`` attribute.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    upper = xml_text.upper()
    if any(marker in upper for marker in _FORBIDDEN_DECLARATIONS):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    return tuple(
        _test_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _run_outcome(results: Sequence[TestResult]) -> tuple[str, float | None]:
    """Collapse repeated cases of one test within a run into one outcome."""
    statuses = {result.status for result in results}
    if FAILED in statuses:
        status = FAILED
    elif PASSED in statuses:
        status = PASSED
    else:
        return SKIPPED, None
    durations = [r.duration for r in results if r.duration is not None]
    return status, (sum(durations) if durations else None)


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, computed with integer arithmetic."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n)
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _rank_key(test: TestFlakiness) -> tuple[int, int, str]:
    return (-test.flips, -test.failures, test.identifier)


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Aggregate per-run results (oldest run first) into a ranked report."""
    identifiers = sorted({result.identifier for run in runs for result in run})
    tests: list[TestFlakiness] = []
    never_executed: list[str] = []
    for identifier in identifiers:
        outcomes: list[str] = []
        durations: list[float] = []
        for run in runs:
            status, duration = _run_outcome(
                [result for result in run if result.identifier == identifier]
            )
            outcomes.append(status)
            if duration is not None:
                durations.append(duration)

        executed = [status for status in outcomes if status != SKIPPED]
        if not executed:
            never_executed.append(identifier)
            continue
        passes = executed.count(PASSED)
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(executed),
                outcomes=tuple(outcomes),
                passes=passes,
                failures=executed.count(FAILED),
                skips=len(outcomes) - len(executed),
                flips=sum(a != b for a, b in zip(executed, executed[1:])),
                pass_rate=Fraction(passes, len(executed)),
                duration_p95=_p95(durations),
            )
        )
    return FlakinessReport(
        tests=tuple(sorted(tests, key=_rank_key)),
        never_executed=tuple(never_executed),
    )


def analyze_junit_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports ordered oldest first and classify them."""
    return classify_runs([parse_junit_xml(text) for text in xml_texts])


def _format_rate(test: TestFlakiness) -> str:
    """Show the unreduced ``passes/executions`` ratio, e.g. ``0/3``."""
    return f"{test.passes}/{test.passes + test.failures}"


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON with sorted keys."""
    payload = {
        "never_executed": list(report.never_executed),
        "tests": [
            {
                "classification": test.classification,
                "duration_p95": test.duration_p95,
                "failures": test.failures,
                "flips": test.flips,
                "identifier": test.identifier,
                "outcomes": list(test.outcomes),
                "pass_rate": _format_rate(test),
                "passes": test.passes,
                "skips": test.skips,
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranked order."""
    lines = [
        "| Rank | Test | Classification | Flips | Failures | Pass rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        p95 = "-" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} "
            f"| {test.flips} | {test.failures} | {_format_rate(test)} "
            f"| {p95} |"
        )
    if report.never_executed:
        names = ", ".join(_md_cell(name) for name in report.never_executed)
        lines.extend(["", f"Never executed: {names}"])
    return "\n".join(lines) + "\n"
