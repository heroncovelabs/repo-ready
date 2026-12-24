"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree` into per-case
observations.  Documents containing a ``<!DOCTYPE`` or ``<!ENTITY``
declaration anywhere in the text are rejected before parsing (fail-closed),
so no internal or external entities are ever defined or expanded.  Failure
messages and captured output are dropped so secrets printed by tests do not
reach the report.

Runs are given oldest first.  For every test the executed (non-skipped)
outcomes are read in run order and classified as:

* ``stable_pass`` -- every execution passed;
* ``stable_fail`` -- every execution failed;
* ``newly_regressed`` -- one or more passes followed only by failures
  (a single pass-to-fail transition, still failing in the latest run);
* ``flaky`` -- any other mix of passes and failures.

Tests that were skipped in every run have no executed outcome and are listed
separately as ``always_skipped``.  Pass rates are exact fractions of executed
outcomes, and the duration p95 uses the nearest-rank method over executed
durations.  Reports rank tests by flakiness (pass/fail transitions per
consecutive pair of executions), then failure count, then identifier.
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

_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
_UNSAFE_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class UnsafeXMLError(ValueError):
    """Raised when a report carries a DOCTYPE or ENTITY declaration."""


@dataclass(frozen=True)
class TestObservation:
    """One ``<testcase>`` outcome from a single report."""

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
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results for a sequence of runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    always_skipped: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; a missing value counts as zero."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("invalid testcase time attribute")
    return duration


def _observation(testcase: ET.Element) -> TestObservation:
    """Classify one ``<testcase>`` element."""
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
    return TestObservation(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_xml(xml_text: str) -> tuple[TestObservation, ...]:
    """Parse one JUnit XML report into observations in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected and namespaces are ignored.  A suite without
    test cases yields an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        UnsafeXMLError: if the text contains a DOCTYPE or ENTITY declaration.
        ValueError: if the document is malformed, has an unexpected root or
            an invalid ``time`` attribute.  Messages never echo document text.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _UNSAFE_DECLARATION_RE.search(xml_text):
        raise UnsafeXMLError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")
    return tuple(
        _observation(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; zero for no samples."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in exact integers
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify executed outcomes given in run order."""
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if first_failure > 0 and PASSED not in outcomes[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _flakiness(outcomes: Sequence[str]) -> Fraction:
    """Fraction of consecutive executions whose outcome flipped."""
    if len(outcomes) < 2:
        return Fraction(0)
    flips = sum(1 for prev, cur in zip(outcomes, outcomes[1:]) if prev != cur)
    return Fraction(flips, len(outcomes) - 1)


def classify_runs(runs: Sequence[Iterable[TestObservation]]) -> FlakinessReport:
    """Aggregate observations from ordered runs (oldest first).

    A test appearing several times within one run (for example via a rerun
    plugin) contributes each occurrence in document order.
    """
    history: dict[str, list[TestObservation]] = {}
    for run in runs:
        for observation in run:
            history.setdefault(observation.identifier, []).append(observation)

    tests: list[TestFlakiness] = []
    always_skipped: list[str] = []
    for identifier, observations in history.items():
        executed = [obs for obs in observations if obs.status != SKIPPED]
        if not executed:
            always_skipped.append(identifier)
            continue
        outcomes = [obs.status for obs in executed]
        passed = outcomes.count(PASSED)
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(outcomes),
                passed=passed,
                failed=outcomes.count(FAILED),
                skipped=len(observations) - len(executed),
                pass_rate=Fraction(passed, len(outcomes)),
                flakiness=_flakiness(outcomes),
                duration_p95=_p95([obs.duration for obs in executed]),
            )
        )

    tests.sort(key=lambda t: (-t.flakiness, -t.failed, t.identifier))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(tests),
        always_skipped=tuple(sorted(always_skipped)),
    )


def analyze_junit_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse ordered JUnit XML reports (oldest first) and classify them."""
    return classify_runs([parse_junit_xml(text) for text in xml_texts])


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON with sorted keys."""
    payload = {
        "run_count": report.run_count,
        "always_skipped": list(report.always_skipped),
        "tests": [
            {
                "rank": rank,
                "identifier": test.identifier,
                "classification": test.classification,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": _fraction_text(test.pass_rate),
                "flakiness": _fraction_text(test.flakiness),
                "duration_p95": test.duration_p95,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked triage table as Markdown."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped "
        "| Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} "
            f"| {float(test.pass_rate):.2%} ({_fraction_text(test.pass_rate)}) "
            f"| {test.passed} | {test.failed} | {test.skipped} "
            f"| {_fraction_text(test.flakiness)} | {test.duration_p95:.3f} |"
        )
    if report.always_skipped:
        lines.append("")
        lines.append("Always skipped: " + ", ".join(_md_cell(t) for t in report.always_skipped))
    return "\n".join(lines) + "\n"
