"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_run`` turns one JUnit XML report into per-test results using
:mod:`xml.etree.ElementTree`.  Any ``<!DOCTYPE`` or ``<!ENTITY`` declaration
anywhere in the document is rejected before parsing, so entities are never
defined or expanded; malformed XML is rejected too.  Free text such as
failure messages is dropped so secrets printed by tests are never echoed.

``aggregate_runs`` combines the results of runs given oldest first.  Skipped
outcomes are ignored for classification; over the remaining pass/fail
outcomes, in run order, a test is:

- ``stable_pass``: it passed every time;
- ``stable_fail``: it failed every time;
- ``newly_regressed``: it passed, then failed in every run since the first
  failure (a single pass-to-fail transition that persists to the latest run);
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run they appeared in are not classified and
are listed in ``FlakinessReport.always_skipped`` instead.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method over non-skipped runs.  ``to_json`` and
``to_markdown`` render the report ranked by flip count (pass/fail transitions
between consecutive runs), then failure count, then test id.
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

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
# Fail closed on any markup declaration that could define entities.
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class TestResult:
    """The outcome of one test case in one run.

    ``test_id`` is ``classname.name`` (or just ``name`` without a class),
    ``outcome`` is :data:`PASSED`, :data:`FAILED` or :data:`SKIPPED`, and
    ``duration`` is the ``time`` attribute in seconds.
    """

    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Classified tests in triage order plus tests that only ever skipped."""

    tests: tuple[TestFlakiness, ...]
    always_skipped: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, test_id: str) -> float:
    """Parse a ``time`` attribute; missing means zero, invalid is an error."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError(f"invalid time attribute for test {test_id!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid time attribute for test {test_id!r}")
    return duration


def _testcase_result(testcase: ET.Element) -> TestResult:
    """Build a :class:`TestResult` from one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestResult(test_id, outcome, _parse_duration(testcase.get("time"), test_id))


def parse_junit_run(xml_text: str) -> tuple[TestResult, ...]:
    """Parse one JUnit XML report into results in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected and namespaces are ignored.  A case with a
    ``<failure>`` or ``<error>`` child failed, one with ``<skipped>`` was
    skipped, and any other case passed.  Suites without cases yield ``()``.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document is empty, declares a DOCTYPE or ENTITY,
            is malformed, has an unexpected root or an invalid ``time``.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if not xml_text.strip():
        raise ValueError("JUnit XML document is empty")
    if _DECLARATION_RE.search(xml_text):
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


def _run_outcomes(results: Iterable[TestResult]) -> dict[str, TestResult]:
    """Collapse repeated cases within one run: failure wins over pass over skip."""
    rank = {SKIPPED: 0, PASSED: 1, FAILED: 2}
    merged: dict[str, TestResult] = {}
    for result in results:
        previous = merged.get(result.test_id)
        if previous is None:
            merged[result.test_id] = result
            continue
        outcome = max(previous.outcome, result.outcome, key=rank.__getitem__)
        merged[result.test_id] = TestResult(
            result.test_id, outcome, previous.duration + result.duration
        )
    return merged


def _classify(outcomes: Sequence[str]) -> str:
    """Classify a non-empty pass/fail sequence given in run order."""
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if first_failure > 0 and PASSED not in outcomes[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def aggregate_runs(runs: Sequence[Iterable[TestResult]]) -> FlakinessReport:
    """Aggregate per-run results, given oldest run first, into a report.

    A test missing from a run simply has no outcome for that run.
    """
    history: dict[str, list[TestResult]] = {}
    for results in runs:
        for test_id, result in _run_outcomes(results).items():
            history.setdefault(test_id, []).append(result)

    tests: list[TestFlakiness] = []
    always_skipped: list[str] = []
    for test_id, results in history.items():
        ran = [result for result in results if result.outcome != SKIPPED]
        if not ran:
            always_skipped.append(test_id)
            continue
        outcomes = [result.outcome for result in ran]
        passes = outcomes.count(PASSED)
        tests.append(
            TestFlakiness(
                test_id=test_id,
                classification=_classify(outcomes),
                passes=passes,
                failures=len(outcomes) - passes,
                skips=len(results) - len(ran),
                flips=sum(a != b for a, b in zip(outcomes, outcomes[1:])),
                pass_rate=Fraction(passes, len(outcomes)),
                duration_p95=_p95([result.duration for result in ran]),
            )
        )

    tests.sort(key=lambda test: (-test.flips, -test.failures, test.test_id))
    return FlakinessReport(tuple(tests), tuple(sorted(always_skipped)))


def analyze_junit_runs(xml_runs: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports, given oldest run first, and aggregate them."""
    return aggregate_runs([parse_junit_run(xml_text) for xml_text in xml_runs])


def to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON with sorted keys.

    ``pass_rate`` is the exact fraction as ``"passes/total"`` text alongside
    a rounded ``pass_rate_float``; durations are rounded to microseconds.
    """
    payload = {
        "always_skipped": list(report.always_skipped),
        "tests": [
            {
                "classification": test.classification,
                "duration_p95": round(test.duration_p95, 6),
                "failures": test.failures,
                "flips": test.flips,
                "pass_rate": f"{test.passes}/{test.passes + test.failures}",
                "pass_rate_float": round(float(test.pass_rate), 6),
                "passes": test.passes,
                "rank": rank,
                "skips": test.skips,
                "test_id": test.test_id,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    """Escape text for a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in rank order."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Passes | Failures | Skips | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_md_cell(test.test_id)}` | {test.classification} "
            f"| {test.passes}/{test.passes + test.failures} ({float(test.pass_rate):.2%}) "
            f"| {test.passes} | {test.failures} | {test.skips} | {test.flips} "
            f"| {test.duration_p95:.3f} |"
        )
    if report.always_skipped:
        skipped = ", ".join(f"`{_md_cell(test_id)}`" for test_id in report.always_skipped)
        lines.extend(["", f"Always skipped: {skipped}"])
    return "\n".join(lines) + "\n"
