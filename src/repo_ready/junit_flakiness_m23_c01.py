"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_run`` turns one JUnit XML document into per-testcase results
using :mod:`xml.etree.ElementTree`.  Parsing fails closed: any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before it
reaches the parser, and malformed XML (including undefined entity references)
raises ``ValueError``.

``classify_runs`` aggregates results from runs given oldest first.  Skipped
outcomes are ignored; the remaining pass/fail outcomes, in run order, decide
the classification:

- ``stable_pass``: every executed outcome passed;
- ``stable_fail``: every executed outcome failed;
- ``newly_regressed``: one or more passes followed only by failures, i.e. the
  test broke at some run and has failed ever since;
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run cannot be classified and are listed
separately.  Pass rates are exact :class:`fractions.Fraction` values and the
duration p95 uses the nearest-rank method over executed outcomes.

``report_to_json`` and ``report_to_markdown`` render the report ranked by
flakiness score (the share of consecutive executed outcomes that flip),
then failure count, then test id, so output is byte-for-byte deterministic.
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
_SUITE_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_P95 = Fraction(95, 100)


@dataclass(frozen=True)
class TestResult:
    """Outcome of one ``<testcase>`` element in a single run."""

    __test__ = False  # not a pytest test class

    test_id: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across the analysed runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float
    outcomes: tuple[str, ...]


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classifications plus the ids of tests that only ever skipped."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def parse_junit_run(xml_text: str) -> tuple[TestResult, ...]:
    """Parse one JUnit XML report into results in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; namespaces are
    ignored.  A case with a ``<failure>`` or ``<error>`` child failed, one with
    a ``<skipped>`` child was skipped, and any other case passed.  A missing
    ``time`` attribute counts as zero seconds.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, is not
            well-formed, has an unexpected root element, or carries a
            non-numeric or negative ``time``.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _SUITE_ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")
    return tuple(
        _testcase_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def classify_runs(runs: Sequence[Iterable[TestResult]]) -> FlakinessReport:
    """Aggregate results from ``runs`` (oldest first) into a ranked report.

    A test appearing several times within one run contributes each outcome in
    document order, so in-run retries count as transitions.
    """
    histories: dict[str, list[TestResult]] = {}
    for run in runs:
        for result in run:
            histories.setdefault(result.test_id, []).append(result)

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for test_id, results in histories.items():
        executed = [result for result in results if result.status != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        outcomes = tuple(result.status for result in executed)
        passed = outcomes.count(PASSED)
        flips = sum(1 for prev, cur in zip(outcomes, outcomes[1:]) if prev != cur)
        tests.append(
            TestFlakiness(
                test_id=test_id,
                classification=_classify(outcomes),
                passed=passed,
                failed=len(outcomes) - passed,
                skipped=len(results) - len(executed),
                pass_rate=Fraction(passed, len(outcomes)),
                flakiness=Fraction(flips, len(outcomes) - 1) if len(outcomes) > 1 else Fraction(0),
                duration_p95=_p95([result.duration for result in executed]),
                outcomes=outcomes,
            )
        )

    tests.sort(key=lambda test: (-test.flakiness, -test.failed, test.test_id))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(tests),
        skipped_only=tuple(sorted(skipped_only)),
    )


def analyze_junit_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest first) and classify their tests."""
    return classify_runs([parse_junit_run(text) for text in xml_texts])


def report_to_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic JSON with sorted keys.

    Fractions are emitted both as exact ``"n/d"`` strings and as floats
    rounded to four decimals for convenience.
    """
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "test_id": test.test_id,
                "classification": test.classification,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": round(float(test.pass_rate), 4),
                "pass_rate_exact": _fraction_text(test.pass_rate),
                "flakiness": round(float(test.flakiness), 4),
                "flakiness_exact": _fraction_text(test.flakiness),
                "duration_p95": test.duration_p95,
                "outcomes": list(test.outcomes),
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def report_to_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table in ranking order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_markdown_cell(test.test_id)}` | {test.classification} "
            f"| {float(test.pass_rate):.2%} ({test.passed}/{test.passed + test.failed}) "
            f"| {test.failed} | {float(test.flakiness):.2f} | {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- `{_markdown_cell(test_id)}`" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _testcase_result(testcase: ET.Element) -> TestResult:
    """Build a :class:`TestResult` from one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return TestResult(test_id=test_id, status=status, duration=_duration(testcase.get("time")))


def _duration(raw: str | None) -> float:
    """Parse a ``time`` attribute in seconds, failing on invalid values."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("testcase time must be a number of seconds") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("testcase time must be a finite, non-negative number")
    return value


def _classify(outcomes: tuple[str, ...]) -> str:
    """Classify a non-empty sequence of pass/fail outcomes in run order."""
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
    return ordered[math.ceil(_P95 * len(ordered)) - 1]


def _fraction_text(value: Fraction) -> str:
    """Format a fraction as ``numerator/denominator``."""
    return f"{value.numerator}/{value.denominator}"


def _markdown_cell(text: str) -> str:
    """Escape characters that would break a Markdown table cell."""
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
