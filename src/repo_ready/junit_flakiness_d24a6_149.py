"""Classify flaky tests across an ordered series of JUnit XML CI runs.

Each run is parsed with :mod:`xml.etree.ElementTree`.  Documents containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected before parsing
(fail-closed), so no entities are ever defined or expanded.  Error messages
never echo document content.

Runs are given oldest first.  For every test, the executed outcomes (passed or
failed; skipped and absent runs are ignored) are classified as:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures.

Tests that never executed (skipped or absent in every run) are not classified
and are listed separately.  Pass rates are exact :class:`fractions.Fraction`
values and duration p95 uses the nearest-rank method, so results are
reproducible bit for bit.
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
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# When a test appears more than once in one run, the most severe outcome wins.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


@dataclass(frozen=True)
class TestResult:
    """The outcome of one ``<testcase>`` in a single run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    flips: int
    pass_rate: Fraction
    duration_p95: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results plus tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    never_executed: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    """Parse a ``time`` attribute; missing or blank values yield ``None``."""
    if raw is None or not raw.strip():
        return None
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("invalid testcase time attribute")
    return duration


def _testcase_result(testcase: ET.Element) -> TestResult:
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
    return TestResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_xml(xml_text: str) -> tuple[TestResult, ...]:
    """Parse one JUnit XML run into per-test results in document order.

    The root element must be ``<testsuites>`` or ``<testsuite>``; suites with
    no test cases yield an empty tuple.  A case with a ``<failure>`` or
    ``<error>`` child failed, one with a ``<skipped>`` child was skipped and
    any other case passed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, is not
            well-formed, has an unexpected root, or carries an invalid
            ``time`` attribute.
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
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    return tuple(
        _testcase_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge_run(results: Sequence[TestResult]) -> dict[str, TestResult]:
    """Collapse duplicate identifiers in one run, keeping the worst outcome."""
    merged: dict[str, TestResult] = {}
    for result in results:
        current = merged.get(result.identifier)
        if current is None or _SEVERITY[result.status] > _SEVERITY[current.status]:
            merged[result.identifier] = result
    return merged


def _p95(durations: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile, or ``None`` when empty."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in exact integers
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify an ordered sequence of passed/failed outcomes."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _rank_key(test: TestFlakiness) -> tuple[int, int, str]:
    """Most flips first, then most failures, then identifier."""
    return (-test.flips, -test.failures, test.identifier)


def aggregate_runs(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked report.

    ``outcomes`` records one entry per run: the test's status, or ``"absent"``
    when the run did not contain it.  ``flips`` counts pass/fail transitions
    between consecutive executed runs.
    """
    merged_runs = [_merge_run(run) for run in runs]
    identifiers = sorted({ident for run in merged_runs for ident in run})

    tests: list[TestFlakiness] = []
    never_executed: list[str] = []
    for identifier in identifiers:
        results = [run.get(identifier) for run in merged_runs]
        executed_results = [
            result for result in results if result is not None and result.status != SKIPPED
        ]
        if not executed_results:
            never_executed.append(identifier)
            continue
        executed = [result.status for result in executed_results]
        passes = executed.count(PASSED)
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(executed),
                outcomes=tuple(
                    "absent" if result is None else result.status for result in results
                ),
                passes=passes,
                failures=executed.count(FAILED),
                flips=sum(1 for prev, cur in zip(executed, executed[1:]) if prev != cur),
                pass_rate=Fraction(passes, len(executed)),
                duration_p95=_p95(
                    [r.duration for r in executed_results if r.duration is not None]
                ),
            )
        )

    tests.sort(key=_rank_key)
    return FlakinessReport(len(merged_runs), tuple(tests), tuple(never_executed))


def analyze_junit_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML documents (oldest run first) and aggregate them."""
    return aggregate_runs([parse_junit_xml(text) for text in xml_texts])


def _format_rate(rate: Fraction) -> str:
    """Render an exact pass rate as ``numerator/denominator``."""
    return f"{rate.numerator}/{rate.denominator}"


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-serialisable view of ``report`` in ranked order."""
    summary = {name: 0 for name in CLASSIFICATIONS}
    for test in report.tests:
        summary[test.classification] += 1
    return {
        "run_count": report.run_count,
        "summary": summary,
        "never_executed": list(report.never_executed),
        "tests": [
            {
                "rank": rank,
                "identifier": test.identifier,
                "classification": test.classification,
                "outcomes": list(test.outcomes),
                "passes": test.passes,
                "failures": test.failures,
                "flips": test.flips,
                "pass_rate": _format_rate(test.pass_rate),
                "duration_p95": test.duration_p95,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }


def render_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic JSON with sorted keys."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table in ranked order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        p95 = "-" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        percent = float(test.pass_rate * 100)
        executed = test.passes + test.failures
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} "
            f"| {percent:.2f}% ({test.passes}/{executed}) | {test.failures} "
            f"| {test.flips} | {p95} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.never_executed:
        names = ", ".join(_md_cell(ident) for ident in report.never_executed)
        lines += ["", f"Never executed: {names}"]
    return "\n".join(lines) + "\n"
