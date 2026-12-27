"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree`.  Any document
mentioning ``<!DOCTYPE`` or ``<!ENTITY`` is rejected before parsing, so no
entity is ever defined or expanded (fail-closed: even a declaration inside a
comment is refused).

Runs are given oldest first.  For every test the executed (non-skipped)
outcomes are classified:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures;
* ``not_run`` -- the test was skipped in every run it appeared in.

Pass rates and flakiness are computed with :class:`fractions.Fraction` and
only rounded when rendered.  ``duration_p95`` uses the nearest-rank method
over executed runs, so it is always an observed duration.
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
NOT_RUN = "not_run"

_CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS, NOT_RUN)
_STATUS_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "."}
_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_RATE_DIGITS = 4


class JUnitXmlError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


@dataclass(frozen=True)
class TestResult:
    """The outcome of one test case in one run."""

    __test__ = False  # not a pytest test class

    test_id: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history and classification of one test across runs.

    ``outcomes`` holds one status per run, oldest first, with ``None`` for
    runs in which the test did not appear.
    """

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    outcomes: tuple[str | None, ...]
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction | None
    flips: int
    flakiness: Fraction
    duration_p95: float | None

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passes + self.failures


@dataclass(frozen=True)
class FlakinessReport:
    """Triage report: tests ranked by flakiness, then failure count."""

    run_count: int
    tests: tuple[TestFlakiness, ...]

    def counts(self) -> dict[str, int]:
        """Number of tests per classification (every class is present)."""
        counts = dict.fromkeys(_CLASSIFICATIONS, 0)
        for test in self.tests:
            counts[test.classification] += 1
        return counts


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    """Parse a ``time`` attribute; reject values that are not finite and >= 0."""
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw.replace(",", ""))
    except ValueError:
        raise JUnitXmlError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise JUnitXmlError("invalid testcase time attribute")
    return value


def _testcase_result(testcase: ET.Element) -> TestResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return TestResult(test_id, status, _parse_duration(testcase.get("time")))


def parse_junit_xml(xml_text: str) -> tuple[TestResult, ...]:
    """Parse one JUnit XML report into its test results in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected and namespaces are ignored.  Suites without
    test cases yield no results.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        JUnitXmlError: if the document declares a DOCTYPE or ENTITY, is not
            well-formed, has an unexpected root, or carries an invalid
            ``time``.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECL_RE.search(xml_text):
        raise JUnitXmlError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise JUnitXmlError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise JUnitXmlError("root element must be <testsuites> or <testsuite>")
    return tuple(
        _testcase_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge_run(results: Sequence[TestResult]) -> dict[str, TestResult]:
    """Collapse duplicate test ids in one run: worst status, longest duration."""
    merged: dict[str, TestResult] = {}
    for result in results:
        previous = merged.get(result.test_id)
        if previous is None:
            merged[result.test_id] = result
            continue
        status = max(
            previous.status, result.status, key=_STATUS_SEVERITY.__getitem__
        )
        durations = [
            d for d in (previous.duration, result.duration) if d is not None
        ]
        merged[result.test_id] = TestResult(
            result.test_id, status, max(durations) if durations else None
        )
    return merged


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` without samples."""
    if not durations:
        return None
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify the chronological sequence of executed outcomes."""
    if not executed:
        return NOT_RUN
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate_test(
    test_id: str, history: Sequence[TestResult | None]
) -> TestFlakiness:
    """Build the :class:`TestFlakiness` for one test's per-run history."""
    outcomes = tuple(r.status if r is not None else None for r in history)
    executed_results = [r for r in history if r is not None and r.status != SKIPPED]
    executed = [r.status for r in executed_results]
    passes = executed.count(PASSED)
    flips = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
    durations = [r.duration for r in executed_results if r.duration is not None]
    return TestFlakiness(
        test_id=test_id,
        classification=_classify(executed),
        outcomes=outcomes,
        passes=passes,
        failures=len(executed) - passes,
        skips=outcomes.count(SKIPPED),
        pass_rate=Fraction(passes, len(executed)) if executed else None,
        flips=flips,
        flakiness=(
            Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0)
        ),
        duration_p95=_p95(durations),
    )


def aggregate_runs(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked report.

    Tests are ordered by flakiness (descending), then failure count
    (descending), then test id, so the result is fully deterministic.
    """
    merged_runs = [_merge_run(results) for results in runs]
    test_ids = sorted({test_id for run in merged_runs for test_id in run})
    tests = [
        _aggregate_test(test_id, [run.get(test_id) for run in merged_runs])
        for test_id in test_ids
    ]
    tests.sort(key=lambda t: (-t.flakiness, -t.failures, t.test_id))
    return FlakinessReport(run_count=len(merged_runs), tests=tuple(tests))


def analyze_junit_runs(xml_runs: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest first) and aggregate them."""
    return aggregate_runs([parse_junit_xml(text) for text in xml_runs])


def _rate(value: Fraction | None) -> float | None:
    return None if value is None else round(float(value), _RATE_DIGITS)


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-serialisable view of ``report`` in ranked order."""
    return {
        "run_count": report.run_count,
        "summary": report.counts(),
        "tests": [
            {
                "rank": rank,
                "test_id": test.test_id,
                "classification": test.classification,
                "outcomes": list(test.outcomes),
                "executed": test.executed,
                "passes": test.passes,
                "failures": test.failures,
                "skips": test.skips,
                "pass_rate": _rate(test.pass_rate),
                "flips": test.flips,
                "flakiness": _rate(test.flakiness),
                "duration_p95": test.duration_p95,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }


def render_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic JSON with sorted keys."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    """Escape text for a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _md_number(value: float | None, digits: int) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def render_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table in ranked order.

    The history column shows one symbol per run, oldest first: ``P`` passed,
    ``F`` failed, ``S`` skipped and ``.`` absent.
    """
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flakiness"
        " | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        history = "".join(_HISTORY_SYMBOLS[outcome] for outcome in test.outcomes)
        lines.append(
            f"| {rank} | {_md_cell(test.test_id)} | {test.classification}"
            f" | {_md_number(_rate(test.pass_rate), _RATE_DIGITS)}"
            f" | {test.failures}"
            f" | {_md_number(_rate(test.flakiness), _RATE_DIGITS)}"
            f" | {_md_number(test.duration_p95, 3)} | `{history}` |"
        )
    if not report.tests:
        lines.append("| - | _no tests_ | - | - | - | - | - | - |")
    return "\n".join(lines) + "\n"
