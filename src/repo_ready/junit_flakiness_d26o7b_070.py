"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Parsing is
fail-closed: any ``<!DOCTYPE`` or ``<!ENTITY`` markup anywhere in a document
is rejected before the parser sees it, so no entity is ever defined or
expanded.  Failure messages and captured output are dropped.

Runs are given oldest first.  For every test the outcomes of the runs in
which it was executed (skipped runs do not count) are classified as:

* ``stable_pass`` - every executed run passed;
* ``stable_fail`` - every executed run failed;
* ``newly_regressed`` - one or more passing runs followed only by failures,
  i.e. the test broke and has not recovered;
* ``flaky`` - any other mix of passes and failures.

Tests that were skipped in every run are listed separately, as they have no
outcome to classify.  Results are ranked by flakiness (the share of
consecutive executed runs whose outcome flipped), then failure count, then
identifier, so JSON and Markdown output is fully deterministic.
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

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
# Rank of each status when one run reports the same test more than once.
_STATUS_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_MARKUP_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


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
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float
    history: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view with rates rounded to 4 places."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "flips": self.flips,
            "pass_rate": round(float(self.pass_rate), 4),
            "flakiness": round(float(self.flakiness), 4),
            "duration_p95": round(self.duration_p95, 3),
            "history": list(self.history),
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of every executed test plus skipped-only tests."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view of the report."""
        counts = {
            name: sum(1 for test in self.tests if test.classification == name)
            for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
        }
        return {
            "run_count": self.run_count,
            "summary": counts,
            "tests": [test.to_dict() for test in self.tests],
            "skipped_only": list(self.skipped_only),
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; missing means zero, invalid is an error."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("JUnit testcase has a non-numeric time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("JUnit testcase time must be a finite, non-negative number")
    return value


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
    return TestResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_xml(xml_text: str) -> tuple[TestResult, ...]:
    """Parse one JUnit XML report into per-test results in report order.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected and namespaces are ignored.  A suite without
    test cases yields an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains DOCTYPE or ENTITY markup, is not
            well-formed, has an unexpected root, or has an invalid ``time``.
            Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_MARKUP_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    return tuple(
        _testcase_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge_run(results: Sequence[TestResult]) -> dict[str, TestResult]:
    """Collapse repeated cases in one run, keeping the most severe outcome."""
    merged: dict[str, TestResult] = {}
    for result in results:
        previous = merged.get(result.identifier)
        if previous is None:
            merged[result.identifier] = result
            continue
        status = max(previous.status, result.status, key=_STATUS_SEVERITY.__getitem__)
        duration = max(previous.duration, result.duration)
        merged[result.identifier] = TestResult(result.identifier, status, duration)
    return merged


def _p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile, or 0.0 for no samples."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify the ordered pass/fail outcomes of one test."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(identifier: str, runs: Sequence[TestResult]) -> TestFlakiness:
    """Aggregate one test's results, ordered oldest run first."""
    history = tuple(result.status for result in runs)
    executed_runs = [result for result in runs if result.status != SKIPPED]
    executed = [result.status for result in executed_runs]
    passes = executed.count(PASSED)
    flips = sum(1 for older, newer in zip(executed, executed[1:]) if older != newer)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(executed),
        passes=passes,
        failures=len(executed) - passes,
        skips=len(history) - len(executed),
        flips=flips,
        pass_rate=Fraction(passes, len(executed)),
        flakiness=Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0),
        duration_p95=_p95([result.duration for result in executed_runs]),
        history=history,
    )


def analyze_runs(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked report.

    A test absent from a run is simply not counted for that run.
    """
    per_test: dict[str, list[TestResult]] = {}
    for run in runs:
        for identifier, result in _merge_run(run).items():
            per_test.setdefault(identifier, []).append(result)

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier, results in per_test.items():
        if all(result.status == SKIPPED for result in results):
            skipped_only.append(identifier)
        else:
            tests.append(_aggregate(identifier, results))
    tests.sort(key=lambda test: (-test.flakiness, -test.failures, test.identifier))
    return FlakinessReport(
        run_count=len(runs), tests=tuple(tests), skipped_only=tuple(sorted(skipped_only))
    )


def analyze_junit_reports(xml_reports: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest run first) and classify every test."""
    return analyze_runs([parse_junit_xml(text) for text in xml_reports])


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    """Escape text so it stays inside one Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranking order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Flakiness | Failures | Pass rate "
        "| p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        data = test.to_dict()
        history = " ".join(status[0].upper() for status in test.history)
        lines.append(
            f"| {rank} | {_escape_cell(test.identifier)} | {test.classification} "
            f"| {data['flakiness']:.4f} | {test.failures} | {data['pass_rate']:.4f} "
            f"| {data['duration_p95']:.3f} | {history} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- {_escape_cell(identifier)}" for identifier in report.skipped_only]
    return "\n".join(lines) + "\n"
