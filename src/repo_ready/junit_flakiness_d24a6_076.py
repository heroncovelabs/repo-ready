"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Documents that
contain a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing (fail-closed), so no entities are ever defined or expanded.

Outcomes are aggregated per test identifier (``classname.name``) across the
runs, oldest first.  Skipped outcomes are counted but do not take part in
classification; a test is classified from its executed (passed or failed)
outcomes in run order:

* ``stable_pass`` - every executed outcome passed;
* ``stable_fail`` - every executed outcome failed;
* ``newly_regressed`` - one or more passes followed only by failures, i.e. a
  single pass-to-fail transition with the latest executed run failing;
* ``flaky`` - any other mix of passes and failures.

Tests that were skipped in every run they appear in are reported separately
as ``skipped_only``.  Pass rates are exact :class:`~fractions.Fraction`
values and the duration p95 uses the nearest-rank method over executed runs.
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
# Severity used to collapse duplicate test cases within a single run.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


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
    history: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable representation."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "history": list(self.history),
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            # Fractions are rendered exactly, e.g. "2/3" or "1".
            "pass_rate": str(self.pass_rate),
            "flakiness": str(self.flakiness),
            "duration_p95": round(self.duration_p95, 6),
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of every executed test plus skipped-only tests."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]

    def summary(self) -> dict[str, int]:
        """Return the number of tests in each classification."""
        counts = dict.fromkeys(CLASSIFICATIONS, 0)
        for test in self.tests:
            counts[test.classification] += 1
        return counts


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; missing means zero, garbage is an error."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw.strip())
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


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
    """Parse one JUnit XML report into per-test results in document order.

    The root element must be ``<testsuites>`` or ``<testsuite>``; an empty
    suite yields an empty tuple.  XML namespaces are ignored.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document is empty, declares a DOCTYPE or ENTITY,
            is malformed, has an unexpected root or an invalid ``time``.
            Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if not xml_text.strip():
        raise ValueError("empty JUnit XML document")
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


def _collapse_run(results: Sequence[TestResult]) -> dict[str, TestResult]:
    """Merge duplicate identifiers in one run, keeping the worst outcome."""
    merged: dict[str, TestResult] = {}
    for result in results:
        previous = merged.get(result.identifier)
        if previous is None:
            merged[result.identifier] = result
            continue
        status = max(previous.status, result.status, key=_SEVERITY.__getitem__)
        duration = max(previous.duration, result.duration)
        merged[result.identifier] = TestResult(result.identifier, status, duration)
    return merged


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of ``durations`` (zero when empty)."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) without floats
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed outcomes in run order."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if executed[0] == PASSED and PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(identifier: str, history: Sequence[TestResult]) -> TestFlakiness:
    """Aggregate one test's results (in run order) into a classification."""
    executed = [r for r in history if r.status != SKIPPED]
    statuses = [r.status for r in executed]
    passed = statuses.count(PASSED)
    transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(statuses),
        history=tuple(r.status for r in history),
        passed=passed,
        failed=len(statuses) - passed,
        skipped=len(history) - len(executed),
        pass_rate=Fraction(passed, len(statuses)),
        flakiness=Fraction(transitions, len(statuses) - 1) if len(statuses) > 1 else Fraction(0),
        duration_p95=_p95([r.duration for r in executed]),
    )


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Aggregate per-run results, ordered oldest first, into a ranked report.

    Tests are ranked by flakiness (the share of consecutive executed runs
    whose outcome changed) descending, then failure count descending, then
    identifier ascending.  A test absent from a run simply has no outcome
    for it.
    """
    histories: dict[str, list[TestResult]] = {}
    for run in runs:
        for identifier, result in _collapse_run(run).items():
            histories.setdefault(identifier, []).append(result)

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier, history in histories.items():
        if all(r.status == SKIPPED for r in history):
            skipped_only.append(identifier)
        else:
            tests.append(_aggregate(identifier, history))

    tests.sort(key=lambda t: (-t.flakiness, -t.failed, t.identifier))
    return FlakinessReport(len(runs), tuple(tests), tuple(sorted(skipped_only)))


def classify_junit_reports(xml_reports: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest first) and classify their tests."""
    return classify_runs([parse_junit_xml(text) for text in xml_reports])


def render_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "summary": report.summary(),
        "tests": [test.to_dict() for test in report.tests],
        "skipped_only": list(report.skipped_only),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    """Escape text for a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a ranked Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped "
        "| Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} "
            f"| {test.pass_rate} | {test.passed} | {test.failed} "
            f"| {test.skipped} | {test.flakiness} "
            f"| {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - | - |")
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- {_md_cell(identifier)}" for identifier in report.skipped_only]
    return "\n".join(lines) + "\n"
