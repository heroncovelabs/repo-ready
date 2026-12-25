"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is one JUnit XML document (``<testsuites>`` or ``<testsuite>`` root)
parsed with :mod:`xml.etree.ElementTree`.  Documents mentioning a
``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected before
parsing, so no internal or external entities are ever defined or expanded.
Error messages never include document content.

Runs are given oldest first.  Skipped outcomes do not count as executions;
over the executed outcomes of each test:

* ``stable_pass`` -- every execution passed;
* ``stable_fail`` -- every execution failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures.

Tests that were never executed (absent or skipped in every run) cannot be
classified and are listed separately.  Pass rates are exact fractions of
passes over executions, and the duration p95 uses the nearest-rank method so
it is always one of the reported durations.

Tests are ranked by flakiness (pass/fail flips between consecutive
executions), then failure count, both descending, then identifier.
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
_SKIPPED_TAGS = frozenset({"skipped"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
# Higher is worse; used to merge repeated cases within one run.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_CODES = {PASSED: "P", FAILED: "F", SKIPPED: "S"}
_ABSENT_CODE = "."

_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run.

    ``duration`` is the ``time`` attribute in seconds, or ``None`` if absent.
    """

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: str
    passes: int
    failures: int
    skips: int
    flips: int
    duration_p95: float | None

    @property
    def executions(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passes + self.failures

    @property
    def pass_rate(self) -> Fraction:
        """Exact fraction of executions that passed."""
        return Fraction(self.passes, self.executions)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable mapping; the pass rate is a fraction string."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "history": self.history,
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "executions": self.executions,
            "flips": self.flips,
            "pass_rate": str(self.pass_rate),
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test statistics plus the tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    never_executed: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(testcase: ET.Element) -> float | None:
    raw = testcase.get("time")
    if raw is None or not raw.strip():
        return None
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError("invalid time attribute on JUnit testcase") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("invalid time attribute on JUnit testcase")
    return duration


def _case_result(testcase: ET.Element) -> CaseResult:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(identifier, status, _parse_duration(testcase))


def _merge(first: CaseResult, second: CaseResult) -> CaseResult:
    """Combine repeated cases of one run: worst status, longest duration."""
    status = max(first.status, second.status, key=_SEVERITY.__getitem__)
    durations = [d for d in (first.duration, second.duration) if d is not None]
    return CaseResult(first.identifier, status, max(durations, default=None))


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one run's JUnit XML report into results sorted by identifier.

    A case with a ``<failure>`` or ``<error>`` child failed, one with a
    ``<skipped>`` child was skipped, and any other case passed.  Cases
    repeated within the run are merged into their worst outcome.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has a root other than ``<testsuites>`` or
            ``<testsuite>``, or has an invalid ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    merged: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        result = _case_result(element)
        previous = merged.get(result.identifier)
        merged[result.identifier] = result if previous is None else _merge(previous, result)
    return tuple(merged[identifier] for identifier in sorted(merged))


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` without durations."""
    if not durations:
        return None
    rank = (95 * len(durations) + 99) // 100  # ceil(0.95 * n) in exact integers
    return sorted(durations)[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    if PASSED not in executed[executed.index(FAILED) :]:
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(identifier: str, history: Sequence[CaseResult | None]) -> TestFlakiness:
    statuses = [result.status for result in history if result is not None]
    executed = [status for status in statuses if status != SKIPPED]
    durations = [
        result.duration
        for result in history
        if result is not None and result.status != SKIPPED and result.duration is not None
    ]
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(executed),
        history="".join(
            _ABSENT_CODE if result is None else _HISTORY_CODES[result.status]
            for result in history
        ),
        passes=executed.count(PASSED),
        failures=executed.count(FAILED),
        skips=statuses.count(SKIPPED),
        flips=sum(a != b for a, b in zip(executed, executed[1:])),
        duration_p95=_p95(durations),
    )


def classify_runs(runs: Sequence[Iterable[CaseResult]]) -> FlakinessReport:
    """Aggregate per-run results, given oldest run first, into a ranked report."""
    by_run = [{result.identifier: result for result in run} for run in runs]
    identifiers = sorted({identifier for run in by_run for identifier in run})

    tests: list[TestFlakiness] = []
    never_executed: list[str] = []
    for identifier in identifiers:
        history = [run.get(identifier) for run in by_run]
        if all(result is None or result.status == SKIPPED for result in history):
            never_executed.append(identifier)
        else:
            tests.append(_aggregate(identifier, history))

    tests.sort(key=lambda test: (-test.flips, -test.failures, test.identifier))
    return FlakinessReport(len(by_run), tuple(tests), tuple(never_executed))


def analyze_junit_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports, oldest run first, and classify their tests."""
    return classify_runs([parse_junit_run(text) for text in xml_texts])


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON with sorted keys."""
    payload = {
        "run_count": report.run_count,
        "tests": [test.to_dict() for test in report.tests],
        "never_executed": list(report.never_executed),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in rank order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        rate = f"{test.passes}/{test.executions} ({float(test.pass_rate):.2%})"
        p95 = "-" if test.duration_p95 is None else f"{test.duration_p95:g}"
        lines.append(
            f"| {rank} | {_cell(test.identifier)} | {test.classification} | {rate} "
            f"| {test.failures} | {test.flips} | {p95} | `{test.history}` |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.never_executed:
        lines += ["", "Never executed:", ""]
        lines += [f"- {_cell(identifier)}" for identifier in report.never_executed]
    return "\n".join(lines) + "\n"
