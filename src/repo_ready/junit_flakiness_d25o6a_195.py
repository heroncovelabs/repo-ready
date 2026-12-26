"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Documents that
mention ``<!DOCTYPE`` or ``<!ENTITY`` anywhere are rejected before parsing,
so no entity is ever defined or expanded (fail-closed).

Outcomes are then aggregated per test across the runs, oldest first.  Only
runs where a test actually executed (passed or failed) count towards its
classification; skipped or absent runs are recorded in its history only:

* ``stable_pass`` -- every executed run passed.
* ``stable_fail`` -- every executed run failed.
* ``newly_regressed`` -- one or more passes followed only by failures,
  i.e. a single pass-to-fail transition ending in the latest executed run.
* ``flaky`` -- any other mix of passes and failures.

Tests that never executed are listed separately as ``skipped_only``.  Pass
rates are exact :class:`fractions.Fraction` values and the duration p95 uses
the nearest-rank method over executed runs, so results are reproducible.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})


@dataclass(frozen=True)
class CaseResult:
    """The outcome and duration (seconds) of one test case in one run."""

    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: tuple[str | None, ...]
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results plus tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("invalid testcase time attribute")
    return duration


def _case_result(testcase: ET.Element) -> tuple[str, CaseResult]:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & {"failure", "error"}:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return identifier, CaseResult(status, _parse_duration(testcase.get("time")))


def _merge(first: CaseResult, second: CaseResult) -> CaseResult:
    """Combine repeated cases in one run: a failure wins, then a pass."""
    statuses = {first.status, second.status}
    status = next(s for s in (FAILED, PASSED, SKIPPED) if s in statuses)
    return CaseResult(status, first.duration + second.duration)


def parse_junit_run(xml_text: str) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into ``{identifier: CaseResult}``.

    The root must be ``<testsuites>`` or ``<testsuite>``; namespaces are
    ignored.  A case with a ``<failure>`` or ``<error>`` child failed, one
    with a ``<skipped>`` child was skipped, any other case passed.  A case
    repeated within the run is merged (failure wins, durations add up).

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: on DOCTYPE/ENTITY declarations, malformed XML, an
            unexpected root element or an invalid ``time`` attribute.  The
            message never includes document content.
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
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    results: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        identifier, result = _case_result(element)
        previous = results.get(identifier)
        results[identifier] = result if previous is None else _merge(previous, result)
    return results


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; 0.0 when there are no durations."""
    if not durations:
        return 0.0
    rank = (95 * len(durations) + 99) // 100
    return sorted(durations)[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(identifier: str, history: tuple[CaseResult | None, ...]) -> TestFlakiness:
    statuses = tuple(result.status if result else None for result in history)
    executed = [
        result for result in history if result is not None and result.status != SKIPPED
    ]
    executed_statuses = [result.status for result in executed]
    passed = executed_statuses.count(PASSED)
    transitions = sum(
        1 for before, after in zip(executed_statuses, executed_statuses[1:]) if before != after
    )
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(executed_statuses),
        history=statuses,
        passed=passed,
        failed=len(executed_statuses) - passed,
        skipped=statuses.count(SKIPPED),
        transitions=transitions,
        pass_rate=Fraction(passed, len(executed_statuses)),
        duration_p95=_p95([result.duration for result in executed]),
    )


def classify_runs(runs: Sequence[Mapping[str, CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked :class:`FlakinessReport`.

    Tests are ranked by flakiness (pass/fail transitions between consecutive
    executed runs), then failure count, both descending, then identifier.
    """
    identifiers = sorted({identifier for run in runs for identifier in run})
    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier in identifiers:
        history = tuple(run.get(identifier) for run in runs)
        if all(result is None or result.status == SKIPPED for result in history):
            skipped_only.append(identifier)
        else:
            tests.append(_aggregate(identifier, history))
    tests.sort(key=lambda test: (-test.transitions, -test.failed, test.identifier))
    return FlakinessReport(len(runs), tuple(tests), tuple(skipped_only))


def analyze_junit_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports of ordered CI runs (oldest first) and classify them."""
    return classify_runs([parse_junit_run(text) for text in xml_texts])


def _history_string(history: Sequence[str | None]) -> str:
    return "".join(_HISTORY_SYMBOLS[status] for status in history)


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "classification": test.classification,
                "duration_p95": test.duration_p95,
                "failed": test.failed,
                "history": _history_string(test.history),
                "id": test.identifier,
                "pass_rate": f"{test.pass_rate.numerator}/{test.pass_rate.denominator}",
                "passed": test.passed,
                "skipped": test.skipped,
                "transitions": test.transitions,
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Transitions | Failed | Pass rate | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_markdown_cell(test.identifier)} | {test.classification} "
            f"| {test.transitions} | {test.failed} "
            f"| {test.passed}/{test.passed + test.failed} "
            f"| {test.duration_p95:.3f} | `{_history_string(test.history)}` |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- {_markdown_cell(identifier)}" for identifier in report.skipped_only]
    return "\n".join(lines) + "\n"
