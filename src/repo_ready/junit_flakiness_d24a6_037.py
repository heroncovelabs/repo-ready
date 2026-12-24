"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree`.  Any document
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing (fail-closed), so no entity is ever defined or expanded.

Runs are aggregated oldest first.  Only executed outcomes (passed or failed)
count towards classification; skipped cases and runs where a test is absent
are recorded in its history but otherwise ignored:

* ``stable_pass`` -- every executed run passed.
* ``stable_fail`` -- every executed run failed.
* ``newly_regressed`` -- one or more passes followed by failures that persist
  through the latest executed run (a single pass-to-fail transition).
* ``flaky`` -- any other mix of passes and failures.

Tests that never executed are listed separately as ``not_executed``.  Pass
rates are exact :class:`~fractions.Fraction` values and the duration p95 uses
the nearest-rank method over executed runs, so results are reproducible.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
ABSENT = "absent"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
# When a test id repeats within one run (e.g. retries), the worst outcome wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


@dataclass(frozen=True)
class TestResult:
    """The outcome and duration (seconds) of one test case in one run."""

    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated outcomes of one executed test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flips: int
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test statistics for a sequence of runs."""

    run_count: int
    tests: tuple[TestStats, ...]
    not_executed: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, test_id: str) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError(f"invalid time for test {test_id!r}") from None
    if not 0.0 <= duration < float("inf"):
        raise ValueError(f"invalid time for test {test_id!r}")
    return duration


def _parse_testcase(testcase: ET.Element) -> TestResult:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif SKIPPED in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestResult(test_id, outcome, _parse_duration(testcase.get("time"), test_id))


def parse_junit_xml(xml_text: str) -> tuple[TestResult, ...]:
    """Parse one JUnit XML report into its test results, in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; empty suites yield
    an empty tuple.  A case with a ``<failure>`` or ``<error>`` child failed,
    one with a ``<skipped>`` child was skipped, and any other case passed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, is empty or
            malformed, has an unexpected root, or holds an invalid ``time``.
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

    return tuple(
        _parse_testcase(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _nearest_rank_p95(durations: Sequence[float]) -> float:
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(outcome == FAILED for outcome in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _merge_run(results: Sequence[TestResult]) -> dict[str, list[TestResult]]:
    merged: dict[str, list[TestResult]] = {}
    for result in results:
        merged.setdefault(result.test_id, []).append(result)
    return merged


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked report.

    Tests are ranked by flakiness (number of pass/fail flips between
    consecutive executed runs), then failure count, both descending, then by
    test id.
    """
    merged_runs = [_merge_run(results) for results in runs]
    test_ids = sorted({test_id for run in merged_runs for test_id in run})

    stats: list[TestStats] = []
    not_executed: list[str] = []
    for test_id in test_ids:
        history: list[str] = []
        durations: list[float] = []
        for run in merged_runs:
            results = run.get(test_id)
            if results is None:
                history.append(ABSENT)
                continue
            outcome = max((r.outcome for r in results), key=_OUTCOME_SEVERITY.__getitem__)
            history.append(outcome)
            durations.extend(r.duration for r in results if r.outcome != SKIPPED)

        executed = [outcome for outcome in history if outcome in (PASSED, FAILED)]
        if not executed:
            not_executed.append(test_id)
            continue
        passed = executed.count(PASSED)
        stats.append(
            TestStats(
                test_id=test_id,
                classification=_classify(executed),
                history=tuple(history),
                passed=passed,
                failed=executed.count(FAILED),
                skipped=history.count(SKIPPED),
                pass_rate=Fraction(passed, len(executed)),
                flips=sum(a != b for a, b in zip(executed, executed[1:])),
                duration_p95=_nearest_rank_p95(durations),
            )
        )

    stats.sort(key=lambda s: (-s.flips, -s.failed, s.test_id))
    return FlakinessReport(len(merged_runs), tuple(stats), tuple(not_executed))


def analyze_junit_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports of ordered runs (oldest first) and classify them."""
    return classify_runs([parse_junit_xml(text) for text in xml_texts])


def _format_pass_rate(rate: Fraction) -> str:
    return f"{rate.numerator}/{rate.denominator}"


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    summary = dict.fromkeys(CLASSIFICATIONS, 0)
    for test in report.tests:
        summary[test.classification] += 1
    payload = {
        "run_count": report.run_count,
        "summary": summary,
        "not_executed": list(report.not_executed),
        "tests": [
            {
                "rank": rank,
                "test_id": test.test_id,
                "classification": test.classification,
                "history": list(test.history),
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": _format_pass_rate(test.pass_rate),
                "flips": test.flips,
                "duration_p95_s": test.duration_p95,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failed | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(test.test_id)} | {test.classification} "
            f"| {_format_pass_rate(test.pass_rate)} ({float(test.pass_rate):.2%}) "
            f"| {test.failed} | {test.flips} | {test.duration_p95:.3f} |"
        )
    if report.not_executed:
        lines.extend(["", "Not executed in any run:", ""])
        lines.extend(f"- {_escape_cell(test_id)}" for test_id in report.not_executed)
    return "\n".join(lines) + "\n"
