"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is one JUnit XML document (``<testsuites>`` or ``<testsuite>`` root)
parsed with :mod:`xml.etree.ElementTree`.  Documents containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected before
parsing, so no entity is ever defined or expanded.

Outcomes are aggregated per test identifier (``classname.name``) across the
runs, oldest first.  Skipped runs are recorded in the history but do not
count towards the pass rate or the classification:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures.

Tests that never executed (skipped or absent in every run) are listed
separately as ``skipped_only``.  Reports are ranked by flip rate (the share of
consecutive executed runs whose outcome changed), then failure count, then
test identifier, so the JSON and Markdown output is fully deterministic.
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

_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
_STATUS_PRECEDENCE = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case within a single run."""

    status: str
    duration: float | None


@dataclass(frozen=True)
class TestStats:
    """Aggregated outcomes of one test across all runs.

    ``history`` holds one status per run (``None`` when the test was absent).
    ``pass_rate`` and ``flip_rate`` are exact fractions over executed runs.
    """

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: tuple[str | None, ...]
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test statistics for a sequence of CI runs."""

    run_count: int
    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    """Parse a ``time`` attribute; missing values yield ``None``."""
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


def _case_result(testcase: ET.Element) -> tuple[str, CaseResult]:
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
    return test_id, CaseResult(status, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into ``{test_id: CaseResult}``.

    When the same test appears more than once in a run, a failure outweighs a
    pass, which outweighs a skip, and the longest duration is kept.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, is not
            well-formed, has an unexpected root element or an invalid
            ``time`` attribute.  Messages never include document content.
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

    results: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        test_id, result = _case_result(element)
        previous = results.get(test_id)
        if previous is not None:
            status = max(
                previous.status, result.status, key=_STATUS_PRECEDENCE.__getitem__
            )
            durations = [d for d in (previous.duration, result.duration) if d is not None]
            result = CaseResult(status, max(durations) if durations else None)
        results[test_id] = result
    return results


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` without samples."""
    if not durations:
        return None
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed outcomes, oldest first."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _test_stats(test_id: str, results: Sequence[CaseResult | None]) -> TestStats | None:
    """Aggregate one test's per-run results, or ``None`` if it never ran."""
    executed = [r.status for r in results if r is not None and r.status != SKIPPED]
    if not executed:
        return None
    flips = sum(1 for prev, cur in zip(executed, executed[1:]) if prev != cur)
    passed = executed.count(PASSED)
    return TestStats(
        test_id=test_id,
        classification=_classify(executed),
        history=tuple(r.status if r is not None else None for r in results),
        passed=passed,
        failed=len(executed) - passed,
        skipped=sum(1 for r in results if r is not None and r.status == SKIPPED),
        pass_rate=Fraction(passed, len(executed)),
        flip_rate=Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0),
        duration_p95=_p95(
            [
                r.duration
                for r in results
                if r is not None and r.status != SKIPPED and r.duration is not None
            ]
        ),
    )


def analyze_runs(xml_runs: Sequence[str]) -> FlakinessReport:
    """Parse ordered JUnit XML runs (oldest first) and rank every test."""
    runs = [parse_junit_run(xml_text) for xml_text in xml_runs]
    test_ids = sorted({test_id for run in runs for test_id in run})

    tests: list[TestStats] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        stats = _test_stats(test_id, [run.get(test_id) for run in runs])
        if stats is None:
            skipped_only.append(test_id)
        else:
            tests.append(stats)
    tests.sort(key=lambda s: (-s.flip_rate, -s.failed, s.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(skipped_only))


def _history_string(history: Sequence[str | None]) -> str:
    return "".join(_HISTORY_SYMBOLS[status] for status in history)


def _rate(value: Fraction) -> float:
    return round(float(value), 4)


def _seconds(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "test_id": stats.test_id,
                "classification": stats.classification,
                "history": _history_string(stats.history),
                "passed": stats.passed,
                "failed": stats.failed,
                "skipped": stats.skipped,
                "pass_rate": _rate(stats.pass_rate),
                "flip_rate": _rate(stats.flip_rate),
                "duration_p95": _seconds(stats.duration_p95),
            }
            for rank, stats in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a ranked Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failed | Flip rate | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        p95 = _seconds(stats.duration_p95)
        lines.append(
            f"| {rank} | {_md_cell(stats.test_id)} | {stats.classification} "
            f"| {_rate(stats.pass_rate):.4f} | {stats.failed} "
            f"| {_rate(stats.flip_rate):.4f} | {'-' if p95 is None else f'{p95:.3f}'} "
            f"| `{_history_string(stats.history)}` |"
        )
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- {_md_cell(test_id)}" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"
