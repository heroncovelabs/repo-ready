"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree`.  Any document
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing (fail-closed, even inside comments or CDATA), so no entity is ever
defined or expanded.

Per test, the executed outcomes (passed or failed; skipped and missing runs
are ignored) are read in run order and classified as:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures, i.e. a
  single pass-to-fail transition ending in failure;
* ``flaky`` -- any other mix of passes and failures.

Tests that were never executed (skipped or absent in every run) are listed
separately as skipped-only.  Pass rates are exact :class:`~fractions.Fraction`
values and the duration p95 uses the nearest-rank method over executed runs.
The triage order is: most outcome flips first, then most failures, then
identifier.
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
MISSING = "missing"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_STATUS_SEVERITY = {MISSING: 0, SKIPPED: 1, PASSED: 2, FAILED: 3}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", MISSING: "-"}


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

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
    flips: int
    pass_rate: Fraction
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Triage-ranked classification of every test seen across the runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float:
    """Parse a ``time`` attribute as non-negative finite seconds."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid duration for test {identifier!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid duration for test {identifier!r}")
    return value


def _case_result(testcase: ET.Element) -> CaseResult:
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
    duration = _parse_duration(testcase.get("time"), identifier)
    return CaseResult(identifier=identifier, status=status, duration=duration)


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test cases in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; an empty suite
    yields an empty tuple.  A case with a ``<failure>`` or ``<error>`` child
    is failed, one with a ``<skipped>`` child is skipped, any other passed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, is empty or
            malformed, has an unexpected root, or holds an invalid ``time``.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECL_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    if not xml_text.strip():
        raise ValueError("JUnit XML report is empty")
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
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge_run(cases: Sequence[CaseResult]) -> dict[str, CaseResult]:
    """Collapse duplicate identifiers in one run: worst status, summed time."""
    merged: dict[str, CaseResult] = {}
    for case in cases:
        previous = merged.get(case.identifier)
        if previous is None:
            merged[case.identifier] = case
            continue
        status = max(previous.status, case.status, key=_STATUS_SEVERITY.__getitem__)
        merged[case.identifier] = CaseResult(
            identifier=case.identifier,
            status=status,
            duration=previous.duration + case.duration,
        )
    return merged


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in exact integers
    return ordered[rank - 1]


def _classify(executed: Sequence[str], flips: int) -> str:
    """Classify a non-empty sequence of executed outcomes in run order."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    if flips == 1 and executed[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate per-run case results (oldest run first) into a report."""
    merged_runs = [_merge_run(cases) for cases in runs]
    identifiers = sorted({name for run in merged_runs for name in run})

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier in identifiers:
        results = [run.get(identifier) for run in merged_runs]
        history = tuple(MISSING if r is None else r.status for r in results)
        executed_results = [
            r for r in results if r is not None and r.status in (PASSED, FAILED)
        ]
        if not executed_results:
            skipped_only.append(identifier)
            continue

        executed = [r.status for r in executed_results]
        flips = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
        passed = executed.count(PASSED)
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(executed, flips),
                history=history,
                passed=passed,
                failed=executed.count(FAILED),
                skipped=history.count(SKIPPED),
                flips=flips,
                pass_rate=Fraction(passed, len(executed)),
                duration_p95=_p95([r.duration for r in executed_results]),
            )
        )

    tests.sort(key=lambda t: (-t.flips, -t.failed, t.identifier))
    return FlakinessReport(
        run_count=len(merged_runs),
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )


def analyze_junit_runs(xml_reports: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest run first) and classify their tests."""
    return classify_runs([parse_junit_xml(text) for text in xml_reports])


def _format_rate(rate: Fraction) -> str:
    return f"{rate.numerator}/{rate.denominator}"


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON with sorted keys."""
    counts = {
        name: sum(1 for t in report.tests if t.classification == name)
        for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
    }
    payload = {
        "run_count": report.run_count,
        "summary": counts,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "identifier": t.identifier,
                "classification": t.classification,
                "history": list(t.history),
                "passed": t.passed,
                "failed": t.failed,
                "skipped": t.skipped,
                "flips": t.flips,
                "pass_rate": _format_rate(t.pass_rate),
                "duration_p95": t.duration_p95,
            }
            for rank, t in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in rank order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failed | Flips | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, t in enumerate(report.tests, start=1):
        history = "".join(_HISTORY_SYMBOLS[status] for status in t.history)
        lines.append(
            f"| {rank} | {_escape_cell(t.identifier)} | {t.classification} "
            f"| {_format_rate(t.pass_rate)} ({float(t.pass_rate):.1%}) "
            f"| {t.failed} | {t.flips} | {t.duration_p95:.3f} | `{history}` |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | | | | | | |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- {_escape_cell(name)}" for name in report.skipped_only)
    return "\n".join(lines) + "\n"
