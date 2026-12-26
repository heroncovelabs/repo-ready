"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree`.  Any document
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing (fail-closed), so no entities are ever defined or expanded.  Failure
messages and captured output are dropped; only identifiers, outcomes and
durations are kept.

Across runs (oldest first) every test is classified from its *executed*
outcomes (skipped or absent runs do not count):

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures up to
  the latest run (e.g. ``P P F F``);
* ``flaky`` -- any other mix of passes and failures;
* ``skipped`` -- the test never executed, so no verdict is possible.

Pass rates are exact :class:`fractions.Fraction` values and duration p95 uses
the nearest-rank method over executed runs.  Results are ranked by flakiness
(number of pass/fail flips between consecutive executed runs), then failure
count, then identifier, and rendered as sorted JSON or a Markdown table.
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
NEVER_RUN = "skipped"

CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS, NEVER_RUN)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_SUITE_ROOTS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
# When a test appears more than once in a run, the worst outcome wins.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_MARKS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in a single run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction | None
    duration_p95: float | None
    history: str

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passed + self.failed


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results for ``run_count`` ordered runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]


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
        value = float(raw)
    except ValueError:
        raise ValueError("JUnit testcase has a non-numeric time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("JUnit testcase time must be a finite non-negative number")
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
    return CaseResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one run's JUnit XML report into case results in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; an empty suite
    yields an empty tuple.  Namespaces are ignored.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has an unexpected root or an invalid ``time``.
            Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if _FORBIDDEN_DECL_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _SUITE_ROOTS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge_run(cases: Sequence[CaseResult]) -> dict[str, CaseResult]:
    """Collapse duplicate identifiers in one run, keeping the worst outcome."""
    merged: dict[str, CaseResult] = {}
    for case in cases:
        previous = merged.get(case.identifier)
        if previous is None:
            merged[case.identifier] = case
            continue
        status = max(previous.status, case.status, key=_SEVERITY.__getitem__)
        duration = max(previous.duration, case.duration)
        merged[case.identifier] = CaseResult(case.identifier, status, duration)
    return merged


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` for no samples."""
    if not durations:
        return None
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify a test from its executed outcomes in run order."""
    if not outcomes:
        return NEVER_RUN
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if first_failure > 0 and PASSED not in outcomes[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(identifier: str, history: Sequence[CaseResult | None]) -> TestFlakiness:
    """Summarize one test's per-run results (``None`` when absent)."""
    executed = [case for case in history if case is not None and case.status != SKIPPED]
    outcomes = [case.status for case in executed]
    passed = outcomes.count(PASSED)
    flips = sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(outcomes),
        passed=passed,
        failed=outcomes.count(FAILED),
        skipped=sum(1 for case in history if case is not None and case.status == SKIPPED),
        flips=flips,
        pass_rate=Fraction(passed, len(outcomes)) if outcomes else None,
        duration_p95=_p95([case.duration for case in executed]),
        history="".join(
            _HISTORY_MARKS[None if case is None else case.status] for case in history
        ),
    )


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked :class:`FlakinessReport`."""
    merged_runs = [_merge_run(cases) for cases in runs]
    identifiers = sorted({name for run in merged_runs for name in run})
    tests = [
        _aggregate(name, [run.get(name) for run in merged_runs]) for name in identifiers
    ]
    tests.sort(key=lambda test: (-test.flips, -test.failed, test.identifier))
    return FlakinessReport(run_count=len(merged_runs), tests=tuple(tests))


def analyze_junit_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports of ordered runs (oldest first) and classify them."""
    return classify_runs([parse_junit_xml(text) for text in xml_texts])


def _format_rate(rate: Fraction | None) -> float | None:
    return None if rate is None else round(float(rate), 6)


def _format_seconds(seconds: float | None) -> float | None:
    return None if seconds is None else round(seconds, 6)


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-serializable view of ``report`` in rank order."""
    summary = {name: 0 for name in CLASSIFICATIONS}
    for test in report.tests:
        summary[test.classification] += 1
    return {
        "run_count": report.run_count,
        "summary": summary,
        "tests": [
            {
                "rank": rank,
                "identifier": test.identifier,
                "classification": test.classification,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "executed": test.executed,
                "flips": test.flips,
                "pass_rate": _format_rate(test.pass_rate),
                "pass_rate_fraction": (
                    None if test.pass_rate is None else f"{test.passed}/{test.executed}"
                ),
                "duration_p95_s": _format_seconds(test.duration_p95),
                "history": test.history,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }


def render_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic JSON with sorted keys."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table in rank order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped "
        "| Flips | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        rate = "n/a" if test.pass_rate is None else f"{float(test.pass_rate):.2%}"
        p95 = "n/a" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} "
            f"| {rate} | {test.passed} | {test.failed} | {test.skipped} "
            f"| {test.flips} | {p95} | `{test.history}` |"
        )
    if not report.tests:
        lines.append("| - | _no tests_ | - | - | - | - | - | - | - | - |")
    return "\n".join(lines) + "\n"
