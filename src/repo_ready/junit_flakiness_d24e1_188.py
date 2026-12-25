"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_xml`` turns one ``<testsuites>``/``<testsuite>`` report into
per-case results.  It uses :mod:`xml.etree.ElementTree` and fails closed:
any ``<!DOCTYPE`` or ``<!ENTITY`` markup anywhere in the text is rejected
before parsing, so no entity is ever defined or expanded.

``aggregate_runs`` takes the parsed runs oldest first and classifies every
test from its executed (passed or failed) outcomes; skipped and missing runs
are ignored:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures, i.e. the
  test was green and is red since its latest pass/fail transition;
- ``flaky``: any other mix of passes and failures.

Tests that were never executed are listed separately as ``unexecuted``.
Pass rates are exact :class:`~fractions.Fraction` values and the duration
p95 uses the nearest-rank method, so it is always an observed duration.

``render_json`` and ``render_markdown`` emit the triage table ranked by
flakiness (pass/fail flips), then failure count, then test id.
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
_FORBIDDEN_MARKUP_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# Within one run a duplicated case keeps its worst outcome.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one ``<testcase>`` in a single run."""

    test_id: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked triage of all executed tests plus never-executed test ids."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    unexecuted: tuple[str, ...]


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
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid time for test {test_id!r}")
    return duration


def _case_result(testcase: ET.Element) -> CaseResult:
    name = (testcase.get("name") or "").strip()
    if not name:
        raise ValueError("testcase without a name attribute")
    classname = (testcase.get("classname") or "").strip()
    test_id = f"{classname}.{name}" if classname else name

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    duration = _parse_duration(testcase.get("time"), test_id)
    return CaseResult(test_id=test_id, status=status, duration=duration)


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into case results in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; an empty suite
    yields an empty tuple.  A case with a ``<failure>`` or ``<error>`` child
    failed, one with a ``<skipped>`` child was skipped, any other passed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the text contains DOCTYPE or ENTITY markup, is not
            well-formed, has another root element, or has a nameless case or
            an invalid ``time``.  Messages never echo document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_MARKUP_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")
    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge_run(results: Sequence[CaseResult]) -> dict[str, CaseResult]:
    """Index one run by test id, keeping the worst outcome of duplicates."""
    merged: dict[str, CaseResult] = {}
    for result in results:
        previous = merged.get(result.test_id)
        if previous is None:
            merged[result.test_id] = result
            continue
        status = max(previous.status, result.status, key=_SEVERITY.__getitem__)
        duration = max(previous.duration, result.duration)
        merged[result.test_id] = CaseResult(result.test_id, status, duration)
    return merged


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in integer math
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    last_pass = max(i for i, status in enumerate(executed) if status == PASSED)
    if executed[-1] == FAILED and FAILED not in executed[:last_pass]:
        return NEWLY_REGRESSED
    return FLAKY


def _rank_key(test: TestFlakiness) -> tuple[int, int, str]:
    return (-test.flips, -test.failures, test.test_id)


def aggregate_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs, ordered oldest first, into a ranked report."""
    indexed = [_merge_run(run) for run in runs]
    test_ids = sorted({test_id for run in indexed for test_id in run})

    tests: list[TestFlakiness] = []
    unexecuted: list[str] = []
    for test_id in test_ids:
        results = [run.get(test_id) for run in indexed]
        outcomes = tuple(MISSING if r is None else r.status for r in results)
        executed_results = [r for r in results if r is not None and r.status != SKIPPED]
        if not executed_results:
            unexecuted.append(test_id)
            continue
        executed = [r.status for r in executed_results]
        passes = executed.count(PASSED)
        tests.append(
            TestFlakiness(
                test_id=test_id,
                classification=_classify(executed),
                outcomes=outcomes,
                passes=passes,
                failures=executed.count(FAILED),
                skips=outcomes.count(SKIPPED),
                flips=sum(a != b for a, b in zip(executed, executed[1:])),
                pass_rate=Fraction(passes, len(executed)),
                duration_p95=_p95([r.duration for r in executed_results]),
            )
        )
    return FlakinessReport(
        run_count=len(indexed),
        tests=tuple(sorted(tests, key=_rank_key)),
        unexecuted=tuple(unexecuted),
    )


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-ready mapping; ``pass_rate`` is an exact fraction string."""
    return {
        "run_count": report.run_count,
        "tests": [
            {
                "rank": rank,
                "test_id": test.test_id,
                "classification": test.classification,
                "outcomes": list(test.outcomes),
                "passes": test.passes,
                "failures": test.failures,
                "skips": test.skips,
                "flips": test.flips,
                "pass_rate": str(test.pass_rate),
                "duration_p95": test.duration_p95,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
        "unexecuted": list(report.unexecuted),
    }


def render_json(report: FlakinessReport) -> str:
    """Serialize the report as deterministic, key-sorted JSON."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked triage table as GitHub-flavoured Markdown."""
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        executed = test.passes + test.failures
        lines.append(
            f"| {rank} | `{_md_cell(test.test_id)}` | {test.classification} "
            f"| {float(test.pass_rate) * 100:.2f}% ({test.passes}/{executed}) "
            f"| {test.failures} | {test.flips} | {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.unexecuted:
        names = ", ".join(f"`{_md_cell(test_id)}`" for test_id in report.unexecuted)
        lines += ["", f"Never executed: {names}"]
    return "\n".join(lines) + "\n"
