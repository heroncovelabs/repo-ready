"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_xml`` turns one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>``) into per-case results using :mod:`xml.etree.ElementTree`.
Documents that declare a DOCTYPE or ENTITY are rejected with
:class:`UnsafeXMLError` before any entity can be defined or expanded; the
check runs both on the raw text and inside the parser, so an encoding that
hides the declaration from the text scan still fails closed.

``aggregate_runs`` takes the parsed runs ordered oldest to newest and gives
each test one status, judged on the runs where it actually executed (skipped
or absent runs are ignored):

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: it passed, then failed in every run since;
- ``flaky``: any other mix of passes and failures;
- ``skipped``: it never executed, so it has no pass rate.

Pass rates and flip rates are exact :class:`fractions.Fraction` values and the
duration p95 uses the nearest-rank method.  Tests are ranked by flip rate,
then failure count (both descending), then test id, and ``render_json`` and
``render_markdown`` emit that ranking deterministically.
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

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
NEVER_RUN = "skipped"

_FAILURE_TAGS = frozenset({"failure", "error"})
_HISTORY_MARKS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
_UNSAFE_DECL_RE = re.compile(rb"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class UnsafeXMLError(ValueError):
    """Raised when a JUnit document declares a DOCTYPE or ENTITY."""


@dataclass(frozen=True)
class CaseResult:
    """One test case outcome from a single JUnit report."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs."""

    __test__ = False

    test_id: str
    status: str
    history: tuple[str | None, ...]
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction | None
    flip_rate: Fraction
    duration_p95: float | None

    @property
    def executed(self) -> int:
        return self.passed + self.failed


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked flakiness results for ``run_count`` ordered runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]


class _RejectingTreeBuilder(ET.TreeBuilder):
    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise UnsafeXMLError("DOCTYPE declarations are not allowed")


def parse_junit_xml(source: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML document into case results in document order."""
    raw = source.encode("utf-8") if isinstance(source, str) else source
    if _UNSAFE_DECL_RE.search(raw):
        raise UnsafeXMLError("DOCTYPE/ENTITY declarations are not allowed")
    parser = ET.XMLParser(target=_RejectingTreeBuilder())
    try:
        parser.feed(raw)
        root = parser.close()
    except ET.ParseError as exc:
        raise ValueError(f"invalid JUnit XML: {exc}") from None
    if root.tag not in ("testsuites", "testsuite"):
        raise ValueError(f"unexpected JUnit root element: {root.tag!r}")
    return [_parse_case(case) for case in root.iter("testcase")]


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name", "")
    classname = case.get("classname", "")
    test_id = f"{classname}::{name}" if classname else name
    if not test_id:
        raise ValueError("testcase without a name")
    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif SKIPPED in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    try:
        duration = float(case.get("time") or 0.0)
    except ValueError:
        raise ValueError(f"invalid time for testcase {test_id!r}") from None
    if not 0.0 <= duration < float("inf"):
        raise ValueError(f"invalid time for testcase {test_id!r}")
    return CaseResult(test_id, outcome, duration)


def aggregate_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs, ordered oldest to newest, into a ranked report.

    A test reported more than once in a run counts as failed in that run if
    any attempt failed, else passed if any attempt passed; the durations of
    its executed attempts are summed.
    """
    per_run: list[dict[str, tuple[str, float]]] = []
    for run in runs:
        merged: dict[str, tuple[str, float]] = {}
        for case in run:
            previous = merged.get(case.test_id, (SKIPPED, 0.0))
            merged[case.test_id] = _merge_attempt(previous, case)
        per_run.append(merged)

    test_ids = sorted({test_id for run in per_run for test_id in run})
    tests = [_summarize(test_id, per_run) for test_id in test_ids]
    tests.sort(key=lambda t: (-t.flip_rate, -t.failed, t.test_id))
    return FlakinessReport(run_count=len(per_run), tests=tuple(tests))


def _merge_attempt(
    previous: tuple[str, float], case: CaseResult
) -> tuple[str, float]:
    outcomes = {previous[0], case.outcome}
    if FAILED in outcomes:
        outcome = FAILED
    elif PASSED in outcomes:
        outcome = PASSED
    else:
        outcome = SKIPPED
    duration = previous[1] + (case.duration if case.outcome != SKIPPED else 0.0)
    return outcome, duration


def _summarize(
    test_id: str, per_run: list[dict[str, tuple[str, float]]]
) -> TestFlakiness:
    entries = [run.get(test_id) for run in per_run]
    history = tuple(entry[0] if entry else None for entry in entries)
    executed = [entry for entry in entries if entry and entry[0] != SKIPPED]
    outcomes = [outcome for outcome, _ in executed]
    passed = outcomes.count(PASSED)
    failed = outcomes.count(FAILED)
    flips = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
    return TestFlakiness(
        test_id=test_id,
        status=_classify(outcomes),
        history=history,
        passed=passed,
        failed=failed,
        skipped=history.count(SKIPPED),
        flips=flips,
        pass_rate=Fraction(passed, len(outcomes)) if outcomes else None,
        flip_rate=Fraction(flips, max(len(outcomes) - 1, 1)),
        duration_p95=_p95([duration for _, duration in executed]),
    )


def _classify(outcomes: list[str]) -> str:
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


def _p95(durations: list[float]) -> float | None:
    """Nearest-rank 95th percentile: the ceil(0.95 * n)-th smallest value."""
    if not durations:
        return None
    rank = -(-95 * len(durations) // 100)
    return sorted(durations)[rank - 1]


def _format_fraction(value: Fraction | None) -> str | None:
    return None if value is None else f"{value.numerator}/{value.denominator}"


def _history_text(history: tuple[str | None, ...]) -> str:
    return "".join(_HISTORY_MARKS[outcome] for outcome in history)


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-ready dict; fractions are rendered as ``"n/d"`` strings."""
    statuses = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED, NEVER_RUN)
    summary = {status: 0 for status in statuses}
    for test in report.tests:
        summary[test.status] += 1
    return {
        "run_count": report.run_count,
        "summary": summary,
        "tests": [
            {
                "test_id": test.test_id,
                "status": test.status,
                "history": _history_text(test.history),
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "flips": test.flips,
                "pass_rate": _format_fraction(test.pass_rate),
                "flip_rate": _format_fraction(test.flip_rate),
                "duration_p95": test.duration_p95,
            }
            for test in report.tests
        ],
    }


def render_json(report: FlakinessReport) -> str:
    """Render the ranked report as JSON with sorted keys."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Status | Pass rate | Failures | Flips | History | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        if test.pass_rate is None:
            pass_rate = "n/a"
        else:
            pass_rate = (
                f"{float(test.pass_rate):.2%} ({test.passed}/{test.executed})"
            )
        p95 = "n/a" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_markdown_cell(test.test_id)} | {test.status} "
            f"| {pass_rate} | {test.failed} | {test.flips} "
            f"| `{_history_text(test.history)}` | {p95} |"
        )
    if not report.tests:
        lines.append("| - | _no tests_ | - | - | - | - | - | - |")
    return "\n".join(lines) + "\n"
