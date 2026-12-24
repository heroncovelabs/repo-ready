"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is a JUnit XML document (``<testsuites>`` or a single
``<testsuite>`` root) parsed with :mod:`xml.etree.ElementTree`.  Documents
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration are rejected before
parsing, so no entity is ever defined or expanded; any malformed document
raises :class:`JUnitFlakinessError` instead of being partially read.

Runs must be given oldest first.  Per test, only executed outcomes (passed or
failed) count; skipped cases and runs where the test is absent are ignored.
The executed history is classified as:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures, i.e. a
  single pass-to-fail transition ending in failure;
* ``flaky`` -- any other mix of passes and failures.

Tests that never executed are listed separately as ``unexecuted``.  Pass rates
are exact fractions, the duration p95 uses the nearest-rank method over
executed runs, and flakiness is the exact fraction of consecutive executed
runs whose outcome flipped.  Reports rank tests by flakiness, then failure
count, then identifier, so the JSON and Markdown output is deterministic.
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
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_HISTORY_MARKS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}


class JUnitFlakinessError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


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
    history: tuple[str | None, ...]
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passes + self.failures


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test flakiness for a sequence of runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    unexecuted: tuple[str, ...]


def parse_junit_xml(document: str | bytes) -> list[TestResult]:
    """Parse one JUnit XML report into test results in report order.

    A test case reported more than once in the same run (e.g. a rerun) is
    merged: it failed if any attempt failed, else passed if any attempt
    passed; its duration is the longest attempt.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitFlakinessError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECL_RE.search(document):
        raise JUnitFlakinessError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except (ET.ParseError, ValueError) as exc:
        raise JUnitFlakinessError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in _ROOT_TAGS:
        raise JUnitFlakinessError(f"unexpected JUnit XML root element: {root.tag!r}")

    merged: dict[str, TestResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = merged.get(result.identifier)
        if previous is not None:
            result = _merge_attempts(previous, result)
        merged[result.identifier] = result
    return list(merged.values())


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitFlakinessError("testcase element without a name")
    classname = case.get("classname", "").strip()
    identifier = f"{classname}.{name}" if classname else name

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return TestResult(identifier, status, _parse_duration(case.get("time")))


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError as exc:
        raise JUnitFlakinessError(f"invalid testcase time: {raw!r}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitFlakinessError(f"invalid testcase time: {raw!r}")
    return duration


def _merge_attempts(first: TestResult, second: TestResult) -> TestResult:
    statuses = {first.status, second.status}
    if FAILED in statuses:
        status = FAILED
    elif PASSED in statuses:
        status = PASSED
    else:
        status = SKIPPED
    return TestResult(first.identifier, status, max(first.duration, second.duration))


def classify(executed: Sequence[str]) -> str:
    """Classify an ordered history of executed (passed/failed) outcomes."""
    if not executed:
        raise ValueError("cannot classify a test that never executed")
    if all(status == PASSED for status in executed):
        return STABLE_PASS
    if all(status == FAILED for status in executed):
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and all(
        status == FAILED for status in executed[first_failure:]
    ):
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float:
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n), nearest rank
    return ordered[rank - 1]


def build_report(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked report."""
    by_run = [{result.identifier: result for result in run} for run in runs]
    identifiers = sorted({ident for run in by_run for ident in run})

    tests: list[TestFlakiness] = []
    unexecuted: list[str] = []
    for identifier in identifiers:
        results = [run.get(identifier) for run in by_run]
        history = tuple(r.status if r is not None else None for r in results)
        executed = [r for r in results if r is not None and r.status != SKIPPED]
        if not executed:
            unexecuted.append(identifier)
            continue
        outcomes = [r.status for r in executed]
        passes = outcomes.count(PASSED)
        flips = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=classify(outcomes),
                history=history,
                passes=passes,
                failures=len(outcomes) - passes,
                skips=history.count(SKIPPED),
                pass_rate=Fraction(passes, len(outcomes)),
                flakiness=(
                    Fraction(flips, len(outcomes) - 1)
                    if len(outcomes) > 1
                    else Fraction(0)
                ),
                duration_p95=_p95([r.duration for r in executed]),
            )
        )
    tests.sort(key=lambda t: (-t.flakiness, -t.failures, t.identifier))
    return FlakinessReport(len(runs), tuple(tests), tuple(unexecuted))


def analyze_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML documents (oldest run first) and build a report."""
    return build_report([parse_junit_xml(document) for document in documents])


def _format_history(history: Sequence[str | None]) -> str:
    return "".join(_HISTORY_MARKS[status] for status in history)


def report_to_dict(report: FlakinessReport) -> dict:
    """Return a JSON-serializable view of ``report``."""
    counts = {
        name: sum(1 for t in report.tests if t.classification == name)
        for name in (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)
    }
    return {
        "runs": report.run_count,
        "summary": counts,
        "tests": [
            {
                "rank": rank,
                "id": t.identifier,
                "classification": t.classification,
                "history": _format_history(t.history),
                "passes": t.passes,
                "failures": t.failures,
                "skips": t.skips,
                "executed": t.executed,
                "pass_rate": str(t.pass_rate),
                "flakiness": str(t.flakiness),
                "duration_p95_s": round(t.duration_p95, 6),
            }
            for rank, t in enumerate(report.tests, start=1)
        ],
        "unexecuted": list(report.unexecuted),
    }


def render_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic, key-sorted JSON."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.run_count}",
        "",
        "History legend: P passed, F failed, S skipped, - absent (oldest first).",
        "",
    ]
    if report.tests:
        lines += [
            "| Rank | Test | Classification | Pass rate | Failures | Flakiness "
            "| p95 (s) | History |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for rank, t in enumerate(report.tests, start=1):
            lines.append(
                f"| {rank} | `{_md_cell(t.identifier)}` | {t.classification} "
                f"| {t.pass_rate} ({float(t.pass_rate):.2%}) | {t.failures} "
                f"| {t.flakiness} | {t.duration_p95:.3f} "
                f"| `{_format_history(t.history)}` |"
            )
    else:
        lines.append("No executed tests.")
    if report.unexecuted:
        lines += ["", "## Never executed", ""]
        lines += [f"- `{_md_cell(ident)}`" for ident in report.unexecuted]
    return "\n".join(lines) + "\n"
