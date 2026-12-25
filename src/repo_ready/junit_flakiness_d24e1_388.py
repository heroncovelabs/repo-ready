"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_run`` turns one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>``) into per-test outcomes using :mod:`xml.etree.ElementTree`.
Documents containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are
rejected before parsing, so entities are never defined or expanded.

``classify_runs`` aggregates outcomes across runs given oldest first. Skipped
and missing outcomes are ignored; the remaining *executed* outcomes decide:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

Tests that were never executed are listed separately as ``skipped_only``.
Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method over executed runs that report a ``time``.

``render_json`` and ``render_markdown`` emit deterministic triage output, with
tests ranked by flip rate, then failure count, then test id.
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
MISSING = "missing"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
# When a test appears more than once in a run (e.g. reruns), the
# highest-precedence status wins.
_STATUS_PRECEDENCE = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """Outcome of one test case in one run; ``duration`` is in seconds."""

    status: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results plus tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def parse_junit_run(document: str | bytes) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into ``{test_id: CaseResult}``.

    ``test_id`` is ``classname.name`` (or ``name`` without a classname).
    Raises :class:`JUnitParseError` for DOCTYPE/ENTITY declarations, invalid
    XML, non-JUnit roots, nameless test cases or invalid ``time`` values.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    if not isinstance(document, str):
        raise TypeError(f"document must be str or bytes, not {type(document).__name__}")
    if _FORBIDDEN_DECLARATION_RE.search(document):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document.lstrip("\N{ZERO WIDTH NO-BREAK SPACE}"))
    except ET.ParseError as exc:
        raise JUnitParseError(f"invalid JUnit XML: {exc}") from None
    if root.tag not in _ROOT_TAGS:
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        test_id = _test_id(case)
        result = CaseResult(_case_status(case), _case_duration(case, test_id))
        previous = results.get(test_id)
        if previous is not None:
            result = _merge_results(previous, result)
        results[test_id] = result
    return results


def classify_runs(runs: Sequence[Mapping[str, CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs, ordered oldest first, into a ranked report."""
    test_ids = sorted({test_id for run in runs for test_id in run})
    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        history = [run.get(test_id) for run in runs]
        outcomes = tuple(MISSING if r is None else r.status for r in history)
        executed = [r for r in history if r is not None and r.status != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        statuses = [r.status for r in executed]
        passed = statuses.count(PASSED)
        flips = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
        durations = [r.duration for r in executed if r.duration is not None]
        tests.append(
            TestFlakiness(
                test_id=test_id,
                classification=_classify(statuses),
                outcomes=outcomes,
                passed=passed,
                failed=len(statuses) - passed,
                skipped=outcomes.count(SKIPPED),
                flips=flips,
                pass_rate=Fraction(passed, len(statuses)),
                flip_rate=Fraction(flips, len(statuses) - 1) if len(statuses) > 1 else Fraction(0),
                duration_p95=_p95(durations),
            )
        )
    tests.sort(key=lambda t: (-t.flip_rate, -t.failed, t.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(skipped_only))


def analyze_junit_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML documents, ordered oldest first, and classify them."""
    return classify_runs([parse_junit_run(document) for document in documents])


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    counts = {name: 0 for name in CLASSIFICATIONS}
    for test in report.tests:
        counts[test.classification] += 1
    payload = {
        "run_count": report.run_count,
        "summary": counts,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "test_id": test.test_id,
                "classification": test.classification,
                "outcomes": list(test.outcomes),
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "flips": test.flips,
                "pass_rate": str(test.pass_rate),
                "flip_rate": str(test.flip_rate),
                "duration_p95": test.duration_p95,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        p95 = "-" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | `{_escape_cell(test.test_id)}` | {test.classification} "
            f"| {float(test.pass_rate) * 100:.2f}% ({test.pass_rate}) | {test.passed} "
            f"| {test.failed} | {test.skipped} | {test.flips} | {p95} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - | - |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"


def _test_id(case: ET.Element) -> str:
    name = (case.get("name") or "").strip()
    if not name:
        raise JUnitParseError("testcase without a name attribute")
    classname = (case.get("classname") or "").strip()
    return f"{classname}.{name}" if classname else name


def _case_status(case: ET.Element) -> str:
    tags = {child.tag for child in case}
    if tags & _FAILURE_TAGS:
        return FAILED
    if "skipped" in tags:
        return SKIPPED
    return PASSED


def _case_duration(case: ET.Element, test_id: str) -> float | None:
    raw = case.get("time")
    if raw is None or not raw.strip():
        return None
    try:
        duration = float(raw)
    except ValueError:
        raise JUnitParseError(f"invalid time for {test_id!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time for {test_id!r}")
    return duration


def _merge_results(first: CaseResult, second: CaseResult) -> CaseResult:
    status = max(first.status, second.status, key=_STATUS_PRECEDENCE.__getitem__)
    if first.duration is None or second.duration is None:
        duration = first.duration if second.duration is None else second.duration
    else:
        duration = first.duration + second.duration
    return CaseResult(status, duration)


def _classify(statuses: Sequence[str]) -> str:
    if FAILED not in statuses:
        return STABLE_PASS
    if PASSED not in statuses:
        return STABLE_FAIL
    first_failure = statuses.index(FAILED)
    if PASSED not in statuses[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile: the ceil(0.95 * n)-th smallest value."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
