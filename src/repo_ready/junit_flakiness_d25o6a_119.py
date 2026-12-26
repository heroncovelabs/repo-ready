"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is parsed with :func:`parse_junit_xml` (stdlib
:mod:`xml.etree.ElementTree`).  Documents containing a ``<!DOCTYPE`` or
``<!ENTITY`` declaration anywhere are rejected before parsing, and byte input
that is not UTF-8 is rejected too, so the textual check cannot be bypassed by
an alternative encoding.  Failure messages and captured output are dropped.

:func:`classify_runs` aggregates the runs, ordered oldest to newest.  Skipped
outcomes and runs in which a test is absent are ignored; the remaining
pass/fail sequence decides the classification:

* ``stable_pass`` - every executed run passed;
* ``stable_fail`` - every executed run failed;
* ``newly_regressed`` - one or more passes followed only by failures;
* ``flaky`` - any other mix of passes and failures.

Tests that never executed (always skipped or absent) are listed separately as
unexecuted.  Pass rates are exact :class:`fractions.Fraction` values and the
duration p95 uses the nearest-rank method over executed runs.
"""

from __future__ import annotations

import json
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

ABSENT = "absent"

_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
# When a test id repeats within one run, the highest-precedence outcome wins.
_PRECEDENCE = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case within a single run."""

    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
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
    """Ranked classification of every executed test plus unexecuted ids."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    unexecuted: tuple[str, ...]


def parse_junit_xml(source: str | bytes) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into ``{test_id: CaseResult}``.

    The test id is ``classname::name``, or ``name`` when no classname is
    given.  Raises :class:`JUnitParseError` for DOCTYPE/ENTITY payloads,
    non-UTF-8 bytes, malformed XML, unexpected roots or invalid attributes.
    """
    if isinstance(source, bytes):
        try:
            source = source.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECLARATION_RE.search(source):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(source)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in _ROOT_TAGS:
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        test_id = _case_id(case)
        result = CaseResult(_case_status(case), _case_duration(case, test_id))
        previous = results.get(test_id)
        if previous is not None:
            result = _merge(previous, result)
        results[test_id] = result
    return results


def classify_runs(runs: Sequence[Mapping[str, CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked report.

    Tests are ranked by flips (descending), then failures (descending), then
    test id, so the most unstable and most failing tests come first.
    """
    test_ids = sorted({test_id for run in runs for test_id in run})
    tests: list[TestFlakiness] = []
    unexecuted: list[str] = []
    for test_id in test_ids:
        results = [run.get(test_id) for run in runs]
        history = tuple(ABSENT if r is None else r.status for r in results)
        executed = [r for r in results if r is not None and r.status != SKIPPED]
        if not executed:
            unexecuted.append(test_id)
            continue
        outcomes = [r.status for r in executed]
        passed = outcomes.count(PASSED)
        tests.append(
            TestFlakiness(
                test_id=test_id,
                classification=_classify(outcomes),
                history=history,
                passed=passed,
                failed=len(outcomes) - passed,
                skipped=history.count(SKIPPED),
                flips=sum(a != b for a, b in zip(outcomes, outcomes[1:])),
                pass_rate=Fraction(passed, len(outcomes)),
                duration_p95=_p95([r.duration for r in executed]),
            )
        )
    tests.sort(key=lambda t: (-t.flips, -t.failed, t.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(unexecuted))


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "tests": [
            {
                "test_id": t.test_id,
                "classification": t.classification,
                "history": list(t.history),
                "passed": t.passed,
                "failed": t.failed,
                "skipped": t.skipped,
                "flips": t.flips,
                "pass_rate": f"{t.pass_rate.numerator}/{t.pass_rate.denominator}",
                "duration_p95": t.duration_p95,
            }
            for t in report.tests
        ],
        "unexecuted": list(report.unexecuted),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranked order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Test | Classification | Flips | Failed | Passed | Skipped "
        "| Pass rate | p95 (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for t in report.tests:
        lines.append(
            f"| {_md_escape(t.test_id)} | {t.classification} | {t.flips} "
            f"| {t.failed} | {t.passed} | {t.skipped} "
            f"| {float(t.pass_rate):.2%} | {t.duration_p95:.3f} |"
        )
    if report.unexecuted:
        lines += ["", "Unexecuted tests:", ""]
        lines += [f"- {_md_escape(test_id)}" for test_id in report.unexecuted]
    return "\n".join(lines) + "\n"


def _case_id(case: ET.Element) -> str:
    name = (case.get("name") or "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = (case.get("classname") or "").strip()
    return f"{classname}::{name}" if classname else name


def _case_status(case: ET.Element) -> str:
    tags = {child.tag for child in case}
    if tags & _FAILURE_TAGS:
        return FAILED
    if SKIPPED in tags:
        return SKIPPED
    return PASSED


def _case_duration(case: ET.Element, test_id: str) -> float:
    raw = case.get("time", "0")
    try:
        duration = float(raw)
    except ValueError:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}") from None
    if not duration >= 0 or duration == float("inf"):
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}")
    return duration


def _merge(first: CaseResult, second: CaseResult) -> CaseResult:
    status = max(first.status, second.status, key=_PRECEDENCE.__getitem__)
    return CaseResult(status, max(first.duration, second.duration))


def _classify(outcomes: Sequence[str]) -> str:
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if first_failure > 0 and PASSED not in outcomes[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float:
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) without floats
    return ordered[rank - 1]


def _md_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")
