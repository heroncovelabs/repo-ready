"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_xml`` turns one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>``) into per-test outcomes using :mod:`xml.etree.ElementTree`.
Documents containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are
rejected before parsing, and byte input that is not valid UTF-8 is rejected
rather than guessed at, so no entity is ever defined or expanded.

``classify_runs`` aggregates the parsed runs, ordered oldest to newest. Only
executed runs (passed or failed) count; skipped runs and runs where a test is
absent are ignored, and tests never executed are left out of the report.
Each test gets one status:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

Pass and flip rates are exact :class:`fractions.Fraction` values and the
duration p95 uses the nearest-rank method, so results never depend on
floating-point interpolation. ``render_json`` and ``render_markdown`` emit
triage tables ranked by flip rate, then failure count, then test id.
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
STATUSES = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
# A test reported more than once in one run takes its worst outcome.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised for malformed, unsafe or non-JUnit XML input."""


@dataclass(frozen=True)
class TestOutcome:
    """The outcome of one test case in one run.

    ``test_id`` is ``classname::name`` (or just ``name`` without a class) and
    ``outcome`` is one of :data:`PASSED`, :data:`FAILED` or :data:`SKIPPED`.
    """

    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs.

    ``history`` holds one entry per run, oldest first: an outcome constant or
    ``None`` when the test was absent from that run.
    """

    __test__ = False  # not a pytest test class

    test_id: str
    status: str
    history: tuple[str | None, ...]
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passes + self.failures


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked flakiness results for ``run_count`` ordered runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]

    def status_counts(self) -> dict[str, int]:
        """Number of tests per status, with every status present."""
        counts = dict.fromkeys(STATUSES, 0)
        for test in self.tests:
            counts[test.status] += 1
        return counts


def parse_junit_xml(xml_text: str | bytes) -> list[TestOutcome]:
    """Parse a JUnit XML document into test outcomes in document order.

    Raises :class:`JUnitParseError` for DOCTYPE/ENTITY declarations, invalid
    UTF-8 bytes, malformed XML, an unexpected root element or a bad ``time``.
    """
    if isinstance(xml_text, bytes):
        try:
            xml_text = xml_text.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML bytes must be UTF-8") from exc
    if not isinstance(xml_text, str):
        raise TypeError(f"xml_text must be str or bytes, not {type(xml_text).__name__}")
    if _DECLARATION_RE.search(xml_text):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def classify_runs(runs: Sequence[Sequence[TestOutcome]]) -> FlakinessReport:
    """Aggregate ordered runs (oldest first) into a ranked flakiness report."""
    per_run = [_merge_run(run) for run in runs]
    test_ids = sorted({test_id for run in per_run for test_id in run})
    results = []
    for test_id in test_ids:
        records = [run.get(test_id) for run in per_run]
        history = tuple(record.outcome if record else None for record in records)
        executed = [record for record in records if record and record.outcome != SKIPPED]
        if not executed:
            continue
        outcomes = [record.outcome for record in executed]
        passes = outcomes.count(PASSED)
        flips = sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after)
        results.append(
            TestFlakiness(
                test_id=test_id,
                status=_classify(outcomes),
                history=history,
                passes=passes,
                failures=len(outcomes) - passes,
                skips=history.count(SKIPPED),
                pass_rate=Fraction(passes, len(outcomes)),
                flip_rate=Fraction(flips, len(outcomes) - 1) if len(outcomes) > 1 else Fraction(0),
                duration_p95=_p95([record.duration for record in executed]),
            )
        )
    results.sort(key=lambda test: (-test.flip_rate, -test.failures, test.test_id))
    return FlakinessReport(run_count=len(runs), tests=tuple(results))


def render_json(report: FlakinessReport) -> str:
    """Serialise the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "summary": report.status_counts(),
        "tests": [
            {
                "rank": rank,
                "test_id": test.test_id,
                "status": test.status,
                "history": _history_string(test.history),
                "passes": test.passes,
                "failures": test.failures,
                "skips": test.skips,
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
        "| Rank | Test | Status | Pass rate | Failures | Flip rate | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        test_id = test.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {test.status} "
            f"| {test.passes}/{test.executed} ({float(test.pass_rate):.1%}) "
            f"| {test.failures} | {float(test.flip_rate):.2f} "
            f"| {test.duration_p95:.3f} | `{_history_string(test.history)}` |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    return "\n".join(lines) + "\n"


def _parse_testcase(case: ET.Element) -> TestOutcome:
    name = case.get("name", "")
    classname = case.get("classname", "")
    test_id = f"{classname}::{name}" if classname else name
    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    raw_time = case.get("time", "0") or "0"
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw_time!r} for test {test_id!r}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw_time!r} for test {test_id!r}")
    return TestOutcome(test_id, outcome, duration)


def _merge_run(run: Sequence[TestOutcome]) -> dict[str, TestOutcome]:
    merged: dict[str, TestOutcome] = {}
    for record in run:
        previous = merged.get(record.test_id)
        if previous is None:
            merged[record.test_id] = record
            continue
        worst = max(previous, record, key=lambda item: _OUTCOME_SEVERITY[item.outcome])
        merged[record.test_id] = TestOutcome(
            record.test_id, worst.outcome, max(previous.duration, record.duration)
        )
    return merged


def _classify(outcomes: list[str]) -> str:
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if PASSED not in outcomes[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    ordered = sorted(durations)
    rank = -(-len(ordered) * 95 // 100)  # ceil(0.95 * n) in exact integer arithmetic
    return ordered[rank - 1]


def _history_string(history: tuple[str | None, ...]) -> str:
    return "".join(_HISTORY_SYMBOLS[outcome] for outcome in history)
