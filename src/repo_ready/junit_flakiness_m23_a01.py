"""Classify flaky tests from JUnit XML reports collected over ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree`.  Documents
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing (fail-closed), so no entity is ever defined or expanded.

Runs are supplied oldest first.  For every test only the runs in which it
actually executed (passed or failed) count towards classification; skipped or
missing runs are reported but ignored:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- the test passed, then failed in every executed run
  from some point on (exactly one pass -> fail transition);
* ``flaky`` -- any other mix of passes and failures;
* ``skipped`` -- the test never executed, so it has no pass rate.

Pass rates and flakiness (outcome flips per consecutive executed pair) are
computed as exact :class:`fractions.Fraction` values; the duration p95 uses
the nearest-rank method over executed runs.  Reports are ranked by
flakiness, then failure count, then test id, and rendered deterministically.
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
NEVER_RUN = "skipped"

_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_SUITE_ROOTS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
# Precedence used when one report lists the same test more than once.
_OUTCOME_RANK = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_CODES = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


@dataclass(frozen=True)
class TestResult:
    """The outcome of one test case in one CI run."""

    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: tuple[str | None, ...]
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction | None
    flakiness: Fraction
    duration_p95: float | None

    @property
    def executed(self) -> int:
        return self.passes + self.failures


def parse_junit_xml(source: str | bytes) -> dict[str, TestResult]:
    """Parse one JUnit XML report into results keyed by test id.

    The test id is ``classname.name`` (or ``name`` without a classname).  A
    test listed more than once keeps its worst outcome and longest duration.
    """
    if isinstance(source, bytes):
        try:
            source = source.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECL_RE.search(source):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(source)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in _SUITE_ROOTS:
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, TestResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = results.get(result.test_id)
        if previous is not None:
            result = TestResult(
                test_id=result.test_id,
                outcome=max(
                    previous.outcome, result.outcome, key=_OUTCOME_RANK.__getitem__
                ),
                duration=max(previous.duration, result.duration),
            )
        results[result.test_id] = result
    return results


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("<testcase> without a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}.{name}" if classname else name

    raw_time = case.get("time", "0").strip() or "0"
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not duration >= 0 or duration == float("inf"):
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestResult(test_id=test_id, outcome=outcome, duration=duration)


def classify_runs(
    runs: Sequence[Mapping[str, TestResult]],
) -> list[TestFlakiness]:
    """Aggregate ordered runs (oldest first) into a ranked triage list."""
    test_ids = sorted({test_id for run in runs for test_id in run})
    stats = [_aggregate(test_id, runs) for test_id in test_ids]
    return sorted(stats, key=lambda s: (-s.flakiness, -s.failures, s.test_id))


def _aggregate(
    test_id: str, runs: Sequence[Mapping[str, TestResult]]
) -> TestFlakiness:
    results = [run.get(test_id) for run in runs]
    history = tuple(r.outcome if r is not None else None for r in results)
    executed = [r for r in results if r is not None and r.outcome != SKIPPED]
    outcomes = [r.outcome for r in executed]
    passes = outcomes.count(PASSED)
    failures = outcomes.count(FAILED)
    flips = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)

    if not outcomes:
        classification = NEVER_RUN
    elif failures == 0:
        classification = STABLE_PASS
    elif passes == 0:
        classification = STABLE_FAIL
    elif flips == 1 and outcomes[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    return TestFlakiness(
        test_id=test_id,
        classification=classification,
        history=history,
        passes=passes,
        failures=failures,
        skips=history.count(SKIPPED),
        flips=flips,
        pass_rate=Fraction(passes, len(outcomes)) if outcomes else None,
        flakiness=Fraction(flips, len(outcomes) - 1) if len(outcomes) > 1 else Fraction(0),
        duration_p95=_p95([r.duration for r in executed]),
    )


def _p95(durations: list[float]) -> float | None:
    """Nearest-rank 95th percentile; ``None`` for no samples."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) without floats
    return ordered[rank - 1]


def _ratio(value: Fraction | None) -> float | None:
    return None if value is None else round(float(value), 6)


def _history_code(history: tuple[str | None, ...]) -> str:
    return "".join(_HISTORY_CODES[outcome] for outcome in history)


def to_json(stats: Sequence[TestFlakiness]) -> str:
    """Render the ranked triage list as deterministic, key-sorted JSON."""
    tests = [
        {
            "rank": rank,
            "test_id": s.test_id,
            "classification": s.classification,
            "history": _history_code(s.history),
            "passes": s.passes,
            "failures": s.failures,
            "skips": s.skips,
            "executed": s.executed,
            "flips": s.flips,
            "pass_rate": _ratio(s.pass_rate),
            "flakiness": _ratio(s.flakiness),
            "duration_p95": None if s.duration_p95 is None else round(s.duration_p95, 6),
        }
        for rank, s in enumerate(stats, start=1)
    ]
    return json.dumps({"tests": tests}, indent=2, sort_keys=True) + "\n"


def to_markdown(stats: Sequence[TestFlakiness]) -> str:
    """Render the ranked triage list as a Markdown table."""
    lines = [
        "| Rank | Test | Classification | Flakiness | Failures | Pass rate | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, s in enumerate(stats, start=1):
        pass_rate = "n/a" if s.pass_rate is None else f"{float(s.pass_rate):.2%}"
        p95 = "n/a" if s.duration_p95 is None else f"{s.duration_p95:.3f}"
        test_id = s.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {s.classification} | {float(s.flakiness):.2f} "
            f"| {s.failures} | {pass_rate} | {p95} | `{_history_code(s.history)}` |"
        )
    return "\n".join(lines) + "\n"
