"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_xml`` turns one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>``) into per-test outcomes using :mod:`xml.etree.ElementTree`.
Any ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere in the document is
rejected before parsing, so entities are never defined or expanded.  Byte
input must be UTF-8; other encodings are rejected rather than guessed, so the
check always sees exactly the text the parser would.

``classify_runs`` aggregates the runs, oldest first, and classifies every test
that executed at least once:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: it passed, then failed in every run since the switch,
  including the latest one;
- ``flaky``: any other mix of passes and failures.

Skipped runs, and runs where the test is absent, are left out of pass rates,
transitions and durations.  Tests that were skipped in every run are listed
separately.  Pass rates and flakiness scores are exact :class:`Fraction`
values; the duration p95 uses the nearest-rank method.

``render_json`` and ``render_markdown`` emit byte-for-byte deterministic triage
reports ranked by flakiness score, then failure count, then test id.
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

_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
# When a test case is reported more than once in a run, the worst outcome wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class UnsafeXMLError(ValueError):
    """Raised when a JUnit document carries a DOCTYPE or ENTITY declaration."""


@dataclass(frozen=True)
class CaseResult:
    """Outcome of one test in one run; ``duration`` is in seconds."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated history of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    transitions: int
    duration_p95: float

    @property
    def executed(self) -> int:
        return self.passes + self.failures

    @property
    def pass_rate(self) -> Fraction:
        return Fraction(self.passes, self.executed)

    @property
    def flakiness(self) -> Fraction:
        """Share of consecutive executed runs whose outcome flipped."""
        if self.executed < 2:
            return Fraction(0)
        return Fraction(self.transitions, self.executed - 1)


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test statistics plus the ids of tests that never executed."""

    run_count: int
    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(document: str | bytes) -> dict[str, CaseResult]:
    """Parse one JUnit XML document into results keyed by test id.

    The test id is ``classname::name``, or just ``name`` without a classname.
    Raises :class:`UnsafeXMLError` for DOCTYPE/ENTITY declarations and
    ``ValueError`` for non-UTF-8 bytes, malformed XML, an unexpected root
    element, a nameless test case or an invalid ``time`` attribute.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("JUnit XML bytes must be UTF-8") from exc
    if _FORBIDDEN_DECL_RE.search(document):
        raise UnsafeXMLError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise ValueError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise ValueError(f"unexpected JUnit root element <{root.tag}>")

    results: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        result = _parse_case(case)
        previous = results.get(result.test_id)
        if previous is not None:
            outcome = max(previous.outcome, result.outcome, key=_OUTCOME_SEVERITY.get)
            result = CaseResult(result.test_id, outcome, previous.duration + result.duration)
        results[result.test_id] = result
    return results


def classify_runs(runs: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit documents ordered oldest to newest and classify each test."""
    parsed = [parse_junit_xml(document) for document in runs]
    test_ids = sorted({test_id for run in parsed for test_id in run})

    tests: list[TestStats] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        history = [run[test_id] for run in parsed if test_id in run]
        executed = [result for result in history if result.outcome != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        outcomes = [result.outcome for result in executed]
        tests.append(
            TestStats(
                test_id=test_id,
                classification=_classify(outcomes),
                passes=outcomes.count(PASSED),
                failures=outcomes.count(FAILED),
                skips=len(history) - len(executed),
                transitions=sum(a != b for a, b in zip(outcomes, outcomes[1:])),
                duration_p95=_p95([result.duration for result in executed]),
            )
        )

    tests.sort(key=lambda stats: (-stats.flakiness, -stats.failures, stats.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(skipped_only))


def render_json(report: FlakinessReport) -> str:
    """Render the report as sorted-key, indented JSON."""
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "test_id": stats.test_id,
                "classification": stats.classification,
                "passes": stats.passes,
                "failures": stats.failures,
                "skips": stats.skips,
                "transitions": stats.transitions,
                "pass_rate": _fraction_text(stats.pass_rate),
                "flakiness": _fraction_text(stats.flakiness),
                "duration_p95": stats.duration_p95,
            }
            for rank, stats in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Skips | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(stats.test_id)} | {stats.classification}"
            f" | {stats.passes}/{stats.executed} ({float(stats.pass_rate):.1%})"
            f" | {stats.failures} | {stats.skips} | {_fraction_text(stats.flakiness)}"
            f" | {stats.duration_p95:.3f} |"
        )
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- {_md_cell(test_id)}" for test_id in report.skipped_only]
    return "\n".join(lines) + "\n"


def _parse_case(case: ET.Element) -> CaseResult:
    name = (case.get("name") or "").strip()
    if not name:
        raise ValueError("JUnit testcase without a name")
    classname = (case.get("classname") or "").strip()
    test_id = f"{classname}::{name}" if classname else name

    raw_time = case.get("time", "0") or "0"
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise ValueError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid time {raw_time!r} for {test_id}")

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id, outcome, duration)


def _classify(outcomes: list[str]) -> str:
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if all(outcome == FAILED for outcome in outcomes[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")
