"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_run`` parses one JUnit XML document (a ``<testsuites>`` or a
single ``<testsuite>`` root) with :mod:`xml.etree.ElementTree`.  Documents
containing ``<!DOCTYPE`` or ``<!ENTITY`` anywhere are rejected before parsing,
so no internal or external entities are ever defined or expanded.  Byte input
must be UTF-8; anything else is rejected rather than guessed at.

``analyze_runs`` aggregates the runs, given oldest first, per test id
(``classname::name``).  Skipped runs and runs where a test is absent do not
count as executions.  Each executed test is classified as:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: one or more passes followed only by failures, i.e. a
  single pass-to-fail transition that has not recovered;
- ``flaky``: any other mix of passes and failures.

Tests that were never executed (always skipped) are listed separately.  Pass
and flip rates are exact :class:`fractions.Fraction` values; the duration p95
uses the nearest-rank method, so it is always an observed duration.

``render_json`` and ``render_markdown`` emit deterministic triage output with
tests ranked by flip rate, then failure count, then test id.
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

_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
# When a test case appears more than once in one run, the worst outcome wins.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_MARKUP_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})


class JunitParseError(ValueError):
    """Raised when a JUnit report is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    test_id: str
    status: str
    duration: float


@dataclass(frozen=True)
class FlakinessRecord:
    """Aggregated outcomes of one test across all runs.

    ``history`` has one symbol per run: ``P`` passed, ``F`` failed,
    ``S`` skipped and ``-`` absent.
    """

    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    flips: int
    duration_p95: float
    history: str

    @property
    def executions(self) -> int:
        return self.passes + self.failures

    @property
    def pass_rate(self) -> Fraction:
        return Fraction(self.passes, self.executions)

    @property
    def flip_rate(self) -> Fraction:
        if self.executions < 2:
            return Fraction(0)
        return Fraction(self.flips, self.executions - 1)

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "failures": self.failures,
            "flip_rate": str(self.flip_rate),
            "flips": self.flips,
            "history": self.history,
            "pass_rate": str(self.pass_rate),
            "passes": self.passes,
            "skips": self.skips,
            "test_id": self.test_id,
        }


@dataclass(frozen=True)
class FlakinessAnalysis:
    """Ranked records for executed tests plus ids of never-executed tests."""

    run_count: int
    records: tuple[FlakinessRecord, ...]
    never_executed: tuple[str, ...]


def parse_junit_run(document: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML report into per-test results sorted by test id."""
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JunitParseError("JUnit report is not valid UTF-8") from exc
    if _FORBIDDEN_MARKUP_RE.search(document):
        raise JunitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JunitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in _ROOT_TAGS:
        raise JunitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        result = _parse_case(case)
        previous = results.get(result.test_id)
        if previous is None or _SEVERITY[result.status] > _SEVERITY[previous.status]:
            results[result.test_id] = result
    return [results[test_id] for test_id in sorted(results)]


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name")
    if not name:
        raise JunitParseError("testcase without a name attribute")
    classname = case.get("classname", "")
    test_id = f"{classname}::{name}" if classname else name

    raw_time = case.get("time", "0")
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JunitParseError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JunitParseError(f"invalid time {raw_time!r} for {test_id}")

    child_tags = {child.tag for child in case}
    if child_tags & {"failure", "error"}:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(test_id=test_id, status=status, duration=duration)


def analyze_runs(documents: Sequence[str | bytes]) -> FlakinessAnalysis:
    """Aggregate JUnit reports of ordered CI runs, oldest first."""
    runs = [
        {result.test_id: result for result in parse_junit_run(document)}
        for document in documents
    ]
    test_ids = sorted({test_id for run in runs for test_id in run})

    records: list[FlakinessRecord] = []
    never_executed: list[str] = []
    for test_id in test_ids:
        results = [run.get(test_id) for run in runs]
        record = _build_record(test_id, results)
        if record is None:
            never_executed.append(test_id)
        else:
            records.append(record)

    records.sort(key=lambda r: (-r.flip_rate, -r.failures, r.test_id))
    return FlakinessAnalysis(
        run_count=len(runs),
        records=tuple(records),
        never_executed=tuple(never_executed),
    )


def _build_record(
    test_id: str, results: list[CaseResult | None]
) -> FlakinessRecord | None:
    executed = [r for r in results if r is not None and r.status != SKIPPED]
    if not executed:
        return None
    outcomes = [r.status for r in executed]
    passes = outcomes.count(PASSED)
    failures = outcomes.count(FAILED)
    flips = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)

    if failures == 0:
        classification = STABLE_PASS
    elif passes == 0:
        classification = STABLE_FAIL
    elif flips == 1 and outcomes[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    history = "".join(
        _HISTORY_SYMBOLS[r.status if r is not None else None] for r in results
    )
    return FlakinessRecord(
        test_id=test_id,
        classification=classification,
        passes=passes,
        failures=failures,
        skips=sum(1 for r in results if r is not None and r.status == SKIPPED),
        flips=flips,
        duration_p95=_nearest_rank_p95([r.duration for r in executed]),
        history=history,
    )


def _nearest_rank_p95(durations: list[float]) -> float:
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def render_json(analysis: FlakinessAnalysis) -> str:
    """Render the analysis as deterministic, key-sorted JSON."""
    payload = {
        "never_executed": list(analysis.never_executed),
        "run_count": analysis.run_count,
        "tests": [record.to_dict() for record in analysis.records],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(analysis: FlakinessAnalysis) -> str:
    """Render the analysis as a Markdown triage table."""
    lines = [
        f"## Flaky test triage ({analysis.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flip rate"
        " | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, record in enumerate(analysis.records, start=1):
        test_id = record.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {record.classification}"
            f" | {record.passes}/{record.executions} | {record.failures}"
            f" | {record.flip_rate} | {record.duration_p95:.3f}"
            f" | `{record.history}` |"
        )
    if not analysis.records:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if analysis.never_executed:
        lines += ["", "Never executed (always skipped):", ""]
        lines += [f"- `{test_id}`" for test_id in analysis.never_executed]
    return "\n".join(lines) + "\n"
