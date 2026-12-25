"""Classify flaky tests across several CI runs of JUnit XML reports.

``parse_junit_xml`` turns one JUnit XML document (a ``<testsuites>`` or a
single ``<testsuite>`` root) into :class:`CaseResult` records using
:mod:`xml.etree.ElementTree`.  Documents containing a ``<!DOCTYPE`` or
``<!ENTITY`` declaration anywhere are rejected before parsing, so entities are
never defined or expanded.  Bytes must be UTF-8 so the check sees exactly the
text handed to the parser.

``aggregate_runs`` takes the parsed runs in CI order and classifies every test
from the sequence of its executed (non-skipped) outcomes:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures, i.e. a
  single pass-to-fail transition that persists to the latest run;
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run have no outcome to classify and are
listed separately.  Pass rates are exact fractions of executed runs and the
duration p95 uses the nearest-rank method over executed runs.

``render_json`` and ``render_markdown`` emit the report ranked by flip rate
(outcome changes between consecutive executed runs), then failure count, then
test id, so the output is byte-for-byte deterministic.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_UNSAFE_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
# When a test is reported more than once in a run, the worst outcome wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class UnsafeXMLError(ValueError):
    """Raised when a JUnit document carries a DOCTYPE or ENTITY declaration."""


@dataclass(frozen=True)
class CaseResult:
    """Outcome of one ``<testcase>`` in one run.

    ``test_id`` is ``classname::name`` (or ``name`` without a classname),
    ``outcome`` is :data:`PASSED`, :data:`FAILED` or :data:`SKIPPED` and
    ``duration`` is the ``time`` attribute in seconds.
    """

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated history of one test across the ordered runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "outcomes": list(self.outcomes),
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "pass_rate": round(float(self.pass_rate), 6),
            "pass_rate_fraction": f"{self.passes}/{self.passes + self.failures}",
            "flip_rate": round(float(self.flip_rate), 6),
            "duration_p95": round(self.duration_p95, 6),
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test statistics plus tests that never executed."""

    run_count: int
    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        summary = {name: 0 for name in CLASSIFICATIONS}
        for stats in self.tests:
            summary[stats.classification] += 1
        return {
            "run_count": self.run_count,
            "summary": summary,
            "tests": [stats.to_dict() for stats in self.tests],
            "skipped_only": list(self.skipped_only),
        }


def parse_junit_xml(document: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML document into case results in report order.

    Raises :class:`UnsafeXMLError` for DOCTYPE/ENTITY payloads and
    ``ValueError`` for malformed XML, non-UTF-8 bytes, an unexpected root
    element, a nameless test case or an invalid ``time`` attribute.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("JUnit XML bytes must be UTF-8") from exc
    if not isinstance(document, str):
        raise TypeError(f"document must be str or bytes, not {type(document).__name__}")
    if _UNSAFE_DECLARATION_RE.search(document):
        raise UnsafeXMLError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise ValueError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in ("testsuites", "testsuite"):
        raise ValueError(f"unexpected JUnit root element <{root.tag}>")
    return [_parse_case(case) for case in root.iter("testcase")]


def aggregate_runs(runs: Sequence[Iterable[CaseResult]]) -> FlakinessReport:
    """Classify every test across ``runs``, given oldest run first."""
    histories: dict[str, list[CaseResult]] = {}
    for run in runs:
        per_run: dict[str, CaseResult] = {}
        for result in run:
            previous = per_run.get(result.test_id)
            if previous is None or (
                _OUTCOME_SEVERITY[result.outcome] > _OUTCOME_SEVERITY[previous.outcome]
            ):
                per_run[result.test_id] = result
        for test_id, result in per_run.items():
            histories.setdefault(test_id, []).append(result)

    tests: list[TestStats] = []
    skipped_only: list[str] = []
    for test_id, history in histories.items():
        stats = _summarise(test_id, history)
        if stats is None:
            skipped_only.append(test_id)
        else:
            tests.append(stats)
    tests.sort(key=lambda s: (-s.flip_rate, -s.failures, s.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(sorted(skipped_only)))


def analyze_junit_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML documents given oldest run first and aggregate them."""
    return aggregate_runs([parse_junit_xml(document) for document in documents])


def render_json(report: FlakinessReport) -> str:
    """Render the report as sorted, indented JSON with a trailing newline."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flip rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(stats.test_id)} | {stats.classification} "
            f"| {stats.passes}/{stats.passes + stats.failures} | {stats.failures} "
            f"| {float(stats.flip_rate):.2f} | {stats.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- {_escape_cell(test_id)}" for test_id in report.skipped_only]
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
    except ValueError:
        raise ValueError(f"invalid time {raw_time!r} for {test_id}") from None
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


def _summarise(test_id: str, history: list[CaseResult]) -> TestStats | None:
    executed = [result for result in history if result.outcome != SKIPPED]
    if not executed:
        return None
    sequence = [result.outcome for result in executed]
    passes = sequence.count(PASSED)
    failures = len(sequence) - passes
    flips = sum(1 for before, after in zip(sequence, sequence[1:]) if before != after)

    if failures == 0:
        classification = STABLE_PASS
    elif passes == 0:
        classification = STABLE_FAIL
    elif flips == 1 and sequence[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    return TestStats(
        test_id=test_id,
        classification=classification,
        outcomes=tuple(result.outcome for result in history),
        passes=passes,
        failures=failures,
        skips=len(history) - len(executed),
        pass_rate=Fraction(passes, len(sequence)),
        flip_rate=Fraction(flips, len(sequence) - 1) if len(sequence) > 1 else Fraction(0),
        duration_p95=_p95([result.duration for result in executed]),
    )


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty list."""
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
