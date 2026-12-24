"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML document (a ``<testsuites>`` or a bare
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree``. Documents that
declare a DOCTYPE or ENTITY are rejected before parsing, as are undecodable or
malformed documents, so entity-expansion payloads never reach the parser.

``classify_runs`` aggregates the outcomes of CI runs, ordered oldest first, and
assigns each test one classification based on its executed (non-skipped) runs:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: earlier runs passed, then it failed in every run since
  a single pass-to-fail transition;
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run have no executed outcome and are listed
separately. Pass rates are exact fractions, and duration p95 uses the
nearest-rank method, so results are reproducible. ``render_json`` and
``render_markdown`` emit triage tables ranked by classification, flip rate,
failure count and test id.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

PASS = "pass"
FAIL = "fail"
SKIP = "skip"

FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
STABLE_FAIL = "stable_fail"
STABLE_PASS = "stable_pass"

# Triage order: the most actionable classifications are ranked first.
CLASSIFICATION_ORDER: tuple[str, ...] = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

# Within one run a failure outweighs a pass, which outweighs a skip.
_OUTCOME_SEVERITY = {SKIP: 0, PASS: 1, FAIL: 2}

_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """Outcome of one test case in one CI run."""

    test_id: str
    outcome: str
    duration_s: float


@dataclass(frozen=True)
class CaseFlakiness:
    """Aggregated outcomes of one test across all CI runs."""

    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    flips: int
    duration_p95_s: float

    @property
    def executed(self) -> int:
        return self.passes + self.failures

    @property
    def pass_rate(self) -> Fraction:
        return Fraction(self.passes, self.executed)

    @property
    def flip_rate(self) -> Fraction:
        if self.executed < 2:
            return Fraction(0)
        return Fraction(self.flips, self.executed - 1)

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "outcomes": list(self.outcomes),
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "executed": self.executed,
            "pass_rate": str(self.pass_rate),
            "flips": self.flips,
            "flip_rate": str(self.flip_rate),
            "duration_p95_s": self.duration_p95_s,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results plus tests that never executed."""

    run_count: int
    tests: tuple[CaseFlakiness, ...]
    skipped_only: tuple[str, ...]

    def summary(self) -> dict[str, int]:
        counts = {name: 0 for name in CLASSIFICATION_ORDER}
        for test in self.tests:
            counts[test.classification] += 1
        return counts


def parse_junit_xml(document: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML document into per-test results sorted by test id.

    Raises ``JUnitParseError`` for DOCTYPE/ENTITY declarations, undecodable
    bytes, malformed XML or an unexpected root element.
    """
    if isinstance(document, bytes):
        try:
            text = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    else:
        text = document
    if _FORBIDDEN_DECLARATION.search(text):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    merged: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = merged.get(result.test_id)
        if previous is not None:
            result = _merge_repeated(previous, result)
        merged[result.test_id] = result
    return [merged[test_id] for test_id in sorted(merged)]


def _parse_testcase(case: ET.Element) -> CaseResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("<testcase> is missing a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}::{name}" if classname else name

    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAIL
    elif case.find("skipped") is not None:
        outcome = SKIP
    else:
        outcome = PASS

    raw_time = case.get("time", "0") or "0"
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")
    return CaseResult(test_id, outcome, duration)


def _merge_repeated(first: CaseResult, second: CaseResult) -> CaseResult:
    """Combine repeated entries of one test within a run (e.g. in-run retries)."""
    outcome = max(first.outcome, second.outcome, key=_OUTCOME_SEVERITY.__getitem__)
    return CaseResult(first.test_id, outcome, first.duration_s + second.duration_s)


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked flakiness report.

    A test absent from a run is treated as skipped in that run.
    """
    test_ids = sorted({result.test_id for run in runs for result in run})
    indexed = [{result.test_id: result for result in run} for run in runs]

    tests: list[CaseFlakiness] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        results = [run.get(test_id) for run in indexed]
        outcomes = tuple(SKIP if result is None else result.outcome for result in results)
        executed = [result for result in results if result is not None and result.outcome != SKIP]
        if not executed:
            skipped_only.append(test_id)
            continue
        executed_outcomes = [result.outcome for result in executed]
        tests.append(
            CaseFlakiness(
                test_id=test_id,
                classification=_classify(executed_outcomes),
                outcomes=outcomes,
                passes=executed_outcomes.count(PASS),
                failures=executed_outcomes.count(FAIL),
                skips=outcomes.count(SKIP),
                flips=_count_flips(executed_outcomes),
                duration_p95_s=_p95([result.duration_s for result in executed]),
            )
        )
    tests.sort(key=_rank_key)
    return FlakinessReport(len(runs), tuple(tests), tuple(skipped_only))


def analyze_junit_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML documents ordered oldest first and classify them."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def _classify(executed_outcomes: Sequence[str]) -> str:
    if FAIL not in executed_outcomes:
        return STABLE_PASS
    if PASS not in executed_outcomes:
        return STABLE_FAIL
    first_failure = executed_outcomes.index(FAIL)
    if all(outcome == FAIL for outcome in executed_outcomes[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _count_flips(executed_outcomes: Sequence[str]) -> int:
    return sum(1 for a, b in zip(executed_outcomes, executed_outcomes[1:]) if a != b)


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile."""
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _rank_key(test: CaseFlakiness) -> tuple[int, Fraction, int, str]:
    return (
        CLASSIFICATION_ORDER.index(test.classification),
        -test.flip_rate,
        -test.failures,
        test.test_id,
    )


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "summary": report.summary(),
        "tests": [
            {"rank": rank, **test.to_dict()} for rank, test in enumerate(report.tests, start=1)
        ],
        "skipped_only": list(report.skipped_only),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        "# JUnit flakiness triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Skips | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(test.test_id)}` | {test.classification} "
            f"| {test.passes}/{test.executed} | {test.failures} | {test.skips} "
            f"| {test.flips} | {test.duration_p95_s:.3f} |"
        )
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_only]
    return "\n".join(lines) + "\n"


def _escape_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("`", "'")
