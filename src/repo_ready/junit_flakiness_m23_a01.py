"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML report (a ``<testsuites>`` or a bare
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree`` parser. Any
document carrying a DOCTYPE or ENTITY declaration is rejected before parsing,
so entity-expansion payloads never reach the parser.

``aggregate_runs`` combines the per-run results of chronologically ordered CI
runs and classifies every test:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: earlier runs passed, then every run from the first
  failure onwards failed;
- ``flaky``: any other mix of passes and failures;
- ``skipped``: the test was never executed (only skipped in every run).

Pass rates and flakiness are exact ``Fraction`` values over executed runs;
skipped runs and runs where the test is absent are ignored. ``render_json``
and ``render_markdown`` emit deterministic triage reports ranked by
flakiness, then failure count, then test id.
"""

from __future__ import annotations

import json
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
NEVER_RUN = "skipped"

CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS, NEVER_RUN)

# Per-run history symbols: pass, fail, skip, absent from the run.
HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}

FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


@dataclass(frozen=True)
class TestResult:
    """Outcome of one test case in a single run."""

    __test__ = False  # Not a pytest test class despite the name.

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated outcome of one test across all runs."""

    __test__ = False

    test_id: str
    classification: str
    history: str
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction | None
    flakiness: Fraction
    duration_p95: float | None

    @property
    def executions(self) -> int:
        return self.passes + self.failures


def parse_junit_xml(xml_text: str | bytes) -> list[TestResult]:
    """Parse a JUnit XML report into per-test results, sorted by test id.

    Bytes are decoded as UTF-8. DOCTYPE/ENTITY declarations, malformed XML,
    unexpected root elements and invalid ``time`` attributes raise
    :class:`JUnitParseError`. A test case reported more than once in the same
    run (for example by a retry plugin) counts as failed if any attempt
    failed, otherwise passed if any attempt passed; its slowest duration wins.
    """
    if isinstance(xml_text, bytes):
        try:
            xml_text = xml_text.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError(f"report is not valid UTF-8: {exc}") from exc
    if not isinstance(xml_text, str):
        raise TypeError(f"xml_text must be str or bytes, not {type(xml_text).__name__}")
    if FORBIDDEN_DECLARATION_RE.search(xml_text):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, TestResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = results.get(result.test_id)
        if previous is not None:
            result = _merge_attempts(previous, result)
        results[result.test_id] = result
    return [results[test_id] for test_id in sorted(results)]


def aggregate_runs(runs: Sequence[Iterable[TestResult]]) -> list[TestStats]:
    """Aggregate chronologically ordered runs into ranked per-test statistics."""
    per_run = [{result.test_id: result for result in run} for run in runs]
    test_ids = sorted({test_id for run in per_run for test_id in run})
    stats = [
        _aggregate_test(test_id, [run.get(test_id) for run in per_run]) for test_id in test_ids
    ]
    return sorted(stats, key=_rank_key)


def analyze_reports(reports: Sequence[str | bytes]) -> list[TestStats]:
    """Parse chronologically ordered JUnit XML reports and aggregate them."""
    return aggregate_runs([parse_junit_xml(report) for report in reports])


def render_json(stats: Sequence[TestStats]) -> str:
    """Render ranked statistics as deterministic, key-sorted JSON."""
    summary = {classification: 0 for classification in CLASSIFICATIONS}
    for item in stats:
        summary[item.classification] += 1
    payload = {
        "summary": summary,
        "tests": [
            {
                "rank": rank,
                "test_id": item.test_id,
                "classification": item.classification,
                "history": item.history,
                "passes": item.passes,
                "failures": item.failures,
                "skips": item.skips,
                "executions": item.executions,
                "pass_rate": _fraction_text(item.pass_rate),
                "flakiness": _fraction_text(item.flakiness),
                "duration_p95": item.duration_p95,
            }
            for rank, item in enumerate(sorted(stats, key=_rank_key), start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(stats: Sequence[TestStats]) -> str:
    """Render ranked statistics as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flakiness | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, item in enumerate(sorted(stats, key=_rank_key), start=1):
        pass_rate = "n/a" if item.pass_rate is None else f"{float(item.pass_rate):.2%}"
        p95 = "n/a" if item.duration_p95 is None else f"{item.duration_p95:.3f}"
        lines.append(
            f"| {rank} | `{_escape_cell(item.test_id)}` | {item.classification} | {pass_rate} "
            f"| {item.failures} | {_fraction_text(item.flakiness)} | {p95} | `{item.history}` |"
        )
    return "\n".join(lines) + "\n"


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase is missing a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}::{name}" if classname else name

    raw_time = case.get("time", "0") or "0"
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not duration >= 0 or duration == float("inf"):
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")

    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestResult(test_id, outcome, duration)


def _merge_attempts(first: TestResult, second: TestResult) -> TestResult:
    priority = {FAILED: 2, PASSED: 1, SKIPPED: 0}
    outcome = max(first.outcome, second.outcome, key=priority.__getitem__)
    return TestResult(first.test_id, outcome, max(first.duration, second.duration))


def _aggregate_test(test_id: str, results: list[TestResult | None]) -> TestStats:
    executed = [result for result in results if result is not None and result.outcome != SKIPPED]
    outcomes = [result.outcome for result in executed]
    passes = outcomes.count(PASSED)
    failures = outcomes.count(FAILED)
    flips = sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after)
    return TestStats(
        test_id=test_id,
        classification=_classify(outcomes),
        history="".join(HISTORY_SYMBOLS[None if r is None else r.outcome] for r in results),
        passes=passes,
        failures=failures,
        skips=sum(1 for result in results if result is not None and result.outcome == SKIPPED),
        pass_rate=Fraction(passes, len(outcomes)) if outcomes else None,
        flakiness=Fraction(flips, len(outcomes) - 1) if len(outcomes) > 1 else Fraction(0),
        duration_p95=_p95([result.duration for result in executed]),
    )


def _classify(outcomes: list[str]) -> str:
    if not outcomes:
        return NEVER_RUN
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if PASSED not in outcomes[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` when there are no samples."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) in exact integer math
    return ordered[rank - 1]


def _rank_key(item: TestStats) -> tuple[Fraction, int, str]:
    return (-item.flakiness, -item.failures, item.test_id)


def _fraction_text(value: Fraction | None) -> str | None:
    if value is None:
        return None
    return f"{value.numerator}/{value.denominator}"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'")
