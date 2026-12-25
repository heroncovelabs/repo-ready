"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_run`` reads one JUnit XML report (a ``<testsuites>`` or a single
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree`` parser. Reports
carrying a DOCTYPE or ENTITY declaration are rejected before parsing, so
entity-expansion payloads never reach the parser (fail-closed).

``classify_runs`` aggregates the parsed runs, ordered oldest first, into one
``TestSummary`` per test id. Skipped runs are ignored when classifying; the
remaining executed outcomes decide the status:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures, i.e. the
  single outcome change is pass -> fail and the latest run failed;
- ``flaky``: any other mix of passes and failures;
- ``skipped``: the test never executed, so it has no pass rate.

Pass rates and flip rates are computed with ``fractions.Fraction`` and only
rounded when emitted. The duration p95 uses the nearest-rank method over the
executed runs. ``render_json`` and ``render_markdown`` rank tests by flip rate,
then failure count, then test id, so identical input yields identical output.
"""

from __future__ import annotations

import json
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
NEVER_RUN = "skipped"

STATUSES = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS, NEVER_RUN)
RATE_DIGITS = 4

_HISTORY_CODES = {PASSED: "P", FAILED: "F", SKIPPED: "S"}
# When a test id repeats within one run, the most severe outcome is kept.
_OUTCOME_PRIORITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit report is unsafe or malformed."""


@dataclass(frozen=True)
class TestResult:
    """Outcome of one test case in one CI run."""

    __test__ = False

    test_id: str
    outcome: str
    duration: float | None


@dataclass(frozen=True)
class TestSummary:
    """Aggregated outcome of one test across all CI runs."""

    __test__ = False

    test_id: str
    status: str
    history: str
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction | None
    flip_rate: Fraction
    duration_p95: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "status": self.status,
            "history": self.history,
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "pass_rate": _rounded(self.pass_rate),
            "flip_rate": _rounded(self.flip_rate),
            "duration_p95": self.duration_p95,
        }


def parse_junit_run(xml_text: str) -> dict[str, TestResult]:
    """Parse one JUnit XML report into results keyed by test id."""
    if _FORBIDDEN_DECLARATION.search(xml_text):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, TestResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = results.get(result.test_id)
        if previous is None or (
            _OUTCOME_PRIORITY[result.outcome] >= _OUTCOME_PRIORITY[previous.outcome]
        ):
            results[result.test_id] = result
    return results


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}::{name}" if classname else name

    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestResult(test_id, outcome, _parse_duration(case.get("time"), test_id))


def _parse_duration(raw: str | None, test_id: str) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        duration = float(raw)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}") from exc
    if not duration >= 0 or duration == float("inf"):
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}")
    return duration


def classify_runs(runs: Sequence[dict[str, TestResult]]) -> list[TestSummary]:
    """Classify every test seen in ``runs`` (oldest first), ranked for triage."""
    test_ids = sorted({test_id for run in runs for test_id in run})
    summaries = [_summarize(test_id, runs) for test_id in test_ids]
    return sorted(summaries, key=_rank_key)


def analyze_junit_runs(xml_reports: Sequence[str]) -> list[TestSummary]:
    """Parse ordered JUnit XML reports and classify their tests."""
    return classify_runs([parse_junit_run(report) for report in xml_reports])


def _summarize(test_id: str, runs: Sequence[dict[str, TestResult]]) -> TestSummary:
    present = [run[test_id] for run in runs if test_id in run]
    history = "".join(
        _HISTORY_CODES[run[test_id].outcome] if test_id in run else "-" for run in runs
    )
    executed = [result for result in present if result.outcome != SKIPPED]
    outcomes = [result.outcome for result in executed]
    passes = outcomes.count(PASSED)
    failures = outcomes.count(FAILED)
    flips = sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after)
    durations = [r.duration for r in executed if r.duration is not None]

    return TestSummary(
        test_id=test_id,
        status=_status(outcomes, flips),
        history=history,
        passes=passes,
        failures=failures,
        skips=len(present) - len(executed),
        pass_rate=Fraction(passes, len(outcomes)) if outcomes else None,
        flip_rate=Fraction(flips, len(outcomes) - 1) if len(outcomes) > 1 else Fraction(0),
        duration_p95=_p95(durations),
    )


def _status(outcomes: list[str], flips: int) -> str:
    if not outcomes:
        return NEVER_RUN
    if flips == 0:
        return STABLE_PASS if outcomes[0] == PASSED else STABLE_FAIL
    if flips == 1 and outcomes[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float | None:
    """Nearest-rank 95th percentile."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def _rank_key(summary: TestSummary) -> tuple[Fraction, int, str]:
    return (-summary.flip_rate, -summary.failures, summary.test_id)


def _rounded(value: Fraction | None) -> float | None:
    return None if value is None else float(round(value, RATE_DIGITS))


def render_json(summaries: Sequence[TestSummary]) -> str:
    """Render the triage report as deterministic, key-sorted JSON."""
    ranked = sorted(summaries, key=_rank_key)
    counts = {status: 0 for status in STATUSES}
    for summary in ranked:
        counts[summary.status] += 1
    payload = {"counts": counts, "tests": [summary.to_dict() for summary in ranked]}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(summaries: Sequence[TestSummary]) -> str:
    """Render the triage report as a Markdown table."""
    lines = [
        "| Rank | Test | Status | History | Pass rate | Flip rate | Failures | p95 (s) |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, summary in enumerate(sorted(summaries, key=_rank_key), start=1):
        pass_rate = _rounded(summary.pass_rate)
        lines.append(
            f"| {rank} | {_escape_cell(summary.test_id)} | {summary.status} "
            f"| `{summary.history}` "
            f"| {'n/a' if pass_rate is None else f'{pass_rate:.{RATE_DIGITS}f}'} "
            f"| {_rounded(summary.flip_rate):.{RATE_DIGITS}f} | {summary.failures} "
            f"| {'n/a' if summary.duration_p95 is None else f'{summary.duration_p95:.3f}'} |"
        )
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
