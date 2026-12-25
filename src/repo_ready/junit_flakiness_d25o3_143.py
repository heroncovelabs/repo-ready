"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` turns one JUnit XML report (``<testsuites>`` or a bare
``<testsuite>``) into a mapping of test id to ``CaseResult``. Documents carrying a
DOCTYPE or ENTITY declaration are rejected before parsing, and so is anything
that is not valid UTF-8, so entity-expansion payloads never reach the parser.

``classify_runs`` aggregates reports from ordered CI runs (oldest first). Only
executed runs (passed or failed) count; skipped or absent runs are ignored:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures;
- ``skipped``: the test never executed.

Pass rates are exact ``Fraction`` values and the duration p95 uses the
nearest-rank method. Summaries are ranked by outcome flips (flakiness), then
failure count, then test id, and rendered as sorted JSON or a Markdown table.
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
SKIPPED_OUTCOME = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
SKIPPED = "skipped"

# Higher wins when the same test id appears more than once in a single report.
_OUTCOME_SEVERITY = {SKIPPED_OUTCOME: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED_OUTCOME: "S", None: "-"}
_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit report is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """Outcome of one test case in one CI run."""

    outcome: str
    duration: float


@dataclass(frozen=True)
class CaseSummary:
    """Aggregated outcome of one test across ordered CI runs."""

    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction | None
    duration_p95: float
    history: str

    def to_dict(self) -> dict[str, object]:
        rate = self.pass_rate
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "flips": self.flips,
            "pass_rate": None if rate is None else f"{rate.numerator}/{rate.denominator}",
            "duration_p95": self.duration_p95,
            "history": self.history,
        }


def parse_junit_xml(document: str | bytes) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into ``{test_id: CaseResult}``."""
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit report must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECLARATION.search(document):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError(f"invalid XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        name = case.get("name")
        if not name:
            raise JUnitParseError("testcase without a name")
        classname = case.get("classname", "")
        test_id = f"{classname}::{name}" if classname else name
        run = CaseResult(_case_outcome(case), _case_duration(case, test_id))
        previous = results.get(test_id)
        if previous is None or _OUTCOME_SEVERITY[run.outcome] > _OUTCOME_SEVERITY[previous.outcome]:
            results[test_id] = run
    return results


def _case_outcome(case: ET.Element) -> str:
    if case.find("failure") is not None or case.find("error") is not None:
        return FAILED
    if case.find("skipped") is not None:
        return SKIPPED_OUTCOME
    return PASSED


def _case_duration(case: ET.Element, test_id: str) -> float:
    raw = case.get("time", "0")
    try:
        duration = float(raw)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}")
    return duration


def classify_runs(runs: Sequence[Mapping[str, CaseResult]]) -> list[CaseSummary]:
    """Aggregate ordered runs (oldest first) into ranked per-test summaries."""
    test_ids = sorted({test_id for run in runs for test_id in run})
    summaries = [_summarize(test_id, [run.get(test_id) for run in runs]) for test_id in test_ids]
    return sorted(summaries, key=lambda s: (-s.flips, -s.failures, s.test_id))


def _summarize(test_id: str, history: list[CaseResult | None]) -> CaseSummary:
    executed = [run for run in history if run is not None and run.outcome != SKIPPED_OUTCOME]
    outcomes = [run.outcome for run in executed]
    passes = outcomes.count(PASSED)
    failures = outcomes.count(FAILED)
    return CaseSummary(
        test_id=test_id,
        classification=_classify(outcomes),
        passes=passes,
        failures=failures,
        skips=sum(1 for run in history if run is not None and run.outcome == SKIPPED_OUTCOME),
        flips=sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after),
        pass_rate=Fraction(passes, len(outcomes)) if outcomes else None,
        duration_p95=_p95([run.duration for run in executed]),
        history="".join(_HISTORY_SYMBOLS[None if run is None else run.outcome] for run in history),
    )


def _classify(outcomes: list[str]) -> str:
    if not outcomes:
        return SKIPPED
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if first_failure > 0 and PASSED not in outcomes[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile, rounded to milliseconds."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = math.ceil(0.95 * len(ordered))
    return round(ordered[rank - 1], 3)


def render_json(summaries: Sequence[CaseSummary]) -> str:
    """Render summaries as deterministic JSON in ranked order."""
    return json.dumps([summary.to_dict() for summary in summaries], indent=2, sort_keys=True) + "\n"


def render_markdown(summaries: Sequence[CaseSummary]) -> str:
    """Render summaries as a Markdown triage table in ranked order."""
    if not summaries:
        return "No tests found.\n"
    lines = [
        "| Test | Classification | Flips | Failures | Pass rate | p95 (s) | History |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for summary in summaries:
        rate = summary.to_dict()["pass_rate"] or "n/a"
        test_id = summary.test_id.replace("|", "\\|")
        lines.append(
            f"| {test_id} | {summary.classification} | {summary.flips} | {summary.failures}"
            f" | {rate} | {summary.duration_p95:.3f} | {summary.history} |"
        )
    return "\n".join(lines) + "\n"
