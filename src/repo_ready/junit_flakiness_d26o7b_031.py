"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML report (a ``<testsuites>`` or a bare
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree``. Documents
containing a DOCTYPE or ENTITY declaration are rejected before parsing, so
entity-expansion payloads never reach the parser.

``aggregate_runs`` takes the parsed runs in CI order (oldest first) and
classifies every test from its executed (non-skipped) outcomes:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

Runs where a test was skipped or absent are ignored for classification;
tests that never executed are listed separately as ``skipped_only``. Pass
rates are exact fractions and duration p95 uses the nearest-rank method.

``render_json`` and ``render_markdown`` emit the triage table ranked by flip
rate (outcome changes between consecutive executed runs), then failure count,
then test id, so the output is byte-for-byte reproducible.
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

_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# When a test appears more than once in a run (e.g. reruns), the worst wins.
_OUTCOME_PRIORITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit document is malformed or unsafe to parse."""


@dataclass(frozen=True)
class TestCaseResult:
    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestSummary:
    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    flips: int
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
            "flips": self.flips,
            "pass_rate": _fraction_text(self.pass_rate),
            "flip_rate": _fraction_text(self.flip_rate),
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    run_count: int
    tests: tuple[TestSummary, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        counts = {
            name: sum(1 for test in self.tests if test.classification == name)
            for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
        }
        return {
            "run_count": self.run_count,
            "counts": counts,
            "tests": [test.to_dict() for test in self.tests],
            "skipped_only": list(self.skipped_only),
        }


def parse_junit_xml(document: str | bytes) -> list[TestCaseResult]:
    """Parse one JUnit report into per-test results sorted by test id."""
    text = document.decode("utf-8", errors="replace") if isinstance(document, bytes) else document
    if _FORBIDDEN_DECLARATION.search(text):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    # The text check above can miss non-UTF-8 encodings (e.g. UTF-16 bytes),
    # so the parser target also refuses any DOCTYPE (ENTITY declarations can
    # only appear inside one).
    parser = ET.XMLParser(target=_NoDoctypeTreeBuilder())
    try:
        parser.feed(document)
        root = parser.close()
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, TestCaseResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = results.get(result.test_id)
        if previous is None or (
            _OUTCOME_PRIORITY[result.outcome] > _OUTCOME_PRIORITY[previous.outcome]
        ):
            results[result.test_id] = result
    return [results[test_id] for test_id in sorted(results)]


def aggregate_runs(runs: Sequence[Sequence[TestCaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs, given oldest first, into a ranked report."""
    history: dict[str, list[TestCaseResult]] = {}
    for run in runs:
        for result in run:
            history.setdefault(result.test_id, []).append(result)

    summaries: list[TestSummary] = []
    skipped_only: list[str] = []
    for test_id in sorted(history):
        summary = _summarize(test_id, history[test_id])
        if summary is None:
            skipped_only.append(test_id)
        else:
            summaries.append(summary)
    summaries.sort(key=lambda s: (-s.flip_rate, -s.failures, s.test_id))
    return FlakinessReport(
        run_count=len(runs), tests=tuple(summaries), skipped_only=tuple(skipped_only)
    )


def analyze_junit_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit documents given in CI order and aggregate them."""
    return aggregate_runs([parse_junit_xml(document) for document in documents])


def render_json(report: FlakinessReport) -> str:
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    lines = [f"## Flaky test triage ({report.run_count} runs)", ""]
    if not report.tests:
        lines.append("No executed tests found.")
    else:
        lines.append("| Rank | Test | Status | Pass rate | Failures | Flips | p95 (s) |")
        lines.append("| ---: | --- | --- | ---: | ---: | ---: | ---: |")
        for rank, test in enumerate(report.tests, start=1):
            lines.append(
                f"| {rank} | `{_escape_cell(test.test_id)}` | {test.classification} "
                f"| {test.passes}/{test.passes + test.failures} | {test.failures} "
                f"| {test.flips} | {test.duration_p95:.3f} |"
            )
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"


def duration_p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; 0.0 for an empty sequence."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without float rounding
    return ordered[rank - 1]


class _NoDoctypeTreeBuilder(ET.TreeBuilder):
    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")


def _parse_testcase(case: ET.Element) -> TestCaseResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}::{name}" if classname else name

    raw_time = case.get("time", "0").strip() or "0"
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")

    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestCaseResult(test_id=test_id, outcome=outcome, duration=duration)


def _summarize(test_id: str, results: list[TestCaseResult]) -> TestSummary | None:
    executed = [result for result in results if result.outcome != SKIPPED]
    if not executed:
        return None
    outcomes = tuple(result.outcome for result in executed)
    passes = outcomes.count(PASSED)
    failures = outcomes.count(FAILED)
    flips = sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after)
    return TestSummary(
        test_id=test_id,
        classification=_classify(outcomes, flips),
        outcomes=outcomes,
        passes=passes,
        failures=failures,
        skips=len(results) - len(executed),
        flips=flips,
        pass_rate=Fraction(passes, len(outcomes)),
        flip_rate=Fraction(flips, len(outcomes) - 1) if len(outcomes) > 1 else Fraction(0),
        duration_p95=duration_p95([result.duration for result in executed]),
    )


def _classify(outcomes: tuple[str, ...], flips: int) -> str:
    if flips == 0:
        return STABLE_PASS if outcomes[0] == PASSED else STABLE_FAIL
    if flips == 1 and outcomes[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'")
