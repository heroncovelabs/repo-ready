"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML document (a ``<testsuites>`` or
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree``. Documents
containing a DOCTYPE or ENTITY declaration are rejected before parsing, and
any input that cannot be decoded or parsed raises ``JUnitParseError``: the
parser fails closed instead of guessing.

``classify_runs`` aggregates parsed results across CI runs ordered oldest to
newest. Skipped runs carry no pass/fail evidence and are excluded from pass
rates; a test that never executed is reported in ``skipped_only``. Each
executed test gets one classification:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: it passed, then failed in every later executed run
  (exactly one pass -> fail transition);
- ``flaky``: any other mix of passes and failures.

Tests are ranked by flip rate (outcome changes per consecutive executed pair),
then failure count, then test id, so ``render_json`` and ``render_markdown``
produce byte-identical output for identical input.
"""

from __future__ import annotations

import json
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

FORBIDDEN_DECLARATIONS = ("<!DOCTYPE", "<!ENTITY")
HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
# Within one run, a test reported more than once keeps its worst outcome.
OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
RATE_DIGITS = 4
DURATION_DIGITS = 6


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class TestCaseResult:
    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: tuple[str | None, ...]
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    transitions: int
    flip_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "history": format_history(self.history),
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "pass_rate": round(float(self.pass_rate), RATE_DIGITS),
            "transitions": self.transitions,
            "flip_rate": round(float(self.flip_rate), RATE_DIGITS),
            "duration_p95": round(self.duration_p95, DURATION_DIGITS),
        }


@dataclass(frozen=True)
class FlakinessReport:
    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        counts = {name: 0 for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)}
        for test in self.tests:
            counts[test.classification] += 1
        return {
            "run_count": self.run_count,
            "summary": counts,
            "tests": [test.to_dict() for test in self.tests],
            "skipped_only": list(self.skipped_only),
        }


def parse_junit_xml(source: str | bytes) -> list[TestCaseResult]:
    """Parse one JUnit XML document into per-testcase results."""
    if isinstance(source, bytes):
        try:
            text = source.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    else:
        text = source
    upper = text.upper()
    for declaration in FORBIDDEN_DECLARATIONS:
        if declaration in upper:
            raise JUnitParseError(f"{declaration} declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> TestCaseResult:
    name = case.get("name")
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname")
    test_id = f"{classname}::{name}" if classname else name
    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    raw_time = case.get("time", "0")
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not duration >= 0:  # also rejects NaN
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")
    return TestCaseResult(test_id=test_id, outcome=outcome, duration=duration)


def classify_runs(runs: Sequence[Sequence[TestCaseResult]]) -> FlakinessReport:
    """Aggregate results from CI runs ordered oldest first into a ranked report."""
    per_run: list[dict[str, TestCaseResult]] = []
    for results in runs:
        merged: dict[str, TestCaseResult] = {}
        for result in results:
            previous = merged.get(result.test_id)
            if previous is None or (
                OUTCOME_SEVERITY[result.outcome] > OUTCOME_SEVERITY[previous.outcome]
            ):
                merged[result.test_id] = result
        per_run.append(merged)

    test_ids = sorted({test_id for merged in per_run for test_id in merged})
    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        observed = [merged.get(test_id) for merged in per_run]
        flakiness = _classify_test(test_id, observed)
        if flakiness is None:
            skipped_only.append(test_id)
        else:
            tests.append(flakiness)
    tests.sort(key=lambda t: (-t.flip_rate, -t.failed, t.test_id))
    return FlakinessReport(
        run_count=len(per_run), tests=tuple(tests), skipped_only=tuple(skipped_only)
    )


def _classify_test(
    test_id: str, observed: Sequence[TestCaseResult | None]
) -> TestFlakiness | None:
    history = tuple(result.outcome if result else None for result in observed)
    executed = [result for result in observed if result and result.outcome != SKIPPED]
    if not executed:
        return None
    outcomes = [result.outcome for result in executed]
    passed = outcomes.count(PASSED)
    failed = outcomes.count(FAILED)
    transitions = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
    if failed == 0:
        classification = STABLE_PASS
    elif passed == 0:
        classification = STABLE_FAIL
    elif transitions == 1 and outcomes[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY
    flip_rate = Fraction(transitions, len(outcomes) - 1) if len(outcomes) > 1 else Fraction(0)
    return TestFlakiness(
        test_id=test_id,
        classification=classification,
        history=history,
        passed=passed,
        failed=failed,
        skipped=history.count(SKIPPED),
        pass_rate=Fraction(passed, len(outcomes)),
        transitions=transitions,
        flip_rate=flip_rate,
        duration_p95=percentile_95([result.duration for result in executed]),
    )


def percentile_95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; ``0.0`` for no values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def format_history(history: Sequence[str | None]) -> str:
    """Compact per-run history, e.g. ``PPFS-`` (``-`` = absent from that run)."""
    return "".join(HISTORY_SYMBOLS[outcome] for outcome in history)


def render_json(report: FlakinessReport) -> str:
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flip rate | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        row = test.to_dict()
        test_id = test.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {test.classification} | {row['pass_rate']:.{RATE_DIGITS}f}"
            f" | {test.failed} | {row['flip_rate']:.{RATE_DIGITS}f}"
            f" | {row['duration_p95']:.3f} | `{row['history']}` |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.skipped_only:
        lines.append("")
        lines.append("Skipped in every run: " + ", ".join(f"`{t}`" for t in report.skipped_only))
    return "\n".join(lines) + "\n"


def analyze_junit_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML documents ordered oldest first and classify their tests."""
    return classify_runs([parse_junit_xml(document) for document in documents])
