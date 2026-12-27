"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML report (a ``<testsuites>`` or a single
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree``. Payloads that
declare a DOCTYPE or ENTITY are rejected before parsing, so entity-expansion
attacks fail closed with ``JunitXmlError``.

``classify_runs`` aggregates results across CI runs ordered oldest to newest.
Skipped results are counted but do not affect the classification, which uses
only executed (passed or failed) outcomes:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run have nothing to classify and are omitted.
Pass rates are exact ``Fraction`` values and the duration p95 uses the
nearest-rank method over executed runs.

``render_json`` and ``render_markdown`` emit triage output ranked by flakiness
(the share of consecutive executed runs whose outcome changed), then failure
count, then test id, so identical input always yields identical output.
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

_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JunitXmlError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


@dataclass(frozen=True)
class TestResult:
    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestSummary:
    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float
    outcomes: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "pass_rate": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "flakiness": f"{self.flakiness.numerator}/{self.flakiness.denominator}",
            "duration_p95": self.duration_p95,
            "outcomes": list(self.outcomes),
        }


def parse_junit_xml(payload: str | bytes) -> list[TestResult]:
    """Return the test results of one JUnit XML report in document order."""
    if isinstance(payload, bytes):
        try:
            payload = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JunitXmlError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECLARATION.search(payload):
        raise JunitXmlError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise JunitXmlError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JunitXmlError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name")
    if not name:
        raise JunitXmlError("testcase is missing a name")
    classname = case.get("classname")
    test_id = f"{classname}::{name}" if classname else name
    try:
        duration = float(case.get("time") or 0.0)
    except ValueError as exc:
        raise JunitXmlError(f"invalid time for {test_id!r}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JunitXmlError(f"invalid time for {test_id!r}")
    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestResult(test_id=test_id, outcome=outcome, duration=duration)


def classify_runs(runs: Sequence[Iterable[TestResult]]) -> list[TestSummary]:
    """Classify every test across ``runs`` (oldest first), ranked for triage."""
    history: dict[str, list[TestResult]] = {}
    for run in runs:
        for result in run:
            history.setdefault(result.test_id, []).append(result)
    summaries = [
        summary
        for test_id, results in history.items()
        if (summary := _summarize(test_id, results)) is not None
    ]
    return sorted(summaries, key=lambda s: (-s.flakiness, -s.failures, s.test_id))


def analyze_junit_runs(payloads: Sequence[str | bytes]) -> list[TestSummary]:
    """Parse one JUnit XML report per CI run (oldest first) and classify them."""
    return classify_runs([parse_junit_xml(payload) for payload in payloads])


def _summarize(test_id: str, results: list[TestResult]) -> TestSummary | None:
    executed = [r for r in results if r.outcome != SKIPPED]
    if not executed:
        return None
    outcomes = tuple(r.outcome for r in executed)
    passes = outcomes.count(PASSED)
    failures = len(outcomes) - passes
    transitions = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
    flakiness = Fraction(transitions, len(outcomes) - 1) if len(outcomes) > 1 else Fraction(0)
    return TestSummary(
        test_id=test_id,
        classification=_classify(outcomes, transitions),
        passes=passes,
        failures=failures,
        skips=len(results) - len(executed),
        pass_rate=Fraction(passes, len(outcomes)),
        flakiness=flakiness,
        duration_p95=_p95([r.duration for r in executed]),
        outcomes=outcomes,
    )


def _classify(outcomes: tuple[str, ...], transitions: int) -> str:
    if transitions == 0:
        return STABLE_PASS if outcomes[0] == PASSED else STABLE_FAIL
    if transitions == 1 and outcomes[0] == PASSED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def render_json(summaries: Iterable[TestSummary]) -> str:
    return json.dumps([s.to_dict() for s in summaries], indent=2, sort_keys=True) + "\n"


def render_markdown(summaries: Iterable[TestSummary]) -> str:
    lines = [
        "| Test | Classification | Pass rate | Flakiness | Failures | Skips | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in summaries:
        test_id = s.test_id.replace("|", "\\|")
        lines.append(
            f"| {test_id} | {s.classification} | {float(s.pass_rate):.2%} "
            f"| {float(s.flakiness):.2f} | {s.failures} | {s.skips} | {s.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
