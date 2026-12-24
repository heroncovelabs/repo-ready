"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML report (``<testsuites>`` or a bare
``<testsuite>``) with the stdlib ``xml.etree.ElementTree`` parser. Payloads that
declare a DOCTYPE or ENTITY are rejected before parsing, so entity-expansion
attacks fail closed instead of being partially processed.

``classify_runs`` aggregates per-run results, given oldest run first, and
assigns each test one classification based on its executed (non-skipped)
outcomes in run order:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures, i.e. the
  test broke once and has stayed broken;
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run carry no signal and are left out. Pass
rates are exact fractions and the duration p95 uses the nearest-rank method,
so it is always one of the observed durations.

``to_json`` and ``to_markdown`` render the stats ranked by flakiness (number of
pass/fail flips), then failure count, then test id, so output is deterministic.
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

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

# When a test id appears several times in one run, the worst outcome wins.
_OUTCOME_SEVERITY = {SKIP: 0, PASS: 1, FAIL: 2}
_UNSAFE_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class UnsafeXMLError(ValueError):
    """Raised when a report declares a DOCTYPE or ENTITY."""


class _NoDoctypeTreeBuilder(ET.TreeBuilder):
    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise UnsafeXMLError("JUnit XML must not declare a DOCTYPE or ENTITY")


@dataclass(frozen=True)
class TestResult:
    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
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
            "pass_rate": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "duration_p95": self.duration_p95,
        }


def parse_junit_xml(text: str | bytes) -> list[TestResult]:
    """Parse one JUnit XML report into test results in document order."""
    probe = text.decode("utf-8", errors="replace") if isinstance(text, bytes) else text
    if _UNSAFE_DECLARATION.search(probe):
        raise UnsafeXMLError("JUnit XML must not declare a DOCTYPE or ENTITY")
    # The text probe misses non-ASCII-compatible encodings such as UTF-16, so the
    # parser itself also refuses any DOCTYPE before its internal subset is read.
    parser = ET.XMLParser(target=_NoDoctypeTreeBuilder())
    try:
        parser.feed(text)
        root = parser.close()
    except ET.ParseError as exc:
        raise ValueError(f"invalid JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise ValueError(f"unexpected JUnit root element: <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name", "")
    classname = case.get("classname", "")
    test_id = f"{classname}::{name}" if classname else name
    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAIL
    elif case.find("skipped") is not None:
        outcome = SKIP
    else:
        outcome = PASS
    try:
        duration = max(float(case.get("time", "0")), 0.0)
    except ValueError:
        duration = 0.0
    if not math.isfinite(duration):
        duration = 0.0
    return TestResult(test_id=test_id, outcome=outcome, duration=duration)


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> list[TestStats]:
    """Classify every executed test across runs given oldest first."""
    history: dict[str, list[TestResult]] = {}
    for run in runs:
        merged: dict[str, TestResult] = {}
        for result in run:
            previous = merged.get(result.test_id)
            if (
                previous is None
                or _OUTCOME_SEVERITY[result.outcome] > _OUTCOME_SEVERITY[previous.outcome]
            ):
                merged[result.test_id] = result
        for test_id, result in merged.items():
            history.setdefault(test_id, []).append(result)

    stats = [_summarise(test_id, results) for test_id, results in history.items()]
    return rank([s for s in stats if s is not None])


def _summarise(test_id: str, results: list[TestResult]) -> TestStats | None:
    executed = [r for r in results if r.outcome != SKIP]
    if not executed:
        return None
    outcomes = tuple(r.outcome for r in executed)
    passes = outcomes.count(PASS)
    failures = outcomes.count(FAIL)
    flips = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
    return TestStats(
        test_id=test_id,
        classification=_classify(outcomes, flips),
        outcomes=outcomes,
        passes=passes,
        failures=failures,
        skips=len(results) - len(executed),
        flips=flips,
        pass_rate=Fraction(passes, len(executed)),
        duration_p95=_p95([r.duration for r in executed]),
    )


def _classify(outcomes: tuple[str, ...], flips: int) -> str:
    if flips == 0:
        return STABLE_PASS if outcomes[0] == PASS else STABLE_FAIL
    if flips == 1 and outcomes[-1] == FAIL:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def rank(stats: Sequence[TestStats]) -> list[TestStats]:
    """Order by flips, then failures (both descending), then test id."""
    return sorted(stats, key=lambda s: (-s.flips, -s.failures, s.test_id))


def to_json(stats: Sequence[TestStats]) -> str:
    ranked = rank(stats)
    summary = {name: 0 for name in CLASSIFICATIONS}
    for item in ranked:
        summary[item.classification] += 1
    payload = {"summary": summary, "tests": [s.to_dict() for s in ranked]}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def to_markdown(stats: Sequence[TestStats]) -> str:
    lines = [
        "| Rank | Test | Classification | Flips | Failures | Pass rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for index, item in enumerate(rank(stats), start=1):
        rate = item.pass_rate
        lines.append(
            f"| {index} | `{_escape_cell(item.test_id)}` | {item.classification} "
            f"| {item.flips} | {item.failures} "
            f"| {rate.numerator}/{rate.denominator} ({float(rate) * 100:.2f}%) "
            f"| {item.duration_p95:.3f} |"
        )
    if len(lines) == 2:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    return "\n".join(lines) + "\n"


def _escape_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("`", "'").replace("\n", " ")
