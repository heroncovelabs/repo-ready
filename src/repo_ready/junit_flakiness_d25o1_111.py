"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit report (a ``<testsuites>`` or a single
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree``. Documents that
contain a DOCTYPE or ENTITY declaration are rejected before parsing, so entity
expansion attacks never reach the parser; this is deliberately fail-closed and
also rejects such text inside comments or CDATA sections.

``aggregate_runs`` combines reports from CI runs ordered oldest to newest.
Skipped outcomes are counted but ignored for classification and pass rates:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures, i.e. the
  test broke once and has stayed broken;
- ``flaky``: any other mix of passes and failures;
- ``skipped``: the test never executed, so it cannot be classified.

``to_json`` and ``to_markdown`` render the aggregate as a triage table ranked
by flakiness score (outcome flips per consecutive executed pair), then by
failure count, then by test id, so output is byte-for-byte reproducible.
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
NEVER_RUN = "skipped"

# Worst outcome wins when a test id appears more than once in a single run.
OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}

FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit report is malformed or unsafe to parse."""


@dataclass(frozen=True)
class TestResult:
    """Outcome of one test case in one CI run."""

    __test__ = False  # Not a pytest test class despite the name.

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated history of one test across ordered CI runs."""

    __test__ = False

    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction | None
    flakiness: Fraction
    duration_p95: float | None

    @property
    def executed(self) -> int:
        return self.passed + self.failed

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "outcomes": list(self.outcomes),
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "executed": self.executed,
            "flips": self.flips,
            "pass_rate": _fraction_str(self.pass_rate),
            "flakiness": _fraction_str(self.flakiness),
            "duration_p95": self.duration_p95,
        }


def parse_junit_xml(xml_text: str | bytes) -> list[TestResult]:
    """Parse one JUnit report into test results sorted by test id.

    ``bytes`` must be UTF-8. Raises ``JUnitParseError`` for DOCTYPE/ENTITY
    declarations, malformed XML, an unexpected root element or an invalid
    ``time`` attribute. An empty suite yields an empty list.
    """
    if isinstance(xml_text, bytes):
        try:
            xml_text = xml_text.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit report bytes must be UTF-8") from exc
    if not isinstance(xml_text, str):
        raise TypeError(f"xml_text must be str or bytes, not {type(xml_text).__name__}")
    if FORBIDDEN_DECLARATION_RE.search(xml_text):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")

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
        if previous is None or OUTCOME_SEVERITY[result.outcome] > OUTCOME_SEVERITY[previous.outcome]:
            results[result.test_id] = result
    return [results[test_id] for test_id in sorted(results)]


def aggregate_runs(runs: Sequence[Iterable[TestResult]]) -> list[TestStats]:
    """Aggregate per-run results (ordered oldest first) into ranked stats."""
    history: dict[str, list[TestResult]] = {}
    for run in runs:
        for result in run:
            history.setdefault(result.test_id, []).append(result)
    stats = [_summarise(test_id, results) for test_id, results in history.items()]
    return sorted(stats, key=lambda s: (-s.flakiness, -s.failed, s.test_id))


def to_json(stats: Sequence[TestStats]) -> str:
    """Render stats as deterministic JSON with a per-classification summary."""
    summary = {
        name: sum(1 for s in stats if s.classification == name)
        for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED, NEVER_RUN)
    }
    payload = {"summary": summary, "tests": [s.to_dict() for s in stats]}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def to_markdown(stats: Sequence[TestStats]) -> str:
    """Render stats as a Markdown triage table in ranking order."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, s in enumerate(stats, start=1):
        pass_rate = "n/a" if s.pass_rate is None else f"{float(s.pass_rate) * 100:.1f}%"
        p95 = "n/a" if s.duration_p95 is None else f"{s.duration_p95:.3f}"
        test_id = s.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {s.classification} | {pass_rate} | {s.passed} "
            f"| {s.failed} | {s.skipped} | {s.flips} | {p95} |"
        )
    if not stats:
        lines.append("| - | _no tests recorded_ | - | - | - | - | - | - | - |")
    return "\n".join(lines) + "\n"


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase is missing a name attribute")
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
    return TestResult(test_id, outcome, duration)


def _summarise(test_id: str, results: list[TestResult]) -> TestStats:
    outcomes = tuple(r.outcome for r in results)
    executed = [o for o in outcomes if o != SKIPPED]
    passed = executed.count(PASSED)
    failed = executed.count(FAILED)
    flips = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
    durations = [r.duration for r in results if r.outcome != SKIPPED]
    return TestStats(
        test_id=test_id,
        classification=_classify(executed, flips),
        outcomes=outcomes,
        passed=passed,
        failed=failed,
        skipped=len(outcomes) - len(executed),
        flips=flips,
        pass_rate=Fraction(passed, len(executed)) if executed else None,
        flakiness=Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0),
        duration_p95=_p95(durations),
    )


def _classify(executed: list[str], flips: int) -> str:
    if not executed:
        return NEVER_RUN
    if flips == 0:
        return STABLE_PASS if executed[0] == PASSED else STABLE_FAIL
    if flips == 1 and executed[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float | None:
    """Nearest-rank 95th percentile."""
    if not durations:
        return None
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _fraction_str(value: Fraction | None) -> str | None:
    return None if value is None else f"{value.numerator}/{value.denominator}"
