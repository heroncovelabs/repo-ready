"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` turns one JUnit XML report (a ``<testsuites>`` or a single
``<testsuite>`` root) into per-test results using the stdlib ElementTree.
Documents that carry a DOCTYPE or ENTITY declaration are rejected before
parsing, so entity-expansion and external-entity payloads fail closed.

``analyze_runs`` aggregates results from CI runs ordered oldest to newest and
classifies every test that executed at least once:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures, ending
  with the latest executed run;
- ``flaky``: any other mix of passes and failures.

Skipped runs are counted but do not affect the classification, pass rate or
duration p95. Tests skipped in every run are listed separately.

``to_json`` and ``to_markdown`` render the report deterministically, ranked by
flakiness (outcome flips), then failure count, then test id.
"""

from __future__ import annotations

import json
import math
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
STATUSES = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

FORBIDDEN_MARKUP = ("<!doctype", "<!entity")
ROOT_TAGS = ("testsuites", "testsuite")
# Within one run a repeated test id keeps its worst outcome.
OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is malformed or unsafe."""


@dataclass(frozen=True)
class TestResult:
    """Outcome of one test case in one run."""

    __test__ = False  # Not a pytest test class.

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # Not a pytest test class.

    test_id: str
    status: str
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "status": self.status,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "flips": self.flips,
            "pass_rate": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test statistics plus tests that never executed."""

    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]

    def summary(self) -> dict[str, int]:
        counts = {status: 0 for status in STATUSES}
        for stats in self.tests:
            counts[stats.status] += 1
        return counts


def parse_junit_xml(document: str | bytes) -> list[TestResult]:
    """Parse one JUnit XML report into results sorted by test id.

    ``bytes`` must be UTF-8. DOCTYPE/ENTITY declarations, malformed XML and
    unexpected root elements raise :class:`JUnitParseError`.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    if not isinstance(document, str):
        raise TypeError(f"document must be str or bytes, not {type(document).__name__}")

    lowered = document.lower()
    for marker in FORBIDDEN_MARKUP:
        if marker in lowered:
            raise JUnitParseError(f"refusing JUnit XML containing {marker.upper()!r}")

    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ROOT_TAGS:
        raise JUnitParseError(f"unexpected JUnit root element {root.tag!r}")

    results: dict[str, TestResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = results.get(result.test_id)
        if previous is None or OUTCOME_SEVERITY[result.outcome] > OUTCOME_SEVERITY[previous.outcome]:
            results[result.test_id] = result
    return [results[test_id] for test_id in sorted(results)]


def analyze_runs(runs: Sequence[Iterable[TestResult]]) -> FlakinessReport:
    """Aggregate results from runs ordered oldest to newest."""
    history: dict[str, list[TestResult]] = {}
    for run in runs:
        for result in run:
            history.setdefault(result.test_id, []).append(result)

    tests: list[TestStats] = []
    skipped_only: list[str] = []
    for test_id, results in history.items():
        executed = [result for result in results if result.outcome != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        outcomes = [result.outcome for result in executed]
        passed = outcomes.count(PASSED)
        tests.append(
            TestStats(
                test_id=test_id,
                status=_classify(outcomes),
                passed=passed,
                failed=len(outcomes) - passed,
                skipped=len(results) - len(executed),
                flips=sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b),
                pass_rate=Fraction(passed, len(outcomes)),
                duration_p95=_p95([result.duration for result in executed]),
            )
        )
    tests.sort(key=lambda stats: (-stats.flips, -stats.failed, stats.test_id))
    return FlakinessReport(tests=tuple(tests), skipped_only=tuple(sorted(skipped_only)))


def to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "summary": report.summary(),
        "tests": [stats.to_dict() for stats in report.tests],
        "skipped_only": list(report.skipped_only),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def to_markdown(report: FlakinessReport) -> str:
    """Render the report as a ranked Markdown triage table."""
    lines = [
        "| Rank | Test | Status | Pass rate | Passed | Failed | Skipped | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(stats.test_id)} | {stats.status}"
            f" | {float(stats.pass_rate) * 100:.1f}% | {stats.passed} | {stats.failed}"
            f" | {stats.skipped} | {stats.flips} | {stats.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("")
        lines.append("_No executed tests._")
    if report.skipped_only:
        lines.append("")
        lines.append("Skipped in every run: " + ", ".join(f"`{t}`" for t in report.skipped_only))
    return "\n".join(lines) + "\n"


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name", "").strip()
    classname = case.get("classname", "").strip()
    test_id = f"{classname}::{name}" if classname else name
    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestResult(test_id=test_id, outcome=outcome, duration=_parse_duration(case.get("time")))


def _parse_duration(raw: str | None) -> float:
    """Return a non-negative finite duration, defaulting to 0.0."""
    try:
        value = float(raw) if raw is not None else 0.0
    except ValueError:
        return 0.0
    return value if math.isfinite(value) and value >= 0 else 0.0


def _classify(outcomes: Sequence[str]) -> str:
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if first_failure > 0 and PASSED not in outcomes[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile."""
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")
