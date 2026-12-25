"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML report (a ``<testsuites>`` or a single
``<testsuite>`` root) with :mod:`xml.etree.ElementTree`. Payloads containing a
``DOCTYPE`` or ``ENTITY`` declaration are rejected before parsing, so entity
expansion attacks never reach the parser; bytes that are not UTF-8 are
rejected too, because the declaration check could not be trusted on them.

``classify_runs`` aggregates the parsed reports of ordered CI runs (oldest
first) and assigns each test one status over its executed (non-skipped)
outcomes:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run have no executed outcome; they are listed
separately in :attr:`FlakinessReport.skipped_only`. Pass rates and flakiness
(outcome flips per consecutive executed pair) are exact fractions, and
``duration_p95`` uses the nearest-rank percentile of executed durations.

``render_json`` and ``render_markdown`` emit byte-for-byte deterministic
triage output ranked by flakiness, then failure count, then test id.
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

# Within one run a test id may appear several times (e.g. reruns); the
# outcome with the highest precedence wins.
_OUTCOME_PRECEDENCE = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_UNSAFE_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = ("testsuites", "testsuite")


class JUnitParseError(ValueError):
    """Raised when a JUnit report is malformed or unsafe to parse."""


@dataclass(frozen=True)
class TestCaseResult:
    """Outcome of one ``<testcase>`` in a single run."""

    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across ordered runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    status: str
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float
    history: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready mapping; fractions are rendered as ``"n/d"``."""
        return {
            "test_id": self.test_id,
            "status": self.status,
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "flips": self.flips,
            "pass_rate": _fraction_text(self.pass_rate),
            "flakiness": _fraction_text(self.flakiness),
            "duration_p95": self.duration_p95,
            "history": list(self.history),
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of every executed test plus never-run tests."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(payload: str | bytes) -> list[TestCaseResult]:
    """Parse one JUnit XML report into per-test results sorted by test id.

    Raises :class:`JUnitParseError` for DOCTYPE/ENTITY declarations, non-UTF-8
    bytes, malformed XML, an unexpected root element, or invalid durations.
    """
    if isinstance(payload, bytes):
        try:
            payload = payload.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit report is not valid UTF-8") from exc
    if not isinstance(payload, str):
        raise TypeError(f"payload must be str or bytes, not {type(payload).__name__}")
    if _UNSAFE_DECLARATION_RE.search(payload):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in _ROOT_TAGS:
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, TestCaseResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = results.get(result.test_id)
        if previous is None:
            results[result.test_id] = result
            continue
        outcome = max(previous.outcome, result.outcome, key=_OUTCOME_PRECEDENCE.__getitem__)
        duration = max(previous.duration, result.duration)
        results[result.test_id] = TestCaseResult(result.test_id, outcome, duration)
    return [results[test_id] for test_id in sorted(results)]


def classify_runs(runs: Sequence[Iterable[TestCaseResult]]) -> FlakinessReport:
    """Classify tests across ``runs``, ordered from oldest to newest."""
    outcomes: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for run_index, run in enumerate(runs):
        for result in run:
            history = outcomes.setdefault(result.test_id, [])
            # Pad runs where the test was absent so history stays run-aligned.
            history.extend(["absent"] * (run_index - len(history)))
            if len(history) > run_index:
                raise ValueError(f"duplicate test id {result.test_id!r} in run {run_index}")
            history.append(result.outcome)
            if result.outcome != SKIPPED:
                durations.setdefault(result.test_id, []).append(result.duration)

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for test_id in sorted(outcomes):
        history = outcomes[test_id]
        history.extend(["absent"] * (len(runs) - len(history)))
        executed = [outcome for outcome in history if outcome in (PASSED, FAILED)]
        if not executed:
            skipped_only.append(test_id)
            continue
        tests.append(_summarise(test_id, history, executed, durations[test_id]))

    tests.sort(key=lambda t: (-t.flakiness, -t.failures, t.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(skipped_only))


def render_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic, key-sorted JSON."""
    document = {
        "run_count": report.run_count,
        "tests": [test.to_dict() for test in report.tests],
        "skipped_only": list(report.skipped_only),
    }
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a ranked Markdown triage table."""
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Status | Pass rate | Failures | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(test.test_id)}` | {test.status}"
            f" | {float(test.pass_rate) * 100:.2f}% | {test.failures}"
            f" | {test.flips} | {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"


def _parse_testcase(case: ET.Element) -> TestCaseResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("<testcase> is missing a name")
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
    return TestCaseResult(test_id, outcome, duration)


def _summarise(
    test_id: str, history: list[str], executed: list[str], durations: list[float]
) -> TestFlakiness:
    passes = executed.count(PASSED)
    failures = executed.count(FAILED)
    flips = sum(1 for before, after in zip(executed, executed[1:]) if before != after)
    if failures == 0:
        status = STABLE_PASS
    elif passes == 0:
        status = STABLE_FAIL
    elif flips == 1 and executed[-1] == FAILED:
        status = NEWLY_REGRESSED
    else:
        status = FLAKY
    flakiness = Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0)
    return TestFlakiness(
        test_id=test_id,
        status=status,
        passes=passes,
        failures=failures,
        skips=history.count(SKIPPED),
        flips=flips,
        pass_rate=Fraction(passes, len(executed)),
        flakiness=flakiness,
        duration_p95=_nearest_rank_p95(durations),
        history=tuple(history),
    )


def _nearest_rank_p95(values: list[float]) -> float:
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
