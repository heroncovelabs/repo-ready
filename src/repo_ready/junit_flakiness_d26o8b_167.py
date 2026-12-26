"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` turns one JUnit XML document (a ``<testsuites>`` or a
single ``<testsuite>`` root) into a mapping of test id to ``TestOutcome``.
Documents containing a DOCTYPE or ENTITY declaration are rejected before
parsing, so entity-expansion payloads never reach the XML parser.

``aggregate_runs`` combines parsed runs, ordered oldest first, and classifies
every test from its executed (non-skipped) outcomes:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run are listed separately as skipped-only.
Pass rates are exact fractions, duration p95 uses the nearest-rank method, and
the triage order is by flakiness (outcome flips per transition), then failure
count, then test id, so the JSON and Markdown renderings are deterministic.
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
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class TestOutcome:
    test_id: str
    outcome: str
    duration_s: float


@dataclass(frozen=True)
class TestStats:
    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95_s: float
    history: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "flips": self.flips,
            "pass_rate": _fraction_text(self.pass_rate),
            "flakiness": _fraction_text(self.flakiness),
            "duration_p95_s": self.duration_p95_s,
            "history": list(self.history),
        }


@dataclass(frozen=True)
class FlakinessReport:
    run_count: int
    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "run_count": self.run_count,
            "tests": [stats.to_dict() for stats in self.tests],
            "skipped_only": list(self.skipped_only),
        }


def parse_junit_xml(source: str | bytes) -> dict[str, TestOutcome]:
    """Parse one JUnit XML document into outcomes keyed by test id."""
    if isinstance(source, bytes):
        try:
            source = source.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECLARATION.search(source):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(source)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    outcomes: dict[str, TestOutcome] = {}
    for case in root.iter("testcase"):
        outcome = _parse_testcase(case)
        if outcome.test_id in outcomes:
            raise JUnitParseError(f"duplicate test case {outcome.test_id!r}")
        outcomes[outcome.test_id] = outcome
    return outcomes


def _parse_testcase(case: ET.Element) -> TestOutcome:
    name = case.get("name")
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname")
    test_id = f"{classname}::{name}" if classname else name

    raw_time = case.get("time", "0")
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id!r}") from exc
    if not math.isfinite(duration) or duration < 0.0:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id!r}")

    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestOutcome(test_id=test_id, outcome=outcome, duration_s=duration)


def aggregate_runs(runs: Sequence[Mapping[str, TestOutcome]]) -> FlakinessReport:
    """Classify every test across ``runs``, which are ordered oldest first."""
    histories: dict[str, list[TestOutcome]] = {}
    for run in runs:
        for test_id, outcome in run.items():
            histories.setdefault(test_id, []).append(outcome)

    tests: list[TestStats] = []
    skipped_only: list[str] = []
    for test_id, history in histories.items():
        stats = _summarise(test_id, history)
        if stats is None:
            skipped_only.append(test_id)
        else:
            tests.append(stats)

    tests.sort(key=lambda s: (-s.flakiness, -s.failures, s.test_id))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(tests),
        skipped_only=tuple(sorted(skipped_only)),
    )


def _summarise(test_id: str, history: list[TestOutcome]) -> TestStats | None:
    executed = [o for o in history if o.outcome != SKIPPED]
    if not executed:
        return None
    sequence = [o.outcome for o in executed]
    passes = sequence.count(PASSED)
    failures = sequence.count(FAILED)
    flips = sum(1 for prev, cur in zip(sequence, sequence[1:]) if prev != cur)
    flakiness = Fraction(flips, len(sequence) - 1) if len(sequence) > 1 else Fraction(0)
    return TestStats(
        test_id=test_id,
        classification=_classify(sequence, flips),
        passes=passes,
        failures=failures,
        skips=len(history) - len(executed),
        flips=flips,
        pass_rate=Fraction(passes, len(sequence)),
        flakiness=flakiness,
        duration_p95_s=_p95([o.duration_s for o in executed]),
        history=tuple(o.outcome for o in history),
    )


def _classify(sequence: list[str], flips: int) -> str:
    if FAILED not in sequence:
        return STABLE_PASS
    if PASSED not in sequence:
        return STABLE_FAIL
    if flips == 1 and sequence[0] == PASSED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile, computed with integer arithmetic."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def render_json(report: FlakinessReport) -> str:
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(stats.test_id)} | {stats.classification} "
            f"| {stats.passes}/{stats.passes + stats.failures} "
            f"({float(stats.pass_rate):.1%}) | {stats.failures} | {stats.flips} "
            f"| {stats.duration_p95_s:.3f} |"
        )
    if report.skipped_only:
        skipped = ", ".join(_md_cell(test_id) for test_id in report.skipped_only)
        lines.extend(["", f"Skipped in every run: {skipped}"])
    return "\n".join(lines) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")
