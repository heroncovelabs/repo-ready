"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit report (a ``<testsuites>`` or a single
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree``. Any document
that declares a DOCTYPE or an ENTITY is rejected before ElementTree sees it,
so entity-expansion and external-entity payloads fail closed.

``analyze_runs`` aggregates reports from ordered CI runs (oldest first) and
classifies every test by its executed (non-skipped) outcomes:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures, i.e. a
  single pass-to-fail transition with the latest run failing;
- ``flaky``: any other mix of passes and failures;
- ``skipped``: the test never executed, so no verdict is possible.

Pass rates are exact ``Fraction`` values; duration p95 uses the nearest-rank
method over executed runs. Results are ranked by flip count (outcome changes
between consecutive executed runs), then failure count, then test id, and can
be rendered as sorted JSON or a Markdown triage table.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from xml.parsers import expat

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
NEVER_RUN = "skipped"

CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS, NEVER_RUN)


class JUnitXMLError(ValueError):
    """Raised when a JUnit report is malformed or contains forbidden markup."""


@dataclass(frozen=True)
class CaseResult:
    test_id: str
    outcome: str
    duration_s: float


@dataclass(frozen=True)
class FlakinessRecord:
    test_id: str
    classification: str
    outcomes: tuple[str | None, ...]
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction | None
    duration_p95_s: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "outcomes": list(self.outcomes),
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "flips": self.flips,
            "pass_rate": None if self.pass_rate is None else float(self.pass_rate),
            "pass_rate_fraction": _format_fraction(self.pass_rate),
            "duration_p95_s": self.duration_p95_s,
        }


def _reject_declaration(*_args: object) -> None:
    raise JUnitXMLError("DOCTYPE and ENTITY declarations are not allowed")


def _reject_dtd(data: str | bytes) -> None:
    scanner = expat.ParserCreate()
    scanner.StartDoctypeDeclHandler = _reject_declaration
    scanner.EntityDeclHandler = _reject_declaration
    try:
        scanner.Parse(data, True)
    except expat.ExpatError as exc:
        raise JUnitXMLError(f"malformed XML: {exc}") from exc


def _outcome(testcase: ET.Element) -> str:
    if testcase.find("failure") is not None or testcase.find("error") is not None:
        return FAILED
    if testcase.find("skipped") is not None:
        return SKIPPED
    return PASSED


def _duration(testcase: ET.Element, test_id: str) -> float:
    raw = testcase.get("time", "0")
    try:
        value = float(raw)
    except ValueError as exc:
        raise JUnitXMLError(f"invalid time {raw!r} for {test_id}") from exc
    if not math.isfinite(value) or value < 0:
        raise JUnitXMLError(f"invalid time {raw!r} for {test_id}")
    return value


def parse_junit_xml(data: str | bytes) -> list[CaseResult]:
    """Parse one JUnit report into per-test results, sorted by test id."""
    _reject_dtd(data)
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise JUnitXMLError(f"malformed XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitXMLError(f"unexpected root element <{root.tag}>")

    results: dict[str, CaseResult] = {}
    for testcase in root.iter("testcase"):
        name = testcase.get("name")
        if not name:
            raise JUnitXMLError("testcase without a name attribute")
        classname = testcase.get("classname")
        test_id = f"{classname}::{name}" if classname else name
        if test_id in results:
            raise JUnitXMLError(f"duplicate testcase {test_id}")
        results[test_id] = CaseResult(
            test_id, _outcome(testcase), _duration(testcase, test_id)
        )
    return [results[test_id] for test_id in sorted(results)]


def _p95(durations: Sequence[float]) -> float | None:
    if not durations:
        return None
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str], flips: int) -> str:
    if not executed:
        return NEVER_RUN
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    if flips == 1 and executed[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _summarize(test_id: str, results: Sequence[CaseResult | None]) -> FlakinessRecord:
    present = [result for result in results if result is not None]
    executed = [result for result in present if result.outcome != SKIPPED]
    outcomes = [result.outcome for result in executed]
    passed = outcomes.count(PASSED)
    flips = sum(1 for prev, cur in zip(outcomes, outcomes[1:]) if prev != cur)
    return FlakinessRecord(
        test_id=test_id,
        classification=_classify(outcomes, flips),
        outcomes=tuple(None if result is None else result.outcome for result in results),
        passed=passed,
        failed=len(outcomes) - passed,
        skipped=len(present) - len(executed),
        flips=flips,
        pass_rate=Fraction(passed, len(outcomes)) if outcomes else None,
        duration_p95_s=_p95([result.duration_s for result in executed]),
    )


def analyze_runs(runs: Sequence[str | bytes]) -> list[FlakinessRecord]:
    """Aggregate ordered JUnit reports (oldest first) into a ranked triage list.

    ``outcomes`` holds one entry per run, ``None`` where the test was absent.
    """
    parsed = [
        {result.test_id: result for result in parse_junit_xml(run)} for run in runs
    ]
    test_ids = sorted({test_id for run in parsed for test_id in run})
    report = [
        _summarize(test_id, [run.get(test_id) for run in parsed]) for test_id in test_ids
    ]
    return sorted(report, key=lambda item: (-item.flips, -item.failed, item.test_id))


def _format_fraction(value: Fraction | None) -> str | None:
    if value is None:
        return None
    return f"{value.numerator}/{value.denominator}"


def report_to_json(report: Sequence[FlakinessRecord]) -> str:
    counts = {name: 0 for name in CLASSIFICATIONS}
    for item in report:
        counts[item.classification] += 1
    payload = {"summary": counts, "tests": [item.to_dict() for item in report]}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: Sequence[FlakinessRecord]) -> str:
    lines = [
        "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped "
        "| Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, item in enumerate(report, start=1):
        rate = (
            "n/a"
            if item.pass_rate is None
            else f"{_format_fraction(item.pass_rate)} ({float(item.pass_rate):.2%})"
        )
        p95 = "n/a" if item.duration_p95_s is None else f"{item.duration_p95_s:.3f}"
        lines.append(
            f"| {rank} | {_escape_cell(item.test_id)} | {item.classification} "
            f"| {rate} | {item.passed} | {item.failed} | {item.skipped} "
            f"| {item.flips} | {p95} |"
        )
    return "\n".join(lines) + "\n"
