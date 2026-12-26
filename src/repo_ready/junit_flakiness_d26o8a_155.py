"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit report (``<testsuites>`` or a bare
``<testsuite>``) with the stdlib ``xml.etree.ElementTree`` parser. Any markup
declaration other than comments and CDATA (``<!DOCTYPE``, ``<!ENTITY``, ...)
is rejected before parsing, so entity-expansion payloads fail closed.

``classify_runs`` aggregates per-test outcomes across CI runs ordered from
oldest to newest. Skipped outcomes are ignored for pass rates; each test with
at least one executed (passed or failed) outcome is classified as:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures up to the
  latest executed run (a single pass -> fail transition);
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run they appear in are classified
``skipped`` and carry no pass rate.

Results are ranked by flakiness (outcome transitions per executed run pair),
then failure count, then test id, and can be rendered as sorted JSON or a
Markdown triage table.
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
SKIPPED_ONLY = "skipped"

# When a test id repeats within one report, the outcome with the higher rank wins.
_OUTCOME_RANK = {SKIPPED: 0, PASSED: 1, FAILED: 2}

# "<!" is only allowed to open a comment or a CDATA section.
_FORBIDDEN_DECLARATION = re.compile(r"<!(?!--|\[CDATA\[)")


class JUnitParseError(ValueError):
    """Raised when a JUnit report is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    test_id: str
    classification: str
    runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction | None
    flakiness: Fraction
    duration_p95: float | None
    history: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "failed": self.failed,
            "flakiness": _fraction_to_float(self.flakiness),
            "history": list(self.history),
            "pass_rate": _fraction_to_float(self.pass_rate),
            "pass_rate_exact": _fraction_to_str(self.pass_rate),
            "passed": self.passed,
            "runs": self.runs,
            "skipped": self.skipped,
            "test_id": self.test_id,
        }


def parse_junit_xml(payload: str | bytes) -> dict[str, CaseResult]:
    """Parse one JUnit report into ``{test_id: CaseResult}``."""
    if isinstance(payload, bytes):
        try:
            payload = payload.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit report must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECLARATION.search(payload):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise JUnitParseError(f"invalid JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        test_id = _test_id(case)
        result = CaseResult(_outcome(case), _duration(case, test_id))
        previous = results.get(test_id)
        if previous is not None:
            outcome = max(previous.outcome, result.outcome, key=_OUTCOME_RANK.__getitem__)
            result = CaseResult(outcome, max(previous.duration, result.duration))
        results[test_id] = result
    return results


def classify_runs(runs: Sequence[Mapping[str, CaseResult]]) -> list[TestFlakiness]:
    """Classify every test seen in ``runs`` (ordered oldest to newest), ranked for triage."""
    test_ids = sorted({test_id for run in runs for test_id in run})
    results = [_classify([run[t] for run in runs if t in run], t) for t in test_ids]
    return sorted(results, key=lambda r: (-r.flakiness, -r.failed, r.test_id))


def render_json(results: Sequence[TestFlakiness]) -> str:
    return json.dumps([r.to_dict() for r in results], indent=2, sort_keys=True) + "\n"


def render_markdown(results: Sequence[TestFlakiness]) -> str:
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flakiness | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, r in enumerate(results, start=1):
        pass_rate = "n/a" if r.pass_rate is None else f"{r.passed}/{r.passed + r.failed}"
        p95 = "n/a" if r.duration_p95 is None else f"{r.duration_p95:.3f}"
        history = " ".join(outcome[0].upper() for outcome in r.history)
        test_id = r.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {r.classification} | {pass_rate} | {r.failed} "
            f"| {float(r.flakiness):.2f} | {p95} | {history} |"
        )
    return "\n".join(lines) + "\n"


def _classify(history: list[CaseResult], test_id: str) -> TestFlakiness:
    outcomes = tuple(result.outcome for result in history)
    executed = [result for result in history if result.outcome != SKIPPED]
    executed_outcomes = [result.outcome for result in executed]
    passed = executed_outcomes.count(PASSED)
    failed = executed_outcomes.count(FAILED)
    transitions = sum(a != b for a, b in zip(executed_outcomes, executed_outcomes[1:]))

    if not executed:
        classification = SKIPPED_ONLY
    elif failed == 0:
        classification = STABLE_PASS
    elif passed == 0:
        classification = STABLE_FAIL
    elif transitions == 1 and executed_outcomes[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    return TestFlakiness(
        test_id=test_id,
        classification=classification,
        runs=len(history),
        passed=passed,
        failed=failed,
        skipped=len(history) - len(executed),
        pass_rate=Fraction(passed, len(executed)) if executed else None,
        flakiness=Fraction(transitions, len(executed) - 1) if len(executed) > 1 else Fraction(0),
        duration_p95=_p95([result.duration for result in executed]),
        history=outcomes,
    )


def _p95(durations: list[float]) -> float | None:
    """Nearest-rank 95th percentile, so the result is always an observed sample."""
    if not durations:
        return None
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _test_id(case: ET.Element) -> str:
    name = case.get("name")
    if not name:
        raise JUnitParseError("<testcase> is missing a name attribute")
    classname = case.get("classname")
    return f"{classname}::{name}" if classname else name


def _outcome(case: ET.Element) -> str:
    if case.find("failure") is not None or case.find("error") is not None:
        return FAILED
    if case.find("skipped") is not None:
        return SKIPPED
    return PASSED


def _duration(case: ET.Element, test_id: str) -> float:
    raw = case.get("time", "0")
    try:
        duration = float(raw)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}")
    return duration


def _fraction_to_float(value: Fraction | None) -> float | None:
    return None if value is None else round(float(value), 6)


def _fraction_to_str(value: Fraction | None) -> str | None:
    return None if value is None else f"{value.numerator}/{value.denominator}"
