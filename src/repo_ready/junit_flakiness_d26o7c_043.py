"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit report (``<testsuites>`` or a single
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree`` parser. Any
document containing a DOCTYPE or ENTITY declaration is rejected before parsing,
so entity-expansion and external-entity payloads fail closed.

``build_report`` aggregates parsed runs, given in CI order (oldest first), and
classifies every test that executed at least once:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix, i.e. a pass came after a failure.

Skipped runs and runs where the test is absent do not count as executions.
Tests that never executed are listed separately in ``never_executed``.
Pass rates are exact fractions and the duration p95 uses the nearest-rank
method over executed runs. Tests are ranked by flakiness (pass/fail flips),
then failure count, then test id, so ``render_json`` and ``render_markdown``
produce byte-identical output for identical input.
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

HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}

# When a test case appears several times in one run, the worst outcome wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}

_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit document is malformed or unsafe to parse."""


@dataclass(frozen=True)
class CaseResult:
    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class FlakinessSummary:
    test_id: str
    classification: str
    history: tuple[str | None, ...]
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flips: int
    duration_p95: float

    @property
    def executed(self) -> int:
        return self.passed + self.failed


@dataclass(frozen=True)
class FlakinessReport:
    run_count: int
    tests: tuple[FlakinessSummary, ...]
    never_executed: tuple[str, ...]


def parse_junit_xml(document: str | bytes) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into results keyed by test id."""
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECLARATION.search(document):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        result = _parse_case(case)
        previous = results.get(result.test_id)
        if previous is not None:
            result = CaseResult(
                test_id=result.test_id,
                outcome=max(previous.outcome, result.outcome, key=_OUTCOME_SEVERITY.__getitem__),
                duration=previous.duration + result.duration,
            )
        results[result.test_id] = result
    return results


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("<testcase> is missing a name attribute")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}::{name}" if classname else name

    raw_time = case.get("time", "0")
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0.0:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")

    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id=test_id, outcome=outcome, duration=duration)


def build_report(runs: Sequence[Mapping[str, CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs, ordered oldest first, into a ranked report."""
    test_ids = sorted({test_id for run in runs for test_id in run})
    tests: list[FlakinessSummary] = []
    never_executed: list[str] = []
    for test_id in test_ids:
        results = [run.get(test_id) for run in runs]
        summary = _summarise(test_id, results)
        if summary is None:
            never_executed.append(test_id)
        else:
            tests.append(summary)
    tests.sort(key=lambda t: (-t.flips, -t.failed, t.test_id))
    return FlakinessReport(
        run_count=len(runs), tests=tuple(tests), never_executed=tuple(never_executed)
    )


def _summarise(test_id: str, results: list[CaseResult | None]) -> FlakinessSummary | None:
    executed = [r for r in results if r is not None and r.outcome != SKIPPED]
    if not executed:
        return None
    outcomes = [r.outcome for r in executed]
    passed = outcomes.count(PASSED)
    failed = outcomes.count(FAILED)
    flips = sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after)
    return FlakinessSummary(
        test_id=test_id,
        classification=_classify(outcomes),
        history=tuple(r.outcome if r is not None else None for r in results),
        passed=passed,
        failed=failed,
        skipped=sum(1 for r in results if r is not None and r.outcome == SKIPPED),
        pass_rate=Fraction(passed, len(outcomes)),
        flips=flips,
        duration_p95=percentile_nearest_rank([r.duration for r in executed], 95),
    )


def _classify(outcomes: list[str]) -> str:
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if first_failure > 0 and PASSED not in outcomes[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def percentile_nearest_rank(values: Sequence[float], percentile: int) -> float:
    """Return the nearest-rank percentile of a non-empty sequence."""
    if not values:
        raise ValueError("percentile of an empty sequence is undefined")
    ordered = sorted(values)
    rank = max(1, -(-percentile * len(ordered) // 100))
    return ordered[rank - 1]


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    return {
        "run_count": report.run_count,
        "tests": [
            {
                "rank": rank,
                "test_id": t.test_id,
                "classification": t.classification,
                "history": "".join(HISTORY_SYMBOLS[o] for o in t.history),
                "passed": t.passed,
                "failed": t.failed,
                "skipped": t.skipped,
                "executed": t.executed,
                "pass_rate": f"{t.pass_rate.numerator}/{t.pass_rate.denominator}",
                "flips": t.flips,
                "duration_p95": round(t.duration_p95, 6),
            }
            for rank, t in enumerate(report.tests, start=1)
        ],
        "never_executed": list(report.never_executed),
    }


def render_json(report: FlakinessReport) -> str:
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    lines = [f"## Flaky test triage ({report.run_count} runs)", ""]
    if report.tests:
        lines.append(
            "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) | History |"
        )
        lines.append("|---:|---|---|---:|---:|---:|---:|---|")
        for rank, t in enumerate(report.tests, start=1):
            history = "".join(HISTORY_SYMBOLS[o] for o in t.history)
            lines.append(
                f"| {rank} | `{_escape_cell(t.test_id)}` | {t.classification} "
                f"| {float(t.pass_rate):.2%} ({t.passed}/{t.executed}) | {t.failed} "
                f"| {t.flips} | {t.duration_p95:.3f} | `{history}` |"
            )
    else:
        lines.append("_No executed tests._")
    if report.never_executed:
        lines.extend(["", "### Never executed", ""])
        lines.extend(f"- `{_escape_cell(test_id)}`" for test_id in report.never_executed)
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
