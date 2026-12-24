"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML report (a ``<testsuites>`` or a single
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree``. Payloads that
carry a ``<!DOCTYPE`` or ``<!ENTITY`` declaration are rejected before parsing,
so entity-expansion and external-entity tricks never reach the parser.

``classify_runs`` aggregates the parsed reports of ordered CI runs (oldest
first). Skipped and absent runs are ignored; the remaining executed outcomes
decide the classification:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix, i.e. a failure later followed by a pass;
- ``skipped``: the test was never executed, so it cannot be classified.

``report_json`` and ``report_markdown`` render a triage report ranked by
flakiness (the share of consecutive executed runs whose outcome flipped), then
failure count, then test id, so identical input always yields identical output.
"""

from __future__ import annotations

import json
import math
import re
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
NOT_RUN = "skipped"

CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS, NOT_RUN)

# When a test id appears more than once in a single report, the worst wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JunitXmlError(ValueError):
    """Raised when a JUnit XML payload is unsafe or malformed."""


@dataclass(frozen=True)
class TestResult:
    test_id: str
    outcome: str
    duration_s: float


@dataclass(frozen=True)
class TestFlakiness:
    test_id: str
    classification: str
    history: str
    executed: int
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction | None
    flakiness: Fraction
    duration_p95_s: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "history": self.history,
            "executed": self.executed,
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "pass_rate": _fraction_float(self.pass_rate),
            "pass_rate_exact": _fraction_text(self.pass_rate),
            "flakiness": _fraction_float(self.flakiness),
            "duration_p95_s": self.duration_p95_s,
        }


def parse_junit_xml(payload: str | bytes) -> list[TestResult]:
    """Parse one JUnit XML report into per-test results sorted by test id."""
    if isinstance(payload, bytes):
        try:
            payload = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JunitXmlError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECLARATION.search(payload):
        raise JunitXmlError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise JunitXmlError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JunitXmlError(f"unexpected root element <{root.tag}>")

    results: dict[str, TestResult] = {}
    for case in root.iter("testcase"):
        result = _parse_testcase(case)
        previous = results.get(result.test_id)
        if previous is None or (
            _OUTCOME_SEVERITY[result.outcome] > _OUTCOME_SEVERITY[previous.outcome]
        ):
            results[result.test_id] = result
    return [results[test_id] for test_id in sorted(results)]


def _parse_testcase(case: ET.Element) -> TestResult:
    name = case.get("name", "").strip()
    if not name:
        raise JunitXmlError("<testcase> is missing a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}::{name}" if classname else name

    raw_time = case.get("time", "0") or "0"
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JunitXmlError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JunitXmlError(f"invalid time {raw_time!r} for {test_id}")

    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestResult(test_id=test_id, outcome=outcome, duration_s=duration)


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> list[TestFlakiness]:
    """Classify every test seen across ``runs`` (ordered oldest first)."""
    per_run = [{result.test_id: result for result in run} for run in runs]
    test_ids = sorted({test_id for run in per_run for test_id in run})
    stats = [
        _classify_test(test_id, [run.get(test_id) for run in per_run]) for test_id in test_ids
    ]
    return sorted(stats, key=lambda s: (-s.flakiness, -s.failures, s.test_id))


def _classify_test(test_id: str, history: list[TestResult | None]) -> TestFlakiness:
    executed = [result for result in history if result is not None and result.outcome != SKIPPED]
    outcomes = [result.outcome for result in executed]
    passes = outcomes.count(PASSED)
    failures = outcomes.count(FAILED)
    flips = sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after)

    if not outcomes:
        classification = NOT_RUN
    elif failures == 0:
        classification = STABLE_PASS
    elif passes == 0:
        classification = STABLE_FAIL
    elif outcomes[-1] == FAILED and flips == 1:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    return TestFlakiness(
        test_id=test_id,
        classification=classification,
        history="".join(
            _HISTORY_SYMBOLS[result.outcome if result else None] for result in history
        ),
        executed=len(outcomes),
        passes=passes,
        failures=failures,
        skips=sum(1 for result in history if result is not None and result.outcome == SKIPPED),
        pass_rate=Fraction(passes, len(outcomes)) if outcomes else None,
        flakiness=Fraction(flips, len(outcomes) - 1) if len(outcomes) > 1 else Fraction(0),
        duration_p95_s=_p95([result.duration_s for result in executed]),
    )


def _p95(durations: list[float]) -> float | None:
    """Nearest-rank 95th percentile."""
    if not durations:
        return None
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _fraction_float(value: Fraction | None) -> float | None:
    return None if value is None else round(float(value), 4)


def _fraction_text(value: Fraction | None) -> str | None:
    return None if value is None else f"{value.numerator}/{value.denominator}"


def report_json(stats: Sequence[TestFlakiness], run_count: int) -> str:
    summary = {name: 0 for name in CLASSIFICATIONS}
    for item in stats:
        summary[item.classification] += 1
    document = {
        "runs": run_count,
        "summary": summary,
        "tests": [item.to_dict() for item in stats],
    }
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


def report_markdown(stats: Sequence[TestFlakiness]) -> str:
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flakiness | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, item in enumerate(stats, start=1):
        pass_rate = "n/a" if item.pass_rate is None else f"{float(item.pass_rate):.2%}"
        p95 = "n/a" if item.duration_p95_s is None else f"{item.duration_p95_s:.3f}"
        test_id = item.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {item.classification} | {pass_rate} | "
            f"{item.failures} | {float(item.flakiness):.2f} | {p95} | `{item.history}` |"
        )
    return "\n".join(lines) + "\n"
