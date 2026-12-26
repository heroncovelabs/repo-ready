"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML report (``<testsuites>`` or a bare
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree`` parser.
Documents carrying a DOCTYPE or ENTITY declaration are rejected before
parsing, so entity-expansion payloads never reach the parser.

``aggregate_runs`` combines the parsed reports of ordered CI runs (oldest
first) and classifies every test that executed at least once:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

Skipped runs are counted but excluded from the pass rate, the classification
and the duration p95. Tests that were skipped in every run have no outcome to
classify and are omitted. When a test appears several times in one run (for
example through reruns), a failure in that run wins over a pass.

``to_json`` and ``to_markdown`` render the summaries ranked by flakiness (the
number of pass/fail flips between consecutive executed runs), then failure
count, then test id, so the output is byte-for-byte reproducible.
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

_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_OUTCOME_PRIORITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitXMLError(ValueError):
    """Raised when a report is unsafe, malformed or not JUnit XML."""


@dataclass(frozen=True)
class CaseResult:
    test_id: str
    outcome: str
    duration_s: float


@dataclass(frozen=True)
class CaseSummary:
    test_id: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    duration_p95_s: float

    @property
    def executed(self) -> int:
        return self.passed + self.failed

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "executed": self.executed,
            "flips": self.flips,
            "pass_rate": round(float(self.pass_rate), 4),
            "duration_p95_s": round(self.duration_p95_s, 3),
        }


def parse_junit_xml(document: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML report into per-testcase results."""
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitXMLError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECLARATION.search(document):
        raise JUnitXMLError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitXMLError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitXMLError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> CaseResult:
    name = case.get("name", "")
    classname = case.get("classname", "")
    test_id = f"{classname}::{name}" if classname else name
    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    try:
        duration = float(case.get("time", "0") or 0)
    except ValueError as exc:
        raise JUnitXMLError(f"invalid time for {test_id!r}") from exc
    return CaseResult(test_id=test_id, outcome=outcome, duration_s=duration)


def aggregate_runs(runs: Sequence[Sequence[CaseResult]]) -> list[CaseSummary]:
    """Classify tests across ordered runs; return summaries in triage order."""
    history: dict[str, list[CaseResult]] = {}
    for run in runs:
        merged: dict[str, CaseResult] = {}
        for result in run:
            current = merged.get(result.test_id)
            if (
                current is None
                or _OUTCOME_PRIORITY[result.outcome] > _OUTCOME_PRIORITY[current.outcome]
            ):
                merged[result.test_id] = result
        for test_id, result in merged.items():
            history.setdefault(test_id, []).append(result)

    summaries = [
        summary
        for test_id, results in history.items()
        if (summary := _summarise(test_id, results)) is not None
    ]
    return sorted(summaries, key=lambda s: (-s.flips, -s.failed, s.test_id))


def _summarise(test_id: str, results: list[CaseResult]) -> CaseSummary | None:
    executed = [r for r in results if r.outcome != SKIPPED]
    if not executed:
        return None
    outcomes = [r.outcome for r in executed]
    passed = outcomes.count(PASSED)
    failed = outcomes.count(FAILED)
    flips = sum(1 for prev, cur in zip(outcomes, outcomes[1:]) if prev != cur)
    return CaseSummary(
        test_id=test_id,
        classification=_classify(outcomes, flips),
        passed=passed,
        failed=failed,
        skipped=len(results) - len(executed),
        flips=flips,
        pass_rate=Fraction(passed, len(outcomes)),
        duration_p95_s=_p95([r.duration_s for r in executed]),
    )


def _classify(outcomes: list[str], flips: int) -> str:
    if flips == 0:
        return STABLE_PASS if outcomes[0] == PASSED else STABLE_FAIL
    if flips == 1 and outcomes[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile."""
    ordered = sorted(durations)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[rank - 1]


def to_json(summaries: Sequence[CaseSummary]) -> str:
    return json.dumps([s.to_dict() for s in summaries], indent=2, sort_keys=True) + "\n"


def to_markdown(summaries: Sequence[CaseSummary]) -> str:
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, s in enumerate(summaries, start=1):
        test_id = s.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {s.classification} | "
            f"{s.passed}/{s.executed} ({float(s.pass_rate):.1%}) | "
            f"{s.failed} | {s.flips} | {s.duration_p95_s:.3f} |"
        )
    return "\n".join(lines) + "\n"
