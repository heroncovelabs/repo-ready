"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit report (a ``<testsuites>`` or a single
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree`` parser.
Documents containing a DOCTYPE or ENTITY declaration are rejected before
parsing, so entity-expansion payloads never reach the parser.

``analyze_runs`` aggregates reports from ordered CI runs (oldest first) and
classifies every test that executed at least once:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

Skipped runs are counted but never affect classification; tests that were
skipped in every run are listed separately. ``render_json`` and
``render_markdown`` emit triage output ranked by flakiness (number of
pass/fail transitions), then failure count, then test id.
"""

from __future__ import annotations

import json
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

# The most severe outcome wins when one test appears several times in a run.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class UnsafeJUnitXMLError(ValueError):
    """Raised when a JUnit document contains a DOCTYPE or ENTITY declaration."""


@dataclass(frozen=True)
class CaseOutcome:
    """Outcome of one test case in one run."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class CaseSummary:
    """Aggregated outcomes of one test across all runs."""

    test_id: str
    status: str
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "status": self.status,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "transitions": self.transitions,
            "pass_rate": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked test summaries plus tests that never executed."""

    run_count: int
    tests: tuple[CaseSummary, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(xml_text: str | bytes) -> list[CaseOutcome]:
    """Parse one JUnit XML report into per-test outcomes.

    Raises ``UnsafeJUnitXMLError`` for DOCTYPE/ENTITY declarations and
    ``ValueError`` for malformed XML or an unexpected root element. A test id
    is ``classname::name`` (or ``name`` alone without a classname). If a test
    appears more than once, the most severe outcome wins (failed > passed >
    skipped) and the durations are summed.
    """
    if isinstance(xml_text, bytes):
        xml_text = xml_text.decode("utf-8", errors="replace")
    if _FORBIDDEN_DECLARATION_RE.search(xml_text):
        raise UnsafeJUnitXMLError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ValueError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise ValueError(f"unexpected JUnit root element: {root.tag!r}")

    outcomes: dict[str, CaseOutcome] = {}
    for case in root.iter("testcase"):
        current = CaseOutcome(_test_id(case), _case_outcome(case), _duration(case))
        previous = outcomes.get(current.test_id)
        if previous is not None:
            worst = max(previous.outcome, current.outcome, key=_OUTCOME_SEVERITY.__getitem__)
            current = CaseOutcome(current.test_id, worst, previous.duration + current.duration)
        outcomes[current.test_id] = current
    return [outcomes[test_id] for test_id in sorted(outcomes)]


def analyze_runs(runs: Sequence[str | bytes]) -> FlakinessReport:
    """Aggregate JUnit reports from ordered CI runs (oldest first)."""
    history: dict[str, list[CaseOutcome]] = {}
    for xml_text in runs:
        for outcome in parse_junit_xml(xml_text):
            history.setdefault(outcome.test_id, []).append(outcome)

    summaries = []
    skipped_only = []
    for test_id in sorted(history):
        summary = _summarise(test_id, history[test_id])
        if summary is None:
            skipped_only.append(test_id)
        else:
            summaries.append(summary)
    summaries.sort(key=lambda s: (-s.transitions, -s.failed, s.test_id))
    return FlakinessReport(len(runs), tuple(summaries), tuple(skipped_only))


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "tests": [summary.to_dict() for summary in report.tests],
        "skipped_only": list(report.skipped_only),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a ranked Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Status | Pass rate | Passed | Failed | Skipped | Transitions | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, s in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_escape(s.test_id)} | {s.status} "
            f"| {float(s.pass_rate):.2%} | {s.passed} | {s.failed} | {s.skipped} "
            f"| {s.transitions} | {s.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - | - |")
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- {_md_escape(test_id)}" for test_id in report.skipped_only]
    return "\n".join(lines) + "\n"


def _summarise(test_id: str, outcomes: list[CaseOutcome]) -> CaseSummary | None:
    executed = [o for o in outcomes if o.outcome != SKIPPED]
    if not executed:
        return None
    sequence = [o.outcome for o in executed]
    passed = sequence.count(PASSED)
    failed = len(sequence) - passed
    transitions = sum(1 for a, b in zip(sequence, sequence[1:]) if a != b)

    if failed == 0:
        status = STABLE_PASS
    elif passed == 0:
        status = STABLE_FAIL
    elif sequence[0] == PASSED and transitions == 1:
        status = NEWLY_REGRESSED
    else:
        status = FLAKY

    return CaseSummary(
        test_id=test_id,
        status=status,
        passed=passed,
        failed=failed,
        skipped=len(outcomes) - len(executed),
        transitions=transitions,
        pass_rate=Fraction(passed, len(sequence)),
        duration_p95=_p95([o.duration for o in executed]),
    )


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def _test_id(case: ET.Element) -> str:
    name = case.get("name", "").strip()
    classname = case.get("classname", "").strip()
    return f"{classname}::{name}" if classname else name


def _case_outcome(case: ET.Element) -> str:
    if case.find("failure") is not None or case.find("error") is not None:
        return FAILED
    if case.find("skipped") is not None:
        return SKIPPED
    return PASSED


def _duration(case: ET.Element) -> float:
    try:
        duration = float(case.get("time", "0") or 0)
    except ValueError:
        return 0.0
    return duration if duration >= 0 else 0.0


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")
