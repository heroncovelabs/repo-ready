"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit report (a ``<testsuites>`` or
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree``. Documents
containing a DOCTYPE or ENTITY declaration are rejected before parsing, so
entity-expansion payloads never reach the XML parser.

``classify_runs`` aggregates the outcomes of ordered CI runs (oldest first)
and assigns each test one classification:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: passed at first, then failed in every run since;
- ``flaky``: any other mix of passes and failures.

Skipped or missing results are not executions: they neither count towards
the pass rate nor break a pass/fail streak. Tests that never executed are
left out of the classification.

Reports are ranked by flip rate (outcome changes between consecutive
executions), then failure count, then test id, and can be rendered as
sorted JSON or as a Markdown triage table.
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
_ROOT_TAGS = ("testsuites", "testsuite")
_STATUS_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit report is malformed or unsafe to parse."""


@dataclass(frozen=True)
class CaseOutcome:
    """The result of one test case in one run."""

    status: str
    duration: float


@dataclass(frozen=True)
class CaseReport:
    """Aggregated outcomes of one test across ordered runs."""

    test_id: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flips: int
    duration_p95: float

    @property
    def executed(self) -> int:
        return self.passed + self.failed

    @property
    def pass_rate(self) -> Fraction:
        return Fraction(self.passed, self.executed)

    @property
    def flip_rate(self) -> Fraction:
        if self.executed < 2:
            return Fraction(0)
        return Fraction(self.flips, self.executed - 1)

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "executed": self.executed,
            "failed": self.failed,
            "flip_rate": round(float(self.flip_rate), 4),
            "flips": self.flips,
            "pass_rate": round(float(self.pass_rate), 4),
            "pass_rate_exact": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "passed": self.passed,
            "skipped": self.skipped,
            "test_id": self.test_id,
        }


def parse_junit_xml(document: str | bytes) -> dict[str, CaseOutcome]:
    """Parse one JUnit report into outcomes keyed by ``classname::name``."""
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit report is not valid UTF-8") from exc
    if _FORBIDDEN_DECLARATION.search(document):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in _ROOT_TAGS:
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    outcomes: dict[str, CaseOutcome] = {}
    for case in root.iter("testcase"):
        test_id = _test_id(case)
        outcome = CaseOutcome(_status(case), _duration(case))
        previous = outcomes.get(test_id)
        # A test reported twice in one run (e.g. a rerun) keeps its worst status.
        if previous is None or _STATUS_SEVERITY[outcome.status] > _STATUS_SEVERITY[previous.status]:
            outcomes[test_id] = outcome
    return outcomes


def _test_id(case: ET.Element) -> str:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("<testcase> is missing a name")
    classname = case.get("classname", "").strip()
    return f"{classname}::{name}" if classname else name


def _status(case: ET.Element) -> str:
    if case.find("failure") is not None or case.find("error") is not None:
        return FAILED
    if case.find("skipped") is not None:
        return SKIPPED
    return PASSED


def _duration(case: ET.Element) -> float:
    raw = case.get("time", "0").strip() or "0"
    try:
        duration = float(raw)
    except ValueError as exc:
        raise JUnitParseError(f"invalid testcase time {raw!r}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid testcase time {raw!r}")
    return duration


def classify_runs(runs: Sequence[Mapping[str, CaseOutcome]]) -> list[CaseReport]:
    """Classify every executed test across ``runs`` (oldest first), ranked."""
    test_ids = sorted({test_id for run in runs for test_id in run})
    reports = []
    for test_id in test_ids:
        history = [run[test_id] for run in runs if test_id in run]
        report = _classify(test_id, history)
        if report is not None:
            reports.append(report)
    return rank_reports(reports)


def _classify(test_id: str, history: Sequence[CaseOutcome]) -> CaseReport | None:
    executed = [outcome for outcome in history if outcome.status != SKIPPED]
    if not executed:
        return None
    statuses = [outcome.status for outcome in executed]
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)
    flips = sum(1 for before, after in zip(statuses, statuses[1:]) if before != after)

    if failed == 0:
        classification = STABLE_PASS
    elif passed == 0:
        classification = STABLE_FAIL
    elif flips == 1 and statuses[0] == PASSED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    return CaseReport(
        test_id=test_id,
        classification=classification,
        passed=passed,
        failed=failed,
        skipped=len(history) - len(executed),
        flips=flips,
        duration_p95=_p95([outcome.duration for outcome in executed]),
    )


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile."""
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)
    return ordered[rank - 1]


def rank_reports(reports: Sequence[CaseReport]) -> list[CaseReport]:
    """Order by flip rate, then failure count (both descending), then test id."""
    return sorted(reports, key=lambda r: (-r.flip_rate, -r.failed, r.test_id))


def analyze_junit_runs(documents: Sequence[str | bytes]) -> list[CaseReport]:
    """Parse ordered JUnit reports (oldest first) and classify their tests."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def render_json(reports: Sequence[CaseReport]) -> str:
    """Render ranked reports as deterministic JSON."""
    counts = {
        classification: sum(1 for r in reports if r.classification == classification)
        for classification in (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)
    }
    payload = {
        "summary": counts,
        "tests": [report.to_dict() for report in rank_reports(reports)],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(reports: Sequence[CaseReport]) -> str:
    """Render ranked reports as a Markdown triage table."""
    lines = ["## Flaky test triage", ""]
    if not reports:
        lines.append("_No executed tests found._")
        return "\n".join(lines) + "\n"
    lines.append("| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |")
    lines.append("| ---: | --- | --- | ---: | ---: | ---: | ---: |")
    for rank, report in enumerate(rank_reports(reports), start=1):
        test_id = report.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {report.classification} "
            f"| {report.passed}/{report.executed} ({float(report.pass_rate):.1%}) "
            f"| {report.failed} | {report.flips} | {report.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
