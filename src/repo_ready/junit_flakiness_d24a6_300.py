"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML document (a ``<testsuites>`` or
``<testsuite>`` root, nested suites allowed) with the stdlib
``xml.etree.ElementTree``. Documents containing a ``<!DOCTYPE`` or
``<!ENTITY`` declaration are rejected before parsing, so entity-expansion and
external-entity payloads fail closed with ``JUnitParseError``.

``aggregate_runs`` combines parsed runs, ordered oldest to newest, into one
``FlakinessReport`` record per test. Skipped and missing observations do not
count as executions. Each test is classified as:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: one or more passes followed only by failures, i.e. a
  single pass-to-fail transition that is still failing in the latest run;
- ``flaky``: any other mix of passes and failures;
- ``skipped``: the test never executed (skipped or missing in every run).

Pass rates are exact ``Fraction`` values and the duration p95 uses the
nearest-rank method over executed runs. Records are ranked by flip rate
(outcome transitions per adjacent pair of executions), then failure count,
then test id, and rendered as sorted JSON or a Markdown triage table.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
MISSING = "missing"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
NEVER_RAN = "skipped"

_FORBIDDEN_DECLARATION = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    test_id: str
    outcome: str
    duration_s: float


@dataclass(frozen=True)
class FlakinessReport:
    test_id: str
    status: str
    history: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction | None
    flips: int
    flip_rate: Fraction
    duration_p95_s: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "status": self.status,
            "history": list(self.history),
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "pass_rate": None if self.pass_rate is None else float(self.pass_rate),
            "flips": self.flips,
            "flip_rate": float(self.flip_rate),
            "duration_p95_s": self.duration_p95_s,
        }


def parse_junit_xml(source: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML document into per-testcase results."""
    if isinstance(source, bytes):
        try:
            source = source.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError(f"JUnit XML is not valid UTF-8: {exc}") from exc
    if _FORBIDDEN_DECLARATION.search(source):
        raise JUnitParseError("JUnit XML must not contain DOCTYPE or ENTITY declarations")
    try:
        root = ET.fromstring(source)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected JUnit root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> CaseResult:
    name = case.get("name")
    if not name:
        raise JUnitParseError("testcase is missing a name attribute")
    classname = case.get("classname")
    test_id = f"{classname}::{name}" if classname else name
    raw_time = case.get("time", "0")
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")
    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id=test_id, outcome=outcome, duration_s=duration)


def aggregate_runs(runs: Sequence[Sequence[CaseResult]]) -> list[FlakinessReport]:
    """Classify every test seen across ``runs`` (oldest first), ranked for triage."""
    per_run = [_collapse_run(run) for run in runs]
    test_ids = sorted({test_id for run in per_run for test_id in run})
    reports = [_classify(test_id, per_run) for test_id in test_ids]
    return sorted(reports, key=_rank_key)


def analyze_junit_runs(documents: Sequence[str | bytes]) -> list[FlakinessReport]:
    """Parse JUnit XML documents ordered oldest to newest and classify their tests."""
    return aggregate_runs([parse_junit_xml(document) for document in documents])


def _collapse_run(run: Sequence[CaseResult]) -> dict[str, tuple[str, float]]:
    """Merge repeated testcases within one run: any failure wins, durations add up."""
    precedence = {SKIPPED: 0, PASSED: 1, FAILED: 2}
    collapsed: dict[str, tuple[str, float]] = {}
    for result in run:
        if result.test_id in collapsed:
            outcome, duration = collapsed[result.test_id]
            outcome = max(outcome, result.outcome, key=precedence.__getitem__)
            collapsed[result.test_id] = (outcome, duration + result.duration_s)
        else:
            collapsed[result.test_id] = (result.outcome, result.duration_s)
    return collapsed


def _classify(test_id: str, per_run: list[dict[str, tuple[str, float]]]) -> FlakinessReport:
    observations = [run.get(test_id, (MISSING, 0.0)) for run in per_run]
    history = tuple(outcome for outcome, _ in observations)
    executed = [outcome for outcome in history if outcome in (PASSED, FAILED)]
    durations = [duration for outcome, duration in observations if outcome in (PASSED, FAILED)]
    passed = executed.count(PASSED)
    failed = executed.count(FAILED)
    flips = sum(1 for before, after in zip(executed, executed[1:]) if before != after)

    if not executed:
        status = NEVER_RAN
    elif failed == 0:
        status = STABLE_PASS
    elif passed == 0:
        status = STABLE_FAIL
    elif flips == 1 and executed[-1] == FAILED:
        status = NEWLY_REGRESSED
    else:
        status = FLAKY

    return FlakinessReport(
        test_id=test_id,
        status=status,
        history=history,
        passed=passed,
        failed=failed,
        skipped=history.count(SKIPPED),
        pass_rate=Fraction(passed, len(executed)) if executed else None,
        flips=flips,
        flip_rate=Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0),
        duration_p95_s=_p95(durations),
    )


def _p95(durations: list[float]) -> float | None:
    """Nearest-rank 95th percentile."""
    if not durations:
        return None
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _rank_key(report: FlakinessReport) -> tuple[Fraction, int, str]:
    return (-report.flip_rate, -report.failed, report.test_id)


def render_json(reports: Sequence[FlakinessReport]) -> str:
    """Render ranked reports and per-status counts as deterministic JSON."""
    summary: dict[str, int] = {}
    for report in reports:
        summary[report.status] = summary.get(report.status, 0) + 1
    payload = {
        "summary": summary,
        "tests": [report.to_dict() for report in sorted(reports, key=_rank_key)],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(reports: Sequence[FlakinessReport]) -> str:
    """Render ranked reports as a Markdown triage table."""
    lines = [
        "| Rank | Test | Status | Pass rate | Failures | Flips | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, report in enumerate(sorted(reports, key=_rank_key), start=1):
        pass_rate = (
            "n/a"
            if report.pass_rate is None
            else f"{report.passed}/{report.passed + report.failed} ({float(report.pass_rate):.1%})"
        )
        p95 = "n/a" if report.duration_p95_s is None else f"{report.duration_p95_s:.3f}"
        history = " ".join(outcome[0].upper() for outcome in report.history)
        test_id = report.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {report.status} | {pass_rate} | {report.failed}"
            f" | {report.flips} | {p95} | {history} |"
        )
    return "\n".join(lines) + "\n"
