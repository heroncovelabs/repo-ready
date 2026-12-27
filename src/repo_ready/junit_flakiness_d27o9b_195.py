"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is parsed with :func:`parse_junit_xml` into a mapping of test id to
:class:`TestRun`.  :func:`classify_runs` aggregates those mappings, given
oldest run first, into one :class:`TestReport` per test:

* ``stable_pass`` - every executed run passed.
* ``stable_fail`` - every executed run failed.
* ``newly_regressed`` - one or more passes followed only by failures, so the
  test broke once and has stayed broken.
* ``flaky`` - any other mix of passes and failures.

Skipped runs are not executions: they count towards ``skipped`` but not
towards the pass rate, the flip rate or the duration p95.  Tests that were
skipped in every run cannot be classified and are reported separately.

Security: any document containing ``<!DOCTYPE`` or ``<!ENTITY`` is rejected
before it reaches :mod:`xml.etree.ElementTree`, so entities are never defined
or expanded.  Failure messages and captured output are dropped.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FAILURE_TAGS = frozenset({"failure", "error"})
_FORBIDDEN_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_STATUS_RANK = {FLAKY: 0, NEWLY_REGRESSED: 1, STABLE_FAIL: 2, STABLE_PASS: 3}


class JunitXmlError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class TestRun:
    """The outcome of one test case in one CI run."""

    __test__ = False  # not a pytest test class

    outcome: str
    duration: float


@dataclass(frozen=True)
class TestReport:
    """Aggregated outcome of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    status: str
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flip_rate: float
    duration_p95: float

    @property
    def executed(self) -> int:
        return self.passed + self.failed

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "status": self.status,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "executed": self.executed,
            "pass_rate": self.pass_rate,
            "flip_rate": self.flip_rate,
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessSummary:
    """Ranked reports plus the ids of tests that never executed."""

    reports: tuple[TestReport, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(xml_text: str) -> dict[str, TestRun]:
    """Parse one JUnit XML document into ``{test_id: TestRun}``.

    The root may be ``<testsuites>`` or a single ``<testsuite>``.  Test ids are
    ``classname::name`` (or ``name`` without a classname).  A test id that
    appears twice in one document is rejected as ambiguous.
    """
    if _FORBIDDEN_RE.search(xml_text):
        raise JunitXmlError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise JunitXmlError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in {"testsuites", "testsuite"}:
        raise JunitXmlError(f"unexpected root element: {root.tag!r}")

    results: dict[str, TestRun] = {}
    for case in root.iter("testcase"):
        test_id = _test_id(case)
        if test_id in results:
            raise JunitXmlError(f"duplicate test case: {test_id!r}")
        results[test_id] = TestRun(_outcome(case), _duration(case, test_id))
    return results


def classify_runs(runs: Sequence[Mapping[str, TestRun]]) -> FlakinessSummary:
    """Aggregate per-run results, given oldest run first, into ranked reports.

    Reports are ranked by flip rate (descending), then failure count
    (descending), then status and test id, so the output is deterministic.
    """
    history: dict[str, list[TestRun]] = {}
    for run in runs:
        for test_id, result in run.items():
            history.setdefault(test_id, []).append(result)

    reports = []
    skipped_only = []
    for test_id in sorted(history):
        report = _build_report(test_id, history[test_id])
        if report is None:
            skipped_only.append(test_id)
        else:
            reports.append(report)
    reports.sort(
        key=lambda r: (-r.flip_rate, -r.failed, _STATUS_RANK[r.status], r.test_id)
    )
    return FlakinessSummary(tuple(reports), tuple(skipped_only))


def to_json(summary: FlakinessSummary) -> str:
    """Render the summary as deterministic, key-sorted JSON."""
    payload = {
        "tests": [report.to_dict() for report in summary.reports],
        "skipped_only": list(summary.skipped_only),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def to_markdown(summary: FlakinessSummary) -> str:
    """Render the ranked reports as a Markdown triage table."""
    lines = [
        "| Rank | Test | Status | Pass rate | Flip rate | Failed | Skipped "
        "| p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, report in enumerate(summary.reports, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(report.test_id)} | {report.status} "
            f"| {report.passed}/{report.executed} ({report.pass_rate:.2%}) "
            f"| {report.flip_rate:.2%} | {report.failed} | {report.skipped} "
            f"| {report.duration_p95:.3f} |"
        )
    if summary.skipped_only:
        skipped = ", ".join(f"`{test_id}`" for test_id in summary.skipped_only)
        lines.extend(["", f"Skipped in every run: {skipped}"])
    return "\n".join(lines) + "\n"


def duration_p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of ``durations`` (0.0 if empty)."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _build_report(test_id: str, results: list[TestRun]) -> TestReport | None:
    executed = [r for r in results if r.outcome != SKIPPED]
    if not executed:
        return None
    outcomes = [r.outcome for r in executed]
    passed = outcomes.count(PASSED)
    failed = len(outcomes) - passed
    flips = sum(1 for prev, cur in zip(outcomes, outcomes[1:]) if prev != cur)
    return TestReport(
        test_id=test_id,
        status=_status(outcomes, flips),
        passed=passed,
        failed=failed,
        skipped=len(results) - len(executed),
        pass_rate=passed / len(outcomes),
        flip_rate=flips / (len(outcomes) - 1) if len(outcomes) > 1 else 0.0,
        duration_p95=duration_p95([r.duration for r in executed]),
    )


def _status(outcomes: list[str], flips: int) -> str:
    if flips == 0:
        return STABLE_PASS if outcomes[0] == PASSED else STABLE_FAIL
    if flips == 1 and outcomes[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _test_id(case: ET.Element) -> str:
    name = case.get("name", "").strip()
    if not name:
        raise JunitXmlError("testcase without a name")
    classname = case.get("classname", "").strip()
    return f"{classname}::{name}" if classname else name


def _outcome(case: ET.Element) -> str:
    tags = {child.tag for child in case}
    if tags & _FAILURE_TAGS:
        return FAILED
    if "skipped" in tags:
        return SKIPPED
    return PASSED


def _duration(case: ET.Element, test_id: str) -> float:
    raw = case.get("time", "0").strip() or "0"
    try:
        value = float(raw)
    except ValueError:
        raise JunitXmlError(f"invalid time for {test_id!r}: {raw!r}") from None
    if not math.isfinite(value) or value < 0:
        raise JunitXmlError(f"invalid time for {test_id!r}: {raw!r}")
    return value


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
