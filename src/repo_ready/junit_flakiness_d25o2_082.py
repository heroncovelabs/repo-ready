"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` turns one JUnit XML report (a ``<testsuites>`` or a single
``<testsuite>`` root) into per-test outcomes using the stdlib
``xml.etree.ElementTree``. Documents that mention ``<!DOCTYPE`` or
``<!ENTITY`` anywhere are rejected before parsing, so no entity expansion can
happen; the check is deliberately fail-closed and also rejects such text
inside comments or CDATA.

``classify_runs`` aggregates outcomes across CI runs ordered oldest first.
Skipped outcomes do not count as executions; a test that was only ever
skipped is left out of the report. Each remaining test is classified as:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: one or more passes followed only by failures, so the
  latest execution failed and the test never recovered;
- ``flaky``: any other mix of passes and failures.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method over executed runs. ``render_json`` and
``render_markdown`` emit byte-for-byte deterministic triage output ranked by
flips between pass and fail, then failure count, then test id.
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
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = ("testsuites", "testsuite")


@dataclass(frozen=True)
class TestOutcome:
    """Result of one test case in a single run."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestReport:
    """Aggregated history of one test across ordered runs."""

    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    flips: int
    duration_p95: float

    @property
    def executions(self) -> int:
        return self.passes + self.failures

    @property
    def pass_rate(self) -> Fraction:
        return Fraction(self.passes, self.executions)

    def to_dict(self) -> dict[str, object]:
        rate = self.pass_rate
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "executions": self.executions,
            "failures": self.failures,
            "flips": self.flips,
            "pass_rate": f"{rate.numerator}/{rate.denominator}",
            "passes": self.passes,
            "skips": self.skips,
            "test_id": self.test_id,
        }


def parse_junit_xml(document: str | bytes) -> list[TestOutcome]:
    """Parse a JUnit XML report into outcomes sorted by test id.

    Bytes must be UTF-8. A test case with a ``<failure>`` or ``<error>``
    child failed, one with ``<skipped>`` was skipped, any other passed. When
    a test id repeats within the report, a failure outranks a pass, which
    outranks a skip, and durations are summed.

    Raises:
        ValueError: for DOCTYPE/ENTITY declarations, malformed XML, a root
            other than ``testsuites``/``testsuite``, or an invalid ``time``.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("JUnit XML bytes must be UTF-8") from exc
    if not isinstance(document, str):
        raise TypeError(f"document must be str or bytes, not {type(document).__name__}")
    if _FORBIDDEN_DECL_RE.search(document):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise ValueError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in _ROOT_TAGS:
        raise ValueError(f"unexpected JUnit XML root element: {root.tag!r}")

    results: dict[str, TestOutcome] = {}
    for case in root.iter("testcase"):
        current = TestOutcome(_test_id(case), _outcome(case), _duration(case))
        previous = results.get(current.test_id)
        if previous is not None:
            current = TestOutcome(
                current.test_id,
                max(previous.outcome, current.outcome, key=_OUTCOME_SEVERITY.__getitem__),
                previous.duration + current.duration,
            )
        results[current.test_id] = current
    return [results[test_id] for test_id in sorted(results)]


def classify_runs(runs: Sequence[Sequence[TestOutcome]]) -> list[TestReport]:
    """Aggregate per-run outcomes (oldest run first) into ranked reports."""
    history: dict[str, list[TestOutcome]] = {}
    for run in runs:
        for result in run:
            history.setdefault(result.test_id, []).append(result)

    reports = []
    for test_id, results in history.items():
        executed = [result for result in results if result.outcome != SKIPPED]
        if not executed:
            continue
        sequence = [result.outcome for result in executed]
        passes = sequence.count(PASSED)
        failures = len(sequence) - passes
        flips = sum(1 for before, after in zip(sequence, sequence[1:]) if before != after)
        reports.append(
            TestReport(
                test_id=test_id,
                classification=_classify(sequence, flips),
                passes=passes,
                failures=failures,
                skips=len(results) - len(executed),
                flips=flips,
                duration_p95=_p95([result.duration for result in executed]),
            )
        )
    return sorted(reports, key=lambda report: (-report.flips, -report.failures, report.test_id))


def render_json(reports: Sequence[TestReport]) -> str:
    """Render reports and a per-classification summary as sorted JSON."""
    summary = {name: 0 for name in CLASSIFICATIONS}
    for report in reports:
        summary[report.classification] += 1
    payload = {"summary": summary, "tests": [report.to_dict() for report in reports]}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(reports: Sequence[TestReport]) -> str:
    """Render reports as a Markdown triage table in ranking order."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, report in enumerate(reports, start=1):
        test_id = report.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {report.classification} "
            f"| {report.passes}/{report.executions} | {report.failures} "
            f"| {report.flips} | {report.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"


def _test_id(case: ET.Element) -> str:
    name = case.get("name", "").strip()
    if not name:
        raise ValueError("JUnit testcase is missing a name")
    classname = case.get("classname", "").strip()
    return f"{classname}::{name}" if classname else name


def _outcome(case: ET.Element) -> str:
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
        raise ValueError(f"invalid testcase time: {raw!r}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid testcase time: {raw!r}")
    return duration


def _classify(sequence: list[str], flips: int) -> str:
    if flips == 0:
        return STABLE_PASS if sequence[0] == PASSED else STABLE_FAIL
    if flips == 1 and sequence[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile: the ceil(0.95 * n)-th smallest value."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]
