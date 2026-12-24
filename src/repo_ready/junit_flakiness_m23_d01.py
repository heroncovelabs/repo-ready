"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML report (a ``<testsuites>`` or a bare
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree``. Reports that
contain a ``<!DOCTYPE`` or ``<!ENTITY`` declaration are rejected before parsing,
so entity-expansion and external-entity payloads never reach the parser.

``classify_runs`` aggregates the outcomes of ordered CI runs (oldest first).
Skipped executions are ignored; the remaining passes and failures (``failure``
and ``error`` both count as failures) classify each test as:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: earlier executions passed and every execution since the
  first failure failed (a single pass-to-fail transition);
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run have no outcome to classify and are listed
separately as ``skipped_only``. Pass rates are exact fractions and duration p95
uses the nearest-rank method, so results never depend on float interpolation.

``report_to_json`` and ``report_to_markdown`` render triage tables ranked by
flakiness (number of outcome flips), then failure count, then test id.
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

FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
ROOT_TAGS = ("testsuites", "testsuite")


class JunitFlakinessError(ValueError):
    """Raised when a JUnit report is unsafe, malformed or inconsistent."""


@dataclass(frozen=True)
class TestOutcome:
    """Result of one test case in one run."""

    __test__ = False  # keep pytest from collecting this class

    test_id: str
    status: str
    duration_s: float


@dataclass(frozen=True)
class TestSummary:
    """Aggregated outcome of one test across all runs."""

    __test__ = False

    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    duration_p95_s: float

    @property
    def executed(self) -> int:
        return self.passes + self.failures

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "executed": self.executed,
            "flips": self.flips,
            "pass_rate": round(float(self.pass_rate), 6),
            "pass_rate_exact": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "duration_p95_s": round(self.duration_p95_s, 6),
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked test summaries plus the ids of tests that never executed."""

    runs: int
    tests: tuple[TestSummary, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(xml_text: str | bytes) -> list[TestOutcome]:
    """Parse one JUnit XML report into per-test outcomes in document order.

    ``bytes`` must be UTF-8. Any DOCTYPE or ENTITY declaration, malformed XML,
    an unexpected root element, a non-numeric ``time`` or a test id repeated
    within the report raises :class:`JunitFlakinessError`.
    """
    if isinstance(xml_text, bytes):
        try:
            xml_text = xml_text.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JunitFlakinessError("JUnit XML must be UTF-8 encoded") from exc
    if not isinstance(xml_text, str):
        raise TypeError(f"xml_text must be str or bytes, not {type(xml_text).__name__}")
    if FORBIDDEN_DECLARATION_RE.search(xml_text):
        raise JunitFlakinessError("DOCTYPE/ENTITY declarations are not allowed in JUnit XML")

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise JunitFlakinessError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ROOT_TAGS:
        raise JunitFlakinessError(f"unexpected JUnit root element <{root.tag}>")

    outcomes: list[TestOutcome] = []
    seen: set[str] = set()
    for case in root.iter("testcase"):
        test_id = _test_id(case)
        if test_id in seen:
            raise JunitFlakinessError(f"duplicate test case {test_id!r} in one run")
        seen.add(test_id)
        outcomes.append(TestOutcome(test_id, _status(case), _duration(case, test_id)))
    return outcomes


def classify_runs(runs: Sequence[Sequence[TestOutcome]]) -> FlakinessReport:
    """Aggregate ordered runs (oldest first) into a ranked report."""
    history: dict[str, list[TestOutcome]] = {}
    for run in runs:
        for outcome in run:
            history.setdefault(outcome.test_id, []).append(outcome)

    summaries: list[TestSummary] = []
    skipped_only: list[str] = []
    for test_id, outcomes in history.items():
        executed = [outcome for outcome in outcomes if outcome.status != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        summaries.append(_summarise(test_id, executed, len(outcomes) - len(executed)))

    summaries.sort(key=lambda s: (-s.flips, -s.failures, s.test_id))
    return FlakinessReport(len(runs), tuple(summaries), tuple(sorted(skipped_only)))


def analyze_junit_runs(xml_runs: Sequence[str | bytes]) -> FlakinessReport:
    """Parse ordered JUnit XML reports (oldest first) and classify their tests."""
    return classify_runs([parse_junit_xml(xml_text) for xml_text in xml_runs])


def report_to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "runs": report.runs,
        "tests": [summary.to_dict() for summary in report.tests],
        "skipped_only": list(report.skipped_only),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def report_to_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        f"## Flaky test triage ({report.runs} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flips | Skips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, summary in enumerate(report.tests, start=1):
        pass_rate = (
            f"{summary.passes}/{summary.executed} ({float(summary.pass_rate) * 100:.2f}%)"
        )
        lines.append(
            f"| {rank} | `{_escape_cell(summary.test_id)}` | {summary.classification} "
            f"| {pass_rate} | {summary.failures} | {summary.flips} | {summary.skips} "
            f"| {summary.duration_p95_s:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_only]
    return "\n".join(lines) + "\n"


def _test_id(case: ET.Element) -> str:
    name = case.get("name", "").strip()
    if not name:
        raise JunitFlakinessError("testcase element without a name")
    classname = case.get("classname", "").strip()
    return f"{classname}::{name}" if classname else name


def _status(case: ET.Element) -> str:
    if case.find("failure") is not None or case.find("error") is not None:
        return FAILED
    if case.find("skipped") is not None:
        return SKIPPED
    return PASSED


def _duration(case: ET.Element, test_id: str) -> float:
    raw = case.get("time", "0").strip() or "0"
    try:
        duration = float(raw.replace(",", ""))
    except ValueError as exc:
        raise JunitFlakinessError(f"invalid time {raw!r} for {test_id!r}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JunitFlakinessError(f"invalid time {raw!r} for {test_id!r}")
    return duration


def _summarise(test_id: str, executed: list[TestOutcome], skips: int) -> TestSummary:
    statuses = [outcome.status for outcome in executed]
    passes = statuses.count(PASSED)
    failures = len(statuses) - passes
    flips = sum(1 for prev, cur in zip(statuses, statuses[1:]) if prev != cur)
    if failures == 0:
        classification = STABLE_PASS
    elif passes == 0:
        classification = STABLE_FAIL
    elif flips == 1 and statuses[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY
    return TestSummary(
        test_id=test_id,
        classification=classification,
        passes=passes,
        failures=failures,
        skips=skips,
        flips=flips,
        pass_rate=Fraction(passes, len(statuses)),
        duration_p95_s=_p95([outcome.duration_s for outcome in executed]),
    )


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile: the ceil(0.95 * n)-th smallest value."""
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)
    return ordered[rank - 1]


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
