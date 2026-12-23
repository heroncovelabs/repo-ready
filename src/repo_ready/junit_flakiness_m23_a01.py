"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is a JUnit XML document (``<testsuites>`` or a bare ``<testsuite>``)
parsed with :mod:`xml.etree.ElementTree`.  Any document mentioning a
``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before parsing, so no
entities are ever defined or expanded (fail-closed, even if the declaration
sits inside a CDATA section).

Runs are given oldest first.  For every test the executed (non-skipped)
outcomes are read in run order and classified as:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures.

Tests that were skipped in every run they appeared in are not classified and
are listed separately.  Pass rates are exact :class:`~fractions.Fraction`
values and the duration p95 uses the nearest-rank method over executed runs,
so all results are reproducible.  Reports are ranked by flip count, then
failure count (both descending), then test id.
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

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# When a test appears more than once in one run, the worst outcome wins.
_STATUS_PRECEDENCE = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_CODES = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}


@dataclass(frozen=True)
class TestOutcome:
    """One ``<testcase>`` result from a single run."""

    __test__ = False  # not a pytest test class

    test_id: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestVerdict:
    """The aggregated classification of one test across all runs.

    ``history`` holds one character per run: ``P`` passed, ``F`` failed,
    ``S`` skipped and ``-`` absent from that run.
    """

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    duration_p95: float
    history: str

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passed + self.failed


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked verdicts plus the ids of tests that never executed."""

    run_count: int
    verdicts: tuple[TestVerdict, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, test_id: str) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError(f"invalid time attribute for {test_id!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid time attribute for {test_id!r}")
    return duration


def _outcome(testcase: ET.Element) -> TestOutcome:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return TestOutcome(test_id, status, _parse_duration(testcase.get("time"), test_id))


def parse_junit_run(xml_text: str) -> tuple[TestOutcome, ...]:
    """Parse one JUnit XML report into its test outcomes in document order.

    A case with a ``<failure>`` or ``<error>`` child failed, one with a
    ``<skipped>`` child was skipped, and any other case passed.  Suites
    without test cases yield an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has a root other than ``<testsuites>`` or
            ``<testsuite>``, or carries an invalid ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")
    return tuple(
        _outcome(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; 0.0 for no samples."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(status == FAILED for status in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def aggregate_runs(runs: Sequence[Sequence[TestOutcome]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked report."""
    per_run: list[dict[str, str]] = []
    durations: dict[str, list[float]] = {}
    for outcomes in runs:
        statuses: dict[str, str] = {}
        for outcome in outcomes:
            previous = statuses.get(outcome.test_id)
            if previous is None or (
                _STATUS_PRECEDENCE[outcome.status] > _STATUS_PRECEDENCE[previous]
            ):
                statuses[outcome.test_id] = outcome.status
            samples = durations.setdefault(outcome.test_id, [])
            if outcome.status != SKIPPED:
                samples.append(outcome.duration)
        per_run.append(statuses)

    verdicts: list[TestVerdict] = []
    skipped_only: list[str] = []
    for test_id in sorted(durations):
        history = [statuses.get(test_id) for statuses in per_run]
        executed = [status for status in history if status in (PASSED, FAILED)]
        if not executed:
            skipped_only.append(test_id)
            continue
        passed = executed.count(PASSED)
        verdicts.append(
            TestVerdict(
                test_id=test_id,
                classification=_classify(executed),
                passed=passed,
                failed=len(executed) - passed,
                skipped=history.count(SKIPPED),
                flips=sum(a != b for a, b in zip(executed, executed[1:])),
                pass_rate=Fraction(passed, len(executed)),
                duration_p95=_p95(durations[test_id]),
                history="".join(_HISTORY_CODES[status] for status in history),
            )
        )
    verdicts.sort(key=lambda v: (-v.flips, -v.failed, v.test_id))
    return FlakinessReport(len(per_run), tuple(verdicts), tuple(skipped_only))


def analyze_junit_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports of ordered CI runs (oldest first) and classify."""
    return aggregate_runs([parse_junit_run(text) for text in xml_texts])


def _verdict_dict(verdict: TestVerdict) -> dict[str, object]:
    return {
        "classification": verdict.classification,
        "duration_p95": verdict.duration_p95,
        "executed": verdict.executed,
        "failed": verdict.failed,
        "flips": verdict.flips,
        "history": verdict.history,
        "pass_rate": str(verdict.pass_rate),
        "passed": verdict.passed,
        "skipped": verdict.skipped,
        "test_id": verdict.test_id,
    }


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON with sorted keys.

    ``pass_rate`` is the exact fraction as a string, e.g. ``"2/3"``.
    """
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [_verdict_dict(verdict) for verdict in report.verdicts],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranked order."""
    lines = [f"# Flaky test triage ({report.run_count} runs)", ""]
    if report.verdicts:
        lines += [
            "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) | History |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for rank, verdict in enumerate(report.verdicts, start=1):
            percent = float(verdict.pass_rate * 100)
            lines.append(
                f"| {rank} | `{_cell(verdict.test_id)}` | {verdict.classification}"
                f" | {verdict.pass_rate} ({percent:.2f}%) | {verdict.failed}"
                f" | {verdict.flips} | {verdict.duration_p95:.3f} | `{verdict.history}` |"
            )
    else:
        lines.append("_No executed tests._")
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- `{_cell(test_id)}`" for test_id in report.skipped_only]
    return "\n".join(lines) + "\n"
