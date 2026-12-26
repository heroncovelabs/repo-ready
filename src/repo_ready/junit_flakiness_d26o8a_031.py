"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is one JUnit XML document (a ``<testsuites>`` or ``<testsuite>``
root).  Documents are parsed with :mod:`xml.etree.ElementTree`; any document
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing, so entities are never defined or expanded.

Runs are given oldest first.  For every test, only runs where it passed or
failed count as executions; skipped and absent runs are ignored.  Over the
ordered executions a test is classified as:

* ``stable_pass`` - every execution passed;
* ``stable_fail`` - every execution failed;
* ``newly_regressed`` - one or more passes followed only by failures, i.e. it
  broke once and has failed ever since;
* ``flaky`` - any other mix of passes and failures.

Tests that were never executed (skipped in every run they appear in) are
listed separately as skipped-only.  Reports are ranked by flakiness (number of
pass/fail flips between consecutive executions), then failure count, then
test identifier, so output is fully deterministic.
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
ABSENT = "absent"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_FAILURE_TAGS = frozenset({"failure", "error"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# Within one run a test may appear several times (e.g. retries); the worst
# outcome wins.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", ABSENT: "-"}


class JUnitFlakinessError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case within a single run."""

    test_id: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    flips: int
    duration_p95: float
    history: tuple[str, ...]

    @property
    def executions(self) -> int:
        return self.passes + self.failures

    @property
    def pass_rate(self) -> Fraction:
        return Fraction(self.passes, self.executions)

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "executions": self.executions,
            "failures": self.failures,
            "flips": self.flips,
            "history": list(self.history),
            "pass_rate": f"{self.passes}/{self.executions}",
            "passes": self.passes,
            "skips": self.skips,
            "test_id": self.test_id,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results plus tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]

    def counts(self) -> dict[str, int]:
        counts = dict.fromkeys(CLASSIFICATIONS, 0)
        for test in self.tests:
            counts[test.classification] += 1
        return counts


def parse_junit_xml(document: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML run into per-test results sorted by test id."""
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitFlakinessError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECL_RE.search(document):
        raise JUnitFlakinessError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitFlakinessError(f"invalid JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitFlakinessError(f"unexpected root element <{root.tag}>")

    merged: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        result = _parse_case(case)
        previous = merged.get(result.test_id)
        if previous is not None:
            status = max(
                previous.status, result.status, key=_OUTCOME_SEVERITY.__getitem__
            )
            result = CaseResult(
                result.test_id, status, previous.duration + result.duration
            )
        merged[result.test_id] = result
    return [merged[test_id] for test_id in sorted(merged)]


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name")
    if not name:
        raise JUnitFlakinessError("<testcase> is missing a name")
    classname = case.get("classname")
    test_id = f"{classname}.{name}" if classname else name

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED

    raw_time = case.get("time", "0")
    try:
        duration = float(raw_time)
    except ValueError:
        duration = math.nan
    if not math.isfinite(duration) or duration < 0:
        raise JUnitFlakinessError(f"invalid time {raw_time!r} for {test_id}")
    return CaseResult(test_id, status, duration)


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked flakiness report."""
    test_ids = sorted({result.test_id for run in runs for result in run})
    by_run = [{result.test_id: result for result in run} for run in runs]

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        observed = [run[test_id] for run in by_run if test_id in run]
        executed = [result for result in observed if result.status != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        outcomes = [result.status for result in executed]
        tests.append(
            TestFlakiness(
                test_id=test_id,
                classification=_classify(outcomes),
                passes=outcomes.count(PASSED),
                failures=outcomes.count(FAILED),
                skips=len(observed) - len(executed),
                flips=sum(a != b for a, b in zip(outcomes, outcomes[1:])),
                duration_p95=_p95([result.duration for result in executed]),
                history=tuple(
                    run[test_id].status if test_id in run else ABSENT
                    for run in by_run
                ),
            )
        )
    tests.sort(key=lambda t: (-t.flips, -t.failures, t.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(skipped_only))


def _classify(outcomes: Sequence[str]) -> str:
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if first_failure > 0 and PASSED not in outcomes[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile: always one of the observed samples."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) without floats
    return ordered[rank - 1]


def analyze_documents(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML documents of ordered runs and classify their tests."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "counts": report.counts(),
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [test.to_dict() for test in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render a Markdown triage table of every test that is not stable_pass."""
    counts = report.counts()
    summary = ", ".join(f"{name}: {counts[name]}" for name in CLASSIFICATIONS)
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.run_count}. {summary}, "
        f"skipped_only: {len(report.skipped_only)}.",
        "",
    ]
    triage = [test for test in report.tests if test.classification != STABLE_PASS]
    if not triage:
        lines.append("No failing or flaky tests.")
        return "\n".join(lines) + "\n"
    lines += [
        "| Rank | Test | Classification | Pass rate | Failures | Flips "
        "| p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(triage, start=1):
        history = " ".join(_HISTORY_SYMBOLS[status] for status in test.history)
        lines.append(
            f"| {rank} | {_escape_cell(test.test_id)} | {test.classification} "
            f"| {test.passes}/{test.executions} "
            f"({float(test.pass_rate) * 100:.2f}%) | {test.failures} "
            f"| {test.flips} | {test.duration_p95:.3f} | {history} |"
        )
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
