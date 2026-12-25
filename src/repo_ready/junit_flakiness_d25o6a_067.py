"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree`.  Documents
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing (fail-closed), so no entity is ever defined or expanded.

Runs are given oldest first.  For every test the executed (non-skipped)
outcomes are folded into one :class:`TestFlakiness` record:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures, i.e. a
  single pass-to-fail transition that is still failing in the latest run;
* ``flaky`` -- any other mix of passes and failures.

Tests that were skipped in every run they appear in have no executed outcome
and are listed separately in :attr:`FlakinessReport.skipped_only`.

Pass rates are exact :class:`fractions.Fraction` values over executed runs
(rendered as unreduced ``passed/executed`` strings) and the duration p95
uses the nearest-rank method over executed runs.  Reports are ranked by
flip count (outcome changes between consecutive executed runs),
then failure count, both descending, then test id.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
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
_SUITE_TAGS = frozenset({"testsuites", "testsuite"})
# Severity used to merge repeated entries of one test within a single run.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class TestCaseResult:
    """The outcome of one test case in one run."""

    __test__ = False  # not a pytest test class

    test_id: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    executed: int
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    duration_p95: float
    last_status: str

    @property
    def pass_ratio(self) -> str:
        """The pass rate as an unreduced ``passed/executed`` string."""
        return f"{self.passed}/{self.executed}"

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "executed": self.executed,
            "failed": self.failed,
            "flips": self.flips,
            "last_status": self.last_status,
            "pass_rate": self.pass_ratio,
            "passed": self.passed,
            "skipped": self.skipped,
            "test_id": self.test_id,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test records plus the ids of tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(document: str | bytes) -> list[TestCaseResult]:
    """Parse one JUnit XML report into test case results in document order."""
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_RE.search(document):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    # ElementTree rejects str input that carries an encoding declaration.
    try:
        root = ET.fromstring(document.encode("utf-8"))
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in _SUITE_TAGS:
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> TestCaseResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}.{name}" if classname else name

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED

    raw_time = case.get("time", "0").strip() or "0"
    try:
        duration = float(raw_time)
    except ValueError:
        raise JUnitParseError(f"invalid time for {test_id!r}") from None
    if not duration >= 0 or duration == float("inf"):
        raise JUnitParseError(f"invalid time for {test_id!r}")
    return TestCaseResult(test_id, status, duration)


def classify_runs(
    runs: Sequence[Iterable[TestCaseResult]],
) -> FlakinessReport:
    """Aggregate ordered runs (oldest first) into a ranked flakiness report.

    A test reported several times within one run (for example by a retry
    plugin) counts once for that run with its worst outcome and its longest
    duration.
    """
    history: dict[str, list[TestCaseResult]] = {}
    for run in runs:
        merged: dict[str, TestCaseResult] = {}
        for result in run:
            previous = merged.get(result.test_id)
            if previous is not None:
                result = TestCaseResult(
                    result.test_id,
                    max(previous.status, result.status, key=_SEVERITY.__getitem__),
                    max(previous.duration, result.duration),
                )
            merged[result.test_id] = result
        for test_id, result in merged.items():
            history.setdefault(test_id, []).append(result)

    tests = []
    skipped_only = []
    for test_id, results in history.items():
        stats = _aggregate(test_id, results)
        if stats is None:
            skipped_only.append(test_id)
        else:
            tests.append(stats)
    tests.sort(key=lambda t: (-t.flips, -t.failed, t.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(sorted(skipped_only)))


def _aggregate(
    test_id: str, results: Sequence[TestCaseResult]
) -> TestFlakiness | None:
    executed = [r for r in results if r.status != SKIPPED]
    if not executed:
        return None
    statuses = [r.status for r in executed]
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)
    flips = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    return TestFlakiness(
        test_id=test_id,
        classification=_classify(statuses, flips),
        executed=len(executed),
        passed=passed,
        failed=failed,
        skipped=len(results) - len(executed),
        flips=flips,
        pass_rate=Fraction(passed, len(executed)),
        duration_p95=_p95([r.duration for r in executed]),
        last_status=statuses[-1],
    )


def _classify(statuses: Sequence[str], flips: int) -> str:
    if flips == 0:
        return STABLE_PASS if statuses[0] == PASSED else STABLE_FAIL
    if flips == 1 and statuses[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile: the ceil(0.95 * n)-th smallest value."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [test.to_dict() for test in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a ranked Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flips"
        " | Skipped | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        percent = float(test.pass_rate * 100)
        lines.append(
            f"| {rank} | {_escape_cell(test.test_id)} | {test.classification}"
            f" | {test.pass_ratio} ({percent:.2f}%)"
            f" | {test.failed} | {test.flips} | {test.skipped}"
            f" | {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- {_escape_cell(t)}" for t in report.skipped_only]
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
