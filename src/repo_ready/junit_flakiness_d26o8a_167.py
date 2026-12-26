"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any document that
mentions ``<!DOCTYPE`` or ``<!ENTITY`` is rejected before parsing (fail-closed),
so no internal or external entity is ever defined or expanded.

Runs are given oldest first.  For every test the pass/fail outcomes of the runs
in which it executed are aggregated; skipped runs and runs where the test is
absent do not count towards the pass rate.  Each test that executed at least
once is classified as:

* ``stable_pass``: it passed in every executed run;
* ``stable_fail``: it failed in every executed run;
* ``newly_regressed``: it passed in one or more runs, then failed in every run
  from some point up to the latest one, with no earlier failure;
* ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run they appeared in are listed separately.
Pass rates are exact :class:`~fractions.Fraction` values and the duration p95
uses the nearest-rank method over executed runs.  Reports are ranked by
flakiness (number of pass/fail flips), then failure count, then test id.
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
# Severity used when one report lists the same test more than once.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_CODES = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
_FORBIDDEN_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitXMLError(ValueError):
    """Raised when a JUnit report is malformed or carries a DTD/entity."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one report."""

    test_id: str
    status: str
    duration_s: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    duration_p95_s: float
    history: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable mapping of this record."""
        return {
            "classification": self.classification,
            "duration_p95_s": round(self.duration_p95_s, 6),
            "failed": self.failed,
            "flips": self.flips,
            "history": self.history,
            "pass_rate": float(self.pass_rate),
            "pass_rate_exact": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "passed": self.passed,
            "skipped": self.skipped,
            "test_id": self.test_id,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results plus tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(document: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML report into per-test results in report order.

    Raises :class:`JUnitXMLError` for DTD/entity declarations, malformed XML,
    an unexpected root element or an invalid ``time`` attribute.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitXMLError("JUnit report is not valid UTF-8") from exc
    if _FORBIDDEN_RE.search(document):
        raise JUnitXMLError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitXMLError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in _ROOT_TAGS:
        raise JUnitXMLError(f"unexpected root element <{root.tag}>")
    return [_parse_case(case) for case in root.iter("testcase")]


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name", "")
    classname = case.get("classname", "")
    test_id = f"{classname}.{name}" if classname else name
    if not test_id:
        raise JUnitXMLError("testcase without name or classname")
    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(test_id, status, _parse_duration(case.get("time")))


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise JUnitXMLError(f"invalid testcase time {raw!r}") from None
    if not math.isfinite(value) or value < 0:
        raise JUnitXMLError(f"invalid testcase time {raw!r}")
    return value


def analyze_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate per-run results (oldest run first) into a ranked report."""
    per_test: dict[str, list[CaseResult | None]] = {}
    for index, run in enumerate(runs):
        for result in run:
            slots = per_test.setdefault(result.test_id, [None] * len(runs))
            current = slots[index]
            if current is None or _SEVERITY[result.status] > _SEVERITY[current.status]:
                slots[index] = result

    tests = []
    skipped_only = []
    for test_id, slots in per_test.items():
        record = _aggregate(test_id, slots)
        if record is None:
            skipped_only.append(test_id)
        else:
            tests.append(record)
    tests.sort(key=lambda t: (-t.flips, -t.failed, t.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(sorted(skipped_only)))


def analyze_reports(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest run first) and aggregate them."""
    return analyze_runs([parse_junit_xml(document) for document in documents])


def _aggregate(test_id: str, slots: list[CaseResult | None]) -> TestFlakiness | None:
    history = "".join(_HISTORY_CODES[s.status if s else None] for s in slots)
    executed = [s for s in slots if s is not None and s.status != SKIPPED]
    if not executed:
        return None
    outcomes = "".join(_HISTORY_CODES[s.status] for s in executed)
    passed = outcomes.count("P")
    failed = outcomes.count("F")
    flips = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
    return TestFlakiness(
        test_id=test_id,
        classification=_classify(outcomes),
        passed=passed,
        failed=failed,
        skipped=history.count("S"),
        flips=flips,
        pass_rate=Fraction(passed, len(executed)),
        duration_p95_s=_p95([s.duration_s for s in executed]),
        history=history,
    )


def _classify(outcomes: str) -> str:
    if "F" not in outcomes:
        return STABLE_PASS
    if "P" not in outcomes:
        return STABLE_FAIL
    if re.fullmatch(r"P+F+", outcomes):
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty list."""
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)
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
    """Render the report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        rate = f"{test.passed}/{test.passed + test.failed} ({float(test.pass_rate):.1%})"
        lines.append(
            f"| {rank} | `{_escape(test.test_id)}` | {test.classification} | {rate} "
            f"| {test.failed} | {test.flips} | {test.duration_p95_s:.3f} | `{test.history}` |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- `{_escape(test_id)}`" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"


def _escape(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'")
