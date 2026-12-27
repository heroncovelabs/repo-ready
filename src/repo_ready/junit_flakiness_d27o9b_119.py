"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's JUnit XML is parsed with :mod:`xml.etree.ElementTree`.  Any
document containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected
before parsing (fail-closed), so no entities are ever defined or expanded.

Runs are given oldest first.  For every test, the outcomes of the runs in
which it actually executed (skips and absences are ignored) decide its
classification:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures;
* ``not_run`` -- the test never executed (skipped or absent in every run).

Pass rates are exact :class:`fractions.Fraction` values over executed runs
and the duration p95 uses the nearest-rank method over executed runs.
Reports are ranked by flakiness (number of pass/fail flips between
consecutive executed runs), then failure count, then identifier.
"""

from __future__ import annotations

import json
import math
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
NOT_RUN = "not_run"

_FAILURE_TAGS = frozenset({"failure", "error"})
_SUITE_TAGS = frozenset({"testsuites", "testsuite"})
# Status precedence when one test appears several times in a single run.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_CODES = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class TestOutcome:
    """The outcome of one test case in one run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history and classification of one test across runs.

    ``history`` holds one code per run, oldest first: ``P`` passed,
    ``F`` failed, ``S`` skipped and ``-`` absent.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: str
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction | None
    duration_p95: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "history": self.history,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "flips": self.flips,
            "pass_rate": _format_fraction(self.pass_rate),
            "duration_p95": self.duration_p95,
        }


def parse_junit_xml(source: str | bytes) -> list[TestOutcome]:
    """Return the test case outcomes of one JUnit XML report in document order."""
    if isinstance(source, bytes):
        try:
            source = source.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECL_RE.search(source):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(source)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in _SUITE_TAGS:
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> TestOutcome:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname", "").strip()
    identifier = f"{classname}.{name}" if classname else name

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
        raise JUnitParseError(f"invalid time for {identifier!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time for {identifier!r}")
    return TestOutcome(identifier, status, duration)


def classify_runs(runs: Sequence[Iterable[TestOutcome]]) -> list[TestFlakiness]:
    """Aggregate ordered runs (oldest first) into a ranked flakiness report."""
    per_run: list[dict[str, TestOutcome]] = []
    for outcomes in runs:
        merged: dict[str, TestOutcome] = {}
        for outcome in outcomes:
            previous = merged.get(outcome.identifier)
            merged[outcome.identifier] = (
                outcome if previous is None else _merge(previous, outcome)
            )
        per_run.append(merged)

    identifiers = sorted({ident for run in per_run for ident in run})
    report = [_summarize(ident, [run.get(ident) for run in per_run])
              for ident in identifiers]
    report.sort(key=lambda item: (-item.flips, -item.failed, item.identifier))
    return report


def analyze_junit_runs(documents: Sequence[str | bytes]) -> list[TestFlakiness]:
    """Parse ordered JUnit XML documents (oldest first) and classify them."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def _merge(first: TestOutcome, second: TestOutcome) -> TestOutcome:
    """Combine repeated entries of a test within one run: worst status wins."""
    status = max(first.status, second.status, key=_SEVERITY.__getitem__)
    return TestOutcome(first.identifier, status, max(first.duration, second.duration))


def _summarize(identifier: str, history: list[TestOutcome | None]) -> TestFlakiness:
    executed = [o for o in history if o is not None and o.status != SKIPPED]
    statuses = [o.status for o in executed]
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)
    skipped = sum(1 for o in history if o is not None and o.status == SKIPPED)
    flips = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(statuses, flips),
        history="".join(_HISTORY_CODES[o.status if o else None] for o in history),
        passed=passed,
        failed=failed,
        skipped=skipped,
        flips=flips,
        pass_rate=Fraction(passed, len(statuses)) if statuses else None,
        duration_p95=_p95([o.duration for o in executed]),
    )


def _classify(statuses: list[str], flips: int) -> str:
    if not statuses:
        return NOT_RUN
    if flips == 0:
        return STABLE_PASS if statuses[0] == PASSED else STABLE_FAIL
    if flips == 1 and statuses[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` without samples."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in exact integers
    return ordered[rank - 1]


def _format_fraction(value: Fraction | None) -> str | None:
    if value is None:
        return None
    return f"{value.numerator}/{value.denominator}"


def render_json(report: Sequence[TestFlakiness]) -> str:
    """Render the ranked report as deterministic, key-sorted JSON."""
    return json.dumps(
        {"tests": [item.to_dict() for item in report]}, indent=2, sort_keys=True
    ) + "\n"


def render_markdown(report: Sequence[TestFlakiness]) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | History | Flips | Failed "
        "| Pass rate | p95 (s) |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, item in enumerate(report, start=1):
        if item.pass_rate is None:
            pass_rate = "n/a"
        else:
            executed = item.passed + item.failed
            pass_rate = f"{float(item.pass_rate) * 100:.1f}% ({item.passed}/{executed})"
        p95 = "n/a" if item.duration_p95 is None else f"{item.duration_p95:.3f}"
        test = item.identifier.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test}` | {item.classification} | `{item.history}` "
            f"| {item.flips} | {item.failed} | {pass_rate} | {p95} |"
        )
    return "\n".join(lines) + "\n"
