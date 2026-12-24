"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Documents that
contain a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing (fail-closed), so no entities are ever defined or expanded.

Outcomes are aggregated per test identifier (``classname.name``) across the
runs, oldest first.  Skipped executions are ignored for classification, pass
rates and durations; a test that was never executed is left out of the report
because it has no outcome to classify.  The executed outcomes classify a test
as:

* ``stable_pass`` -- every execution passed;
* ``stable_fail`` -- every execution failed;
* ``newly_regressed`` -- one or more passes followed only by failures up to
  the latest run (a single pass-to-fail transition);
* ``flaky`` -- any other mix of passes and failures.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method, so results never depend on float interpolation.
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
_FORBIDDEN_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_STATUS_RANK = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S"}


@dataclass(frozen=True)
class TestResult:
    """The outcome of one ``<testcase>`` in a single run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history and classification of one test across runs.

    ``history`` holds one symbol per run, oldest first: ``P`` passed, ``F``
    failed, ``S`` skipped and ``-`` absent from that run.  ``flips`` counts
    status changes between consecutive executed (non-skipped) outcomes.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    duration_p95: float
    history: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable mapping; the pass rate is ``"n/d"``."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "flips": self.flips,
            "pass_rate": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "duration_p95": self.duration_p95,
            "history": self.history,
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; a missing value counts as zero seconds."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("invalid testcase time attribute")
    return duration


def _testcase_result(testcase: ET.Element) -> TestResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return TestResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_xml(xml_text: str) -> tuple[TestResult, ...]:
    """Parse one JUnit XML report into per-test results.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected.  When an identifier occurs more than once in
    the report (for example re-runs), the results are merged: failed beats
    passed beats skipped and the longest duration is kept.  Results are
    returned sorted by identifier.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has an unexpected root or an invalid ``time``.
            The message never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    merged: dict[str, TestResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        result = _testcase_result(element)
        previous = merged.get(result.identifier)
        if previous is not None:
            status = max(previous.status, result.status, key=_STATUS_RANK.__getitem__)
            result = TestResult(
                result.identifier, status, max(previous.duration, result.duration)
            )
        merged[result.identifier] = result
    return tuple(merged[identifier] for identifier in sorted(merged))


def _p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of non-empty ``durations``."""
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed outcomes, oldest first."""
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if outcomes[0] == PASSED and PASSED not in outcomes[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> tuple[TestFlakiness, ...]:
    """Aggregate results of ordered runs (oldest first) and classify each test.

    The report is ranked by flips (most flaky first), then failures, both
    descending, then identifier ascending.
    """
    histories: dict[str, list[TestResult | None]] = {}
    for index, run in enumerate(runs):
        for result in run:
            history = histories.setdefault(result.identifier, [None] * len(runs))
            history[index] = result

    report = []
    for identifier, history in histories.items():
        executed = [r for r in history if r is not None and r.status != SKIPPED]
        if not executed:
            continue
        outcomes = [r.status for r in executed]
        passes = outcomes.count(PASSED)
        report.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(outcomes),
                passes=passes,
                failures=outcomes.count(FAILED),
                skips=sum(1 for r in history if r is not None and r.status == SKIPPED),
                flips=sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b),
                pass_rate=Fraction(passes, len(outcomes)),
                duration_p95=_p95([r.duration for r in executed]),
                history="".join(
                    "-" if r is None else _HISTORY_SYMBOLS[r.status] for r in history
                ),
            )
        )
    report.sort(key=lambda t: (-t.flips, -t.failures, t.identifier))
    return tuple(report)


def analyze_junit_runs(xml_reports: Sequence[str]) -> tuple[TestFlakiness, ...]:
    """Parse ordered JUnit XML reports (oldest first) and classify every test."""
    return classify_runs([parse_junit_xml(text) for text in xml_reports])


def render_json(report: Sequence[TestFlakiness]) -> str:
    """Render the ranked report as deterministic JSON with sorted keys."""
    return json.dumps(
        {"tests": [entry.to_dict() for entry in report]}, indent=2, sort_keys=True
    ) + "\n"


def _escape_cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: Sequence[TestFlakiness]) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, entry in enumerate(report, start=1):
        rate = entry.pass_rate
        lines.append(
            f"| {rank} | {_escape_cell(entry.identifier)} | {entry.classification} "
            f"| {rate.numerator}/{rate.denominator} | {entry.failures} "
            f"| {entry.flips} | {entry.duration_p95:.3f} | `{entry.history}` |"
        )
    return "\n".join(lines) + "\n"
