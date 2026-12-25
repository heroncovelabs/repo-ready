"""Classify flaky tests across an ordered series of JUnit XML CI runs.

Each run is parsed with :mod:`xml.etree.ElementTree`.  Any document that
mentions ``<!DOCTYPE`` or ``<!ENTITY`` anywhere is rejected before parsing
(fail-closed), so no internal or external entities are ever expanded.

Runs are given oldest first.  For every test the executed outcomes (passes
and failures, skipped runs excluded) are classified as:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures;
* ``skipped`` -- the test never executed (skipped or absent in every run).

Pass rates are exact :class:`~fractions.Fraction` values and the duration
p95 uses the nearest-rank method over the executed runs' ``time``
attributes.  The JSON and Markdown reports rank tests by flakiness (number of
pass/fail flips), then failure count, then identifier, so output is
deterministic for the same input.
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
NEVER_RUN = "skipped"

_FAILURE_TAGS = frozenset({"failure", "error"})
_STATUS_RANK = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_OUTCOME_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
_UNSAFE_MARKUP_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class UnsafeXMLError(ValueError):
    """Raised when a report contains DOCTYPE or ENTITY declarations."""


@dataclass(frozen=True)
class CaseResult:
    """One test case outcome within a single run."""

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    outcomes: tuple[str | None, ...]
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction | None
    duration_p95: float | None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view; the pass rate is an exact ratio."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "history": _history(self.outcomes),
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "flips": self.flips,
            "pass_rate": None if self.pass_rate is None else str(self.pass_rate),
            "duration_p95": self.duration_p95,
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


def _case_result(testcase: ET.Element) -> CaseResult:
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
    return CaseResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into results keyed by test identifier.

    Both ``<testsuites>`` and bare ``<testsuite>`` roots are accepted, and
    empty suites yield no results.  When an identifier repeats within a run
    (e.g. in-run retries) the worst outcome wins: failed over passed over
    skipped.

    Raises:
        UnsafeXMLError: if the document contains a DOCTYPE or ENTITY
            declaration.
        ValueError: if the document is empty, malformed, not a JUnit report,
            or has an invalid ``time`` attribute.  Messages never include
            document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _UNSAFE_MARKUP_RE.search(xml_text):
        raise UnsafeXMLError("JUnit XML with DOCTYPE/ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in {"testsuites", "testsuite"}:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    results: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        result = _case_result(element)
        previous = results.get(result.identifier)
        if previous is None or _STATUS_RANK[result.status] > _STATUS_RANK[previous.status]:
            results[result.identifier] = result
    return results


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` with no durations."""
    if not durations:
        return None
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    if not executed:
        return NEVER_RUN
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and all(status == FAILED for status in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def aggregate_runs(runs: Sequence[dict[str, CaseResult]]) -> list[TestFlakiness]:
    """Aggregate parsed runs (oldest first) into a ranked flakiness report."""
    identifiers = sorted({identifier for run in runs for identifier in run})
    report = []
    for identifier in identifiers:
        results = [run.get(identifier) for run in runs]
        outcomes = tuple(None if result is None else result.status for result in results)
        executed = [status for status in outcomes if status in (PASSED, FAILED)]
        passed = executed.count(PASSED)
        durations = [
            result.duration
            for result in results
            if result is not None
            and result.status != SKIPPED
            and result.duration is not None
        ]
        report.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(executed),
                outcomes=outcomes,
                passed=passed,
                failed=len(executed) - passed,
                skipped=outcomes.count(SKIPPED),
                flips=sum(1 for a, b in zip(executed, executed[1:]) if a != b),
                pass_rate=Fraction(passed, len(executed)) if executed else None,
                duration_p95=_p95(durations),
            )
        )
    report.sort(key=lambda item: (-item.flips, -item.failed, item.identifier))
    return report


def classify_runs(xml_runs: Sequence[str]) -> list[TestFlakiness]:
    """Parse JUnit XML reports (oldest first) and return the ranked report."""
    return aggregate_runs([parse_junit_run(text) for text in xml_runs])


def _history(outcomes: Sequence[str | None]) -> str:
    """Compact per-run history, e.g. ``PPF-S`` (``-`` means absent)."""
    return "".join(_OUTCOME_SYMBOLS[status] for status in outcomes)


def render_json(report: Sequence[TestFlakiness]) -> str:
    """Render the ranked report as deterministic JSON."""
    return json.dumps([item.to_dict() for item in report], indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: Sequence[TestFlakiness]) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Flips | Failed | Passed | Skipped "
        "| Pass rate | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, item in enumerate(report, start=1):
        pass_rate = "n/a" if item.pass_rate is None else (
            f"{item.pass_rate} ({float(item.pass_rate):.2%})"
        )
        p95 = "n/a" if item.duration_p95 is None else f"{item.duration_p95:.3f}"
        lines.append(
            f"| {rank} | `{_escape_cell(item.identifier)}` | {item.classification} "
            f"| {item.flips} | {item.failed} | {item.passed} | {item.skipped} "
            f"| {pass_rate} | {p95} | `{_history(item.outcomes)}` |"
        )
    return "\n".join(lines) + "\n"
