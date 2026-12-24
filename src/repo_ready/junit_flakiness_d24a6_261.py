"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>``) parsed with :mod:`xml.etree.ElementTree`.  Documents that
contain a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing, so no internal or external entity is ever defined or
expanded.  The check is deliberately fail-closed: such text inside comments
or CDATA is rejected too.

Runs are aggregated oldest first.  Skipped outcomes are not executions: they
do not affect pass rates, durations or classification.  Every test executed
at least once gets one classification:

* ``stable_pass`` -- passed in every executed run;
* ``stable_fail`` -- failed in every executed run;
* ``newly_regressed`` -- passed, then failed in every run since its first
  failure (including the latest one);
* ``flaky`` -- any other mix of passes and failures.

Tests that were skipped (or absent) in every run are listed separately as
never executed.  Pass rates are exact :class:`fractions.Fraction` values and
the duration p95 uses the nearest-rank method, so results never depend on
floating point interpolation.  Reports are ranked by flakiness (the number of
pass/fail flips between consecutive executions), then failure count, then
test identifier.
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

_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# Within one run a test listed more than once takes its most severe outcome.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class UnsafeXMLError(ValueError):
    """Raised when a report declares a DOCTYPE or ENTITY."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestHistory:
    """Aggregated outcomes of one test across the ordered runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    outcomes: tuple[str | None, ...]
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view; ``pass_rate`` is ``"n/d"``."""
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "failed": self.failed,
            "flips": self.flips,
            "identifier": self.identifier,
            "outcomes": list(self.outcomes),
            "pass_rate": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "passed": self.passed,
            "skipped": self.skipped,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked test histories plus tests that never executed."""

    run_count: int
    tests: tuple[TestHistory, ...]
    never_executed: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; missing or empty means zero seconds."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw.replace(",", ""))
    except ValueError:
        raise ValueError(f"invalid testcase time {raw!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid testcase time {raw!r}")
    return value


def _case_result(testcase: ET.Element) -> CaseResult:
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
    return CaseResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case results.

    Results are sorted by identifier.  A test listed several times in the
    same report is merged: failure beats pass beats skip, and durations are
    summed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        UnsafeXMLError: if the document contains a DOCTYPE or ENTITY
            declaration.
        ValueError: if the document is malformed, its root is not
            ``<testsuites>``/``<testsuite>``, or a ``time`` is invalid.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECLARATION_RE.search(xml_text):
        raise UnsafeXMLError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    merged: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        case = _case_result(element)
        previous = merged.get(case.identifier)
        if previous is not None:
            status = max(previous.status, case.status, key=_SEVERITY.__getitem__)
            case = CaseResult(case.identifier, status, previous.duration + case.duration)
        merged[case.identifier] = case
    return tuple(merged[identifier] for identifier in sorted(merged))


def _p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of non-empty ``durations``."""
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed (pass/fail) outcomes."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _history(identifier: str, results: Sequence[CaseResult | None]) -> TestHistory | None:
    """Aggregate one test's per-run results, or ``None`` if never executed."""
    executed = [r for r in results if r is not None and r.status != SKIPPED]
    if not executed:
        return None
    statuses = [r.status for r in executed]
    passed = statuses.count(PASSED)
    return TestHistory(
        identifier=identifier,
        classification=_classify(statuses),
        outcomes=tuple(None if r is None else r.status for r in results),
        passed=passed,
        failed=statuses.count(FAILED),
        skipped=sum(1 for r in results if r is not None and r.status == SKIPPED),
        flips=sum(1 for a, b in zip(statuses, statuses[1:]) if a != b),
        pass_rate=Fraction(passed, len(statuses)),
        duration_p95=_p95([r.duration for r in executed]),
    )


def classify_runs(runs: Iterable[Iterable[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked report.

    A test missing from a run is recorded as ``None`` in its outcomes and,
    like a skip, does not count as an execution.
    """
    per_run = [{case.identifier: case for case in run} for run in runs]
    identifiers = sorted({identifier for run in per_run for identifier in run})

    histories: list[TestHistory] = []
    never_executed: list[str] = []
    for identifier in identifiers:
        history = _history(identifier, [run.get(identifier) for run in per_run])
        if history is None:
            never_executed.append(identifier)
        else:
            histories.append(history)
    histories.sort(key=lambda h: (-h.flips, -h.failed, h.identifier))
    return FlakinessReport(len(per_run), tuple(histories), tuple(never_executed))


def classify_junit_reports(xml_reports: Iterable[str]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest run first) and classify their tests."""
    return classify_runs(parse_junit_run(text) for text in xml_reports)


def render_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic JSON with sorted keys."""
    payload = {
        "never_executed": list(report.never_executed),
        "run_count": report.run_count,
        "tests": [history.to_dict() for history in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    """Escape characters that would break a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a ranked Markdown triage table."""
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, h in enumerate(report.tests, start=1):
        rate = f"{h.pass_rate.numerator}/{h.pass_rate.denominator}"
        lines.append(
            f"| {rank} | {_escape_cell(h.identifier)} | {h.classification} | {rate} "
            f"| {h.passed} | {h.failed} | {h.skipped} | {h.flips} | {h.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - | - |")
    if report.never_executed:
        names = ", ".join(f"`{identifier}`" for identifier in report.never_executed)
        lines += ["", f"Never executed: {names}"]
    return "\n".join(lines) + "\n"
