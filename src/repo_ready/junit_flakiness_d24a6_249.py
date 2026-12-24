"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing (fail-closed), so no internal or external entities are ever defined
or expanded.  Failure messages and captured output are ignored.

Reports are given oldest first.  For every test the executed (passed or
failed) outcomes are classified as:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures.

Skipped runs and runs in which a test is absent are ignored for
classification, pass rate and duration.  Tests that never executed are
listed separately.  Results are ranked by flakiness (number of pass/fail
flips between consecutive executed runs), then failure count, then name.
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
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
# When a test appears more than once in one report, the worst outcome wins.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test in one report; ``duration`` is in seconds."""

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs.

    ``history`` holds one status per run, oldest first, with ``None`` where
    the test was absent from that run's report.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: tuple[str | None, ...]
    passes: int
    failures: int
    flips: int
    duration_p95: float | None

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passes + self.failures

    @property
    def pass_rate(self) -> Fraction:
        """Exact fraction of executed runs that passed."""
        return Fraction(self.passes, self.executed)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable representation."""
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "executed": self.executed,
            "failures": self.failures,
            "flips": self.flips,
            "history": _history_string(self.history),
            "identifier": self.identifier,
            "pass_rate": f"{self.passes}/{self.executed}",
            "passes": self.passes,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked flakiness results for a sequence of runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    never_executed: tuple[str, ...]

    def summary(self) -> dict[str, int]:
        """Count tests per classification, plus never-executed tests."""
        counts = {name: 0 for name in CLASSIFICATIONS}
        for test in self.tests:
            counts[test.classification] += 1
        counts["never_executed"] = len(self.never_executed)
        return counts


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    """Parse a ``time`` attribute; missing or blank values yield ``None``."""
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
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(identifier, status, _parse_duration(testcase.get("time")))


def _merge(first: CaseResult, second: CaseResult) -> CaseResult:
    """Combine repeated entries of one test: worst status, summed duration."""
    status = max(first.status, second.status, key=_SEVERITY.__getitem__)
    durations = [d for d in (first.duration, second.duration) if d is not None]
    return CaseResult(first.identifier, status, sum(durations) if durations else None)


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into per-test results sorted by identifier.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is counted and XML namespaces are ignored.  A case with a
    ``<failure>`` or ``<error>`` child failed, one with a ``<skipped>`` child
    was skipped, and any other case passed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, is not
            well-formed, has an unexpected root, or carries an invalid
            ``time`` attribute.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if _FORBIDDEN_DECLARATION_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    results: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        result = _case_result(element)
        previous = results.get(result.identifier)
        results[result.identifier] = (
            result if previous is None else _merge(previous, result)
        )
    return tuple(results[key] for key in sorted(results))


def classify_outcomes(executed: Sequence[str]) -> str:
    """Classify a non-empty, oldest-first sequence of passed/failed outcomes."""
    if not executed:
        raise ValueError("at least one executed outcome is required")
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    if PASSED not in executed[executed.index(FAILED):]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(values: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile, or ``None`` when empty."""
    if not values:
        return None
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def analyze_runs(reports: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest first) and rank tests by flakiness."""
    runs = [
        {result.identifier: result for result in parse_junit_xml(report)}
        for report in reports
    ]
    identifiers = sorted(set().union(*runs))

    tests: list[TestFlakiness] = []
    never_executed: list[str] = []
    for identifier in identifiers:
        results = [run.get(identifier) for run in runs]
        history = tuple(None if r is None else r.status for r in results)
        executed = [status for status in history if status in (PASSED, FAILED)]
        if not executed:
            never_executed.append(identifier)
            continue
        durations = [
            r.duration
            for r in results
            if r is not None and r.status != SKIPPED and r.duration is not None
        ]
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=classify_outcomes(executed),
                history=history,
                passes=executed.count(PASSED),
                failures=executed.count(FAILED),
                flips=sum(a != b for a, b in zip(executed, executed[1:])),
                duration_p95=_p95(durations),
            )
        )

    tests.sort(key=lambda t: (-t.flips, -t.failures, t.identifier))
    return FlakinessReport(len(runs), tuple(tests), tuple(never_executed))


def _history_string(history: Sequence[str | None]) -> str:
    """Render a history as one symbol per run, e.g. ``PPF-S``."""
    return "".join(_HISTORY_SYMBOLS[status] for status in history)


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "never_executed": list(report.never_executed),
        "run_count": report.run_count,
        "summary": report.summary(),
        "tests": [test.to_dict() for test in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    """Make text safe for a single Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flips "
        "| p95 duration (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        p95 = "-" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_escape_cell(test.identifier)} | {test.classification} "
            f"| {test.passes}/{test.executed} ({float(test.pass_rate):.2%}) "
            f"| {test.failures} | {test.flips} | {p95} "
            f"| `{_history_string(test.history)}` |"
        )
    if report.never_executed:
        lines.append("")
        lines.append("Never executed: " + ", ".join(
            _escape_cell(name) for name in report.never_executed
        ))
    return "\n".join(lines) + "\n"
