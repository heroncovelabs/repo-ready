"""Aggregate JUnit XML from ordered CI runs and classify flaky tests.

Each CI run is a JUnit XML report.  :func:`parse_junit_results` turns one
report into per-case results (identifier, status, duration).  :func:`aggregate_runs`
walks the reports in the order given and classifies every test that executed
at least once:

* ``stable_pass``: every executed run passed.
* ``stable_fail``: every executed run failed.
* ``newly_regressed``: passed in one or more earlier runs, then failed in every
  run from the first failure to the latest run (the latest run failed).
* ``flaky``: any other mix of passes and failures.

Skipped runs are not executed and are ignored for classification and pass
rates; they are only counted.  A test that was skipped in every run has no
executed runs and is left out of the triage.

Pass rates are exact :class:`fractions.Fraction` values.  Duration p95 uses the
nearest-rank method over the durations of executed runs.

Reports are parsed with :mod:`xml.etree.ElementTree`.  Any document containing
a ``DOCTYPE`` or ``ENTITY`` declaration is rejected before parsing, so no
entities are defined or expanded.  Error messages never include document text.

Output is deterministic: :func:`render_json` uses sorted keys and
:func:`render_markdown` uses a fixed column order.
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
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


@dataclass(frozen=True)
class CaseResult:
    """One test case from one run.  ``duration`` is seconds or ``None``."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestTriage:
    """Aggregated outcome of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executed_runs: int
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    pass_rate: Fraction
    duration_p95: float | None

    @property
    def flakiness(self) -> Fraction:
        """Share of executed runs that were in the minority outcome, in [0, 1/2]."""
        return Fraction(min(self.passed_runs, self.failed_runs), self.executed_runs)


@dataclass(frozen=True)
class TriageReport:
    """Triage of all tests across the ordered runs, ranked most urgent first."""

    __test__ = False  # not a pytest test class

    run_labels: tuple[str, ...]
    tests: tuple[TestTriage, ...]

    def count(self, classification: str) -> int:
        """Number of tests with the given classification."""
        return sum(1 for test in self.tests if test.classification == classification)


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    """Parse a ``time`` attribute; missing or blank means unknown."""
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("testcase time attribute is not a number") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("testcase time attribute must be finite and non-negative")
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
    duration = _parse_duration(testcase.get("time"))
    return CaseResult(identifier=identifier, status=status, duration=duration)


def parse_junit_results(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into case results in document order.

    Every ``<testcase>`` element is counted regardless of nesting; XML
    namespaces are ignored.  A case with a ``<failure>`` or ``<error>`` child
    fails, one with a ``<skipped>`` child is skipped, and any other case passes.
    Empty or whitespace-only input yields no results.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, or has a ``time`` attribute that is not a
            finite non-negative number.  Messages never include document text.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _FORBIDDEN_DECL_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _duration_p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` when there are no durations."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed PASSED/FAILED outcomes."""
    if all(outcome == PASSED for outcome in outcomes):
        return STABLE_PASS
    if all(outcome == FAILED for outcome in outcomes):
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED) if FAILED in outcomes else len(outcomes)
    passed_before = all(outcome == PASSED for outcome in outcomes[:first_failure])
    failed_after = all(outcome == FAILED for outcome in outcomes[first_failure:])
    if passed_before and failed_after and first_failure > 0:
        return NEWLY_REGRESSED
    return FLAKY


def _validate_runs(runs: Sequence[tuple[str, str]]) -> None:
    """Reject malformed run lists before any parsing happens."""
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of (label, xml_text) pairs")
    if not runs:
        raise ValueError("at least one run is required")
    for entry in runs:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise TypeError("each run must be a (label, xml_text) tuple")
        label, xml_text = entry
        if not isinstance(label, str) or not label.strip():
            raise ValueError("run label must be a non-empty string")
        if not isinstance(xml_text, str):
            raise TypeError("run xml_text must be a str")


def aggregate_runs(runs: Sequence[tuple[str, str]]) -> TriageReport:
    """Classify every test across ordered CI runs.

    ``runs`` is an ordered sequence of ``(label, junit_xml_text)`` pairs; the
    order is the chronological order of the runs.  Only executed outcomes
    (passed or failed) count toward classification, pass rate and duration;
    skipped or absent runs are ignored.  Tests never executed are omitted.

    The result ranks tests by flakiness (descending), then failed-run count
    (descending), then identifier (ascending).

    Raises:
        TypeError: if ``runs`` is not a sequence of ``(str, str)`` tuples.
        ValueError: if ``runs`` is empty, a label is blank, or an XML report
            is rejected by :func:`parse_junit_results`.
    """
    _validate_runs(runs)
    labels = tuple(label.strip() for label, _ in runs)

    executed_history: dict[str, list[CaseResult]] = {}
    skipped_counts: dict[str, int] = {}
    for _, xml_text in runs:
        for case in parse_junit_results(xml_text):
            if case.status == SKIPPED:
                skipped_counts[case.identifier] = skipped_counts.get(case.identifier, 0) + 1
            else:
                executed_history.setdefault(case.identifier, []).append(case)

    tests: list[TestTriage] = []
    for identifier in sorted(executed_history):
        executed = executed_history[identifier]
        outcomes = [case.status for case in executed]
        passed = outcomes.count(PASSED)
        durations = [case.duration for case in executed if case.duration is not None]
        tests.append(
            TestTriage(
                identifier=identifier,
                classification=_classify(outcomes),
                executed_runs=len(executed),
                passed_runs=passed,
                failed_runs=outcomes.count(FAILED),
                skipped_runs=skipped_counts.get(identifier, 0),
                pass_rate=Fraction(passed, len(executed)),
                duration_p95=_duration_p95(durations),
            )
        )
    tests.sort(key=lambda t: (-t.flakiness, -t.failed_runs, t.identifier))
    return TriageReport(run_labels=labels, tests=tuple(tests))


def _fraction_text(value: Fraction) -> str:
    """Render an exact fraction as ``numerator/denominator``."""
    return f"{value.numerator}/{value.denominator}"


def _duration_value(value: float | None) -> float | None:
    """Return a duration rounded for stable output (microseconds)."""
    return None if value is None else round(value, 6)


def report_to_dict(report: TriageReport) -> dict[str, object]:
    """Convert a :class:`TriageReport` to plain, JSON-ready data."""
    return {
        "runs": list(report.run_labels),
        "counts": {name: report.count(name) for name in CLASSIFICATIONS},
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "executed_runs": test.executed_runs,
                "passed_runs": test.passed_runs,
                "failed_runs": test.failed_runs,
                "skipped_runs": test.skipped_runs,
                "pass_rate": _fraction_text(test.pass_rate),
                "flakiness": _fraction_text(test.flakiness),
                "duration_p95": _duration_value(test.duration_p95),
            }
            for test in report.tests
        ],
    }


def render_json(report: TriageReport) -> str:
    """Render the report as deterministic JSON (sorted keys, 2-space indent)."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def render_markdown(report: TriageReport) -> str:
    """Render a Markdown triage table, ranked as in :func:`aggregate_runs`."""
    lines = [
        "# Flaky test triage",
        "",
        "Runs: " + (", ".join(report.run_labels) or "none"),
        "",
        "| Rank | Test | Classification | Failed | Passed | Skipped | Pass rate | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | --- | --- | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        p95 = "-" if test.duration_p95 is None else f"{_duration_value(test.duration_p95):.6f}"
        lines.append(
            f"| {rank} | {test.identifier} | {test.classification} | "
            f"{test.failed_runs} | {test.passed_runs} | {test.skipped_runs} | "
            f"{_fraction_text(test.pass_rate)} | {_fraction_text(test.flakiness)} | {p95} |"
        )
    return "\n".join(lines) + "\n"
