"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML report with :mod:`xml.etree.ElementTree`
and returns one :class:`CaseRun` per test identifier.  Documents containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration are rejected before parsing, so no
entities are defined or expanded (fail-closed).

``classify_runs`` aggregates ordered CI runs (oldest first) and assigns every
test that executed at least once one of:

- ``stable_pass``: never failed in an executed run;
- ``stable_fail``: never passed in an executed run;
- ``newly_regressed``: passed in every earlier executed run and failed in the
  latest one;
- ``flaky``: any other mixed history.

Skipped runs are ignored for classification and pass rates.  Tests skipped in
every run have no executed outcome and are listed separately as unclassified.

``render_json`` and ``render_markdown`` emit deterministic output ranked by
flakiness (descending), then failure count (descending), then identifier.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_DTD_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseRun:
    """The outcome of one test identifier within one run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class ClassifiedTest:
    """Aggregated history and classification of one test identifier.

    ``pass_rate`` is passed/executed runs and ``flakiness`` is the number of
    status changes between consecutive executed runs divided by
    ``executed_runs - 1`` (0 when fewer than two runs executed).  Both are
    rounded to four decimals for output.  ``duration_p95`` is the nearest-rank
    95th percentile of durations over executed runs.
    """

    identifier: str
    classification: str
    executed_runs: int
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    pass_rate: float
    flakiness: float
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classifications plus the tests with no executed outcome."""

    run_count: int
    tests: tuple[ClassifiedTest, ...]
    unclassified: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _case_status(testcase: ET.Element) -> str:
    """Return the status of one ``<testcase>`` element."""
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        return FAILED
    if child_tags & _SKIPPED_TAGS:
        return SKIPPED
    return PASSED


def _case_duration(testcase: ET.Element) -> float:
    """Return the finite, non-negative ``time`` attribute (0.0 when absent)."""
    raw = testcase.get("time")
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid time attribute in JUnit XML") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("time attribute in JUnit XML must be a finite, non-negative number")
    return value


def _collapse(cases: Iterable[CaseRun]) -> tuple[CaseRun, ...]:
    """Merge duplicate identifiers within one run.

    A test is failed if any of its cases failed, otherwise passed if any
    passed, otherwise skipped.  Durations are summed.  Order is first-seen.
    """
    merged: dict[str, list[CaseRun]] = {}
    for case in cases:
        merged.setdefault(case.identifier, []).append(case)
    result = []
    for identifier, group in merged.items():
        statuses = {case.status for case in group}
        if FAILED in statuses:
            status = FAILED
        elif PASSED in statuses:
            status = PASSED
        else:
            status = SKIPPED
        duration = sum(case.duration for case in group)
        result.append(CaseRun(identifier, status, duration))
    return tuple(result)


def parse_junit_xml(xml_text: str) -> tuple[CaseRun, ...]:
    """Parse one JUnit XML report into one :class:`CaseRun` per identifier.

    Every ``<testcase>`` element is counted whatever its nesting; XML
    namespaces are ignored.  The identifier is ``classname.name`` (or just
    ``name``).  Empty or whitespace-only input and suites without cases yield
    an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed XML, or has an invalid ``time`` attribute.
            Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _DTD_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    outcomes = []
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        name = (element.get("name") or "").strip()
        classname = (element.get("classname") or "").strip()
        identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"
        outcomes.append(CaseRun(identifier, _case_status(element), _case_duration(element)))
    return _collapse(outcomes)


def _classify(statuses: Sequence[str]) -> str:
    """Classify executed statuses given oldest first (no skipped entries)."""
    if FAILED not in statuses:
        return STABLE_PASS
    if PASSED not in statuses:
        return STABLE_FAIL
    if statuses[-1] == FAILED and all(status == PASSED for status in statuses[:-1]):
        return NEWLY_REGRESSED
    return FLAKY


def _nearest_rank(sorted_values: Sequence[float], percent: int) -> float:
    """Return the nearest-rank percentile of already sorted values."""
    rank = -(-percent * len(sorted_values) // 100)  # ceil, 1-based
    return sorted_values[max(rank, 1) - 1]


def classify_runs(runs: Sequence[Sequence[CaseRun]]) -> FlakinessReport:
    """Classify tests across ordered runs (oldest first).

    Each run is first collapsed so a duplicated identifier counts once per run.
    """
    histories: dict[str, list[CaseRun]] = {}
    for run in runs:
        for case in _collapse(run):
            histories.setdefault(case.identifier, []).append(case)

    ranked: list[tuple[tuple[Fraction, int, str], ClassifiedTest]] = []
    unclassified: list[str] = []
    for identifier in sorted(histories):
        cases = histories[identifier]
        executed = [case for case in cases if case.status != SKIPPED]
        if not executed:
            unclassified.append(identifier)
            continue

        statuses = [case.status for case in executed]
        executed_runs = len(statuses)
        passed_runs = statuses.count(PASSED)
        failed_runs = statuses.count(FAILED)
        flips = sum(1 for before, after in zip(statuses, statuses[1:]) if before != after)
        flakiness = Fraction(flips, executed_runs - 1) if executed_runs > 1 else Fraction(0)
        durations = sorted(case.duration for case in executed)

        test = ClassifiedTest(
            identifier=identifier,
            classification=_classify(statuses),
            executed_runs=executed_runs,
            passed_runs=passed_runs,
            failed_runs=failed_runs,
            skipped_runs=len(cases) - executed_runs,
            pass_rate=round(passed_runs / executed_runs, 4),
            flakiness=round(float(flakiness), 4),
            duration_p95=_nearest_rank(durations, 95),
        )
        ranked.append(((-flakiness, -failed_runs, identifier), test))

    ranked.sort(key=lambda item: item[0])
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(test for _, test in ranked),
        unclassified=tuple(unclassified),
    )


def analyze_junit_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse each JUnit XML report (oldest first) and classify the tests.

    Raises:
        TypeError: if ``xml_texts`` is a single string or any item is not a string.
        ValueError: as raised by :func:`parse_junit_xml`.
    """
    if isinstance(xml_texts, str):
        raise TypeError("xml_texts must be a sequence of str, not a str")
    return classify_runs([parse_junit_xml(text) for text in xml_texts])


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "executed_runs": test.executed_runs,
                "passed_runs": test.passed_runs,
                "failed_runs": test.failed_runs,
                "skipped_runs": test.skipped_runs,
                "pass_rate": test.pass_rate,
                "flakiness": test.flakiness,
                "duration_p95": test.duration_p95,
            }
            for test in report.tests
        ],
        "unclassified": list(report.unclassified),
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _md_cell(value: str) -> str:
    """Make a value safe for one Markdown table cell."""
    return " ".join(value.split()).replace("|", "\\|")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table ranked by flakiness and failures."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Pass rate | Flakiness | Failures | p95 (s) |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} "
            f"| {test.pass_rate:.4f} | {test.flakiness:.4f} | {test.failed_runs} "
            f"| {test.duration_p95:.3f} |"
        )
    if report.unclassified:
        lines.extend(["", "Not classified (skipped in every run):", ""])
        lines.extend(f"- {_md_cell(name)}" for name in report.unclassified)
    return "\n".join(lines) + "\n"
