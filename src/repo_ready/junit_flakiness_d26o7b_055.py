"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML report.  :func:`parse_junit_xml` reads one report
with :mod:`xml.etree.ElementTree` and returns its test cases with their
status and duration.  :func:`build_report` aggregates an ordered sequence of
runs and classifies every test as one of:

``stable_pass``
    executed at least once and passed in every executed run.
``stable_fail``
    executed at least once and failed in every executed run.
``newly_regressed``
    passed in every executed run before a final streak of one or more
    failures, i.e. the test broke and has stayed broken since.
``flaky``
    any other mix of passes and failures.

Skipped cases are not outcomes: they are excluded from classification and
pass rates.  A test that was only ever skipped is listed under
``skipped_only`` and is not classified.

XML containing a DOCTYPE or any other markup declaration (``<!ENTITY``,
``<!ELEMENT``, ...) is rejected before parsing, fail-closed, so no entity is
defined or expanded.  Error messages never include document content.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
# Any markup declaration other than a comment or CDATA section.  Matching the
# whole document (not just the prolog) is deliberately conservative.
_DECLARATION_RE = re.compile(r"<!(?!--|\[CDATA\[)")


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` from one report."""

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestHistory:
    """Aggregated outcomes of one test across ordered runs."""

    identifier: str
    classification: str
    outcomes: tuple[str, ...]  # PASSED/FAILED per executed run, in run order
    executed_runs: int
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    pass_rate: float
    transitions: int
    flakiness: float
    duration_p95: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every test seen across an ordered list of runs."""

    run_ids: tuple[str, ...]
    tests: tuple[TestHistory, ...]
    skipped_only: tuple[str, ...]
    counts: Mapping[str, int] = field(default_factory=dict)


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _duration(testcase: ET.Element) -> float | None:
    raw = testcase.get("time")
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("testcase time attribute is not a number") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("testcase time attribute must be a finite non-negative number")
    return value


def _case_result(testcase: ET.Element) -> CaseResult:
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
    return CaseResult(identifier=identifier, status=status, duration=_duration(testcase))


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Return every ``<testcase>`` in one JUnit XML report, in document order.

    Namespaces are ignored and nesting under ``<testsuites>``/``<testsuite>``
    does not matter.  Empty or whitespace-only input, and suites with no test
    cases, yield an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or markup declaration,
            is not well-formed, or has an invalid ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _DECLARATION_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or markup declaration is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile: the value at rank ceil(0.95 * n)."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    if all(o == PASSED for o in outcomes):
        return STABLE_PASS
    if all(o == FAILED for o in outcomes):
        return STABLE_FAIL
    # Passed every run up to a final streak of failures.
    first_fail = len(outcomes)
    while first_fail > 0 and outcomes[first_fail - 1] == FAILED:
        first_fail -= 1
    if first_fail > 0 and all(o == PASSED for o in outcomes[:first_fail]):
        return NEWLY_REGRESSED
    return FLAKY


def _transitions(outcomes: Sequence[str]) -> int:
    return sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)


def build_report(runs: Iterable[tuple[str, str]]) -> FlakinessReport:
    """Aggregate ordered CI runs and classify every test.

    Args:
        runs: ``(run_id, junit_xml_text)`` pairs, oldest first.  Run order is
            the order given; it determines transitions and classification.

    Raises:
        TypeError: if a run is not a ``(str, str)`` pair.
        ValueError: if any report is rejected by :func:`parse_junit_xml`.
    """
    run_ids: list[str] = []
    outcomes: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    skipped: dict[str, int] = {}
    seen: set[str] = set()

    for run in runs:
        if not (isinstance(run, tuple) and len(run) == 2 and all(isinstance(x, str) for x in run)):
            raise TypeError("each run must be a (run_id, xml_text) tuple of strings")
        run_id, xml_text = run
        run_ids.append(run_id)
        cases = parse_junit_xml(xml_text)

        # Within one run, a test with several cases fails if any case failed.
        run_status: dict[str, str] = {}
        for case in cases:
            seen.add(case.identifier)
            if case.status == SKIPPED:
                run_status.setdefault(case.identifier, SKIPPED)
                continue
            if case.duration is not None:
                durations.setdefault(case.identifier, []).append(case.duration)
            if case.status == FAILED or run_status.get(case.identifier) != FAILED:
                run_status[case.identifier] = case.status
        for identifier, status in run_status.items():
            if status == SKIPPED:
                skipped[identifier] = skipped.get(identifier, 0) + 1
            else:
                outcomes.setdefault(identifier, []).append(status)

    tests: list[TestHistory] = []
    for identifier in sorted(outcomes):
        seq = tuple(outcomes[identifier])
        executed = len(seq)
        passed = seq.count(PASSED)
        failed = executed - passed
        transitions = _transitions(seq)
        tests.append(
            TestHistory(
                identifier=identifier,
                classification=_classify(seq),
                outcomes=seq,
                executed_runs=executed,
                passed_runs=passed,
                failed_runs=failed,
                skipped_runs=skipped.get(identifier, 0),
                pass_rate=passed / executed,
                transitions=transitions,
                flakiness=(transitions / (executed - 1)) if executed > 1 else 0.0,
                duration_p95=_p95(durations.get(identifier, [])),
            )
        )

    counts = {name: 0 for name in CLASSIFICATIONS}
    for test in tests:
        counts[test.classification] += 1
    skipped_only = tuple(sorted(seen - set(outcomes)))
    return FlakinessReport(
        run_ids=tuple(run_ids),
        tests=tuple(tests),
        skipped_only=skipped_only,
        counts=counts,
    )


def _ranked(report: FlakinessReport) -> list[TestHistory]:
    """Most flaky first, then most failing, then by identifier."""
    return sorted(
        report.tests,
        key=lambda t: (-t.flakiness, -t.failed_runs, t.identifier),
    )


def _test_dict(test: TestHistory) -> dict[str, object]:
    return {
        "identifier": test.identifier,
        "classification": test.classification,
        "outcomes": list(test.outcomes),
        "executed_runs": test.executed_runs,
        "passed_runs": test.passed_runs,
        "failed_runs": test.failed_runs,
        "skipped_runs": test.skipped_runs,
        "pass_rate": test.pass_rate,
        "transitions": test.transitions,
        "flakiness": test.flakiness,
        "duration_p95": test.duration_p95,
    }


def to_json(report: FlakinessReport) -> str:
    """Deterministic JSON: sorted keys, tests ranked by flakiness then failures."""
    payload = {
        "run_ids": list(report.run_ids),
        "counts": {name: report.counts.get(name, 0) for name in CLASSIFICATIONS},
        "skipped_only": list(report.skipped_only),
        "tests": [_test_dict(test) for test in _ranked(report)],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _md_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Markdown triage tables: classification counts, then ranked tests."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {len(report.run_ids)}",
        "",
        "| Classification | Tests |",
        "| --- | ---: |",
    ]
    for name in CLASSIFICATIONS:
        lines.append(f"| {name} | {report.counts.get(name, 0)} |")
    lines += [
        "",
        "## Tests ranked by flakiness and failures",
        "",
        "| # | Test | Classification | Pass rate | Failed runs | Flakiness | Duration p95 (s) |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(_ranked(report), start=1):
        p95 = "" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} | "
            f"{test.passed_runs}/{test.executed_runs} ({test.pass_rate:.4f}) | "
            f"{test.failed_runs} | {test.flakiness:.4f} | {p95} |"
        )
    if report.skipped_only:
        lines += ["", "## Skipped in every run (not classified)", ""]
        lines += [f"- {_md_cell(identifier)}" for identifier in report.skipped_only]
    return "\n".join(lines) + "\n"
