"""Aggregate JUnit XML from ordered CI runs and classify flaky tests.

Each CI run is one JUnit XML document.  :func:`parse_junit_run` reads a single
document with :mod:`xml.etree.ElementTree` and returns one
:class:`CaseRun` per ``<testcase>``.  :func:`analyze_runs` folds an ordered
sequence of runs (oldest first) into a :class:`FlakinessReport` in which every
test that executed at least once is classified as one of:

* ``stable_pass``: every executed run passed;
* ``stable_fail``: every executed run failed;
* ``newly_regressed``: earlier executed runs passed and the latest executed
  run failed, with no failure before that run;
* ``flaky``: any other mix of passes and failures.

Skipped outcomes and tests absent from a run do not count as executions.  A
test that was only ever skipped is listed in ``unexecuted`` instead of being
classified.

Within one run, repeated identifiers are merged: failed if any copy failed,
otherwise passed if any copy passed, otherwise skipped; durations are summed.

Documents carrying a ``<!DOCTYPE>`` declaration are rejected before parsing so
no entities are defined or expanded.  Failure messages and other free text are
dropped, so nothing a test printed reaches the report or error messages.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass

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
_DOCTYPE_RE = re.compile(
    r"\A\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!DOCTYPE", re.DOTALL
)
_RATIO_DIGITS = 4


@dataclass(frozen=True)
class CaseRun:
    """The outcome of one test case in one JUnit document."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestHistory:
    """Aggregated outcome of one test across all runs.

    ``pass_rate`` is ``passed_runs / executed_runs`` and ``flakiness`` is
    ``min(passed_runs, failed_runs) / executed_runs``, both rounded to four
    decimals.  ``duration_p95`` is the nearest-rank 95th percentile of the
    durations (seconds) over the executed runs.
    """

    __test__ = False  # not a pytest test class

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
    """Classified tests ranked by flakiness, then failure count, then name."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestHistory, ...]
    unexecuted: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _case_duration(testcase: ET.Element) -> float:
    """Read the optional ``time`` attribute of a ``<testcase>`` in seconds."""
    raw = (testcase.get("time") or "").strip()
    if not raw:
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid time attribute on <testcase>") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("time attribute on <testcase> must be a finite, non-negative number")
    return value


def _case_status(testcase: ET.Element) -> str:
    """Return the status implied by the children of a ``<testcase>``."""
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        return FAILED
    if child_tags & _SKIPPED_TAGS:
        return SKIPPED
    return PASSED


def _case_identifier(testcase: ET.Element) -> str:
    """Return ``classname.name`` (or the bare name) for a ``<testcase>``."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    return ".".join(part for part in (classname, name) if part) or "<unnamed>"


def parse_junit_run(xml_text: str) -> tuple[CaseRun, ...]:
    """Parse one JUnit XML document into its test case outcomes.

    Every ``<testcase>`` element is returned in document order, whatever its
    nesting; XML namespaces are ignored.  Empty or whitespace-only input yields
    no cases.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE, is not well-formed XML,
            or has a ``time`` attribute that is not a finite non-negative
            number.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _DOCTYPE_RE.match(text):
        raise ValueError("JUnit XML with a DOCTYPE declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    cases = []
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        cases.append(
            CaseRun(
                identifier=_case_identifier(element),
                status=_case_status(element),
                duration=_case_duration(element),
            )
        )
    return tuple(cases)


def _merge_run(cases: Sequence[CaseRun]) -> dict[str, tuple[str, float]]:
    """Merge repeated identifiers within one run into status and duration."""
    merged: dict[str, tuple[str, float]] = {}
    for case in cases:
        if not isinstance(case, CaseRun):
            raise TypeError("each run must contain CaseRun items")
        if case.status not in (PASSED, FAILED, SKIPPED):
            raise ValueError(f"unknown status: {case.status!r}")
        previous = merged.get(case.identifier)
        if previous is None:
            status, duration = case.status, case.duration
        else:
            status = _combine_status(previous[0], case.status)
            duration = previous[1] + case.duration
        merged[case.identifier] = (status, duration)
    return merged


def _combine_status(first: str, second: str) -> str:
    """Failure beats pass, pass beats skip."""
    if FAILED in (first, second):
        return FAILED
    if PASSED in (first, second):
        return PASSED
    return SKIPPED


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed outcomes, oldest first."""
    failures = outcomes.count(FAILED)
    if failures == 0:
        return STABLE_PASS
    if failures == len(outcomes):
        return STABLE_FAIL
    if outcomes[-1] == FAILED and all(o == PASSED for o in outcomes[:-1]):
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(runs: Sequence[Sequence[CaseRun]]) -> FlakinessReport:
    """Classify every test across ordered CI runs (oldest first).

    Each element of ``runs`` is the tuple of :class:`CaseRun` for one run, as
    returned by :func:`parse_junit_run`.  A test is executed in a run when its
    merged outcome there is passed or failed; skipped and absent outcomes are
    not executions.

    Tests ranked first are the most flaky (highest ``flakiness``), then those
    with the most failed runs, then by identifier.  Tests never executed are
    listed sorted in ``unexecuted``.

    Raises:
        TypeError: if ``runs`` is not a sequence of sequences of CaseRun.
        ValueError: if ``runs`` is empty.
    """
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of runs")
    if len(runs) == 0:
        raise ValueError("at least one run is required")

    merged_runs = []
    for run in runs:
        if isinstance(run, (str, bytes)) or not isinstance(run, Sequence):
            raise TypeError("each run must be a sequence of CaseRun")
        merged_runs.append(_merge_run(run))
    all_identifiers = set()
    for merged in merged_runs:
        all_identifiers.update(merged)

    histories = []
    unexecuted = []
    for identifier in sorted(all_identifiers):
        observations = [
            merged.get(identifier, (SKIPPED, 0.0)) for merged in merged_runs
        ]
        executed = [obs for obs in observations if obs[0] != SKIPPED]
        if not executed:
            unexecuted.append(identifier)
            continue
        outcomes = [status for status, _ in executed]
        passed = outcomes.count(PASSED)
        failed = outcomes.count(FAILED)
        skipped = len(observations) - len(executed)
        total = len(executed)
        histories.append(
            TestHistory(
                identifier=identifier,
                classification=_classify(outcomes),
                executed_runs=total,
                passed_runs=passed,
                failed_runs=failed,
                skipped_runs=skipped,
                pass_rate=round(passed / total, _RATIO_DIGITS),
                flakiness=round(min(passed, failed) / total, _RATIO_DIGITS),
                duration_p95=round(_p95([d for _, d in executed]), 6),
            )
        )

    histories.sort(
        key=lambda h: (-h.flakiness, -h.failed_runs, h.identifier)
    )
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(histories),
        unexecuted=tuple(unexecuted),
    )


def report_to_dict(report: FlakinessReport) -> dict:
    """Return a JSON-ready mapping with a stable key order."""
    return {
        "run_count": report.run_count,
        "tests": [
            {
                "identifier": h.identifier,
                "classification": h.classification,
                "executed_runs": h.executed_runs,
                "passed_runs": h.passed_runs,
                "failed_runs": h.failed_runs,
                "skipped_runs": h.skipped_runs,
                "pass_rate": h.pass_rate,
                "flakiness": h.flakiness,
                "duration_p95": h.duration_p95,
            }
            for h in report.tests
        ],
        "unexecuted": list(report.unexecuted),
    }


def report_to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, sorted, indented JSON."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render a triage table ranked like :attr:`FlakinessReport.tests`."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Flakiness | Failed runs | Duration p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, h in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(h.identifier)} | {h.classification} "
            f"| {h.pass_rate:.4f} | {h.flakiness:.4f} | {h.failed_runs} "
            f"| {h.duration_p95:.6f} |"
        )
    if report.unexecuted:
        lines += ["", "Never executed (only skipped): " + ", ".join(
            _md_cell(name) for name in report.unexecuted
        )]
    return "\n".join(lines) + "\n"
