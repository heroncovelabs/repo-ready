"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

Each CI run is a JUnit XML report.  :func:`parse_run` turns one report into
ordered :class:`RunCase` records (identifier, status, duration).  The reports
of consecutive CI runs, in chronological order, are then passed to
:func:`classify_runs`, which assigns every test identifier one category:

``stable_pass``
    executed at least once and every executed result passed.
``stable_fail``
    executed at least once and every executed result failed.
``newly_regressed``
    every executed result before a final block of failures passed, and the
    history ends with one or more consecutive failures (a clean regression).
``flaky``
    executed with both passing and failing results, not newly regressed.
``skipped``
    never executed: every occurrence was skipped.

Skipped occurrences are not counted as executions.  Within one run, a test
that appears more than once counts as failed if any occurrence failed,
otherwise as passed when any occurrence passed.

``pass_rate`` is ``passed_runs / executed_runs`` (exact float division) and
``duration_p95`` is the nearest-rank 95th percentile of the durations of all
executed occurrences.  ``flakiness`` is the fraction of adjacent executed
result pairs whose status differs (0.0 with fewer than two executions).

Documents declaring a ``<!DOCTYPE>`` (and therefore any ``<!ENTITY>``) are
rejected before parsing.  Failure messages and other free text are dropped.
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
NEVER_EXECUTED = "skipped"

CATEGORIES = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED, NEVER_EXECUTED)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_DOCTYPE_RE = re.compile(
    r"\A\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!DOCTYPE", re.DOTALL
)


@dataclass(frozen=True)
class RunCase:
    """One ``<testcase>`` from one report.

    ``duration`` is the ``time`` attribute in seconds (0.0 when absent).
    """

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestClassification:
    """Cross-run classification of one test identifier."""

    __test__ = False  # not a pytest test class

    identifier: str
    category: str
    runs_executed: int
    passed_runs: int
    failed_runs: int
    pass_rate: float
    flakiness: float
    duration_p95: float


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float:
    """Convert a JUnit ``time`` attribute to a non-negative finite float."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid time attribute for test {identifier!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid time attribute for test {identifier!r}")
    return value


def _run_case(testcase: ET.Element) -> RunCase:
    """Build a :class:`RunCase` from one ``<testcase>`` element."""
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
    duration = _parse_duration(testcase.get("time"), identifier)
    return RunCase(identifier=identifier, status=status, duration=duration)


def parse_run(xml_text: str) -> tuple[RunCase, ...]:
    """Parse one JUnit XML report into its test cases, in document order.

    Every ``<testcase>`` is included whatever its nesting; XML namespaces are
    ignored.  Empty or whitespace-only input, and a document with no test
    cases, yield an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE/ENTITY, is malformed,
            or has a ``time`` attribute that is not a finite, non-negative
            number.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _DOCTYPE_RE.match(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return tuple(
        _run_case(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _nearest_rank_p95(values: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile (0.0 for no values)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _validate_runs(runs: object) -> list[tuple[RunCase, ...]]:
    """Check the ordered run list and return it as tuples of cases."""
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of run case sequences")
    normalized: list[tuple[RunCase, ...]] = []
    for index, run in enumerate(runs):
        if isinstance(run, (str, bytes)) or not isinstance(run, Sequence):
            raise TypeError(f"run {index} must be a sequence of RunCase")
        for case in run:
            if not isinstance(case, RunCase):
                raise TypeError(f"run {index} contains a non-RunCase item")
            if case.status not in (PASSED, FAILED, SKIPPED):
                raise ValueError(f"unknown status {case.status!r} in run {index}")
        normalized.append(tuple(run))
    if not normalized:
        raise ValueError("at least one run is required")
    return normalized


def _classify_history(history: Sequence[bool]) -> str:
    """Return the category for an ordered list of executed results (True = pass)."""
    if not history:
        return NEVER_EXECUTED
    if all(history):
        return STABLE_PASS
    if not any(history):
        return STABLE_FAIL
    trailing = 0
    for passed in reversed(history):
        if passed:
            break
        trailing += 1
    if trailing and all(history[:-trailing]):
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Sequence[Sequence[RunCase]]) -> tuple[TestClassification, ...]:
    """Classify every test identifier across ordered CI runs.

    ``runs`` lists the runs in chronological order, each as the cases from
    :func:`parse_run`.  Within a run, a repeated identifier is failed if any
    occurrence failed, otherwise passed if any occurrence passed, otherwise
    skipped.  Skipped runs are not executions.  See the module docstring for
    the category rules.

    Returns one :class:`TestClassification` per identifier, sorted by
    identifier.

    Raises:
        TypeError: for a non-sequence run list or non-:class:`RunCase` items.
        ValueError: for an empty run list or an unknown status.
    """
    ordered_runs = _validate_runs(runs)
    history: dict[str, list[bool]] = {}
    durations: dict[str, list[float]] = {}
    for run in ordered_runs:
        statuses: dict[str, set[str]] = {}
        for case in run:
            statuses.setdefault(case.identifier, set()).add(case.status)
            history.setdefault(case.identifier, [])
            if case.status != SKIPPED:
                durations.setdefault(case.identifier, []).append(case.duration)
        for identifier, seen in statuses.items():
            if FAILED in seen:
                history[identifier].append(False)
            elif PASSED in seen:
                history[identifier].append(True)

    results = []
    for identifier in sorted(history):
        results_list = history[identifier]
        executed = len(results_list)
        passed_runs = sum(results_list)
        failed_runs = executed - passed_runs
        if executed >= 2:
            changes = sum(
                1 for before, after in zip(results_list, results_list[1:]) if before != after
            )
            flakiness = changes / (executed - 1)
        else:
            flakiness = 0.0
        results.append(
            TestClassification(
                identifier=identifier,
                category=_classify_history(results_list),
                runs_executed=executed,
                passed_runs=passed_runs,
                failed_runs=failed_runs,
                pass_rate=passed_runs / executed if executed else 0.0,
                flakiness=flakiness,
                duration_p95=_nearest_rank_p95(durations.get(identifier, [])),
            )
        )
    return tuple(results)


def triage_order(
    classifications: Sequence[TestClassification],
) -> tuple[TestClassification, ...]:
    """Rank classifications by flakiness, then failed runs, then identifier.

    Higher flakiness and more failed runs come first; ties are broken by
    identifier ascending, so the order is fully deterministic.
    """
    return tuple(
        sorted(
            classifications,
            key=lambda item: (-item.flakiness, -item.failed_runs, item.identifier),
        )
    )


def render_json(classifications: Sequence[TestClassification]) -> str:
    """Render classifications as deterministic JSON sorted by identifier."""
    items = sorted(classifications, key=lambda item: item.identifier)
    payload = {
        "tests": [
            {
                "identifier": item.identifier,
                "category": item.category,
                "runs_executed": item.runs_executed,
                "passed_runs": item.passed_runs,
                "failed_runs": item.failed_runs,
                "pass_rate": item.pass_rate,
                "flakiness": item.flakiness,
                "duration_p95": item.duration_p95,
            }
            for item in items
        ]
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    """Escape a value for use in a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(classifications: Sequence[TestClassification]) -> str:
    """Render a Markdown triage table ranked by :func:`triage_order`."""
    lines = [
        "| Rank | Test | Category | Runs | Failed runs | Pass rate | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, item in enumerate(triage_order(classifications), start=1):
        lines.append(
            f"| {rank} | {_md_cell(item.identifier)} | {item.category} "
            f"| {item.runs_executed} | {item.failed_runs} "
            f"| {item.pass_rate:.4f} | {item.flakiness:.4f} "
            f"| {item.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
