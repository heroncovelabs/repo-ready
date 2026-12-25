"""Aggregate JUnit XML from ordered CI runs and classify tests deterministically.

Each run is a JUnit XML document (``<testsuites>`` or ``<testsuite>`` root).
Cases are normalized to ``classname.name`` identifiers (or ``name`` alone, or
``<unnamed>``).  A case with a ``<failure>`` or ``<error>`` child is failed, one
with a ``<skipped>`` child is skipped, and any other case passed.  A test that
appears several times in one run is failed if any occurrence failed, otherwise
passed if any occurrence passed, otherwise skipped; its ``time`` attributes are
summed.

Skipped runs are not executions: pass rates and classification only use runs
in which a test passed or failed.  Each executed outcome sequence is classified:

* ``stable_pass``: every executed run passed.
* ``stable_fail``: every executed run failed.
* ``newly_regressed``: the first executed run passed, the last failed, and
  there is exactly one transition between them (a single pass-to-fail flip).
* ``flaky``: any other mix of passing and failing executed runs.

Tests that were only ever skipped are listed separately and not classified.

XML is parsed with :mod:`xml.etree.ElementTree`.  Any ``<!DOCTYPE`` or
``<!ENTITY`` text is rejected before parsing, so no entities are defined or
expanded.  Error messages never echo document content.

Outputs are deterministic: tests are ranked by flip count, then failed-run
count (both descending), then identifier.  :func:`to_json` and
:func:`to_markdown` render the same report identically every time.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
SKIPPED_ONLY = "skipped_only"

_PASSED = "passed"
_FAILED = "failed"
_SKIPPED = "skipped"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class RunCase:
    """One test's aggregated result within a single run."""

    status: str
    duration: Decimal


@dataclass(frozen=True)
class TestHistory:
    """Classification and statistics for one test across ordered runs.

    ``outcomes`` holds the executed outcomes (``"passed"`` or ``"failed"``) in
    run order; skipped runs are omitted.  ``pass_rate`` is the exact fraction of
    executed runs that passed.  ``duration_p95`` is the nearest-rank 95th
    percentile of the durations of the executed runs, in seconds.  ``flips``
    counts adjacent executed outcomes that differ.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    category: str
    outcomes: tuple[str, ...]
    executed_runs: int
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    pass_rate: Fraction
    duration_p95: Decimal
    flips: int


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of all tests seen across the ordered runs."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestHistory, ...]
    always_skipped: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _identifier(testcase: ET.Element) -> str:
    """Build the ``classname.name`` identifier of a ``<testcase>``."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    return ".".join(part for part in (classname, name) if part) or "<unnamed>"


def _duration(testcase: ET.Element) -> Decimal:
    """Read the ``time`` attribute of a ``<testcase>`` in seconds."""
    raw = (testcase.get("time") or "").strip()
    if not raw:
        return Decimal(0)
    try:
        value = Decimal(raw)
    except InvalidOperation:
        raise ValueError("testcase time must be a decimal number of seconds") from None
    if not value.is_finite() or value < 0:
        raise ValueError("testcase time must be a finite, non-negative number")
    return value


def _case_status(testcase: ET.Element) -> str:
    """Classify one ``<testcase>`` element as passed, failed or skipped."""
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        return _FAILED
    if child_tags & _SKIPPED_TAGS:
        return _SKIPPED
    return _PASSED


def parse_run(xml_text: str) -> dict[str, RunCase]:
    """Parse one JUnit XML run into ``{identifier: RunCase}``.

    Empty or whitespace-only input yields an empty mapping.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, is not
            well-formed XML, or a ``time`` attribute is not a finite,
            non-negative number.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return {}
    if _FORBIDDEN_DECLARATION_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    rank = {_PASSED: 1, _SKIPPED: 0, _FAILED: 2}
    merged: dict[str, RunCase] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        identifier = _identifier(element)
        status = _case_status(element)
        duration = _duration(element)
        previous = merged.get(identifier)
        if previous is None:
            merged[identifier] = RunCase(status, duration)
        else:
            winner = status if rank[status] > rank[previous.status] else previous.status
            merged[identifier] = RunCase(winner, previous.duration + duration)
    return merged


def _p95(values: Sequence[Decimal]) -> Decimal:
    """Return the nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without floats
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed ``passed``/``failed`` outcomes."""
    if not outcomes:
        return SKIPPED_ONLY
    if all(outcome == _PASSED for outcome in outcomes):
        return STABLE_PASS
    if all(outcome == _FAILED for outcome in outcomes):
        return STABLE_FAIL
    flips = _count_flips(outcomes)
    if outcomes[0] == _PASSED and outcomes[-1] == _FAILED and flips == 1:
        return NEWLY_REGRESSED
    return FLAKY


def _count_flips(outcomes: Sequence[str]) -> int:
    """Count adjacent positions whose executed outcomes differ."""
    return sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after)


def _history(identifier: str, runs: Sequence[dict[str, RunCase]]) -> TestHistory:
    """Build the history of one test from per-run results in run order."""
    outcomes: list[str] = []
    durations: list[Decimal] = []
    skipped_runs = 0
    for run in runs:
        case = run.get(identifier)
        if case is None or case.status == _SKIPPED:
            skipped_runs += 1
            continue
        outcomes.append(case.status)
        durations.append(case.duration)

    passed_runs = outcomes.count(_PASSED)
    failed_runs = outcomes.count(_FAILED)
    return TestHistory(
        identifier=identifier,
        category=_classify(outcomes),
        outcomes=tuple(outcomes),
        executed_runs=len(outcomes),
        passed_runs=passed_runs,
        failed_runs=failed_runs,
        skipped_runs=skipped_runs,
        pass_rate=Fraction(passed_runs, len(outcomes)) if outcomes else Fraction(0),
        duration_p95=_p95(durations) if durations else Decimal(0),
        flips=_count_flips(outcomes),
    )


def analyze_runs(run_xml_texts: Sequence[str]) -> FlakinessReport:
    """Classify every test across ordered JUnit XML runs.

    ``run_xml_texts`` must be a non-empty sequence of JUnit XML strings, given
    oldest first.  A test absent from a run, or skipped in it, is not counted
    as executed in that run.  Tests executed in no run are listed in
    ``always_skipped``.  Tests are ranked by flips and failed runs (both
    descending), then by identifier.

    Raises:
        TypeError: if the input is not a sequence of strings (a bare ``str`` is
            rejected).
        ValueError: if the sequence is empty, or any run is malformed (see
            :func:`parse_run`).
    """
    if isinstance(run_xml_texts, (str, bytes)) or not isinstance(run_xml_texts, Sequence):
        raise TypeError("run_xml_texts must be a sequence of str")
    if not run_xml_texts:
        raise ValueError("at least one run is required")
    for text in run_xml_texts:
        if not isinstance(text, str):
            raise TypeError("every run must be a str")

    runs = [parse_run(text) for text in run_xml_texts]
    identifiers = sorted({identifier for run in runs for identifier in run})

    histories = [_history(identifier, runs) for identifier in identifiers]
    classified = [history for history in histories if history.executed_runs > 0]
    always_skipped = tuple(
        history.identifier for history in histories if history.executed_runs == 0
    )
    ranked = sorted(
        classified,
        key=lambda history: (-history.flips, -history.failed_runs, history.identifier),
    )
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(ranked),
        always_skipped=always_skipped,
    )


def to_json(report: FlakinessReport) -> str:
    """Render a report as deterministic, key-sorted JSON.

    ``pass_rate`` is an exact ``"passed/executed"`` fraction string and
    ``duration_p95`` is a decimal string, so no floating point is involved.
    """
    payload = {
        "run_count": report.run_count,
        "always_skipped": list(report.always_skipped),
        "tests": [
            {
                "identifier": test.identifier,
                "category": test.category,
                "outcomes": list(test.outcomes),
                "executed_runs": test.executed_runs,
                "passed_runs": test.passed_runs,
                "failed_runs": test.failed_runs,
                "skipped_runs": test.skipped_runs,
                "pass_rate": str(test.pass_rate),
                "duration_p95": str(test.duration_p95),
                "flips": test.flips,
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _escape_cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render a report as a Markdown triage table, ranked as in the report."""
    lines = [
        f"# Flakiness triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Category | Pass rate | p95 (s) | Flips | Failed runs |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            "| {rank} | {name} | {category} | {rate} | {p95} | {flips} | {failed} |".format(
                rank=rank,
                name=_escape_cell(test.identifier),
                category=test.category,
                rate=str(test.pass_rate),
                p95=str(test.duration_p95),
                flips=test.flips,
                failed=test.failed_runs,
            )
        )
    if report.always_skipped:
        lines.append("")
        names = ", ".join(_escape_cell(name) for name in report.always_skipped)
        lines.append("Always skipped: " + names)
    return "\n".join(lines) + "\n"
