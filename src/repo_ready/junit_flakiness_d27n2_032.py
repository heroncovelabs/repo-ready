"""Aggregate JUnit XML results across ordered CI runs and classify flakiness.

``parse_junit_run`` reads one JUnit XML report with :mod:`xml.etree.ElementTree`
and returns one :class:`RunCase` per ``<testcase>``.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before it is
parsed, so entities are never defined or expanded (fail-closed).

``classify_runs`` takes the parsed reports in chronological order and assigns
every test one of:

- ``stable_pass``: every executed outcome passed;
- ``stable_fail``: every executed outcome failed;
- ``newly_regressed``: it passed in every earlier executed run and failed in
  the latest one;
- ``flaky``: any other mix of pass and fail outcomes.

Skipped outcomes are not executed, so they do not count towards the pass rate
or the classification.  A test whose only outcomes were skipped is omitted from
the results.

``to_json`` and ``to_markdown`` render the results ranked by flakiness, then by
failure count, then by identifier, so the output is deterministic.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import asdict, dataclass

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_UNSAFE_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


@dataclass(frozen=True)
class RunCase:
    """One test case outcome from a single run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestClassification:
    """Aggregated history of one test across the ordered runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flakiness: float
    failure_count: int
    duration_p95: float


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _duration(raw: str | None) -> float:
    """Parse a JUnit ``time`` attribute; a missing attribute counts as zero."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid test duration: {raw!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid test duration: {raw!r}")
    return value


def _case(testcase: ET.Element) -> RunCase:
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
    return RunCase(
        identifier=identifier,
        status=status,
        duration=_duration(testcase.get("time")),
    )


def parse_junit_run(xml_text: str) -> tuple[RunCase, ...]:
    """Parse one JUnit XML report into its test case outcomes, in report order.

    Empty or whitespace-only input and suites without cases yield ``()``.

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
    if _UNSAFE_DECLARATION_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return tuple(
        _case(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify the executed statuses of one test, oldest first."""
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    earlier = statuses[:-1]
    if (
        earlier
        and statuses[-1] == FAILED
        and all(status == PASSED for status in earlier)
    ):
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(
    runs: Sequence[Sequence[RunCase]],
) -> tuple[TestClassification, ...]:
    """Classify every test seen across ``runs``, which are ordered oldest first.

    ``pass_rate`` is ``passed / executed``.  ``flakiness`` is the fraction of
    consecutive executed outcome pairs whose status changed (0.0 when fewer
    than two outcomes).  ``duration_p95`` is the nearest-rank 95th percentile
    of the durations of executed outcomes.  Tests with no executed outcome are
    omitted.  Results are sorted by identifier.
    """
    history: dict[str, list[RunCase]] = {}
    for run in runs:
        for case in run:
            history.setdefault(case.identifier, []).append(case)

    results = []
    for identifier in sorted(history):
        cases = history[identifier]
        executed = [case for case in cases if case.status != SKIPPED]
        if not executed:
            continue
        statuses = [case.status for case in executed]
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        transitions = sum(
            1 for before, after in zip(statuses, statuses[1:]) if before != after
        )
        flakiness = transitions / (len(statuses) - 1) if len(statuses) > 1 else 0.0
        results.append(
            TestClassification(
                identifier=identifier,
                classification=_classify(statuses),
                executed=len(executed),
                passed=passed,
                failed=failed,
                skipped=len(cases) - len(executed),
                pass_rate=passed / len(executed),
                flakiness=flakiness,
                failure_count=failed,
                duration_p95=_p95([case.duration for case in executed]),
            )
        )
    return tuple(results)


def rank_results(
    results: Sequence[TestClassification],
) -> tuple[TestClassification, ...]:
    """Sort by flakiness, then failure count (both descending), then identifier."""
    return tuple(
        sorted(
            results,
            key=lambda item: (-item.flakiness, -item.failure_count, item.identifier),
        )
    )


def to_json(results: Sequence[TestClassification]) -> str:
    """Render ranked results as JSON with sorted keys."""
    payload = {"tests": [asdict(item) for item in rank_results(results)]}
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(results: Sequence[TestClassification]) -> str:
    """Render ranked results as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Runs | Pass rate | Failures "
        "| Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, item in enumerate(rank_results(results), start=1):
        lines.append(
            f"| {rank} | {_cell(item.identifier)} | {item.classification} "
            f"| {item.executed} | {item.pass_rate:.2%} | {item.failure_count} "
            f"| {item.flakiness:.2%} | {item.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
