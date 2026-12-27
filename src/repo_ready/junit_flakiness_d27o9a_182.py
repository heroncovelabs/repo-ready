"""Multi-run JUnit XML aggregation with a deterministic flaky-test classifier.

Each CI run is one JUnit XML document (``str`` is taken as UTF-8 text, ``bytes``
is passed to the parser unchanged so its own encoding detection applies).  The
runs are given in CI order, oldest first.  Every ``<testcase>`` is one outcome:
a ``<failure>`` or ``<error>`` child makes it failed, a ``<skipped>`` child makes
it skipped, and anything else is passed.  Tests are identified by
``classname.name``.

Parsing is fail-closed.  Documents are fed to
:class:`xml.etree.ElementTree.XMLParser` with a tree builder whose ``doctype()``
hook raises.  Expat itself reports every ``<!DOCTYPE`` (the only place where
entities can be declared), so the rejection does not depend on byte or text
sniffing and also covers UTF-16 with or without a byte order mark.

Classification uses only the runs in which a test actually executed (passed or
failed).  Skipped or absent runs are ignored for the verdict:

* ``stable_pass``: every executed run passed.
* ``stable_fail``: every executed run failed.
* ``newly_regressed``: passes in one or more earlier runs, then failures in
  every later executed run (exactly one pass-to-fail transition).
* ``flaky``: any other mix of passes and failures.

A test with no executed runs is not classified; it is listed in
``unclassified``.  ``flakiness`` is the number of outcome changes between
consecutive executed runs divided by ``executed - 1`` (``0.0`` for one run).
``duration_p95_s`` is the nearest-rank 95th percentile of the ``time``
attribute over executed runs that report one.  Error messages never echo
document content.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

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


class DoctypeRejectedError(ValueError):
    """Raised by the parser target when a DOCTYPE declaration is found."""


class _RejectDoctypeTreeBuilder(ET.TreeBuilder):
    """Tree builder that refuses DOCTYPE declarations inside the parser."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise DoctypeRejectedError("JUnit XML with a DOCTYPE declaration is rejected")


@dataclass(frozen=True)
class TestCaseRecord:
    """One ``<testcase>`` from one run.  ``duration_s`` is ``None`` if untimed."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration_s: float | None


@dataclass(frozen=True)
class TestStats:
    """Aggregated multi-run statistics and verdict for one test."""

    identifier: str
    classification: str
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flakiness: float
    failure_count: int
    duration_p95_s: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`aggregate_runs`.

    ``tests`` is sorted by identifier.  ``unclassified`` lists identifiers that
    were only ever skipped, sorted.
    """

    run_count: int
    tests: tuple[TestStats, ...]
    unclassified: tuple[str, ...] = field(default_factory=tuple)


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


def _case_status(testcase: ET.Element) -> str:
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        return FAILED
    if child_tags & _SKIPPED_TAGS:
        return SKIPPED
    return PASSED


def parse_junit_records(document: str | bytes) -> tuple[TestCaseRecord, ...]:
    """Parse one JUnit XML document into per-testcase records in document order.

    Raises:
        TypeError: if ``document`` is neither ``str`` nor ``bytes``.
        ValueError: if the document contains a DOCTYPE (in any encoding), is not
            well-formed, or has an invalid ``time`` attribute.  The message never
            includes document content.
    """
    if isinstance(document, str):
        try:
            data = document.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("JUnit XML is not valid UTF-8 text") from None
    elif isinstance(document, bytes):
        data = document
    else:
        raise TypeError("document must be str or bytes")

    if not data.strip():
        return ()

    parser = ET.XMLParser(target=_RejectDoctypeTreeBuilder())
    try:
        parser.feed(data)
        root = parser.close()
    except DoctypeRejectedError:
        raise ValueError("JUnit XML with a DOCTYPE declaration is rejected") from None
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    records: list[TestCaseRecord] = []
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        name = (element.get("name") or "").strip()
        classname = (element.get("classname") or "").strip()
        identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"
        records.append(
            TestCaseRecord(
                identifier=identifier,
                status=_case_status(element),
                duration_s=_parse_duration(element.get("time")),
            )
        )
    return tuple(records)


def _run_outcomes(records: Iterable[TestCaseRecord]) -> dict[str, TestCaseRecord]:
    """Collapse one run's records per identifier; a failure beats a pass beats a skip."""
    rank = {SKIPPED: 0, PASSED: 1, FAILED: 2}
    merged: dict[str, TestCaseRecord] = {}
    for record in records:
        current = merged.get(record.identifier)
        if current is None or rank[record.status] > rank[current.status]:
            merged[record.identifier] = record
    return merged


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile."""
    if not values:
        return None
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in integer arithmetic
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> tuple[str, int]:
    """Return ``(classification, transitions)`` for executed statuses in order."""
    transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    if all(s == PASSED for s in statuses):
        return STABLE_PASS, transitions
    if all(s == FAILED for s in statuses):
        return STABLE_FAIL, transitions
    passes = statuses.count(PASSED)
    # P+ F+ : all passes first, then all failures.
    if transitions == 1 and statuses[:passes] == [PASSED] * passes:
        return NEWLY_REGRESSED, transitions
    return FLAKY, transitions


def aggregate_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Aggregate JUnit XML documents given in CI order (oldest first).

    Raises:
        TypeError: if ``documents`` is not a sequence of ``str``/``bytes``.
        ValueError: if any document is rejected by :func:`parse_junit_records`.
    """
    if isinstance(documents, (str, bytes)) or not isinstance(documents, Sequence):
        raise TypeError("documents must be a sequence of str or bytes")

    per_test: dict[str, list[tuple[str, float | None]]] = {}
    for document in documents:
        run = _run_outcomes(parse_junit_records(document))
        for identifier, record in run.items():
            per_test.setdefault(identifier, []).append((record.status, record.duration_s))

    tests: list[TestStats] = []
    unclassified: list[str] = []
    for identifier in sorted(per_test):
        observations = per_test[identifier]
        executed = [(s, d) for s, d in observations if s != SKIPPED]
        if not executed:
            unclassified.append(identifier)
            continue
        statuses = [s for s, _ in executed]
        classification, transitions = _classify(statuses)
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        count = len(statuses)
        tests.append(
            TestStats(
                identifier=identifier,
                classification=classification,
                executed=count,
                passed=passed,
                failed=failed,
                skipped=len(observations) - count,
                pass_rate=passed / count,
                flakiness=transitions / (count - 1) if count > 1 else 0.0,
                failure_count=failed,
                duration_p95_s=_p95([d for _, d in executed if d is not None]),
            )
        )
    return FlakinessReport(
        run_count=len(documents),
        tests=tuple(tests),
        unclassified=tuple(unclassified),
    )


def ranked(report: FlakinessReport) -> tuple[TestStats, ...]:
    """Tests ordered by flakiness, then failure count (both descending), then name."""
    return tuple(
        sorted(
            report.tests,
            key=lambda t: (-t.flakiness, -t.failure_count, t.identifier),
        )
    )


def report_to_dict(report: FlakinessReport) -> dict[str, Any]:
    """Plain-dict form of ``report`` with tests sorted by identifier."""
    counts = {name: 0 for name in CLASSIFICATIONS}
    for test in report.tests:
        counts[test.classification] += 1
    return {
        "run_count": report.run_count,
        "classification_counts": counts,
        "unclassified": list(report.unclassified),
        "tests": [
            {
                "identifier": t.identifier,
                "classification": t.classification,
                "executed": t.executed,
                "passed": t.passed,
                "failed": t.failed,
                "skipped": t.skipped,
                "pass_rate": t.pass_rate,
                "flakiness": t.flakiness,
                "failure_count": t.failure_count,
                "duration_p95_s": t.duration_p95_s,
            }
            for t in sorted(report.tests, key=lambda t: t.identifier)
        ],
    }


def to_json(report: FlakinessReport) -> str:
    """Deterministic JSON: sorted keys, two-space indent, trailing newline."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Markdown triage: a summary, then every classified test ranked by flakiness
    and failure count (highest first)."""
    counts = {name: 0 for name in CLASSIFICATIONS}
    for test in report.tests:
        counts[test.classification] += 1

    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
        "| Classification | Tests |",
        "| --- | ---: |",
    ]
    lines += [f"| {name} | {counts[name]} |" for name in CLASSIFICATIONS]
    lines += [
        "",
        f"Not classified (skipped in every run): {len(report.unclassified)}",
        "",
        "## Ranked triage",
        "",
        "| Rank | Test | Classification | Executed | Passed | Failed | Pass rate |"
        " Flakiness | Duration p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(ranked(report), start=1):
        p95 = "n/a" if test.duration_p95_s is None else f"{test.duration_p95_s:.3f}"
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} | "
            f"{test.executed} | {test.passed} | {test.failed} | "
            f"{test.pass_rate:.4f} | {test.flakiness:.4f} | {p95} |"
        )
    return "\n".join(lines) + "\n"
