"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

``analyze_junit_runs`` takes JUnit XML documents, one per CI run, in run order
and classifies every test that executed at least once:

* ``stable_pass``  - every executed attempt passed.
* ``stable_fail``  - every executed attempt failed.
* ``newly_regressed`` - the test passed, then failed, and the failures run to
  the most recent run with no flip back (exactly one transition, pass to fail).
* ``flaky``        - any other mix of passes and failures.

Skipped attempts are not executions: they are excluded from the pass rate,
the transition count and the duration statistics.  A test whose attempts were
all skipped is not classified and is listed in ``skipped_only`` instead.

Per test the report gives exact integer counts, ``pass_rate`` as
``passed / executed``, a ``flakiness`` score (adjacent outcome changes divided
by ``executed - 1``, ``0.0`` for a single execution) and the nearest-rank p95 of
the durations of executed attempts.

JUnit XML is parsed with :mod:`xml.etree.ElementTree` through an
``XMLParser`` whose target rejects the ``doctype`` event.  The expat parser
itself reports the DOCTYPE, so the check does not depend on the byte encoding
(UTF-8, UTF-16 with or without a byte order mark) or on a text search.  Any
DOCTYPE, and therefore any entity declaration, is refused fail-closed.  Error
messages never include document content.

:func:`to_json` and :func:`to_markdown` render the report deterministically:
JSON has sorted keys and tests sorted by identifier; the Markdown triage table
is ranked by flakiness, then failure count, then identifier.
"""

from __future__ import annotations

import json
import math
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

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_P95_FRACTION = 0.95


class _DoctypeRejected(Exception):
    """Raised by the parser target when a DOCTYPE event arrives."""


class _RejectDoctypeBuilder(ET.TreeBuilder):
    """Tree builder that refuses the DOCTYPE event, the only place entities can be declared."""

    def doctype(self, name, pubid, system):  # noqa: D102 - parser callback
        raise _DoctypeRejected


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` from one run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration_s: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated multi-run outcome of one executed test."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    transitions: int
    flakiness: float
    p95_duration_s: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_junit_runs`.

    ``tests`` holds every classified test sorted by identifier.
    ``skipped_only`` lists sorted identifiers whose attempts were all skipped.
    """

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        duration = float(value)
    except ValueError:
        return None
    if not math.isfinite(duration) or duration < 0:
        return None
    return duration


def _case_status(testcase: ET.Element) -> str:
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        return FAILED
    if child_tags & _SKIPPED_TAGS:
        return SKIPPED
    return PASSED


def _case_identifier(testcase: ET.Element) -> str:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    return ".".join(part for part in (classname, name) if part) or "<unnamed>"


def parse_junit_run(document: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into its test case results, in report order.

    ``str`` and ``bytes`` are both accepted; bytes may be UTF-8 or UTF-16 with
    or without a byte order mark.  An empty or whitespace-only document is an
    empty run (no cases).  Every ``<testcase>`` is counted whatever its nesting
    and namespace.

    Raises:
        TypeError: if ``document`` is neither ``str`` nor ``bytes``.
        ValueError: if the document contains a DOCTYPE (so any entity
            declaration), is not well-formed, or is malformed in any other way.
            The message never includes document content.
    """
    if isinstance(document, str):
        text = document.lstrip("\ufeff")
        if not text.strip():
            return ()
    elif isinstance(document, bytes):
        if not document.strip():
            return ()
    else:
        raise TypeError("document must be str or bytes")

    parser = ET.XMLParser(target=_RejectDoctypeBuilder())
    try:
        parser.feed(document)
        root = parser.close()
    except _DoctypeRejected:
        raise ValueError("JUnit XML with a DOCTYPE declaration is rejected") from None
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    results = []
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        results.append(
            CaseResult(
                identifier=_case_identifier(element),
                status=_case_status(element),
                duration_s=_parse_duration(element.get("time")),
            )
        )
    return tuple(results)


def _nearest_rank(sorted_values: list[float], fraction: float) -> float:
    """Nearest-rank percentile of non-empty ``sorted_values``."""
    rank = max(1, math.ceil(fraction * len(sorted_values)))
    return sorted_values[rank - 1]


def _classify(outcomes: list[bool], transitions: int) -> str:
    """Classify executed outcomes (``True`` = failed) in run order."""
    if not any(outcomes):
        return STABLE_PASS
    if all(outcomes):
        return STABLE_FAIL
    if transitions == 1 and outcomes[-1]:
        return NEWLY_REGRESSED
    return FLAKY


def analyze_junit_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Aggregate JUnit XML documents given in CI run order.

    Raises:
        TypeError: if ``documents`` is not a sequence of ``str``/``bytes``
            documents (a bare ``str`` or ``bytes`` is rejected).
        ValueError: as for :func:`parse_junit_run`.
    """
    if isinstance(documents, (str, bytes)) or not isinstance(documents, Sequence):
        raise TypeError("documents must be a sequence of JUnit XML documents")

    # identifier -> ordered executed outcomes, durations and skip count
    outcomes: dict[str, list[bool]] = {}
    durations: dict[str, list[float]] = {}
    skipped: dict[str, int] = {}

    run_count = 0
    for document in documents:
        run_count += 1
        for case in parse_junit_run(document):
            if case.status == SKIPPED:
                skipped[case.identifier] = skipped.get(case.identifier, 0) + 1
                outcomes.setdefault(case.identifier, [])
                continue
            outcomes.setdefault(case.identifier, []).append(case.status == FAILED)
            if case.duration_s is not None:
                durations.setdefault(case.identifier, []).append(case.duration_s)

    tests = []
    skipped_only = []
    for identifier in sorted(outcomes):
        seq = outcomes[identifier]
        if not seq:
            skipped_only.append(identifier)
            continue
        executed = len(seq)
        failed = sum(seq)
        transitions = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        values = sorted(durations.get(identifier, []))
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(seq, transitions),
                executed=executed,
                passed=executed - failed,
                failed=failed,
                skipped=skipped.get(identifier, 0),
                pass_rate=(executed - failed) / executed,
                transitions=transitions,
                flakiness=transitions / (executed - 1) if executed > 1 else 0.0,
                p95_duration_s=_nearest_rank(values, _P95_FRACTION) if values else None,
            )
        )

    return FlakinessReport(
        run_count=run_count,
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )


def _ranked(report: FlakinessReport) -> list[TestFlakiness]:
    return sorted(
        report.tests,
        key=lambda test: (-test.flakiness, -test.failed, test.identifier),
    )


def to_json(report: FlakinessReport) -> str:
    """Deterministic JSON: sorted keys, tests sorted by identifier."""
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "classification": test.classification,
                "executed": test.executed,
                "failed": test.failed,
                "flakiness": test.flakiness,
                "identifier": test.identifier,
                "p95_duration_s": test.p95_duration_s,
                "pass_rate": test.pass_rate,
                "passed": test.passed,
                "skipped": test.skipped,
                "transitions": test.transitions,
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _md_cell(value: str) -> str:
    return value.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Markdown triage table ranked by flakiness, then failures, then identifier."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.run_count}",
        "",
    ]
    if not report.tests:
        lines.append("_No executed tests._")
    else:
        lines.extend(
            [
                "| Rank | Test | Classification | Executed | Passed | Failed | Skipped "
                "| Pass rate | Flakiness | p95 (s) |",
                "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for rank, test in enumerate(_ranked(report), start=1):
            p95 = "-" if test.p95_duration_s is None else f"{test.p95_duration_s:.3f}"
            lines.append(
                f"| {rank} | {_md_cell(test.identifier)} | {test.classification} "
                f"| {test.executed} | {test.passed} | {test.failed} | {test.skipped} "
                f"| {test.pass_rate:.4f} | {test.flakiness:.4f} | {p95} |"
            )
    if report.skipped_only:
        lines.extend(["", "Skipped only (not classified):", ""])
        lines.extend(f"- {_md_cell(identifier)}" for identifier in report.skipped_only)
    return "\n".join(lines) + "\n"
