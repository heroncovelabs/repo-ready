"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

:func:`parse_junit_document` reads one JUnit XML report with the stdlib
:mod:`xml.etree.ElementTree` parser.  The parser is driven through a
``TreeBuilder`` whose ``doctype()`` callback raises, so a ``<!DOCTYPE>``
declaration (the only place entities can be declared) is refused by the XML
parser itself.  This holds for every encoding the parser detects on its own,
including UTF-16 with or without a byte order mark, which a text search would
miss.  Undefined entity references are then a parse error (fail closed).

:func:`analyze_runs` takes the parsed outcomes of an ordered list of CI runs
and classifies every test as ``stable_pass``, ``stable_fail``, ``flaky`` or
``newly_regressed``.  Skipped outcomes carry no pass/fail information and are
ignored for classification; a test whose every outcome is skipped is listed
in ``skipped_only`` instead of being classified.

Rules over the ordered executed outcomes (``P`` pass, ``F`` fail):

* only ``P`` -> ``stable_pass``; only ``F`` -> ``stable_fail``
* ``P+ F+`` (passes, then fails up to the latest run) -> ``newly_regressed``
* any other mix of ``P`` and ``F`` -> ``flaky``

:func:`to_json` and :func:`to_markdown` render the report deterministically,
ranked by flakiness, then failure count, then identifier.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_MARKDOWN_ESCAPE_RE = re.compile(r"([\\`*_\[\]<>|])")


class DoctypeRefusedError(ValueError):
    """Raised when a JUnit document declares a DOCTYPE."""


class _NoDoctypeTreeBuilder(ET.TreeBuilder):
    """Tree builder that makes the XML parser refuse any DOCTYPE."""

    def doctype(self, name, pubid, system):  # expat callback, any encoding
        raise DoctypeRefusedError("JUnit XML with a DOCTYPE declaration is refused")


@dataclass(frozen=True)
class CaseResult:
    """Outcome of one test case in one run.

    ``duration`` is in seconds, or ``None`` when the report gives no time.
    """

    identifier: str
    status: str
    duration: float | None = None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across the ordered runs."""

    identifier: str
    classification: str
    runs_seen: int
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flip_count: int
    flakiness: float
    duration_p95: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every test seen in the ordered runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...] = field(default_factory=tuple)

    def by_classification(self) -> dict[str, int]:
        """Count tests per classification, including zero counts."""
        counts = {STABLE_PASS: 0, STABLE_FAIL: 0, FLAKY: 0, NEWLY_REGRESSED: 0}
        for test in self.tests:
            counts[test.classification] += 1
        return counts


def parse_junit_document(document: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML document into per-case outcomes in report order.

    Every ``<testcase>`` element is counted whatever its nesting; XML
    namespaces are ignored.  A case with a ``<failure>`` or ``<error>`` child
    is failed, one with ``<skipped>`` is skipped, otherwise passed.  The
    ``time`` attribute gives the duration in seconds when present and valid.

    Raises:
        TypeError: if ``document`` is neither ``str`` nor ``bytes``.
        ValueError: if the document contains a DOCTYPE (refused by the parser
            itself, whatever its encoding) or is malformed.  Messages never
            include document content.
    """
    if isinstance(document, str):
        text = document.lstrip(_BOM)
        if not text.strip():
            return []
        payload: str | bytes = text
    elif isinstance(document, bytes):
        if not document.strip():
            return []
        payload = document
    else:
        raise TypeError("document must be str or bytes")

    parser = ET.XMLParser(target=_NoDoctypeTreeBuilder())
    try:
        parser.feed(payload)
        root = parser.close()
    except DoctypeRefusedError:
        raise DoctypeRefusedError(
            "JUnit XML with a DOCTYPE declaration is refused"
        ) from None
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    return [
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    ]


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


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

    duration: float | None = None
    raw_time = testcase.get("time")
    if raw_time is not None:
        try:
            value = float(raw_time)
        except ValueError:
            value = math.nan
        if math.isfinite(value) and value >= 0:
            duration = value
    return CaseResult(identifier=identifier, status=status, duration=duration)


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile; ``None`` when there are no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _run_status(outcomes: Iterable[CaseResult]) -> str | None:
    """Collapse duplicate identifiers within one run: fail > pass > skip."""
    statuses = {outcome.status for outcome in outcomes}
    if not statuses:
        return None
    if FAILED in statuses:
        return FAILED
    if PASSED in statuses:
        return PASSED
    return SKIPPED


def _classify(executed: Sequence[str]) -> str:
    """Classify an ordered sequence of executed ``passed``/``failed`` outcomes."""
    if all(status == PASSED for status in executed):
        return STABLE_PASS
    if all(status == FAILED for status in executed):
        return STABLE_FAIL
    first_fail = executed.index(FAILED)
    if all(status == PASSED for status in executed[:first_fail]) and all(
        status == FAILED for status in executed[first_fail:]
    ):
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Classify every test across ``runs``, given in CI order (oldest first).

    A test absent from a run is not counted for that run.  Within one run,
    duplicate identifiers collapse to failed if any copy failed, else passed
    if any copy passed, else skipped.  Durations from every run where the
    test has a valid ``time`` feed the p95, skipped runs included.

    An empty ``runs`` sequence, or runs without test cases, yield a report
    with no tests.
    """
    statuses: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    run_count = len(runs)

    for run in runs:
        per_run: dict[str, list[CaseResult]] = {}
        for outcome in run:
            per_run.setdefault(outcome.identifier, []).append(outcome)
            if outcome.duration is not None:
                durations.setdefault(outcome.identifier, []).append(outcome.duration)
        for identifier, outcomes in per_run.items():
            status = _run_status(outcomes)
            if status is not None:
                statuses.setdefault(identifier, []).append(status)

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier in sorted(statuses):
        history = statuses[identifier]
        executed = [status for status in history if status != SKIPPED]
        if not executed:
            skipped_only.append(identifier)
            continue
        passed = executed.count(PASSED)
        failed = executed.count(FAILED)
        flips = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
        pairs = len(executed) - 1
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(executed),
                runs_seen=len(history),
                executed=len(executed),
                passed=passed,
                failed=failed,
                skipped=history.count(SKIPPED),
                pass_rate=passed / len(executed),
                flip_count=flips,
                flakiness=flips / pairs if pairs else 0.0,
                duration_p95=_p95(durations.get(identifier, [])),
            )
        )

    tests.sort(key=lambda t: (-t.flakiness, -t.failed, t.identifier))
    return FlakinessReport(
        run_count=run_count,
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )


def analyze_junit_documents(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse each JUnit document (one per CI run, oldest first) and analyze."""
    return analyze_runs([parse_junit_document(document) for document in documents])


def to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-serialisable mapping of the report."""
    return {
        "run_count": report.run_count,
        "classification_counts": report.by_classification(),
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "runs_seen": test.runs_seen,
                "executed": test.executed,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": test.pass_rate,
                "flip_count": test.flip_count,
                "flakiness": test.flakiness,
                "duration_p95": test.duration_p95,
            }
            for test in report.tests
        ],
    }


def to_json(report: FlakinessReport) -> str:
    """Deterministic JSON: sorted keys, two-space indent, trailing newline."""
    return json.dumps(to_dict(report), sort_keys=True, indent=2) + "\n"


def _escape_cell(text: str) -> str:
    return _MARKDOWN_ESCAPE_RE.sub(r"\\\1", text)


def _format_ratio(value: float) -> str:
    return f"{value:.4f}"


def to_markdown(report: FlakinessReport) -> str:
    """Deterministic Markdown triage table ranked like :func:`analyze_runs`."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Passed/Executed"
        " | Failed | Flakiness | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        p95 = "-" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_escape_cell(test.identifier)} | {test.classification}"
            f" | {_format_ratio(test.pass_rate)}"
            f" | {test.passed}/{test.executed} | {test.failed}"
            f" | {_format_ratio(test.flakiness)} | {test.flip_count}"
            f" | {p95} |"
        )
    if report.skipped_only:
        lines += ["", "Skipped in every run (not classified):", ""]
        lines += [f"- {_escape_cell(name)}" for name in report.skipped_only]
    return "\n".join(lines) + "\n"
