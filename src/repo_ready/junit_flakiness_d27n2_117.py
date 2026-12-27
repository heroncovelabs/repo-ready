"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

``parse_junit_xml`` reads one JUnit report with :mod:`xml.etree.ElementTree`.
The DOCTYPE check is done by the parser itself: the XML parser is created with
a ``TreeBuilder`` subclass whose ``doctype()`` hook raises.  Expat reports a
DOCTYPE only after it has detected the document encoding, so this also covers
UTF-16 documents without a byte order mark, which a text search would miss.
Entities can only be declared inside a DOCTYPE, so no entity is ever defined.

``build_report`` takes the ordered runs (oldest first) and classifies every
test that was executed at least once:

* ``stable_pass``  - every executed outcome passed.
* ``stable_fail``  - every executed outcome failed.
* ``newly_regressed`` - the test passed, then failed and kept failing: all
  executed outcomes before the trailing run of failures are passes, and that
  trailing run is shorter than the whole history.
* ``flaky`` - any other history that contains both a pass and a failure.

Skipped outcomes are not executions: they are left out of the pass rate and the
duration percentile.  A test that was only ever skipped is not classified; its
identifier is listed in ``skipped_only``.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

PASS = "pass"
FAIL = "fail"
SKIP = "skip"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})


@dataclass(frozen=True)
class CaseResult:
    """One test case outcome from one run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str  # PASS, FAIL or SKIP
    duration_s: float = 0.0


@dataclass(frozen=True)
class TestHistory:
    """Classification of one test across the ordered runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs_executed: int
    passes: int
    failures: int
    skipped_runs: int
    pass_rate: float
    flakiness: float
    duration_p95_s: float


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every executed test, ranked for triage."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestHistory, ...]
    skipped_only: tuple[str, ...] = ()


class _RejectDoctypeBuilder(ET.TreeBuilder):
    """Tree builder that refuses any DOCTYPE, the only place entities can be declared."""

    def doctype(self, name, pubid, system):  # type: ignore[override]
        raise ValueError("JUnit XML with a DOCTYPE declaration is not supported")


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid testcase time {raw!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid testcase time {raw!r}")
    return value


def _case_from_element(element: ET.Element) -> CaseResult:
    name = (element.get("name") or "").strip()
    classname = (element.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"
    child_tags = {_local_name(child.tag) for child in element}
    if child_tags & _FAILURE_TAGS:
        status = FAIL
    elif child_tags & _SKIPPED_TAGS:
        status = SKIP
    else:
        status = PASS
    return CaseResult(
        identifier=identifier,
        status=status,
        duration_s=_parse_duration(element.get("time")),
    )


def parse_junit_xml(document: str | bytes) -> tuple[CaseResult, ...]:
    """Return the test case outcomes of one JUnit XML report, in document order.

    Accepts ``str`` or ``bytes``.  Empty or whitespace-only input, and a
    ``<testsuites/>`` with no cases, yield an empty tuple.

    Raises:
        TypeError: if ``document`` is neither ``str`` nor ``bytes``.
        ValueError: if the document has a DOCTYPE (checked by the parser),
            is malformed, or has an invalid ``time`` attribute.  Messages never
            include document content.
    """
    if not isinstance(document, (str, bytes, bytearray)):
        raise TypeError("document must be str or bytes")
    if isinstance(document, bytearray):
        document = bytes(document)
    if not document.strip():
        return ()

    parser = ET.XMLParser(target=_RejectDoctypeBuilder())
    try:
        parser.feed(document)
        root = parser.close()
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    return tuple(
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    """Linearly interpolated percentile of non-empty, sorted values."""
    position = (len(sorted_values) - 1) * fraction
    lower = math.floor(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * weight


def _run_outcomes(run: Iterable[CaseResult]) -> dict[str, tuple[str, float | None]]:
    """Collapse one run to a status per identifier.

    Duplicate identifiers within a run: any failure fails the test, otherwise
    any pass passes it, otherwise it is skipped.
    """
    merged: dict[str, list[CaseResult]] = {}
    for case in run:
        merged.setdefault(case.identifier, []).append(case)
    outcomes: dict[str, tuple[str, float | None]] = {}
    for identifier, cases in merged.items():
        statuses = {case.status for case in cases}
        if FAIL in statuses:
            status = FAIL
        elif PASS in statuses:
            status = PASS
        else:
            status = SKIP
        duration = None
        if status != SKIP:
            duration = sum(c.duration_s for c in cases if c.status != SKIP)
        outcomes[identifier] = (status, duration)
    return outcomes


def _classify(statuses: Sequence[str]) -> str:
    """Classify a non-empty history of executed (PASS/FAIL) outcomes."""
    if all(s == PASS for s in statuses):
        return STABLE_PASS
    if all(s == FAIL for s in statuses):
        return STABLE_FAIL
    trailing = 0
    for s in reversed(statuses):
        if s != FAIL:
            break
        trailing += 1
    head = statuses[: len(statuses) - trailing]
    if trailing >= 1 and all(s == PASS for s in head):
        return NEWLY_REGRESSED
    return FLAKY


def _flip_rate(statuses: Sequence[str]) -> float:
    """Fraction of consecutive executed outcome pairs that changed status."""
    if len(statuses) < 2:
        return 0.0
    flips = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    return flips / (len(statuses) - 1)


def build_report(runs: Sequence[Iterable[CaseResult]]) -> FlakinessReport:
    """Classify every test from ``runs``, ordered oldest first.

    Each run is an iterable of :class:`CaseResult`.  A test absent from a run
    is not counted for that run.  Tests with only skipped outcomes are listed
    in ``skipped_only`` instead of being classified.  Tests are ranked by
    flakiness (descending), then failure count (descending), then identifier.
    """
    per_test: dict[str, list[tuple[str, float | None]]] = {}
    seen: set[str] = set()
    for run in runs:
        outcomes = _run_outcomes(run)
        for identifier, outcome in outcomes.items():
            seen.add(identifier)
            per_test.setdefault(identifier, []).append(outcome)

    tests: list[TestHistory] = []
    skipped_only: list[str] = []
    for identifier in sorted(seen):
        history = per_test[identifier]
        executed = [(s, d) for s, d in history if s != SKIP]
        if not executed:
            skipped_only.append(identifier)
            continue
        statuses = [s for s, _ in executed]
        durations = sorted(d for _, d in executed if d is not None)
        passes = statuses.count(PASS)
        failures = statuses.count(FAIL)
        tests.append(
            TestHistory(
                identifier=identifier,
                classification=_classify(statuses),
                runs_executed=len(executed),
                passes=passes,
                failures=failures,
                skipped_runs=len(history) - len(executed),
                pass_rate=passes / len(executed),
                flakiness=_flip_rate(statuses),
                duration_p95_s=_percentile(durations, 0.95),
            )
        )

    ranked = sorted(
        tests,
        key=lambda t: (-t.flakiness, -t.failures, t.identifier),
    )
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(ranked),
        skipped_only=tuple(skipped_only),
    )


def analyze_junit_documents(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse each JUnit document (oldest first) and classify across them."""
    return build_report([parse_junit_xml(doc) for doc in documents])


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Plain-data form of ``report`` with stable key and row order."""
    return {
        "run_count": report.run_count,
        "tests": [
            {
                "identifier": t.identifier,
                "classification": t.classification,
                "runs_executed": t.runs_executed,
                "passes": t.passes,
                "failures": t.failures,
                "skipped_runs": t.skipped_runs,
                "pass_rate": t.pass_rate,
                "flakiness": t.flakiness,
                "duration_p95_s": t.duration_p95_s,
            }
            for t in report.tests
        ],
        "skipped_only": list(report.skipped_only),
    }


def report_to_json(report: FlakinessReport) -> str:
    """Deterministic JSON: sorted keys, fixed indentation, trailing newline."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Markdown triage table, ranked as in ``report.tests``."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Class | Passes | Failures | Skipped | Pass rate | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, t in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(t.identifier)} | {t.classification} | "
            f"{t.passes}/{t.runs_executed} | {t.failures} | {t.skipped_runs} | "
            f"{t.pass_rate!r} | {t.flakiness!r} | {t.duration_p95_s!r} |"
        )
    if report.skipped_only:
        lines += ["", "Skipped in every run (not classified):", ""]
        lines += [f"- {_md_cell(identifier)}" for identifier in report.skipped_only]
    return "\n".join(lines) + "\n"
