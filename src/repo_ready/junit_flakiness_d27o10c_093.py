"""Parse JUnit XML from ordered CI runs and classify test flakiness.

Each run is a JUnit XML document (``<testsuites>`` or ``<testsuite>``).  The
runs are supplied oldest first, and every test identifier is classified from
its outcome sequence across those runs:

* ``stable_pass``  - every executed run passed.
* ``stable_fail``  - every executed run failed.
* ``newly_regressed`` - a clean transition: passed in one or more earlier
  executed runs, then failed in every later executed run (no flip back).
* ``flaky``        - any other mix of passes and failures.

Skipped outcomes are not executions: they are excluded from the pass rate and
from classification.  A test that was skipped in every run has no executed
outcome and is listed under ``unclassified`` instead of being guessed at.

XML safety: the document is parsed by :mod:`xml.etree.ElementTree` with a
target whose ``doctype`` hook raises.  The parser itself reports every
``<!DOCTYPE>`` (the only place entities can be declared), including UTF-16
documents without a byte order mark, so the check does not depend on a
text search that the input encoding could bypass.  Such documents are
rejected fail-closed with an error that never echoes document content.
"""

from __future__ import annotations

import json
import math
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
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})


class UnsafeJUnitXMLError(ValueError):
    """Raised when a JUnit document declares a DOCTYPE (entities)."""


class MalformedJUnitXMLError(ValueError):
    """Raised when a JUnit document is not well-formed XML."""


class _NoDoctypeTreeBuilder(ET.TreeBuilder):
    """Tree builder that makes the parser refuse any DOCTYPE declaration."""

    def doctype(self, name, pubid, system):  # noqa: D102 - parser hook
        raise UnsafeJUnitXMLError(
            "JUnit XML with a DOCTYPE/ENTITY declaration is not supported"
        )


@dataclass(frozen=True)
class CaseResult:
    """One test case from one run.  ``status`` is passed, failed or skipped."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated multi-run statistics and classification for one test."""

    identifier: str
    classification: str | None
    runs_seen: int
    executed_runs: int
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    pass_rate: float | None
    flip_count: int
    flakiness_score: float
    duration_p95: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Result of analysing an ordered list of CI runs."""

    run_ids: tuple[str, ...]
    tests: tuple[TestFlakiness, ...]
    unclassified: tuple[str, ...] = field(default=())

    def by_classification(self, classification: str) -> tuple[TestFlakiness, ...]:
        return tuple(t for t in self.tests if t.classification == classification)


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
        raise MalformedJUnitXMLError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise MalformedJUnitXMLError("invalid testcase time attribute")
    return value


def _case_from_element(element: ET.Element) -> CaseResult:
    name = (element.get("name") or "").strip()
    classname = (element.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"
    child_tags = {_local_name(child.tag) for child in element}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(
        identifier=identifier,
        status=status,
        duration=_parse_duration(element.get("time")),
    )


def parse_junit_xml(data: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into per-case results in report order.

    Accepts ``str`` or ``bytes`` (any encoding the XML parser supports).
    Empty or whitespace-only input yields no cases.

    Raises:
        TypeError: if ``data`` is neither ``str`` nor ``bytes``.
        UnsafeJUnitXMLError: if the document contains a DOCTYPE declaration.
        MalformedJUnitXMLError: if the document is not well-formed XML or a
            ``time`` attribute is not a finite non-negative number.
    """
    if not isinstance(data, (str, bytes, bytearray)):
        raise TypeError("JUnit XML data must be str or bytes")
    if not data.strip():
        return ()

    parser = ET.XMLParser(target=_NoDoctypeTreeBuilder())
    try:
        parser.feed(data)
        root = parser.close()
    except UnsafeJUnitXMLError:
        raise
    except ET.ParseError as exc:
        line, column = exc.position
        raise MalformedJUnitXMLError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    except (SyntaxError, ValueError):
        raise MalformedJUnitXMLError("malformed JUnit XML") from None

    return tuple(
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _run_outcomes(cases: Iterable[CaseResult]) -> dict[str, tuple[str, float]]:
    """Collapse one run to one outcome per identifier.

    If a identifier appears more than once in a run, failed wins over passed,
    which wins over skipped.  Durations of the duplicates are summed.
    """
    rank = {SKIPPED: 0, PASSED: 1, FAILED: 2}
    outcomes: dict[str, tuple[str, float]] = {}
    for case in cases:
        previous = outcomes.get(case.identifier)
        if previous is None:
            outcomes[case.identifier] = (case.status, case.duration)
        else:
            status = max(previous[0], case.status, key=rank.__getitem__)
            outcomes[case.identifier] = (status, previous[1] + case.duration)
    return outcomes


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile: smallest value covering 95% of samples."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(sequence: Sequence[str]) -> str | None:
    """Classify an ordered sequence of PASSED/FAILED executions."""
    if not sequence:
        return None
    if all(s == PASSED for s in sequence):
        return STABLE_PASS
    if all(s == FAILED for s in sequence):
        return STABLE_FAIL
    first_fail = sequence.index(FAILED)
    if (
        first_fail > 0
        and all(s == PASSED for s in sequence[:first_fail])
        and all(s == FAILED for s in sequence[first_fail:])
    ):
        return NEWLY_REGRESSED
    return FLAKY


def _analyse_test(identifier: str, per_run: Sequence[tuple[str, float] | None]) -> TestFlakiness:
    seen = [entry for entry in per_run if entry is not None]
    executed = [entry for entry in seen if entry[0] != SKIPPED]
    statuses = [status for status, _ in executed]
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)
    flips = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    score = flips / (len(statuses) - 1) if len(statuses) > 1 else 0.0
    durations = [duration for _, duration in executed]
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(statuses),
        runs_seen=len(seen),
        executed_runs=len(executed),
        passed_runs=passed,
        failed_runs=failed,
        skipped_runs=len(seen) - len(executed),
        pass_rate=(passed / len(executed)) if executed else None,
        flip_count=flips,
        flakiness_score=score,
        duration_p95=_p95(durations),
    )


def analyze_runs(runs: Sequence[tuple[str, str | bytes]]) -> FlakinessReport:
    """Classify tests across ordered CI runs.

    Args:
        runs: ``(run_id, junit_xml)`` pairs, oldest run first.  Run order is
            the order given; it is never re-sorted.

    Returns:
        A :class:`FlakinessReport` whose tests are sorted by identifier.
        Tests never executed (only skipped) appear in ``unclassified``.

    Raises:
        ValueError subclasses from :func:`parse_junit_xml` for unsafe or
        malformed input; nothing is partially reported.
    """
    parsed = [
        (str(run_id), _run_outcomes(parse_junit_xml(data))) for run_id, data in runs
    ]
    run_ids = [run_id for run_id, _ in parsed]
    all_ids = sorted({ident for _, outcomes in parsed for ident in outcomes})

    results = []
    for ident in all_ids:
        per_run = [outcomes.get(ident) for _, outcomes in parsed]
        results.append(_analyse_test(ident, per_run))
    tests = tuple(t for t in results if t.classification is not None)
    unclassified = tuple(t.identifier for t in results if t.classification is None)
    return FlakinessReport(
        run_ids=tuple(run_ids),
        tests=tests,
        unclassified=unclassified,
    )


def _triage_order(test: TestFlakiness) -> tuple:
    return (-test.flakiness_score, -test.failed_runs, test.identifier)


def ranked_tests(report: FlakinessReport) -> tuple[TestFlakiness, ...]:
    """Classified tests ranked by flakiness, then failure count, then name."""
    return tuple(sorted(report.tests, key=_triage_order))


def _test_to_dict(test: TestFlakiness) -> dict:
    return {
        "identifier": test.identifier,
        "classification": test.classification,
        "runs_seen": test.runs_seen,
        "executed_runs": test.executed_runs,
        "passed_runs": test.passed_runs,
        "failed_runs": test.failed_runs,
        "skipped_runs": test.skipped_runs,
        "pass_rate": test.pass_rate,
        "flip_count": test.flip_count,
        "flakiness_score": test.flakiness_score,
        "duration_p95": test.duration_p95,
    }


def to_json(report: FlakinessReport) -> str:
    """Deterministic JSON: sorted keys, tests in triage order."""
    counts = {name: len(report.by_classification(name)) for name in CLASSIFICATIONS}
    payload = {
        "run_ids": list(report.run_ids),
        "counts": counts,
        "unclassified": sorted(report.unclassified),
        "tests": [_test_to_dict(t) for t in ranked_tests(report)],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _fmt_rate(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _fmt_seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def to_markdown(report: FlakinessReport) -> str:
    """Deterministic Markdown triage table ranked like :func:`ranked_tests`."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs (oldest first): {len(report.run_ids)}",
        "",
        "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped "
        "| Flips | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(ranked_tests(report), start=1):
        lines.append(
            "| {rank} | {name} | {cls} | {rate} | {passed} | {failed} | {skipped} "
            "| {flips} | {score:.4f} | {p95} |".format(
                rank=rank,
                name=_md_cell(test.identifier),
                cls=test.classification,
                rate=_fmt_rate(test.pass_rate),
                passed=test.passed_runs,
                failed=test.failed_runs,
                skipped=test.skipped_runs,
                flips=test.flip_count,
                score=test.flakiness_score,
                p95=_fmt_seconds(test.duration_p95),
            )
        )
    if report.unclassified:
        lines += ["", "Unclassified (never executed, only skipped): "
                  + ", ".join(_md_cell(name) for name in sorted(report.unclassified))]
    return "\n".join(lines) + "\n"
