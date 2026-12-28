"""Parse JUnit XML from several CI runs and classify test flakiness.

:func:`parse_junit_results` reads one JUnit XML document with
:mod:`xml.etree.ElementTree` and returns a :class:`TestResult` per
``<testcase>``.  The document is parsed through an :class:`~xml.etree.ElementTree.XMLParser`
whose target refuses the ``<!DOCTYPE>`` callback, so the parser itself
rejects any document that declares a DOCTYPE (the only place entities can be
declared), whatever its encoding, including UTF-16 with or without a byte
order mark.  Such documents, and malformed ones, raise :class:`ValueError`
without echoing document content.

:func:`analyze_runs` aggregates the results of ordered CI runs.  Per test,
only runs where the test executed (passed or failed) count toward its pass
rate and classification; skipped runs are excluded.  The classification is:

* ``stable_pass`` - every executed run passed;
* ``stable_fail`` - every executed run failed;
* ``newly_regressed`` - passed in a prefix of runs, then failed in every
  later executed run (a pass-to-fail transition that is not recovered);
* ``flaky`` - any other mixed history (recoveries, alternations, ...).

Tests that were skipped in every run are not classified; they are listed in
``skipped_only``.  Pass rates are exact :class:`~fractions.Fraction` values,
the flip rate is the fraction of adjacent executed runs whose outcome changed,
and the p95 duration uses the nearest-rank method over executed runs.

:func:`render_json` and :func:`render_markdown` emit deterministic output:
tests are sorted by identifier, and the triage ranking orders tests by flip
rate, then failed-run count, then identifier.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Union

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
_STATUSES = frozenset({PASSED, FAILED, SKIPPED})

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_UNNAMED = "<unnamed>"

Document = Union[str, bytes]


@dataclass(frozen=True)
class TestResult:
    """The outcome of one test case in one run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration_s: float = 0.0


@dataclass(frozen=True)
class TestTriage:
    """Aggregated history of one test across ordered runs."""

    identifier: str
    classification: str
    executed_runs: int
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    pass_rate: Fraction
    flip_rate: Fraction
    p95_s: float


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_runs`.

    ``tests`` is sorted by identifier.  ``skipped_only`` lists the identifiers
    skipped in every run, sorted.
    """

    run_count: int
    tests: tuple[TestTriage, ...]
    skipped_only: tuple[str, ...]

    def ranked(self) -> tuple[TestTriage, ...]:
        """Tests ordered by flip rate, failed-run count, then identifier."""
        return tuple(
            sorted(
                self.tests,
                key=lambda t: (-t.flip_rate, -t.failed_runs, t.identifier),
            )
        )


class _DoctypeRefused(Exception):
    """Raised by the parser target when a DOCTYPE declaration is seen."""


class _RefusingTreeBuilder(ET.TreeBuilder):
    """Tree builder that aborts the parse at the first DOCTYPE.

    expat calls ``doctype`` for every ``<!DOCTYPE`` it recognises, before any
    internal subset (and so any ``<!ENTITY>``) is processed.
    """

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise _DoctypeRefused()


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


def parse_junit_results(document: Document) -> tuple[TestResult, ...]:
    """Parse one JUnit XML document into per-testcase results, in report order.

    Every ``<testcase>`` is counted whatever its nesting; XML namespaces are
    ignored.  A case with a ``<failure>`` or ``<error>`` child is failed, one
    with a ``<skipped>`` child is skipped, and any other case passed.  The
    ``time`` attribute gives the duration (missing means 0.0).  Empty or
    whitespace-only input and documents without testcases yield ``()``.

    Raises:
        TypeError: if ``document`` is neither ``str`` nor ``bytes``.
        ValueError: if the document declares a DOCTYPE (refused by the parser
            itself), is malformed, or has an invalid ``time`` attribute.  The
            message never includes document content.
    """
    if not isinstance(document, (str, bytes)):
        raise TypeError("document must be str or bytes")
    if not document.strip():
        return ()

    parser = ET.XMLParser(target=_RefusingTreeBuilder())
    try:
        parser.feed(document)
        root = parser.close()
    except _DoctypeRefused:
        raise ValueError(
            "JUnit XML with a DOCTYPE declaration is refused"
        ) from None
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    results: list[TestResult] = []
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        name = (element.get("name") or "").strip()
        classname = (element.get("classname") or "").strip()
        identifier = ".".join(part for part in (classname, name) if part) or _UNNAMED
        results.append(
            TestResult(
                identifier=identifier,
                status=_case_status(element),
                duration_s=_parse_duration(element.get("time")),
            )
        )
    return tuple(results)


def _collapse_run(results: Iterable[TestResult]) -> dict[str, tuple[str, float]]:
    """Reduce one run to a status and total duration per identifier.

    If an identifier appears more than once in a run, failed beats passed
    beats skipped, and durations are summed.
    """
    precedence = {FAILED: 2, PASSED: 1, SKIPPED: 0}
    collapsed: dict[str, tuple[str, float]] = {}
    for result in results:
        if not isinstance(result, TestResult):
            raise TypeError("runs must contain TestResult items")
        if result.status not in _STATUSES:
            raise ValueError(f"unknown status: {result.status!r}")
        if result.duration_s < 0 or not math.isfinite(result.duration_s):
            raise ValueError("duration_s must be finite and non-negative")
        if result.identifier in collapsed:
            status, duration = collapsed[result.identifier]
            if precedence[result.status] > precedence[status]:
                status = result.status
            collapsed[result.identifier] = (status, duration + result.duration_s)
        else:
            collapsed[result.identifier] = (result.status, result.duration_s)
    return collapsed


def _classify(statuses: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed outcomes (passed/failed)."""
    if all(s == PASSED for s in statuses):
        return STABLE_PASS
    if all(s == FAILED for s in statuses):
        return STABLE_FAIL
    first_fail = statuses.index(FAILED)
    prefix_passed = all(s == PASSED for s in statuses[:first_fail])
    suffix_failed = all(s == FAILED for s in statuses[first_fail:])
    if prefix_passed and suffix_failed:
        return NEWLY_REGRESSED
    return FLAKY


def _p95_nearest_rank(values: Sequence[float]) -> float:
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without floats
    return ordered[rank - 1]


def analyze_runs(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Aggregate the results of ordered CI runs into a :class:`FlakinessReport`.

    ``runs`` is ordered oldest first; the order matters for classification.
    A run with no results still counts toward ``run_count``.
    """
    collapsed_runs = [_collapse_run(run) for run in runs]

    history: dict[str, list[tuple[str, float]]] = {}
    skipped_runs: dict[str, int] = {}
    for run in collapsed_runs:
        for identifier, (status, duration) in run.items():
            if status == SKIPPED:
                skipped_runs[identifier] = skipped_runs.get(identifier, 0) + 1
            else:
                history.setdefault(identifier, []).append((status, duration))
    all_identifiers = {ident for run in collapsed_runs for ident in run}

    tests: list[TestTriage] = []
    skipped_only: list[str] = []
    for identifier in sorted(all_identifiers):
        executed = history.get(identifier, [])
        if not executed:
            skipped_only.append(identifier)
            continue
        statuses = [status for status, _ in executed]
        passed = statuses.count(PASSED)
        failed = len(statuses) - passed
        flips = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
        flip_rate = Fraction(flips, len(statuses) - 1) if len(statuses) > 1 else Fraction(0)
        tests.append(
            TestTriage(
                identifier=identifier,
                classification=_classify(statuses),
                executed_runs=len(statuses),
                passed_runs=passed,
                failed_runs=failed,
                skipped_runs=skipped_runs.get(identifier, 0),
                pass_rate=Fraction(passed, len(statuses)),
                flip_rate=flip_rate,
                p95_s=_p95_nearest_rank([duration for _, duration in executed]),
            )
        )
    return FlakinessReport(
        run_count=len(collapsed_runs),
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )


def analyze_junit_documents(documents: Sequence[Document]) -> FlakinessReport:
    """Parse each JUnit XML document as one ordered run and aggregate them."""
    return analyze_runs([parse_junit_results(doc) for doc in documents])


def _triage_dict(triage: TestTriage) -> dict[str, Any]:
    return {
        "identifier": triage.identifier,
        "classification": triage.classification,
        "executed_runs": triage.executed_runs,
        "passed_runs": triage.passed_runs,
        "failed_runs": triage.failed_runs,
        "skipped_runs": triage.skipped_runs,
        "pass_rate": str(triage.pass_rate),
        "flip_rate": str(triage.flip_rate),
        "p95_s": triage.p95_s,
    }


def render_json(report: FlakinessReport) -> str:
    """Render the report as JSON with sorted keys and tests sorted by identifier."""
    payload = {
        "run_count": report.run_count,
        "tests": [_triage_dict(t) for t in report.tests],
        "ranking": [t.identifier for t in report.ranked()],
        "skipped_only": list(report.skipped_only),
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render a triage table ranked by flip rate, then failed-run count."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Flip rate | Failed runs "
        "| Skipped runs | p95 (s) |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for rank, t in enumerate(report.ranked(), start=1):
        lines.append(
            f"| {rank} | {_md_cell(t.identifier)} | {t.classification} "
            f"| {t.pass_rate} | {t.flip_rate} | {t.failed_runs} "
            f"| {t.skipped_runs} | {t.p95_s:.3f} |"
        )
    if report.skipped_only:
        lines += ["", "Skipped in every run (not classified):", ""]
        lines += [f"- {_md_cell(name)}" for name in report.skipped_only]
    return "\n".join(lines) + "\n"
