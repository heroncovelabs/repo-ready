"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is one JUnit XML document.  Runs are supplied in chronological
order and every test identifier is looked up across them.  Per test, only
executed outcomes (``passed`` or ``failed``) count toward the pass rate, the
flakiness score and the classification; ``skipped`` cases and tests absent
from a run are ignored.

Classification of a test with at least one executed outcome:

* ``stable_pass``: every executed outcome passed.
* ``stable_fail``: every executed outcome failed.
* ``newly_regressed``: the executed history is a run of passes followed by a
  run of failures (a single pass-to-fail transition that ends in failure).
* ``flaky``: any other mixture of passes and failures.

Pass rates are exact :class:`fractions.Fraction` values rendered as
``"passed/executed"``.  Duration p95 uses the nearest-rank method over the
``time`` attributes of the executed cases of a test.

JUnit XML is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere is rejected
before parsing, so no entity is ever defined or expanded.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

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
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """One test case from one run: identifier, status and duration in seconds."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated multi-run history and classification of one test."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float

    @property
    def pass_rate_text(self) -> str:
        """Exact pass rate as ``passed/executed``."""
        return f"{self.passed}/{self.executed}"


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML run into its test cases, in document order.

    A case with a ``<failure>`` or ``<error>`` child is failed, one with a
    ``<skipped>`` child is skipped, and any other case passed.  A missing or
    non-numeric ``time`` attribute counts as ``0.0``.  Namespaces are ignored.
    Empty or whitespace-only input yields no cases.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            or is not well-formed XML.  Messages never echo document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _FORBIDDEN_DECL_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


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

    try:
        duration = float(testcase.get("time") or 0.0)
    except ValueError:
        duration = 0.0
    return CaseResult(identifier=identifier, status=status, duration=duration)


def _merge_run(cases: Iterable[CaseResult]) -> dict[str, CaseResult]:
    """Collapse duplicate identifiers within one run.

    Any failure makes the identifier failed; otherwise any pass makes it
    passed; otherwise it is skipped.  Durations of the merged cases are summed.
    """
    merged: dict[str, CaseResult] = {}
    for case in cases:
        previous = merged.get(case.identifier)
        if previous is None:
            merged[case.identifier] = case
            continue
        statuses = {previous.status, case.status}
        if FAILED in statuses:
            status = FAILED
        elif PASSED in statuses:
            status = PASSED
        else:
            status = SKIPPED
        merged[case.identifier] = CaseResult(
            identifier=case.identifier,
            status=status,
            duration=previous.duration + case.duration,
        )
    return merged


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; ``0.0`` for no values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n), 1-based
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed PASSED/FAILED outcomes."""
    if all(status == PASSED for status in outcomes):
        return STABLE_PASS
    if all(status == FAILED for status in outcomes):
        return STABLE_FAIL
    transitions = sum(
        1 for before, after in zip(outcomes, outcomes[1:]) if before != after
    )
    if transitions == 1 and outcomes[0] == PASSED and outcomes[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def aggregate_runs(runs_xml: Sequence[str]) -> tuple[TestFlakiness, ...]:
    """Aggregate ordered JUnit XML runs into per-test classifications.

    ``runs_xml`` is ordered oldest first.  Tests with no executed outcome in
    any run (only skipped, or never present) are left out.  The result is
    sorted by flakiness (highest first), then failure count (highest first),
    then identifier, so the order is deterministic.

    Raises:
        TypeError: if ``runs_xml`` is a string or contains a non-string.
        ValueError: propagated from :func:`parse_junit_run`.
    """
    if isinstance(runs_xml, str):
        raise TypeError("runs_xml must be a sequence of XML strings, not one string")
    histories: dict[str, list[CaseResult]] = {}
    for xml_text in runs_xml:
        for identifier, case in _merge_run(parse_junit_run(xml_text)).items():
            histories.setdefault(identifier, []).append(case)

    results: list[TestFlakiness] = []
    for identifier, cases in histories.items():
        executed = [case for case in cases if case.status in (PASSED, FAILED)]
        if not executed:
            continue
        outcomes = [case.status for case in executed]
        passed = outcomes.count(PASSED)
        failed = outcomes.count(FAILED)
        skipped = sum(1 for case in cases if case.status == SKIPPED)
        total = len(outcomes)
        transitions = sum(
            1 for before, after in zip(outcomes, outcomes[1:]) if before != after
        )
        flakiness = (
            Fraction(transitions, total - 1) if total > 1 else Fraction(0)
        )
        results.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(outcomes),
                executed=total,
                passed=passed,
                failed=failed,
                skipped=skipped,
                pass_rate=Fraction(passed, total),
                flakiness=flakiness,
                duration_p95=_p95([case.duration for case in executed]),
            )
        )

    results.sort(key=lambda t: (-t.flakiness, -t.failed, t.identifier))
    return tuple(results)


def _counts(results: Sequence[TestFlakiness]) -> dict[str, int]:
    return {name: sum(1 for t in results if t.classification == name) for name in CLASSIFICATIONS}


def to_json(results: Sequence[TestFlakiness], runs: int) -> str:
    """Render the aggregation as deterministic, key-sorted JSON."""
    payload = {
        "runs": runs,
        "summary": _counts(results),
        "tests": [
            {
                "identifier": t.identifier,
                "classification": t.classification,
                "executed": t.executed,
                "passed": t.passed,
                "failed": t.failed,
                "skipped": t.skipped,
                "pass_rate": t.pass_rate_text,
                "flakiness": f"{t.flakiness.numerator}/{t.flakiness.denominator}",
                "duration_p95": t.duration_p95,
            }
            for t in results
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(results: Sequence[TestFlakiness], runs: int) -> str:
    """Render a triage table ranked like :func:`aggregate_runs`."""
    counts = _counts(results)
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {runs}",
        "",
        "| Classification | Tests |",
        "| --- | ---: |",
        *(f"| {name} | {counts[name]} |" for name in CLASSIFICATIONS),
        "",
        "| Rank | Test | Classification | Pass rate | Flakiness | Failures | Skipped | p95 (s) |",
        "| ---: | --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for rank, t in enumerate(results, start=1):
        lines.append(
            f"| {rank} | {_md_cell(t.identifier)} | {t.classification} | "
            f"{t.pass_rate_text} | {t.flakiness.numerator}/{t.flakiness.denominator} | "
            f"{t.failed} | {t.skipped} | {t.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
