"""Multi-run JUnit XML aggregation with a deterministic flaky-test classifier.

:func:`analyze_runs` takes the JUnit XML documents of several CI runs, ordered
from oldest to newest, and classifies every test that executed at least once:

``stable_pass``
    Executed and passed in every run where it executed.
``stable_fail``
    Executed and failed in every run where it executed.
``newly_regressed``
    Passed in the earliest executed run(s), then failed in every run from that
    point on (a single pass-to-fail transition ending in a failure).
``flaky``
    Any other mix of pass and fail outcomes (alternating, recovered, or
    failing again after an earlier failure).

Tests that were only ever skipped have no pass/fail evidence; they are not
classified and are listed in ``skipped_only``.

Pass rates are exact :class:`fractions.Fraction` values over the executed runs
(skipped runs are excluded from the denominator).  Durations are the
``time`` attribute of each executed case; their p95 uses linear interpolation
between closest ranks.  The flakiness score is the fraction of adjacent
executed-run pairs whose outcome changed.

JUnit documents are parsed with :mod:`xml.etree.ElementTree`.  Any document
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration, or any other markup
declaration outside comments and CDATA sections, is rejected before parsing,
so no entities are defined or expanded.  Error messages never echo document
content.

Output: :func:`to_json` and :func:`to_markdown` are byte-for-byte deterministic
for the same input, and tests are ranked by flakiness score, then failure
count, then identifier.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_PASS = "passed"
_FAIL = "failed"
_SKIP = "skipped"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

# Any "<!" that does not open a comment or CDATA section is a markup
# declaration (DOCTYPE, ENTITY, ELEMENT, ...).  Rejecting them all is fail-closed.
_DECLARATION_RE = re.compile(r"<!(?!--|\[CDATA\[)")
_ENTITY_RE = re.compile(r"<!\s*ENTITY", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` from a single run."""

    identifier: str
    status: str
    duration_s: float


@dataclass(frozen=True)
class TestClassification:
    """Cross-run statistics and classification for one test identifier."""

    identifier: str
    classification: str
    runs_executed: int
    passed: int
    failed: int
    pass_rate: Fraction
    transitions: int
    flakiness: Fraction
    duration_p95_s: float

    @property
    def failure_count(self) -> int:
        """Number of executed runs in which the test failed."""
        return self.failed


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_runs`.

    ``tests`` is ranked: highest flakiness first, then most failures, then
    identifier.  ``skipped_only`` holds sorted identifiers that never executed.
    """

    run_count: int
    tests: tuple[TestClassification, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a JUnit ``time`` attribute; a missing value counts as zero."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("JUnit testcase time must be a number") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("JUnit testcase time must be finite and non-negative")
    return value


def _case_from_element(element: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
    name = (element.get("name") or "").strip()
    classname = (element.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in element}
    if child_tags & _FAILURE_TAGS:
        status = _FAIL
    elif child_tags & _SKIPPED_TAGS:
        status = _SKIP
    else:
        status = _PASS
    return CaseResult(
        identifier=identifier,
        status=status,
        duration_s=_parse_duration(element.get("time")),
    )


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML run into its test cases, in document order.

    Every ``<testcase>`` is counted at any nesting depth under
    ``<testsuites>``/``<testsuite>``; namespaces are ignored.  An empty suite,
    or empty/whitespace-only input, yields no cases.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration
            (or any markup declaration), is malformed, or has an invalid
            ``time`` attribute.  The message never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _ENTITY_RE.search(text):
        raise ValueError("JUnit XML with an ENTITY declaration is rejected")
    if _DECLARATION_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or markup declaration is rejected")
    try:
        root = ET.fromstring(text)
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


def _run_outcomes(cases: Iterable[CaseResult]) -> dict[str, tuple[str, list[float]]]:
    """Collapse one run's cases per identifier.

    A test that appears several times in one run fails if any copy failed,
    otherwise passes if any copy passed, otherwise is skipped.  Durations are
    collected from executed copies only.
    """
    grouped: dict[str, list[CaseResult]] = {}
    for case in cases:
        grouped.setdefault(case.identifier, []).append(case)
    outcomes: dict[str, tuple[str, list[float]]] = {}
    for identifier, copies in grouped.items():
        statuses = {case.status for case in copies}
        if _FAIL in statuses:
            status = _FAIL
        elif _PASS in statuses:
            status = _PASS
        else:
            status = _SKIP
        durations = [case.duration_s for case in copies if case.status != _SKIP]
        outcomes[identifier] = (status, durations)
    return outcomes


def _p95(values: Sequence[float]) -> float:
    """95th percentile with linear interpolation between closest ranks."""
    ordered = sorted(values)
    if not ordered:
        return 0.0
    rank = 0.95 * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _classify(outcomes: Sequence[str]) -> str:
    """Classify an ordered, non-empty sequence of executed outcomes."""
    if all(o == _PASS for o in outcomes):
        return STABLE_PASS
    if all(o == _FAIL for o in outcomes):
        return STABLE_FAIL
    if outcomes[0] == _PASS and outcomes[-1] == _FAIL and sum(
        1 for a, b in zip(outcomes, outcomes[1:]) if a != b
    ) == 1:
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(xml_documents: Sequence[str]) -> FlakinessReport:
    """Aggregate JUnit XML runs given oldest first and classify every test.

    Raises:
        TypeError: if ``xml_documents`` is a string or not a sequence, or an
            element is not a string.
        ValueError: propagated from :func:`parse_junit_run`.
    """
    if isinstance(xml_documents, (str, bytes)) or not isinstance(xml_documents, Sequence):
        raise TypeError("xml_documents must be a sequence of XML strings")

    history: dict[str, list[tuple[str, list[float]]]] = {}
    all_ids: set[str] = set()
    for document in xml_documents:
        run = _run_outcomes(parse_junit_run(document))
        for identifier, outcome in run.items():
            all_ids.add(identifier)
            history.setdefault(identifier, []).append(outcome)

    tests: list[TestClassification] = []
    skipped_only: list[str] = []
    for identifier in sorted(all_ids):
        # Per-run entries for this test, in run order; skipped runs excluded.
        executed = [o for o in history.get(identifier, []) if o[0] != _SKIP]
        if not executed:
            skipped_only.append(identifier)
            continue
        statuses = [status for status, _ in executed]
        durations = [d for _, ds in executed for d in ds]
        passed = statuses.count(_PASS)
        failed = statuses.count(_FAIL)
        transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
        n = len(statuses)
        tests.append(
            TestClassification(
                identifier=identifier,
                classification=_classify(statuses),
                runs_executed=n,
                passed=passed,
                failed=failed,
                pass_rate=Fraction(passed, n),
                transitions=transitions,
                flakiness=Fraction(transitions, n - 1) if n > 1 else Fraction(0),
                duration_p95_s=_p95(durations),
            )
        )

    tests.sort(key=lambda t: (-t.flakiness, -t.failure_count, t.identifier))
    return FlakinessReport(
        run_count=len(xml_documents),
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def report_to_dict(report: FlakinessReport) -> dict[str, Any]:
    """Return a JSON-ready mapping; pass rates and flakiness are exact strings."""
    return {
        "run_count": report.run_count,
        "tests": [
            {
                "identifier": t.identifier,
                "classification": t.classification,
                "runs_executed": t.runs_executed,
                "passed": t.passed,
                "failed": t.failed,
                "failure_count": t.failure_count,
                "pass_rate": _fraction_text(t.pass_rate),
                "transitions": t.transitions,
                "flakiness": _fraction_text(t.flakiness),
                "duration_p95_s": t.duration_p95_s,
            }
            for t in report.tests
        ],
        "skipped_only": list(report.skipped_only),
    }


def to_json(report: FlakinessReport) -> str:
    """Deterministic JSON: sorted keys, fixed indentation, trailing newline."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render a triage table ranked like :attr:`FlakinessReport.tests`."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Runs | Passed | Failed | Pass rate "
        "| Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, t in enumerate(report.tests, start=1):
        lines.append(
            "| {rank} | {test} | {cls} | {runs} | {passed} | {failed} | {rate} "
            "| {flaky} | {p95:.3f} |".format(
                rank=rank,
                test=_md_cell(t.identifier),
                cls=t.classification,
                runs=t.runs_executed,
                passed=t.passed,
                failed=t.failed,
                rate=_fraction_text(t.pass_rate),
                flaky=_fraction_text(t.flakiness),
                p95=t.duration_p95_s,
            )
        )
    if report.skipped_only:
        lines += ["", "Skipped in every run (not classified):", ""]
        lines += [f"- {_md_cell(name)}" for name in report.skipped_only]
    return "\n".join(lines) + "\n"


__all__ = [
    "CLASSIFICATIONS",
    "FLAKY",
    "NEWLY_REGRESSED",
    "STABLE_FAIL",
    "STABLE_PASS",
    "CaseResult",
    "FlakinessReport",
    "TestClassification",
    "analyze_runs",
    "parse_junit_run",
    "report_to_dict",
    "to_json",
    "to_markdown",
]
