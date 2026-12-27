"""Aggregate JUnit XML from ordered CI runs into a deterministic flakiness report.

Each run is one JUnit XML document (``<testsuites>``/``<testsuite>`` or a bare
``<testcase>`` tree).  Runs must be given oldest first; their order defines
the transitions used for classification.

Classification uses only executed outcomes (passed or failed).  Skipped
outcomes are counted but never change a test's pass rate or category.  A test
whose only outcomes are skipped is listed in ``skipped_only`` instead of being
classified.  Each classified test gets one category:

``stable_pass``
    Executed in at least one run and passed in every executed run.
``stable_fail``
    Executed and failed in every executed run.
``newly_regressed``
    Passed in one or more leading runs, then failed in every later executed run
    (the outcome sequence is ``P+F+``).
``flaky``
    Any other mix of passed and failed outcomes.

``pass_rate`` is ``passed / executed`` as an exact :class:`~fractions.Fraction`.
``flip_rate`` is the share of consecutive executed-run pairs whose outcome
changed.  ``duration_p95`` is the nearest-rank 95th percentile of the ``time``
attribute of executed cases, as an exact :class:`~decimal.Decimal`.

XML is parsed with :mod:`xml.etree.ElementTree` through a parser whose target
refuses DOCTYPE declarations inside the parser itself.  A text-level check is
not sufficient: expat detects UTF-16 with or without a byte order mark on its
own, so a DOCTYPE can hide from a search of the bytes or of the decoded text.
Documents with a DOCTYPE, which is the only place entities can be declared,
are therefore rejected fail-closed.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction

__all__ = [
    "CATEGORY_FLAKY",
    "CATEGORY_NEWLY_REGRESSED",
    "CATEGORY_STABLE_FAIL",
    "CATEGORY_STABLE_PASS",
    "FAILED",
    "PASSED",
    "SKIPPED",
    "FlakinessReport",
    "JUnitCase",
    "TestStability",
    "analyze_outcomes",
    "analyze_runs",
    "classify_statuses",
    "parse_junit_xml",
    "render_json",
    "render_markdown",
]

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

CATEGORY_STABLE_PASS = "stable_pass"
CATEGORY_STABLE_FAIL = "stable_fail"
CATEGORY_FLAKY = "flaky"
CATEGORY_NEWLY_REGRESSED = "newly_regressed"

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})


@dataclass(frozen=True)
class JUnitCase:
    """One ``<testcase>`` outcome.  ``duration`` is ``None`` when no ``time`` is given."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: Decimal | None = None


@dataclass(frozen=True)
class TestStability:
    """Cross-run classification of one test identifier."""

    __test__ = False  # not a pytest test class

    identifier: str
    category: str
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: Decimal | None

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passed + self.failed


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of every executed test across the analysed runs."""

    __test__ = False  # not a pytest test class

    runs: int
    tests: tuple[TestStability, ...]
    skipped_only: tuple[str, ...]


class _DoctypeRejected(Exception):
    """Raised from the parser target when a DOCTYPE declaration is seen."""


class _NoDoctypeTreeBuilder(ET.TreeBuilder):
    """Tree builder that aborts the parse on the first DOCTYPE declaration."""

    def doctype(self, name, pubid, system):  # noqa: ANN001 - expat callback signature
        raise _DoctypeRejected


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> Decimal | None:
    if raw is None:
        return None
    try:
        value = Decimal(raw.strip())
    except InvalidOperation:
        raise ValueError("invalid testcase time attribute") from None
    if not value.is_finite() or value < 0:
        raise ValueError("testcase time attribute must be a finite, non-negative number")
    return value


def _case_from_element(element: ET.Element) -> JUnitCase:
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
    return JUnitCase(identifier, status, _parse_duration(element.get("time")))


def parse_junit_xml(data: str | bytes) -> tuple[JUnitCase, ...]:
    """Return every ``<testcase>`` in one JUnit XML document, in document order.

    Raises:
        TypeError: if ``data`` is neither ``str`` nor ``bytes``.
        ValueError: if the document has a DOCTYPE (entities are refused), is
            malformed, or has an invalid ``time`` attribute.  Messages never
            include document content.
    """
    if isinstance(data, str):
        payload: str | bytes = data.lstrip("\N{ZERO WIDTH NO-BREAK SPACE}")
    elif isinstance(data, (bytes, bytearray)):
        payload = bytes(data)
    else:
        raise TypeError("JUnit XML data must be str or bytes")

    parser = ET.XMLParser(target=_NoDoctypeTreeBuilder())
    try:
        parser.feed(payload)
        root = parser.close()
    except _DoctypeRejected:
        raise ValueError("JUnit XML with a DOCTYPE declaration is rejected") from None
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None

    return tuple(
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def classify_statuses(statuses: Sequence[str]) -> str | None:
    """Classify executed outcomes (``passed``/``failed`` only, oldest first).

    Returns ``None`` when there are no executed outcomes.
    """
    executed = [status for status in statuses if status != SKIPPED]
    if not executed:
        return None
    if all(status == PASSED for status in executed):
        return CATEGORY_STABLE_PASS
    if all(status == FAILED for status in executed):
        return CATEGORY_STABLE_FAIL
    first_fail = executed.index(FAILED)
    if first_fail > 0 and all(status == PASSED for status in executed[:first_fail]) and all(
        status == FAILED for status in executed[first_fail:]
    ):
        return CATEGORY_NEWLY_REGRESSED
    return CATEGORY_FLAKY


def _nearest_rank_p95(durations: Sequence[Decimal]) -> Decimal | None:
    if not durations:
        return None
    ordered = sorted(durations)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[rank - 1]


def analyze_outcomes(runs: Sequence[Iterable[JUnitCase]]) -> FlakinessReport:
    """Classify tests from already-parsed runs, given oldest first."""
    history: dict[str, list[JUnitCase]] = {}
    for run in runs:
        for case in run:
            history.setdefault(case.identifier, []).append(case)

    classified: list[TestStability] = []
    skipped_only: list[str] = []
    for identifier in sorted(history):
        outcomes = history[identifier]
        statuses = [case.status for case in outcomes]
        category = classify_statuses(statuses)
        if category is None:
            skipped_only.append(identifier)
            continue
        executed = [status for status in statuses if status != SKIPPED]
        passed = executed.count(PASSED)
        failed = executed.count(FAILED)
        flips = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
        flip_rate = Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0)
        durations = [
            case.duration
            for case in outcomes
            if case.status != SKIPPED and case.duration is not None
        ]
        classified.append(
            TestStability(
                identifier=identifier,
                category=category,
                passed=passed,
                failed=failed,
                skipped=statuses.count(SKIPPED),
                pass_rate=Fraction(passed, passed + failed),
                flip_rate=flip_rate,
                duration_p95=_nearest_rank_p95(durations),
            )
        )

    ranked = sorted(
        classified,
        key=lambda test: (-test.flip_rate, -test.failed, test.identifier),
    )
    return FlakinessReport(
        runs=len(runs),
        tests=tuple(ranked),
        skipped_only=tuple(skipped_only),
    )


def analyze_runs(xml_runs: Sequence[str | bytes]) -> FlakinessReport:
    """Parse each JUnit XML document (oldest first) and classify the tests.

    Raises the same errors as :func:`parse_junit_xml`, naming no document content.
    """
    return analyze_outcomes([parse_junit_xml(xml) for xml in xml_runs])


def _report_dict(report: FlakinessReport) -> dict[str, object]:
    return {
        "runs": report.runs,
        "tests": [
            {
                "rank": rank,
                "identifier": test.identifier,
                "category": test.category,
                "executed": test.executed,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": str(test.pass_rate),
                "flip_rate": str(test.flip_rate),
                "duration_p95": None if test.duration_p95 is None else str(test.duration_p95),
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
        "skipped_only": list(report.skipped_only),
    }


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON (sorted keys, trailing newline)."""
    return json.dumps(_report_dict(report), indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked triage table as Markdown."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.runs}",
        "",
    ]
    if report.tests:
        lines += [
            "| Rank | Test | Category | Executed | Passed | Failed | Skipped "
            "| Pass rate | Flip rate | p95 (s) |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for rank, test in enumerate(report.tests, start=1):
            pass_pct = f"{float(test.pass_rate) * 100:.2f}%"
            p95 = "-" if test.duration_p95 is None else str(test.duration_p95)
            lines.append(
                f"| {rank} | `{_md_cell(test.identifier)}` | {test.category} "
                f"| {test.executed} | {test.passed} | {test.failed} | {test.skipped} "
                f"| {test.pass_rate} ({pass_pct}) | {test.flip_rate} | {p95} |"
            )
    else:
        lines.append("_No executed tests._")
    if report.skipped_only:
        lines += ["", "## Skipped only", ""]
        lines += [f"- `{_md_cell(identifier)}`" for identifier in report.skipped_only]
    return "\n".join(lines) + "\n"
