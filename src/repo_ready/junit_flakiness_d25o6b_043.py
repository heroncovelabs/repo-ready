"""Multi-run JUnit XML aggregation with a deterministic flaky-test classifier.

Each CI run is supplied as one JUnit XML document, in chronological order.
:func:`classify_runs` folds the per-run outcomes of every test identifier
into one of four classifications:

``stable_pass``
    every executed outcome of the test passed.
``stable_fail``
    every executed outcome of the test failed.
``newly_regressed``
    the outcomes are a run of passes followed by a run of failures that is
    still ongoing (at least one pass, and the latest executed outcome is a
    failure, with no recovery in between).
``flaky``
    any other mixture of passes and failures.

Skipped cases are not executions: they are excluded from every count, rate
and classification.  A test that was only ever skipped is reported in
``not_executed_tests`` rather than being classified.

Pass rates are exact :class:`fractions.Fraction` values over executed runs.
The flakiness score is the fraction of consecutive executed outcome pairs
that changed status (0 when fewer than two executions exist).  Duration p95
uses the nearest-rank method over the ``time`` attributes of executed cases.

XML is parsed with :mod:`xml.etree.ElementTree`.  Any document containing a
``<!DOCTYPE`` or ``<!ENTITY`` marker is rejected before parsing (fail-closed),
so no entity is ever defined or expanded.  Error messages never echo document
content.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

PASS = "pass"
FAIL = "fail"
SKIP = "skip"

_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_FORBIDDEN_MARKERS = ("<!DOCTYPE", "<!ENTITY")


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` outcome from a single run."""

    identifier: str
    status: str  # PASS, FAIL or SKIP
    duration: float | None


@dataclass(frozen=True)
class TestTriage:
    """Aggregated multi-run statistics for one test identifier."""

    identifier: str
    classification: str
    runs: int  # executed runs (skips excluded)
    passes: int
    failures: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float | None

    @property
    def failure_count(self) -> int:
        return self.failures


@dataclass(frozen=True)
class FlakinessReport:
    """Result of classifying an ordered sequence of CI runs."""

    run_count: int
    tests: tuple[TestTriage, ...]  # ranked, most triage-worthy first
    not_executed_tests: tuple[str, ...] = field(default=())


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid time attribute on testcase {identifier!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid time attribute on testcase {identifier!r}")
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
    duration = _parse_duration(element.get("time"), identifier)
    return CaseResult(identifier=identifier, status=status, duration=duration)


def parse_junit_xml(xml_text: str) -> list[CaseResult]:
    """Parse one JUnit XML run into its case outcomes, in document order.

    Accepts a ``<testsuites>`` or ``<testsuite>`` root with any nesting of
    ``<testcase>`` elements (namespaces ignored).  A document with no test
    cases yields an empty list.

    Raises:
        TypeError: if ``xml_text`` is not a ``str``.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has an unexpected root element, or has an
            invalid ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    for marker in _FORBIDDEN_MARKERS:
        if marker in xml_text:
            raise ValueError("JUnit XML with DOCTYPE/ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be testsuites or testsuite")
    return [
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    ]


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile; ``None`` when there are no samples."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[max(rank, 1) - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify a non-empty sequence of PASS/FAIL outcomes in run order."""
    if all(s == PASS for s in statuses):
        return STABLE_PASS
    if all(s == FAIL for s in statuses):
        return STABLE_FAIL
    # Passes followed by a still-open failure streak, with no recovery.
    first_fail = statuses.index(FAIL) if FAIL in statuses else len(statuses)
    if (
        first_fail > 0
        and all(s == PASS for s in statuses[:first_fail])
        and all(s == FAIL for s in statuses[first_fail:])
    ):
        return NEWLY_REGRESSED
    return FLAKY


def _triage(identifier: str, statuses: Sequence[str], durations: Sequence[float]) -> TestTriage:
    runs = len(statuses)
    passes = statuses.count(PASS)
    failures = statuses.count(FAIL)
    transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    flakiness = Fraction(transitions, runs - 1) if runs > 1 else Fraction(0)
    return TestTriage(
        identifier=identifier,
        classification=_classify(statuses),
        runs=runs,
        passes=passes,
        failures=failures,
        pass_rate=Fraction(passes, runs),
        flakiness=flakiness,
        duration_p95=_p95(durations),
    )


def _rank_key(test: TestTriage) -> tuple:
    # Most flaky first, then most failures, then identifier for determinism.
    return (-test.flakiness, -test.failure_count, test.identifier)


def classify_runs(run_documents: Iterable[str]) -> FlakinessReport:
    """Classify tests across ordered JUnit XML runs.

    Args:
        run_documents: one JUnit XML document per CI run, oldest first.

    Raises:
        TypeError / ValueError: propagated from :func:`parse_junit_xml`.
    """
    statuses: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    seen: set[str] = set()
    run_count = 0
    for document in run_documents:
        run_count += 1
        for case in parse_junit_xml(document):
            seen.add(case.identifier)
            if case.status == SKIP:
                continue
            statuses.setdefault(case.identifier, []).append(case.status)
            if case.duration is not None:
                durations.setdefault(case.identifier, []).append(case.duration)

    tests = [
        _triage(identifier, outcomes, durations.get(identifier, []))
        for identifier, outcomes in statuses.items()
    ]
    tests.sort(key=_rank_key)
    not_executed = tuple(sorted(seen - statuses.keys()))
    return FlakinessReport(
        run_count=run_count,
        tests=tuple(tests),
        not_executed_tests=not_executed,
    )


def _fraction_str(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def report_to_dict(report: FlakinessReport) -> dict:
    """Return a JSON-ready dict; fractions are exact ``"n/d"`` strings."""
    return {
        "run_count": report.run_count,
        "tests": [
            {
                "identifier": t.identifier,
                "classification": t.classification,
                "runs": t.runs,
                "passes": t.passes,
                "failures": t.failures,
                "pass_rate": _fraction_str(t.pass_rate),
                "flakiness": _fraction_str(t.flakiness),
                "duration_p95": t.duration_p95,
            }
            for t in report.tests
        ],
        "not_executed_tests": list(report.not_executed_tests),
    }


def to_json(report: FlakinessReport) -> str:
    """Serialize the report as deterministic, key-sorted JSON."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render a triage table ranked by flakiness, then failure count."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Runs | Passes | Failures | Pass rate | Flakiness | p95 (s) |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, t in enumerate(report.tests, start=1):
        p95 = "n/a" if t.duration_p95 is None else f"{t.duration_p95:.3f}"
        lines.append(
            "| {rank} | {test} | {cls} | {runs} | {passes} | {failures} | "
            "{rate} | {flak} | {p95} |".format(
                rank=rank,
                test=_md_cell(t.identifier),
                cls=t.classification,
                runs=t.runs,
                passes=t.passes,
                failures=t.failures,
                rate=f"{float(t.pass_rate) * 100:.2f}%",
                flak=f"{float(t.flakiness) * 100:.2f}%",
                p95=p95,
            )
        )
    if report.not_executed_tests:
        lines += ["", "Not executed (skipped in every run): " + ", ".join(
            _md_cell(name) for name in report.not_executed_tests
        )]
    return "\n".join(lines) + "\n"
