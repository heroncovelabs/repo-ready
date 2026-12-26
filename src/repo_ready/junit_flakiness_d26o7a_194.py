"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

:func:`parse_junit_xml` turns one JUnit XML report into a tuple of
:class:`CaseResult` values using :mod:`xml.etree.ElementTree`.  Any document
mentioning a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing (fail-closed), so no entity is ever defined or expanded.

:func:`aggregate_runs` takes the parsed reports of ordered CI runs (oldest
first) and classifies every test that executed at least once:

* ``stable_pass``      - every executed run passed.
* ``stable_fail``      - every executed run failed.
* ``newly_regressed``  - the test passed in at least one earlier executed run,
  the latest executed run failed, and no earlier run failed.
* ``flaky``            - any other mix of passing and failing executed runs.

Skipped runs are excluded from the pass-rate denominator.  Tests that were
skipped in every run are not classified and are only counted in
``never_executed``.

Output is deterministic: :func:`report_to_json` sorts keys and tests by
identifier, and :func:`report_to_markdown` ranks rows by flakiness score,
failed runs, then identifier.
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

_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` outcome from a single run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float | None = None


@dataclass(frozen=True)
class TestClassification:
    """Aggregated history of one test across ordered runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs: int
    executed_runs: int
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    pass_rate: float
    flakiness_score: float
    duration_p95: float | None

    @property
    def sort_key(self) -> tuple:
        """Ranking key: most flaky first, then most failures, then name."""
        return (-self.flakiness_score, -self.failed_runs, self.identifier)


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every executed test across all runs."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestClassification, ...]
    never_executed: tuple[str, ...] = field(default=())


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
        raise ValueError(f"invalid time attribute for test {identifier!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid time attribute for test {identifier!r}")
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
    duration = _parse_duration(element.get("time"), identifier)
    return CaseResult(identifier=identifier, status=status, duration=duration)


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into case results in document order.

    Empty or whitespace-only input, or a suite with no ``<testcase>``
    elements, yields an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a ``<!DOCTYPE`` or ``<!ENTITY``
            declaration, is not well-formed, or has an invalid ``time``
            attribute.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip("\N{ZERO WIDTH NO-BREAK SPACE}")
    if not text.strip():
        return ()
    if _FORBIDDEN_DECLARATION_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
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


def _run_status(outcomes: Iterable[CaseResult]) -> str | None:
    """Collapse duplicate identifiers within one run: fail > pass > skip."""
    statuses = {case.status for case in outcomes}
    if not statuses:
        return None
    if FAILED in statuses:
        return FAILED
    if PASSED in statuses:
        return PASSED
    return SKIPPED


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile; ``None`` when there are no samples."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(
    identifier: str,
    history: Sequence[str],
    durations: Sequence[float],
) -> TestClassification:
    passed_runs = history.count(PASSED)
    failed_runs = history.count(FAILED)
    skipped_runs = history.count(SKIPPED)
    executed = [status for status in history if status != SKIPPED]
    executed_runs = len(executed)

    if failed_runs == 0:
        label = STABLE_PASS
    elif passed_runs == 0:
        label = STABLE_FAIL
    elif executed[-1] == FAILED and all(s == PASSED for s in executed[:-1]):
        label = NEWLY_REGRESSED
    else:
        label = FLAKY

    return TestClassification(
        identifier=identifier,
        classification=label,
        runs=len(history),
        executed_runs=executed_runs,
        passed_runs=passed_runs,
        failed_runs=failed_runs,
        skipped_runs=skipped_runs,
        pass_rate=passed_runs / executed_runs,
        flakiness_score=2 * min(passed_runs, failed_runs) / executed_runs,
        duration_p95=_p95(durations),
    )


def aggregate_runs(
    runs: Sequence[Sequence[CaseResult]],
) -> FlakinessReport:
    """Classify tests across ``runs``, ordered oldest first.

    A test missing from a run is treated as not executed in that run.  Empty
    ``runs`` or runs without cases produce an empty report.
    """
    histories: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for run in runs:
        by_identifier: dict[str, list[CaseResult]] = {}
        for case in run:
            by_identifier.setdefault(case.identifier, []).append(case)
        for identifier in by_identifier:
            status = _run_status(by_identifier[identifier])
            histories.setdefault(identifier, []).append(status)
        for case in run:
            if case.status != SKIPPED and case.duration is not None:
                durations.setdefault(case.identifier, []).append(case.duration)

    classified: list[TestClassification] = []
    never_executed: list[str] = []
    for identifier in sorted(histories):
        history = histories[identifier]
        if all(status == SKIPPED for status in history):
            never_executed.append(identifier)
            continue
        classified.append(
            _classify(identifier, history, durations.get(identifier, []))
        )
    classified.sort(key=lambda item: item.sort_key)
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(classified),
        never_executed=tuple(never_executed),
    )


def _round(value: float | None, digits: int = 6) -> float | None:
    return None if value is None else round(value, digits)


def report_to_dict(report: FlakinessReport) -> dict:
    """Return a JSON-ready mapping with tests sorted by identifier."""
    tests = sorted(report.tests, key=lambda item: item.identifier)
    return {
        "run_count": report.run_count,
        "never_executed": sorted(report.never_executed),
        "tests": [
            {
                "identifier": t.identifier,
                "classification": t.classification,
                "runs": t.runs,
                "executed_runs": t.executed_runs,
                "passed_runs": t.passed_runs,
                "failed_runs": t.failed_runs,
                "skipped_runs": t.skipped_runs,
                "pass_rate": _round(t.pass_rate),
                "flakiness_score": _round(t.flakiness_score),
                "duration_p95": _round(t.duration_p95),
            }
            for t in tests
        ],
    }


def report_to_json(report: FlakinessReport) -> str:
    """Serialize the report as deterministic, key-sorted JSON."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render a triage table ranked by flakiness, then failure count."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Runs | Passed | Failed | Skipped "
        "| Pass rate | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, t in enumerate(sorted(report.tests, key=lambda x: x.sort_key), 1):
        p95 = "n/a" if t.duration_p95 is None else f"{t.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_md_cell(t.identifier)} | {t.classification} "
            f"| {t.runs} | {t.passed_runs} | {t.failed_runs} | {t.skipped_runs} "
            f"| {t.pass_rate:.4f} | {t.flakiness_score:.4f} | {p95} |"
        )
    if report.never_executed:
        lines += ["", "Never executed (skipped in every run): "
                  + ", ".join(_md_cell(n) for n in sorted(report.never_executed))]
    return "\n".join(lines) + "\n"
