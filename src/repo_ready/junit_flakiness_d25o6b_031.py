"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is one JUnit XML document (``<testsuites>`` or ``<testsuite>`` root).
Runs are supplied in chronological order; the order is significant because
classification depends on outcome transitions across runs.

Per test identifier (``classname.name``) the outcomes of the *executed* runs
(``passed`` or ``failed``; ``skipped`` runs are not executed) are classified as:

* ``stable_pass``      - every executed run passed.
* ``stable_fail``      - every executed run failed.
* ``newly_regressed``  - passing runs followed by a non-empty tail of failing runs
                         (exactly one pass-to-fail transition, at the end).
* ``flaky``            - any other mixture of passes and failures.

Tests that were never executed (all runs skipped or absent) are not classified;
they are counted in ``Report.unexecuted_tests``.

XML documents containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration are
rejected fail-closed before parsing.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


@dataclass(frozen=True)
class CaseResult:
    """One test case outcome inside one run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float | None = None


@dataclass(frozen=True)
class TestClassification:
    """Aggregated multi-run history and classification for one test."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs_seen: int
    runs_executed: int
    passed: int
    failed: int
    pass_rate: float | None
    flakiness: float
    duration_p95: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "runs_seen": self.runs_seen,
            "runs_executed": self.runs_executed,
            "passed": self.passed,
            "failed": self.failed,
            "pass_rate": self.pass_rate,
            "flakiness": self.flakiness,
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class Report:
    """Aggregated result over all runs, with classifications ranked."""

    __test__ = False  # not a pytest test class

    run_count: int
    unexecuted_tests: int
    tests: tuple[TestClassification, ...] = field(default_factory=tuple)

    def counts(self) -> dict[str, int]:
        result = {STABLE_PASS: 0, STABLE_FAIL: 0, FLAKY: 0, NEWLY_REGRESSED: 0}
        for test in self.tests:
            result[test.classification] += 1
        return result


# --------------------------------------------------------------------------- parsing


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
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


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML run into case results in document order.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, is malformed,
            or carries an invalid ``time`` attribute.  Messages never include
            document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _FORBIDDEN_DECL_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    return tuple(
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


# --------------------------------------------------------------------- aggregation


def _run_status(cases: Sequence[CaseResult]) -> str | None:
    """Collapse duplicate identifiers within one run; ``None`` if absent."""
    statuses = [case.status for case in cases]
    if FAILED in statuses:
        return FAILED
    if PASSED in statuses:
        return PASSED
    if statuses:
        return SKIPPED
    return None


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile; ``None`` for an empty sequence."""
    if not values:
        return None
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in integer arithmetic
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify an ordered sequence of executed outcomes (``passed``/``failed``)."""
    if all(o == PASSED for o in outcomes):
        return STABLE_PASS
    if all(o == FAILED for o in outcomes):
        return STABLE_FAIL
    first_fail = outcomes.index(FAILED)
    prefix, tail = outcomes[:first_fail], outcomes[first_fail:]
    if prefix and all(o == PASSED for o in prefix) and all(o == FAILED for o in tail):
        return NEWLY_REGRESSED
    return FLAKY


def analyze_case_runs(runs: Sequence[Sequence[CaseResult]]) -> Report:
    """Aggregate ordered runs of case results into a :class:`Report`."""
    per_test: dict[str, list[tuple[str, float | None]]] = {}
    seen_in_run: dict[str, int] = {}
    run_cases: list[dict[str, list[CaseResult]]] = []
    for cases in runs:
        grouped: dict[str, list[CaseResult]] = {}
        for case in cases:
            grouped.setdefault(case.identifier, []).append(case)
        run_cases.append(grouped)
        for identifier in grouped:
            seen_in_run[identifier] = seen_in_run.get(identifier, 0) + 1

    identifiers = sorted(seen_in_run)
    results: list[TestClassification] = []
    unexecuted = 0
    for identifier in identifiers:
        outcomes: list[str] = []
        durations: list[float] = []
        for grouped in run_cases:
            cases = grouped.get(identifier)
            status = _run_status(cases) if cases else None
            if status not in (PASSED, FAILED):
                continue
            outcomes.append(status)
            if cases is not None:
                durations.extend(
                    c.duration for c in cases
                    if c.status == status and c.duration is not None
                )
        if not outcomes:
            unexecuted += 1
            continue
        passed = outcomes.count(PASSED)
        failed = outcomes.count(FAILED)
        executed = len(outcomes)
        transitions = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
        results.append(
            TestClassification(
                identifier=identifier,
                classification=_classify(outcomes),
                runs_seen=seen_in_run[identifier],
                runs_executed=executed,
                passed=passed,
                failed=failed,
                pass_rate=passed / executed,
                flakiness=(transitions / (executed - 1)) if executed > 1 else 0.0,
                duration_p95=_p95(durations),
            )
        )

    results.sort(key=lambda t: (-t.flakiness, -t.failed, t.identifier))
    return Report(run_count=len(runs), unexecuted_tests=unexecuted, tests=tuple(results))


def analyze_junit_runs(xml_documents: Sequence[str]) -> Report:
    """Parse each JUnit XML document (one per CI run, oldest first) and aggregate."""
    return analyze_case_runs([parse_junit_run(doc) for doc in xml_documents])


# ----------------------------------------------------------------------- rendering


def report_to_dict(report: Report) -> dict[str, Any]:
    return {
        "run_count": report.run_count,
        "unexecuted_tests": report.unexecuted_tests,
        "counts": report.counts(),
        "tests": [t.to_dict() for t in report.tests],
    }


def report_to_json(report: Report) -> str:
    """Deterministic JSON: sorted keys, fixed indentation, trailing newline."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _fmt_rate(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _fmt_seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def report_to_markdown(report: Report) -> str:
    """Markdown triage table ranked by flakiness, then failure count, then name."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.run_count}  ",
        f"Unexecuted tests (not classified): {report.unexecuted_tests}",
        "",
        "| Rank | Test | Classification | Executed | Passed | Failed | Pass rate | Flakiness | p95 (s) |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            "| {rank} | {name} | {cls} | {ex} | {ps} | {fl} | {pr} | {fk:.4f} | {p95} |".format(
                rank=rank,
                name=_md_cell(test.identifier),
                cls=test.classification,
                ex=test.runs_executed,
                ps=test.passed,
                fl=test.failed,
                pr=_fmt_rate(test.pass_rate),
                fk=test.flakiness,
                p95=_fmt_seconds(test.duration_p95),
            )
        )
    return "\n".join(lines) + "\n"
