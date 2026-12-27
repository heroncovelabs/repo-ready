"""Parse JUnit XML from multiple ordered CI runs and classify flaky tests.

Each run is one JUnit XML document (``str`` or ``bytes``).  Runs are given in
chronological order.  For every test identifier (``classname.name``) the
executed outcomes across runs are aggregated and classified as:

``stable_pass``
    every executed run passed.
``stable_fail``
    every executed run failed.
``newly_regressed``
    the test passed in every executed run before its trailing streak of
    failures, and the most recent executed run failed.
``flaky``
    any other mix of passing and failing executed runs.

Skipped cases are not executed: they do not count towards the pass rate and
do not change the classification.  A test that was only ever skipped is listed
as ``skipped_only`` rather than classified.  A test absent from a run is not
counted for that run.

XML is parsed with :mod:`xml.etree.ElementTree` using an ``XMLParser`` whose
target refuses the ``doctype`` event.  The parser itself reports the DOCTYPE
(which is the only place entities can be declared), so the check does not
depend on how the bytes are encoded: UTF-8, UTF-16 with or without a byte
order mark, or ``str`` input are all refused.  Parsing fails closed.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

PASS = "passed"
FAIL = "failed"
SKIP = "skipped"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})


class UnsafeXMLError(ValueError):
    """Raised when a JUnit document declares a DOCTYPE (entity payload)."""


class _NoDoctypeBuilder(ET.TreeBuilder):
    """Tree builder that makes the XML parser refuse any DOCTYPE."""

    def doctype(self, name, pubid, system):  # noqa: D102 - parser callback
        raise UnsafeXMLError("JUnit XML with a DOCTYPE declaration is refused")


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` of a single run, after normalisation."""

    identifier: str
    status: str  # PASS, FAIL or SKIP
    duration: float | None


@dataclass(frozen=True)
class TestClassification:
    """Aggregated multi-run history and classification of one test."""

    identifier: str
    classification: str
    executed_runs: int
    passed_runs: int
    failed_runs: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "executed_runs": self.executed_runs,
            "passed_runs": self.passed_runs,
            "failed_runs": self.failed_runs,
            "pass_fraction": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "pass_rate": float(self.pass_rate),
            "flip_rate": float(self.flip_rate),
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Result of analysing an ordered series of CI runs."""

    run_count: int
    tests: tuple[TestClassification, ...]  # sorted by identifier
    skipped_only: tuple[str, ...]  # sorted; never executed in any run

    @property
    def triage(self) -> tuple[TestClassification, ...]:
        """Tests ranked by flakiness (flip rate), then failure count."""
        return tuple(
            sorted(
                self.tests,
                key=lambda t: (-t.flip_rate, -t.failed_runs, t.identifier),
            )
        )

    def counts(self) -> dict[str, int]:
        result = {name: 0 for name in CLASSIFICATIONS}
        for test in self.tests:
            result[test.classification] += 1
        return result

    def to_json(self) -> str:
        """Deterministic JSON document (sorted keys, fixed indentation)."""
        ranked = [
            {"rank": rank, "identifier": test.identifier}
            for rank, test in enumerate(self.triage, start=1)
        ]
        document = {
            "run_count": self.run_count,
            "counts": self.counts(),
            "tests": [test.to_dict() for test in self.tests],
            "triage": ranked,
            "skipped_only": list(self.skipped_only),
        }
        return json.dumps(document, sort_keys=True, indent=2) + "\n"

    def to_markdown(self) -> str:
        """Markdown triage table, ranked by flakiness then failure count."""
        lines = [
            "# Flaky test triage",
            "",
            f"Runs analysed: {self.run_count}",
            "",
        ]
        if not self.tests:
            lines.append("_No executed tests._")
        else:
            lines.extend(
                [
                    "| Rank | Test | Classification | Executed | Passed | Failed "
                    "| Pass rate | Flip rate | p95 duration (s) |",
                    "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for rank, test in enumerate(self.triage, start=1):
                p95 = "" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
                name = test.identifier.replace("|", "\\|")
                lines.append(
                    f"| {rank} | {name} | {test.classification} "
                    f"| {test.executed_runs} | {test.passed_runs} | {test.failed_runs} "
                    f"| {test.pass_rate.numerator}/{test.pass_rate.denominator} "
                    f"| {float(test.flip_rate):.4f} | {p95} |"
                )
        if self.skipped_only:
            lines.extend(["", "Never executed (skipped in every run):", ""])
            lines.extend(f"- {name}" for name in self.skipped_only)
        return "\n".join(lines) + "\n"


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
        status = FAIL
    elif child_tags & _SKIPPED_TAGS:
        status = SKIP
    else:
        status = PASS
    return CaseResult(
        identifier=identifier,
        status=status,
        duration=_parse_duration(element.get("time")),
    )


def parse_junit_run(document: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML run into its test cases, in document order.

    Empty or whitespace-only input, or a suite without ``<testcase>`` elements,
    yields no cases.

    Raises:
        TypeError: if ``document`` is neither ``str`` nor ``bytes``.
        UnsafeXMLError: if the document contains a DOCTYPE (refused by the
            parser, for any encoding).
        ValueError: if the document is not well-formed XML or a ``time``
            attribute is not a finite non-negative number.  Messages never
            include document content.
    """
    if not isinstance(document, (str, bytes)):
        raise TypeError("document must be str or bytes")
    if isinstance(document, str):
        document = document.lstrip(_BOM)
    if not document.strip():
        return ()

    parser = ET.XMLParser(target=_NoDoctypeBuilder())
    try:
        parser.feed(document)
        root = parser.close()
    except UnsafeXMLError:
        raise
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


def _merge_run(cases: Iterable[CaseResult]) -> dict[str, CaseResult]:
    """Collapse duplicate identifiers within one run: fail > pass > skip."""
    merged: dict[str, CaseResult] = {}
    durations: dict[str, list[float]] = {}
    for case in cases:
        if case.duration is not None and case.status != SKIP:
            durations.setdefault(case.identifier, []).append(case.duration)
        previous = merged.get(case.identifier)
        if previous is None:
            merged[case.identifier] = case
            continue
        rank = {FAIL: 2, PASS: 1, SKIP: 0}
        if rank[case.status] > rank[previous.status]:
            merged[case.identifier] = case
    result: dict[str, CaseResult] = {}
    for identifier, case in merged.items():
        values = durations.get(identifier)
        result[identifier] = CaseResult(
            identifier=identifier,
            status=case.status,
            duration=max(values) if values else None,
        )
    return result


def _nearest_rank_p95(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n), integer maths
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    if FAIL not in outcomes:
        return STABLE_PASS
    if PASS not in outcomes:
        return STABLE_FAIL
    if outcomes[-1] == FAIL:
        trailing = 0
        for outcome in reversed(outcomes):
            if outcome != FAIL:
                break
            trailing += 1
        if all(outcome == PASS for outcome in outcomes[:-trailing]):
            return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(documents: Iterable[str | bytes]) -> FlakinessReport:
    """Parse ordered JUnit XML runs and classify every test across them.

    Args:
        documents: one JUnit XML document per CI run, oldest first.

    Raises:
        Any error from :func:`parse_junit_run`, for the offending run.
    """
    run_count = 0
    outcomes: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    seen: set[str] = set()

    for document in documents:
        run_count += 1
        cases = _merge_run(parse_junit_run(document))
        for identifier, case in cases.items():
            seen.add(identifier)
            if case.status == SKIP:
                continue
            outcomes.setdefault(identifier, []).append(case.status)
            if case.duration is not None:
                durations.setdefault(identifier, []).append(case.duration)

    tests: list[TestClassification] = []
    for identifier in sorted(outcomes):
        history = outcomes[identifier]
        executed = len(history)
        passed = history.count(PASS)
        failed = executed - passed
        flips = sum(1 for a, b in zip(history, history[1:]) if a != b)
        tests.append(
            TestClassification(
                identifier=identifier,
                classification=_classify(history),
                executed_runs=executed,
                passed_runs=passed,
                failed_runs=failed,
                pass_rate=Fraction(passed, executed),
                flip_rate=Fraction(flips, executed - 1) if executed > 1 else Fraction(0),
                duration_p95=_nearest_rank_p95(durations.get(identifier, [])),
            )
        )

    skipped_only = tuple(sorted(seen - set(outcomes)))
    return FlakinessReport(
        run_count=run_count,
        tests=tuple(tests),
        skipped_only=skipped_only,
    )
