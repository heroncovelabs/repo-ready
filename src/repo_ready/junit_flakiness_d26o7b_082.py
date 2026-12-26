"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

:func:`parse_junit_run` turns one JUnit XML report into per-case outcomes and
durations using :mod:`xml.etree.ElementTree`.  Documents containing a
``<!DOCTYPE>`` declaration (and therefore any internal or external ``<!ENTITY>``
declaration) are rejected fail-closed before ElementTree sees them.

:func:`aggregate_runs` takes the parsed runs in CI order and classifies every
executed test as:

* ``stable_pass``  - every executed run passed;
* ``stable_fail``  - every executed run failed;
* ``newly_regressed`` - passed in one or more earlier runs, then failed in every
  run since (the outcome sequence is ``P+ F+``);
* ``flaky`` - any other mix of passing and failing executed runs.

Skipped runs are excluded from pass/fail counts.  Tests that were only ever
skipped are listed separately as ``unexecuted``.

Outputs (:func:`to_json`, :func:`to_markdown`) are sorted and deterministic.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from xml.parsers import expat

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})


@dataclass(frozen=True)
class JUnitCase:
    """One ``<testcase>`` from one run: identifier, status and duration (s)."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated multi-run result for one executed test."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float

    @property
    def failure_count(self) -> int:
        return self.failed


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every test seen across an ordered list of runs."""

    __test__ = False  # not a pytest test class

    runs: int
    tests: tuple[TestFlakiness, ...]
    unexecuted: tuple[str, ...] = field(default=())

    def ranked(self) -> tuple[TestFlakiness, ...]:
        """Tests ranked by flakiness, then failure count, then identifier."""
        return tuple(
            sorted(
                self.tests,
                key=lambda t: (-t.flakiness, -t.failed, t.identifier),
            )
        )


def _reject_doctype(text: str) -> None:
    """Fail closed on any DOCTYPE declaration, which is where entities live.

    A throwaway expat pass reports declarations structurally, so a literal
    ``<!DOCTYPE`` inside CDATA or a comment is not mistaken for one.
    """

    def _refuse(*_args: object) -> None:
        raise ValueError("JUnit XML with a DOCTYPE/ENTITY declaration is not supported")

    parser = expat.ParserCreate()
    parser.StartDoctypeDeclHandler = _refuse
    parser.EntityDeclHandler = _refuse
    try:
        parser.Parse(text, True)
    except expat.ExpatError:
        # Malformed XML is reported by ElementTree below with a clean message.
        return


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
    if value != value or value < 0 or value == float("inf"):
        raise ValueError("invalid testcase time attribute")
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
    return JUnitCase(
        identifier=identifier,
        status=status,
        duration=_parse_duration(element.get("time")),
    )


def parse_junit_run(xml_text: str) -> tuple[JUnitCase, ...]:
    """Parse one JUnit XML report (``testsuites`` or ``testsuite`` root).

    Every ``<testcase>`` at any depth is returned in document order.  Within a
    single run, repeated identifiers are merged: failed if any copy failed,
    otherwise passed if any copy passed, otherwise skipped; durations are summed.
    Empty or whitespace-only input yields no cases.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: on a DOCTYPE/ENTITY declaration, malformed XML, or an
            invalid ``time`` attribute.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    _reject_doctype(text)
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    cases = [
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    ]
    return _merge_duplicates(cases)


def _merge_duplicates(cases: Iterable[JUnitCase]) -> tuple[JUnitCase, ...]:
    order: list[str] = []
    grouped: dict[str, list[JUnitCase]] = {}
    for case in cases:
        if case.identifier not in grouped:
            order.append(case.identifier)
            grouped[case.identifier] = []
        grouped[case.identifier].append(case)

    merged: list[JUnitCase] = []
    for identifier in order:
        group = grouped[identifier]
        statuses = {case.status for case in group}
        if FAILED in statuses:
            status = FAILED
        elif PASSED in statuses:
            status = PASSED
        else:
            status = SKIPPED
        duration = sum(case.duration for case in group)
        merged.append(JUnitCase(identifier, status, duration))
    return tuple(merged)


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile: ``sorted[ceil(0.95 * n) - 1]``."""
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    if all(status == PASSED for status in outcomes):
        return STABLE_PASS
    if all(status == FAILED for status in outcomes):
        return STABLE_FAIL
    # newly_regressed: P+ F+ (stable passing, then failing with no recovery).
    split = outcomes.index(FAILED)
    if split >= 1 and all(s == PASSED for s in outcomes[:split]) and all(
        s == FAILED for s in outcomes[split:]
    ):
        return NEWLY_REGRESSED
    return FLAKY


def aggregate_runs(runs: Sequence[Sequence[JUnitCase]]) -> FlakinessReport:
    """Classify tests across ``runs`` given in CI order (oldest first)."""
    per_test: dict[str, list[tuple[str, float]]] = {}
    seen_order: list[str] = []
    executed_order: dict[str, list[str]] = {}

    for run in runs:
        for case in run:
            if case.identifier not in per_test:
                per_test[case.identifier] = []
                executed_order[case.identifier] = []
                seen_order.append(case.identifier)
            per_test[case.identifier].append((case.status, case.duration))
            if case.status in (PASSED, FAILED):
                executed_order[case.identifier].append(case.status)

    tests: list[TestFlakiness] = []
    unexecuted: list[str] = []
    for identifier in sorted(seen_order):
        outcomes = executed_order[identifier]
        if not outcomes:
            unexecuted.append(identifier)
            continue
        observations = per_test[identifier]
        passed = outcomes.count(PASSED)
        failed = outcomes.count(FAILED)
        skipped = sum(1 for status, _ in observations if status == SKIPPED)
        transitions = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
        flakiness = (
            Fraction(transitions, len(outcomes) - 1) if len(outcomes) > 1 else Fraction(0)
        )
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(outcomes),
                runs=len(outcomes),
                passed=passed,
                failed=failed,
                skipped=skipped,
                pass_rate=Fraction(passed, passed + failed),
                flakiness=flakiness,
                duration_p95=_p95([d for _, d in observations]),
            )
        )
    return FlakinessReport(
        runs=len(runs), tests=tuple(tests), unexecuted=tuple(unexecuted)
    )


def analyze_junit_xml_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse each XML report (oldest first) and classify across them."""
    return aggregate_runs([parse_junit_run(text) for text in xml_texts])


def _fraction_str(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def to_dict(report: FlakinessReport) -> dict[str, object]:
    """Plain-dict form of ``report`` with tests in ranked order."""
    return {
        "runs": report.runs,
        "unexecuted": sorted(report.unexecuted),
        "tests": [
            {
                "identifier": t.identifier,
                "classification": t.classification,
                "runs": t.runs,
                "passed": t.passed,
                "failed": t.failed,
                "skipped": t.skipped,
                "pass_rate": float(t.pass_rate),
                "pass_rate_fraction": _fraction_str(t.pass_rate),
                "flakiness": float(t.flakiness),
                "flakiness_fraction": _fraction_str(t.flakiness),
                "duration_p95": t.duration_p95,
            }
            for t in report.ranked()
        ],
    }


def to_json(report: FlakinessReport) -> str:
    """Deterministic JSON (sorted keys, fixed indentation, trailing newline)."""
    return json.dumps(to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Markdown triage table ranked by flakiness, then failure count."""
    lines = [
        f"# Flaky test triage ({report.runs} runs)",
        "",
        "| Rank | Test | Classification | Runs | Passed | Failed | Skipped "
        "| Pass rate | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, t in enumerate(report.ranked(), start=1):
        lines.append(
            f"| {rank} | {_md_cell(t.identifier)} | {t.classification} | {t.runs} "
            f"| {t.passed} | {t.failed} | {t.skipped} "
            f"| {_fraction_str(t.pass_rate)} ({float(t.pass_rate):.2%}) "
            f"| {_fraction_str(t.flakiness)} ({float(t.flakiness):.2%}) "
            f"| {t.duration_p95:.3f} |"
        )
    if report.unexecuted:
        lines += ["", "Never executed (skipped in every run): "
                  + ", ".join(_md_cell(i) for i in sorted(report.unexecuted))]
    return "\n".join(lines) + "\n"
