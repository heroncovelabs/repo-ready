"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

:func:`parse_junit_xml` turns one JUnit XML report (``<testsuites>`` or a bare
``<testsuite>``) into :class:`TestCaseResult` records using
:mod:`xml.etree.ElementTree`.  Any document containing a DTD or markup
declaration other than comments and CDATA sections (``<!DOCTYPE``,
``<!ENTITY``, ``<!ELEMENT`` ...) is rejected fail-closed before parsing, so no
entity is ever defined or expanded.

:func:`build_report` takes the parsed results of several CI runs, given in
chronological order, and classifies every test that executed at least once:

* ``stable_pass``      - every executed run passed;
* ``stable_fail``      - every executed run failed;
* ``newly_regressed``  - passed in earlier runs, then failed in every run since
  (exactly one pass-to-fail transition, no later recovery);
* ``flaky``            - any other mix of passes and failures.

Skipped runs are ignored for classification, pass rates and durations; a test
that was only ever skipped is listed in the summary but not classified.

Output is deterministic: tests are ranked by flakiness score (descending),
failure count (descending) and identifier (ascending); JSON uses sorted keys
and Markdown rows follow the same ranking.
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
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
# Any "<!" that does not open a comment or CDATA section is a DTD/markup
# declaration (DOCTYPE, ENTITY, ELEMENT, ATTLIST, ...).
_DECLARATION_RE = re.compile(r"<!(?!--|\[CDATA\[)")


class JUnitParseError(ValueError):
    """Raised for unsafe or malformed JUnit XML.

    Messages never include document content, so test output cannot leak
    through error text.
    """


@dataclass(frozen=True)
class TestCaseResult:
    """One ``<testcase>`` outcome from a single run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestHistory:
    """Aggregated outcomes of one test across ordered CI runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    run_count: int
    pass_count: int
    fail_count: int
    skipped_runs: int
    pass_rate: float
    pass_rate_fraction: str
    flakiness_score: float
    duration_p95: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "run_count": self.run_count,
            "pass_count": self.pass_count,
            "fail_count": self.fail_count,
            "skipped_runs": self.skipped_runs,
            "pass_rate": self.pass_rate,
            "pass_rate_fraction": self.pass_rate_fraction,
            "flakiness_score": self.flakiness_score,
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class TriageReport:
    """Ranked per-test histories plus summary counts."""

    run_count: int
    histories: tuple[TestHistory, ...]
    skipped_only: tuple[str, ...] = field(default=())

    def counts(self) -> dict[str, int]:
        counts = {name: 0 for name in CLASSIFICATIONS}
        for history in self.histories:
            counts[history.classification] += 1
        return counts

    def to_dict(self) -> dict[str, object]:
        return {
            "run_count": self.run_count,
            "summary": self.counts(),
            "skipped_only": list(self.skipped_only),
            "tests": [history.to_dict() for history in self.histories],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2) + "\n"

    def to_markdown(self) -> str:
        lines = [
            "# Flaky test triage",
            "",
            f"Runs analysed: {self.run_count}",
            "",
            "| Rank | Test | Classification | Pass rate | Runs | Failures "
            "| Flakiness | p95 duration (s) |",
            "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for rank, history in enumerate(self.histories, start=1):
            p95 = "-" if history.duration_p95 is None else f"{history.duration_p95:.6f}"
            lines.append(
                f"| {rank} | {_md_escape(history.identifier)} "
                f"| {history.classification} "
                f"| {history.pass_rate_fraction} ({history.pass_rate:.4f}) "
                f"| {history.run_count} | {history.fail_count} "
                f"| {history.flakiness_score:.4f} | {p95} |"
            )
        if self.skipped_only:
            lines += ["", "Skipped in every run (not classified): "
                      + ", ".join(_md_escape(name) for name in self.skipped_only)]
        return "\n".join(lines) + "\n"


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError as exc:
        raise JUnitParseError("invalid testcase time attribute") from exc
    if not math.isfinite(value) or value < 0:
        raise JUnitParseError("testcase time attribute must be a finite non-negative number")
    return value


def _case_result(testcase: ET.Element) -> TestCaseResult:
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
    return TestCaseResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_xml(xml: str | bytes) -> tuple[TestCaseResult, ...]:
    """Parse one JUnit XML report into per-testcase results in report order.

    Empty or whitespace-only input, and suites without test cases, yield an
    empty tuple.

    Raises:
        TypeError: if ``xml`` is neither ``str`` nor ``bytes``.
        JUnitParseError: if the document contains a DTD or markup declaration
            (DOCTYPE/ENTITY and similar), is not valid UTF-8 when given as
            bytes, is not well-formed, or has an invalid ``time`` attribute.
    """
    if isinstance(xml, bytes):
        try:
            xml = xml.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    elif not isinstance(xml, str):
        raise TypeError("xml must be str or bytes")

    text = xml.lstrip("\N{ZERO WIDTH NO-BREAK SPACE}")
    if not text.strip():
        return ()
    if _DECLARATION_RE.search(text):
        raise JUnitParseError("JUnit XML with DTD or entity declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JUnitParseError("malformed JUnit XML") from exc

    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _run_outcomes(run: Iterable[TestCaseResult]) -> dict[str, TestCaseResult]:
    """Collapse one run to one outcome per identifier (failed > passed > skipped)."""
    rank = {FAILED: 2, PASSED: 1, SKIPPED: 0}
    merged: dict[str, TestCaseResult] = {}
    for case in run:
        current = merged.get(case.identifier)
        if current is None or rank[case.status] > rank[current.status]:
            merged[case.identifier] = case
        elif rank[case.status] == rank[current.status]:
            merged[case.identifier] = TestCaseResult(
                case.identifier, case.status, current.duration + case.duration
            )
    return merged


def _nearest_rank_p95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) using integers
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify a non-empty chronological sequence of PASSED/FAILED outcomes."""
    if all(s == PASSED for s in statuses):
        return STABLE_PASS
    if all(s == FAILED for s in statuses):
        return STABLE_FAIL
    first_fail = statuses.index(FAILED)
    if (
        statuses[0] == PASSED
        and all(s == PASSED for s in statuses[:first_fail])
        and all(s == FAILED for s in statuses[first_fail:])
    ):
        return NEWLY_REGRESSED
    return FLAKY


def build_report(runs: Sequence[Iterable[TestCaseResult]]) -> TriageReport:
    """Classify tests across ``runs``, given in chronological order.

    Each element of ``runs`` is the output of :func:`parse_junit_xml` for one
    CI run.  An empty ``runs`` sequence or runs without test cases produce an
    empty report.
    """
    ordered_runs = [_run_outcomes(run) for run in runs]

    timeline: dict[str, list[TestCaseResult]] = {}
    skipped_runs: dict[str, int] = {}
    for outcomes in ordered_runs:
        for identifier, case in outcomes.items():
            timeline.setdefault(identifier, [])
            if case.status == SKIPPED:
                skipped_runs[identifier] = skipped_runs.get(identifier, 0) + 1
            else:
                timeline[identifier].append(case)

    histories: list[TestHistory] = []
    skipped_only: list[str] = []
    for identifier in sorted(timeline):
        executed = timeline[identifier]
        if not executed:
            skipped_only.append(identifier)
            continue
        statuses = [case.status for case in executed]
        run_count = len(statuses)
        passes = statuses.count(PASSED)
        fails = run_count - passes
        transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
        flakiness = transitions / (run_count - 1) if run_count > 1 else 0.0
        histories.append(
            TestHistory(
                identifier=identifier,
                classification=_classify(statuses),
                run_count=run_count,
                pass_count=passes,
                fail_count=fails,
                skipped_runs=skipped_runs.get(identifier, 0),
                pass_rate=passes / run_count,
                pass_rate_fraction=f"{passes}/{run_count}",
                flakiness_score=flakiness,
                duration_p95=_nearest_rank_p95([case.duration for case in executed]),
            )
        )

    histories.sort(key=lambda h: (-h.flakiness_score, -h.fail_count, h.identifier))
    return TriageReport(
        run_count=len(ordered_runs),
        histories=tuple(histories),
        skipped_only=tuple(skipped_only),
    )
