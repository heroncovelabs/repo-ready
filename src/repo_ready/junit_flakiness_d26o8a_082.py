"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing, so no internal or external entities are ever defined or expanded.

Runs are aggregated oldest first.  Skipped executions are ignored when
classifying; only passed and failed executions count:

* ``stable_pass`` - every execution passed.
* ``stable_fail`` - every execution failed.
* ``newly_regressed`` - one or more passes followed only by failures, so the
  test broke and has not recovered since.
* ``flaky`` - any other mix of passes and failures.

Tests that were skipped in every run have no executions and are omitted from
the report.  Pass rates are exact :class:`fractions.Fraction` values and the
duration p95 uses the nearest-rank method over executed durations.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class TestExecution:
    """One ``<testcase>`` outcome from a single run."""

    __test__ = False  # not a pytest test class

    test_id: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestVerdict:
    """The aggregated classification of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    flips: int
    duration_p95: float

    @property
    def executions(self) -> int:
        """Number of executions that passed or failed."""
        return self.passes + self.failures

    @property
    def pass_rate(self) -> Fraction:
        """Exact fraction of executions that passed."""
        return Fraction(self.passes, self.executions)


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute in seconds; a missing value is zero."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError("testcase time is not a number") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("testcase time must be a finite, non-negative number")
    return duration


def _execution(testcase: ET.Element) -> TestExecution:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return TestExecution(test_id, status, _parse_duration(testcase.get("time")))


def parse_junit_xml(xml_text: str) -> list[TestExecution]:
    """Parse one JUnit XML report into executions in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected and XML namespaces are ignored.  A case with a
    ``<failure>`` or ``<error>`` child failed, one with a ``<skipped>`` child
    was skipped, and any other case passed.  A suite without test cases
    yields an empty list.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has an unexpected root or an invalid ``time``.
            Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    return [
        _execution(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    ]


def _p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of ``durations``."""
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify the ordered pass/fail statuses of one test."""
    if FAILED not in statuses:
        return STABLE_PASS
    if PASSED not in statuses:
        return STABLE_FAIL
    first_failure = statuses.index(FAILED)
    if PASSED not in statuses[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _rank_key(verdict: TestVerdict) -> tuple[int, int, str]:
    """Most flips first, then most failures, then by test id."""
    return (-verdict.flips, -verdict.failures, verdict.test_id)


def classify_runs(runs: Sequence[Sequence[TestExecution]]) -> list[TestVerdict]:
    """Aggregate executions from runs ordered oldest first into ranked verdicts.

    A test missing from some runs is judged on the runs it appears in; a test
    repeated within one run contributes each execution in document order.
    Verdicts are ranked by flakiness (number of pass/fail flips), then by
    failure count, then by test id.
    """
    history: dict[str, list[TestExecution]] = {}
    for run in runs:
        for execution in run:
            history.setdefault(execution.test_id, []).append(execution)

    verdicts = []
    for test_id, executions in history.items():
        executed = [e for e in executions if e.status != SKIPPED]
        if not executed:
            continue
        statuses = [e.status for e in executed]
        verdicts.append(
            TestVerdict(
                test_id=test_id,
                classification=_classify(statuses),
                passes=statuses.count(PASSED),
                failures=statuses.count(FAILED),
                skips=len(executions) - len(executed),
                flips=sum(a != b for a, b in zip(statuses, statuses[1:])),
                duration_p95=_p95([e.duration for e in executed]),
            )
        )
    return sorted(verdicts, key=_rank_key)


def classify_reports(xml_reports: Sequence[str]) -> list[TestVerdict]:
    """Parse JUnit XML reports ordered oldest first and classify their tests."""
    return classify_runs([parse_junit_xml(report) for report in xml_reports])


def to_json(verdicts: Sequence[TestVerdict]) -> str:
    """Render verdicts as deterministic JSON with sorted keys, in rank order."""
    ranked = sorted(verdicts, key=_rank_key)
    counts = {name: 0 for name in CLASSIFICATIONS}
    for verdict in ranked:
        counts[verdict.classification] += 1
    payload = {
        "summary": counts,
        "tests": [
            {
                "test_id": v.test_id,
                "classification": v.classification,
                "passes": v.passes,
                "failures": v.failures,
                "skips": v.skips,
                "flips": v.flips,
                "pass_rate": str(v.pass_rate),
                "duration_p95": v.duration_p95,
            }
            for v in ranked
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    """Escape characters that would break a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(verdicts: Sequence[TestVerdict]) -> str:
    """Render verdicts as a Markdown triage table in rank order."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, v in enumerate(sorted(verdicts, key=_rank_key), start=1):
        lines.append(
            f"| {rank} | {_escape_cell(v.test_id)} | {v.classification} "
            f"| {v.passes}/{v.executions} | {v.failures} | {v.flips} "
            f"| {v.duration_p95:.3f} |"
        )
    if len(lines) == 2:
        return "_No executed tests._\n"
    return "\n".join(lines) + "\n"
