"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_run`` turns one JUnit XML document into per-case results with
durations.  ``classify_runs`` aggregates the results of runs given oldest
first and assigns every test one classification:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: a passing history followed by failures in every
  executed run up to and including the latest one;
- ``flaky``: any other mix of passes and failures;
- ``skipped``: the test was seen but never executed (skipped in every run).

Skipped runs and runs where a test is absent do not count towards the pass
rate or the classification; they only appear in the per-test history.  Pass
rates are exact :class:`fractions.Fraction` values and the duration p95 uses
the nearest-rank method over executed runs.

``render_json`` and ``render_markdown`` emit deterministic triage reports
ranked by flakiness (pass/fail flips), then failure count, then identifier.

JUnit XML is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing, so entities are never defined or expanded.  Failure messages and
captured output are dropped so secrets printed by tests are not propagated.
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
NOT_EXECUTED = "skipped"

CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS, NOT_EXECUTED)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
# When a case is reported more than once in a run, the worst outcome wins.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_CODES = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
_DTD_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one ``<testcase>`` in a single run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs.

    ``history`` has one character per run, oldest first: ``P`` passed,
    ``F`` failed, ``S`` skipped and ``-`` absent from that run.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction | None
    duration_p95: float | None
    history: str

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passed + self.failed

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable mapping of this result."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "executed": self.executed,
            "flips": self.flips,
            "pass_rate": None if self.pass_rate is None else float(self.pass_rate),
            "duration_p95": self.duration_p95,
            "history": self.history,
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _duration(value: str | None) -> float:
    """Parse a ``time`` attribute; missing, invalid or negative values are 0."""
    try:
        seconds = float(value) if value is not None else 0.0
    except ValueError:
        return 0.0
    return seconds if math.isfinite(seconds) and seconds > 0 else 0.0


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(identifier, status, _duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into case results sorted by identifier.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected and namespaces are ignored.  A case with a
    ``<failure>`` or ``<error>`` child failed, one with ``<skipped>`` was
    skipped and any other case passed.  A case reported several times in the
    same run keeps its worst outcome and its longest duration.  Empty input
    or empty suites yield an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, or has an unexpected root element.  The
            message never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _DTD_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    merged: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        result = _case_result(element)
        previous = merged.get(result.identifier)
        if previous is not None:
            status = max(previous.status, result.status, key=_SEVERITY.__getitem__)
            duration = max(previous.duration, result.duration)
            result = CaseResult(result.identifier, status, duration)
        merged[result.identifier] = result
    return tuple(merged[identifier] for identifier in sorted(merged))


def _p95(durations: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile, or ``None`` when empty."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify the executed (passed/failed) outcomes of a test, oldest first."""
    if not outcomes:
        return NOT_EXECUTED
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if PASSED not in outcomes[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _summarise(identifier: str, statuses: Sequence[CaseResult | None]) -> TestFlakiness:
    """Aggregate one test's per-run results (``None`` when absent)."""
    executed = [r for r in statuses if r is not None and r.status != SKIPPED]
    outcomes = [r.status for r in executed]
    passed = outcomes.count(PASSED)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(outcomes),
        passed=passed,
        failed=outcomes.count(FAILED),
        skipped=sum(1 for r in statuses if r is not None and r.status == SKIPPED),
        flips=sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b),
        pass_rate=Fraction(passed, len(outcomes)) if outcomes else None,
        duration_p95=_p95([r.duration for r in executed]),
        history="".join(_HISTORY_CODES[None if r is None else r.status] for r in statuses),
    )


def _rank_key(test: TestFlakiness) -> tuple[int, int, str]:
    return (-test.flips, -test.failed, test.identifier)


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> tuple[TestFlakiness, ...]:
    """Aggregate ordered runs (oldest first) into ranked per-test results.

    Results are ranked by flips (descending), failures (descending) and then
    identifier, so the output is independent of case order within a run.
    """
    by_run = [{result.identifier: result for result in run} for run in runs]
    identifiers = sorted({identifier for run in by_run for identifier in run})
    results = [
        _summarise(identifier, [run.get(identifier) for run in by_run])
        for identifier in identifiers
    ]
    return tuple(sorted(results, key=_rank_key))


def analyze_junit_runs(xml_documents: Sequence[str]) -> tuple[TestFlakiness, ...]:
    """Parse JUnit XML documents (oldest run first) and classify their tests."""
    return classify_runs([parse_junit_run(document) for document in xml_documents])


def build_report(tests: Sequence[TestFlakiness], run_count: int) -> dict[str, object]:
    """Return the JSON-serialisable triage report for ranked ``tests``."""
    counts = {name: 0 for name in CLASSIFICATIONS}
    for test in tests:
        counts[test.classification] += 1
    return {
        "runs": run_count,
        "summary": counts,
        "tests": [test.to_dict() for test in tests],
    }


def render_json(tests: Sequence[TestFlakiness], run_count: int) -> str:
    """Render the triage report as deterministic, key-sorted JSON."""
    return json.dumps(build_report(tests, run_count), indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(tests: Sequence[TestFlakiness], run_count: int) -> str:
    """Render the ranked triage report as a Markdown table."""
    lines = [f"## Flaky test triage ({run_count} runs)", ""]
    if not tests:
        lines.append("_No test cases found._")
        return "\n".join(lines) + "\n"
    lines.append(
        "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped"
        " | Flips | p95 (s) | History |"
    )
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---|")
    for rank, test in enumerate(tests, start=1):
        pass_rate = "n/a" if test.pass_rate is None else f"{float(test.pass_rate):.1%}"
        p95 = "n/a" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_markdown_cell(test.identifier)} | {test.classification}"
            f" | {pass_rate} | {test.passed} | {test.failed} | {test.skipped}"
            f" | {test.flips} | {p95} | `{test.history}` |"
        )
    return "\n".join(lines) + "\n"
