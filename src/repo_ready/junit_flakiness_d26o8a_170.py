"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>`` root), parsed with :mod:`xml.etree.ElementTree`.  Documents
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing, so no entity is ever defined or expanded; anything that is not
well-formed JUnit XML raises :class:`ValueError` rather than being skipped.

Runs are given oldest first.  For every test that was executed (passed or
failed) in at least one run, the outcomes of the executed runs decide its
classification:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passing runs followed only by failing
  runs (a single pass-to-fail transition, still failing in the latest run);
* ``flaky`` -- any other mix of passes and failures.

Skipped runs and runs where the test is absent are ignored for the
classification, the pass rate and the duration percentile.  Tests that were
never executed are left out of the report.  Pass rates are exact
:class:`fractions.Fraction` values and the duration p95 uses the nearest-rank
method over executed runs.

Reports are ranked by flakiness (the number of pass/fail flips between
consecutive executed runs), then by failure count, both descending, with the
test identifier as the final tie-breaker, so output is fully deterministic.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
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
# Higher wins when a test appears more than once in the same run.
_OUTCOME_PRECEDENCE = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class TestResult:
    """The outcome of one test case in one CI run."""

    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class FlakinessReport:
    """Aggregated outcomes of one test across all runs.

    ``history`` has one symbol per run, oldest first: ``P`` passed, ``F``
    failed, ``S`` skipped and ``-`` absent from that run.
    """

    test_id: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    duration_p95: float
    history: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable mapping; the pass rate stays exact."""
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "failed": self.failed,
            "flips": self.flips,
            "history": self.history,
            "pass_rate": _format_fraction(self.pass_rate),
            "passed": self.passed,
            "skipped": self.skipped,
            "test_id": self.test_id,
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, test_id: str) -> float:
    """Parse a ``time`` attribute; a missing value counts as zero seconds."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError(f"invalid time attribute for test {test_id!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid time attribute for test {test_id!r}")
    return duration


def _testcase_result(testcase: ET.Element) -> TestResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    if not name:
        raise ValueError("JUnit testcase without a name attribute")
    test_id = f"{classname}.{name}" if classname else name

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestResult(test_id, outcome, _parse_duration(testcase.get("time"), test_id))


def parse_junit_run(xml_text: str) -> dict[str, TestResult]:
    """Parse one JUnit XML report into results keyed by test identifier.

    The identifier is ``classname.name`` (or ``name`` without a class).  A
    case with a ``<failure>`` or ``<error>`` child failed, one with a
    ``<skipped>`` child was skipped, and any other case passed.  When the same
    identifier appears more than once (e.g. reruns), failed beats passed beats
    skipped and the durations are summed.  A suite without test cases yields
    an empty mapping.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has a root other than ``<testsuites>`` or
            ``<testsuite>``, or holds an unnamed case or invalid ``time``.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    results: dict[str, TestResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        result = _testcase_result(element)
        previous = results.get(result.test_id)
        if previous is not None:
            outcome = max(
                previous.outcome, result.outcome, key=_OUTCOME_PRECEDENCE.__getitem__
            )
            result = TestResult(
                result.test_id, outcome, previous.duration + result.duration
            )
        results[result.test_id] = result
    return results


def _nearest_rank_p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of non-empty ``durations``."""
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify the executed (passed/failed) outcomes of a test, oldest first."""
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if first_failure > 0 and PASSED not in outcomes[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _report(test_id: str, history: Sequence[TestResult | None]) -> FlakinessReport | None:
    """Aggregate one test's per-run results, or ``None`` if never executed."""
    executed = [r for r in history if r is not None and r.outcome != SKIPPED]
    if not executed:
        return None
    outcomes = [r.outcome for r in executed]
    passed = outcomes.count(PASSED)
    return FlakinessReport(
        test_id=test_id,
        classification=_classify(outcomes),
        passed=passed,
        failed=outcomes.count(FAILED),
        skipped=sum(1 for r in history if r is not None and r.outcome == SKIPPED),
        flips=sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b),
        pass_rate=Fraction(passed, len(outcomes)),
        duration_p95=_nearest_rank_p95([r.duration for r in executed]),
        history="".join(
            _HISTORY_SYMBOLS[r.outcome if r is not None else None] for r in history
        ),
    )


def classify_runs(runs: Sequence[dict[str, TestResult]]) -> list[FlakinessReport]:
    """Aggregate parsed runs (oldest first) into ranked flakiness reports."""
    test_ids = sorted({test_id for run in runs for test_id in run})
    reports = [
        report
        for test_id in test_ids
        if (report := _report(test_id, [run.get(test_id) for run in runs])) is not None
    ]
    reports.sort(key=lambda r: (-r.flips, -r.failed, r.test_id))
    return reports


def analyze_junit_runs(xml_texts: Iterable[str]) -> list[FlakinessReport]:
    """Parse JUnit XML reports of ordered CI runs and classify every test."""
    return classify_runs([parse_junit_run(text) for text in xml_texts])


def _format_fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def render_json(reports: Sequence[FlakinessReport], run_count: int) -> str:
    """Render reports as deterministic JSON with sorted keys and summary counts."""
    counts = {name: 0 for name in CLASSIFICATIONS}
    for report in reports:
        counts[report.classification] += 1
    payload = {
        "run_count": run_count,
        "summary": counts,
        "tests": [
            {"rank": rank, **report.to_dict()}
            for rank, report in enumerate(reports, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(reports: Sequence[FlakinessReport]) -> str:
    """Render reports as a Markdown triage table in ranking order."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped "
        "| Flips | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, r in enumerate(reports, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(r.test_id)} | {r.classification} "
            f"| {_format_fraction(r.pass_rate)} ({float(r.pass_rate):.2%}) "
            f"| {r.passed} | {r.failed} | {r.skipped} | {r.flips} "
            f"| {r.duration_p95:.3f} | `{r.history}` |"
        )
    return "\n".join(lines) + "\n"
