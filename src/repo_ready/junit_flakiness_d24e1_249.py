"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is one JUnit XML document (``<testsuites>`` or a single
``<testsuite>`` root), given oldest first.  Every test that was executed
(passed or failed) in at least one run gets a :class:`TestVerdict`:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures, i.e.
  the single pass-to-fail transition happened and has not recovered;
* ``flaky`` -- any other mix of passes and failures.

Skipped runs, and runs in which a test is absent, are ignored for
classification; tests that were never executed are listed separately as
``skipped_only``.  Pass rates are exact :class:`fractions.Fraction` values
and the duration p95 uses the nearest-rank method, so it is always one of the
observed durations.

XML is parsed with :mod:`xml.etree.ElementTree`.  Any document containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before parsing, so no
entity is ever defined or expanded.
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

_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
# When a test is reported more than once in a run, the worst outcome wins.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    status: str
    duration: float


@dataclass(frozen=True)
class TestVerdict:
    """Aggregated outcome of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: str
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    duration_p95: float

    @property
    def flakiness(self) -> Fraction:
        """Share of consecutive executed runs whose outcome changed."""
        executed = self.passes + self.failures
        if executed < 2:
            return Fraction(0)
        return Fraction(self.flips, executed - 1)


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked verdicts for all executed tests plus never-executed tests."""

    run_count: int
    verdicts: tuple[TestVerdict, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError(f"invalid testcase time: {raw!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid testcase time: {raw!r}")
    return duration


def _case_result(testcase: ET.Element) -> tuple[str, CaseResult]:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return test_id, CaseResult(status, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> dict[str, CaseResult]:
    """Parse one JUnit XML run into ``{test_id: CaseResult}``.

    ``test_id`` is ``classname.name``.  A test reported more than once keeps
    its worst outcome (failed over passed over skipped) and longest duration.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has a non-testsuite root, or has an invalid
            ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    results: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        test_id, result = _case_result(element)
        previous = results.get(test_id)
        if previous is not None:
            status = max(previous.status, result.status, key=_SEVERITY.__getitem__)
            result = CaseResult(status, max(previous.duration, result.duration))
        results[test_id] = result
    return results


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) in exact integers
    return ordered[rank - 1]


def _classify(executed: Sequence[str], flips: int) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    if flips == 1 and executed[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _verdict(test_id: str, results: Sequence[CaseResult | None]) -> TestVerdict:
    statuses = [result.status if result else None for result in results]
    executed = [status for status in statuses if status in (PASSED, FAILED)]
    passes = executed.count(PASSED)
    flips = sum(1 for before, after in zip(executed, executed[1:]) if before != after)
    return TestVerdict(
        test_id=test_id,
        classification=_classify(executed, flips),
        history="".join(_HISTORY_SYMBOLS[status] for status in statuses),
        passes=passes,
        failures=len(executed) - passes,
        skips=statuses.count(SKIPPED),
        flips=flips,
        pass_rate=Fraction(passes, len(executed)),
        duration_p95=_p95(
            [result.duration for result in results if result and result.status != SKIPPED]
        ),
    )


def _rank_key(verdict: TestVerdict) -> tuple[Fraction, int, str]:
    return (-verdict.flakiness, -verdict.failures, verdict.test_id)


def analyze_runs(runs: Sequence[str]) -> FlakinessReport:
    """Aggregate JUnit XML reports of ordered CI runs (oldest first).

    Verdicts are ranked by flakiness (descending), then failure count
    (descending), then test id.
    """
    parsed = [parse_junit_run(run) for run in runs]
    test_ids = sorted({test_id for run in parsed for test_id in run})

    verdicts: list[TestVerdict] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        results = [run.get(test_id) for run in parsed]
        if all(result is None or result.status == SKIPPED for result in results):
            skipped_only.append(test_id)
        else:
            verdicts.append(_verdict(test_id, results))
    return FlakinessReport(
        run_count=len(parsed),
        verdicts=tuple(sorted(verdicts, key=_rank_key)),
        skipped_only=tuple(skipped_only),
    )


def _verdict_dict(verdict: TestVerdict) -> dict[str, object]:
    return {
        "test_id": verdict.test_id,
        "classification": verdict.classification,
        "history": verdict.history,
        "passes": verdict.passes,
        "failures": verdict.failures,
        "skips": verdict.skips,
        "flips": verdict.flips,
        "flakiness": str(verdict.flakiness),
        "pass_rate": str(verdict.pass_rate),
        "duration_p95": verdict.duration_p95,
    }


def report_to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON with sorted keys.

    Exact fractions (``pass_rate``, ``flakiness``) are emitted as strings
    such as ``"2/3"``; ``tests`` keeps the triage ranking.
    """
    payload = {
        "run_count": report.run_count,
        "tests": [_verdict_dict(verdict) for verdict in report.verdicts],
        "skipped_only": list(report.skipped_only),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render the ranked verdicts as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flakiness "
        "| p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, verdict in enumerate(report.verdicts, start=1):
        lines.append(
            f"| {rank} | {_markdown_cell(verdict.test_id)} "
            f"| {verdict.classification} "
            f"| {verdict.passes}/{verdict.passes + verdict.failures} "
            f"({float(verdict.pass_rate):.2%}) "
            f"| {verdict.failures} | {verdict.flakiness} "
            f"| {verdict.duration_p95:.3f} | `{verdict.history}` |"
        )
    if report.skipped_only:
        lines.append("")
        lines.append(
            "Skipped in every run: "
            + ", ".join(_markdown_cell(test_id) for test_id in report.skipped_only)
        )
    return "\n".join(lines) + "\n"
