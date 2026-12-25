"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is one JUnit XML document (``<testsuites>`` or a single
``<testsuite>`` root).  Documents are parsed with :mod:`xml.etree.ElementTree`
and fail closed: any ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected
before parsing, so entities are never defined or expanded.

Per run, every test gets one outcome: ``failed`` if any of its ``<testcase>``
entries has a ``<failure>`` or ``<error>`` child, else ``passed`` if any entry
ran, else ``skipped``.  Across runs (oldest first), skipped runs are ignored
and the executed outcomes classify the test as:

* ``stable_pass`` -- passed in every executed run;
* ``stable_fail`` -- failed in every executed run;
* ``newly_regressed`` -- passed, then failed in every run from some point on
  through the latest executed run (exactly one pass-to-fail transition);
* ``flaky`` -- any other mix of passes and failures;
* ``skipped`` -- never executed, so there is nothing to classify.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method over the durations of executed entries.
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
NOT_RUN = "skipped"

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_UNSAFE_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_MARKDOWN_HEADER = (
    "| Rank | Test | Classification | Pass rate | Failures | Flips | Runs | p95 (s) |\n"
    "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |"
)


class UnsafeXMLError(ValueError):
    """Raised when a report declares a DOCTYPE or ENTITY."""


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` entry of a single run."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated history of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction | None
    duration_p95: float | None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view; the pass rate is an exact fraction string."""
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "outcomes": list(self.outcomes),
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "flips": self.flips,
            "pass_rate": None if self.pass_rate is None else str(self.pass_rate),
            "duration_p95": self.duration_p95,
        }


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
        raise ValueError(f"invalid testcase time {raw!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid testcase time {raw!r}")
    return duration


def _case_result(testcase: ET.Element) -> CaseResult:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif SKIPPED in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id, outcome, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test cases, in document order.

    Bytes must be UTF-8.  An empty ``<testsuites/>`` or ``<testsuite/>``
    yields no cases.

    Raises:
        UnsafeXMLError: if the document contains a DOCTYPE or ENTITY declaration.
        ValueError: if the input is not UTF-8, not well-formed XML, has a root
            other than ``testsuites``/``testsuite``, or a testcase has an
            invalid ``time``.
    """
    if isinstance(xml_text, bytes):
        try:
            xml_text = xml_text.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("JUnit XML bytes must be UTF-8") from None
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be str or bytes")
    if _UNSAFE_DECL_RE.search(xml_text):
        raise UnsafeXMLError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _run_outcome(cases: Sequence[CaseResult]) -> str:
    outcomes = {case.outcome for case in cases}
    if FAILED in outcomes:
        return FAILED
    if PASSED in outcomes:
        return PASSED
    return SKIPPED


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` for no durations."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def _classify(executed: Sequence[str], flips: int) -> str:
    if not executed:
        return NOT_RUN
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    if flips == 1 and executed[0] == PASSED:
        return NEWLY_REGRESSED
    return FLAKY


def _rank_key(stats: TestStats) -> tuple[int, int, str]:
    return (-stats.flips, -stats.failures, stats.test_id)


def aggregate_runs(runs: Sequence[Sequence[CaseResult]]) -> list[TestStats]:
    """Aggregate parsed runs (oldest first) into ranked per-test statistics.

    Tests are ranked by flips (pass/fail transitions between executed runs),
    then failure count, both descending, then by test id.  Runs in which a
    test does not appear are not counted for it.
    """
    history: dict[str, list[tuple[str, list[float]]]] = {}
    for cases in runs:
        by_test: dict[str, list[CaseResult]] = {}
        for case in cases:
            by_test.setdefault(case.test_id, []).append(case)
        for test_id, test_cases in by_test.items():
            durations = [c.duration for c in test_cases if c.outcome != SKIPPED]
            history.setdefault(test_id, []).append((_run_outcome(test_cases), durations))

    report = []
    for test_id, entries in history.items():
        outcomes = tuple(outcome for outcome, _ in entries)
        executed = [outcome for outcome in outcomes if outcome != SKIPPED]
        flips = sum(1 for prev, cur in zip(executed, executed[1:]) if prev != cur)
        passes = executed.count(PASSED)
        report.append(
            TestStats(
                test_id=test_id,
                classification=_classify(executed, flips),
                outcomes=outcomes,
                passes=passes,
                failures=executed.count(FAILED),
                skips=outcomes.count(SKIPPED),
                flips=flips,
                pass_rate=Fraction(passes, len(executed)) if executed else None,
                duration_p95=_p95([d for _, durations in entries for d in durations]),
            )
        )
    return sorted(report, key=_rank_key)


def analyze_runs(reports: Sequence[str | bytes]) -> list[TestStats]:
    """Parse JUnit XML reports of ordered runs (oldest first) and aggregate them."""
    return aggregate_runs([parse_junit_run(report) for report in reports])


def render_json(stats: Sequence[TestStats]) -> str:
    """Render ranked statistics as deterministic, key-sorted JSON."""
    return json.dumps(
        {"tests": [item.to_dict() for item in sorted(stats, key=_rank_key)]},
        indent=2,
        sort_keys=True,
    )


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(stats: Sequence[TestStats]) -> str:
    """Render ranked statistics as a Markdown triage table."""
    rows = [_MARKDOWN_HEADER]
    for rank, item in enumerate(sorted(stats, key=_rank_key), start=1):
        if item.pass_rate is None:
            pass_rate = "n/a"
        else:
            pass_rate = f"{item.pass_rate} ({float(item.pass_rate) * 100:.2f}%)"
        p95 = "n/a" if item.duration_p95 is None else f"{item.duration_p95:.3f}"
        rows.append(
            f"| {rank} | {_md_cell(item.test_id)} | {item.classification} | {pass_rate} "
            f"| {item.failures} | {item.flips} | {len(item.outcomes)} | {p95} |"
        )
    return "\n".join(rows) + "\n"
