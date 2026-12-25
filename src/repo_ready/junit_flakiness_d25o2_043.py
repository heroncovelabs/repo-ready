"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any document that
mentions ``<!DOCTYPE`` or ``<!ENTITY`` is rejected before parsing, so no
entity is ever defined or expanded; undefined entity references make the
parser fail, which is also reported as an error.

Runs are given oldest first.  For every test the executed (non-skipped)
outcomes are read in run order and the test is classified as:

* ``stable_pass``: every executed outcome passed;
* ``stable_fail``: every executed outcome failed;
* ``newly_regressed``: one or more passes followed only by failures, i.e. the
  test broke once and has stayed broken;
* ``flaky``: any other mix of passes and failures;
* ``skipped``: the test never executed, so there is no signal to classify.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method, so results never depend on float rounding.
Reports are ranked by flip rate (status changes between consecutive executed
runs), then failure count, then test identifier.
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
NEVER_RUN = "skipped"

_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
_FORBIDDEN_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_STATUS_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    test_id: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction | None
    flip_rate: Fraction
    duration_p95: float | None
    outcomes: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view of this record."""
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "flips": self.flips,
            "pass_rate": _fraction_text(self.pass_rate),
            "flip_rate": _fraction_text(self.flip_rate),
            "duration_p95": self.duration_p95,
            "outcomes": list(self.outcomes),
        }


def _fraction_text(value: Fraction | None) -> str | None:
    """Render a fraction exactly as ``"numerator/denominator"``."""
    if value is None:
        return None
    return f"{value.numerator}/{value.denominator}"


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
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

    raw_time = (testcase.get("time") or "0").strip()
    try:
        duration = float(raw_time)
    except ValueError:
        raise ValueError(f"invalid time attribute for test {test_id!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid time attribute for test {test_id!r}")
    return CaseResult(test_id=test_id, status=status, duration=duration)


def parse_junit_run(xml_text: str) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into results keyed by test identifier.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected.  When a test appears more than once in the
    same report the most severe outcome wins (failed over passed over skipped)
    and the longest duration is kept.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has an unexpected root, or has a bad ``time``.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_RE.search(xml_text):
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
        case = _case_result(element)
        previous = results.get(case.test_id)
        if previous is not None:
            status = max(previous.status, case.status, key=_STATUS_SEVERITY.__getitem__)
            case = CaseResult(case.test_id, status, max(previous.duration, case.duration))
        results[case.test_id] = case
    return results


def _p95(durations: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile, or ``None`` when empty."""
    if not durations:
        return None
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a test from its executed outcomes in run order."""
    if not executed:
        return NEVER_RUN
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(status == FAILED for status in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(test_id: str, results: Sequence[CaseResult]) -> TestFlakiness:
    """Aggregate one test's results, given in run order."""
    executed = [result.status for result in results if result.status != SKIPPED]
    passes = executed.count(PASSED)
    failures = executed.count(FAILED)
    flips = sum(1 for before, after in zip(executed, executed[1:]) if before != after)
    return TestFlakiness(
        test_id=test_id,
        classification=_classify(executed),
        passes=passes,
        failures=failures,
        skips=len(results) - len(executed),
        flips=flips,
        pass_rate=Fraction(passes, len(executed)) if executed else None,
        flip_rate=Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0),
        duration_p95=_p95(
            [result.duration for result in results if result.status != SKIPPED]
        ),
        outcomes=tuple(result.status for result in results),
    )


def classify_runs(runs: Sequence[dict[str, CaseResult]]) -> list[TestFlakiness]:
    """Aggregate parsed runs (oldest first) into ranked flakiness records.

    A test missing from a run is simply not counted for that run.  Records are
    ordered by flip rate, then failure count (both descending), then test id.
    """
    history: dict[str, list[CaseResult]] = {}
    for run in runs:
        for test_id, result in run.items():
            history.setdefault(test_id, []).append(result)
    records = [_aggregate(test_id, results) for test_id, results in history.items()]
    return sorted(records, key=lambda r: (-r.flip_rate, -r.failures, r.test_id))


def analyze_reports(reports: Sequence[str]) -> list[TestFlakiness]:
    """Parse JUnit XML reports of ordered runs (oldest first) and classify them."""
    return classify_runs([parse_junit_run(report) for report in reports])


def render_json(records: Sequence[TestFlakiness]) -> str:
    """Render ranked records as deterministic, key-sorted JSON."""
    payload = {"tests": [record.to_dict() for record in records]}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    """Escape characters that would break a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(records: Sequence[TestFlakiness]) -> str:
    """Render ranked records as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Passes | Failures | Skips"
        " | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, record in enumerate(records, start=1):
        pass_rate = _fraction_text(record.pass_rate) or "n/a"
        p95 = "n/a" if record.duration_p95 is None else f"{record.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_markdown_cell(record.test_id)} | {record.classification}"
            f" | {pass_rate} | {record.passes} | {record.failures} | {record.skips}"
            f" | {record.flips} | {p95} |"
        )
    return "\n".join(lines) + "\n"
