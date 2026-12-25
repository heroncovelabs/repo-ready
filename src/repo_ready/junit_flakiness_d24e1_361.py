"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

:func:`parse_junit_run` turns one JUnit XML report into per-test results.
Documents containing ``<!DOCTYPE`` or ``<!ENTITY`` anywhere are rejected
before parsing (fail-closed, even inside comments or CDATA), so no entity is
ever defined or expanded; malformed XML and unexpected roots are rejected too.

:func:`classify_runs` aggregates the runs, oldest first, and classifies every
test that executed (passed or failed) at least once.  Skipped and absent runs
are ignored for classification, pass rates and durations:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures, i.e. a
  single pass-to-fail transition and the latest executed run failed;
- ``flaky``: any other mix of passes and failures.

Tests skipped (or absent) in every run are listed separately.  Pass rates are
exact :class:`fractions.Fraction` values and the duration p95 uses the
nearest-rank method, so it is always an observed duration.

:func:`render_json` and :func:`render_markdown` emit deterministic triage
reports ranked by flakiness (number of outcome flips), then failure count,
then test id.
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
ABSENT = "absent"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_SUITE_ROOTS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
# Within one run a repeated test keeps its worst outcome.
_STATUS_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", ABSENT: "-"}


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test in one run.

    ``duration`` is the ``time`` attribute in seconds, or ``None`` if absent.
    """

    test_id: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcome of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    duration_p95: float | None

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passes + self.failures


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classifications plus the tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, test_id: str) -> float | None:
    """Parse a ``time`` attribute, rejecting negative or non-finite values."""
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw.replace(",", ""))
    except ValueError:
        raise ValueError(f"invalid time for test {test_id!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid time for test {test_id!r}")
    return value


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(test_id, status, _parse_duration(testcase.get("time"), test_id))


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into results sorted by test id.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is counted and namespaces are ignored.  A test repeated in
    the same report keeps its worst outcome (failed over passed over skipped)
    and its longest duration.  Empty suites yield an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: on DOCTYPE/ENTITY declarations, malformed XML, an
            unexpected root element or an invalid ``time`` attribute.  The
            message never includes document content.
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
    if _local_name(root.tag) not in _SUITE_ROOTS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    merged: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        result = _case_result(element)
        previous = merged.get(result.test_id)
        if previous is not None:
            status = max(previous.status, result.status, key=_STATUS_SEVERITY.__getitem__)
            durations = [d for d in (previous.duration, result.duration) if d is not None]
            result = CaseResult(result.test_id, status, max(durations, default=None))
        merged[result.test_id] = result
    return tuple(merged[test_id] for test_id in sorted(merged))


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` for no durations."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) in integer math
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a non-empty sequence of passed/failed outcomes in run order."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked report."""
    histories: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for index, run in enumerate(runs):
        for result in run:
            history = histories.setdefault(result.test_id, [ABSENT] * len(runs))
            history[index] = result.status
            if result.status != SKIPPED and result.duration is not None:
                durations.setdefault(result.test_id, []).append(result.duration)

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for test_id, history in histories.items():
        executed = [status for status in history if status in (PASSED, FAILED)]
        if not executed:
            skipped_only.append(test_id)
            continue
        passes = executed.count(PASSED)
        tests.append(
            TestFlakiness(
                test_id=test_id,
                classification=_classify(executed),
                history=tuple(history),
                passes=passes,
                failures=len(executed) - passes,
                skips=history.count(SKIPPED),
                flips=sum(1 for a, b in zip(executed, executed[1:]) if a != b),
                pass_rate=Fraction(passes, len(executed)),
                duration_p95=_p95(durations.get(test_id, ())),
            )
        )
    tests.sort(key=lambda t: (-t.flips, -t.failures, t.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(sorted(skipped_only)))


def analyze_junit_runs(xml_runs: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest first) and classify their tests."""
    return classify_runs([parse_junit_run(xml_text) for xml_text in xml_runs])


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-ready mapping; pass rates are exact ``"p/q"`` strings."""
    return {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "classification": t.classification,
                "duration_p95": t.duration_p95,
                "executed": t.executed,
                "failures": t.failures,
                "flips": t.flips,
                "history": list(t.history),
                "pass_rate": str(t.pass_rate),
                "passes": t.passes,
                "rank": rank,
                "skips": t.skips,
                "test_id": t.test_id,
            }
            for rank, t in enumerate(report.tests, start=1)
        ],
    }


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    """Escape text for a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, t in enumerate(report.tests, start=1):
        p95 = "n/a" if t.duration_p95 is None else f"{t.duration_p95:.3f}"
        history = "".join(_HISTORY_SYMBOLS[status] for status in t.history)
        lines.append(
            f"| {rank} | {_md_cell(t.test_id)} | {t.classification} "
            f"| {float(t.pass_rate):.2%} ({t.passes}/{t.executed}) | {t.failures} "
            f"| {t.flips} | {p95} | `{history}` |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | | | | | | |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- {_md_cell(test_id)}" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"
