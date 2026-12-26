"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before it
reaches the parser, so entities are never defined or expanded.

Outcomes are aggregated per test identifier (``classname.name``) across the
runs, given oldest first.  Skipped runs, and runs in which a test is absent,
carry no pass/fail evidence and are ignored when classifying.  Over the
remaining *executed* runs a test is:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures up to
  the latest executed run (a single pass -> fail transition);
* ``flaky`` -- any other mix of passes and failures;
* ``skipped`` -- never executed, so there is nothing to classify.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method, so it is always an observed duration.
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
NEVER_RUN = "skipped"

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# Worst outcome wins when a test id appears more than once in one run.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    test_id: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated cross-run verdict for one test."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: tuple[str | None, ...]
    passes: int
    failures: int
    skips: int
    transitions: int
    pass_rate: Fraction | None
    flakiness: Fraction
    duration_p95: float | None

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passes + self.failures

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view; fractions become ``"n/d"``."""
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "history": "".join(_HISTORY_SYMBOLS[s] for s in self.history),
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "executed": self.executed,
            "transitions": self.transitions,
            "pass_rate": _fraction_text(self.pass_rate),
            "flakiness": _fraction_text(self.flakiness),
            "duration_p95": self.duration_p95,
        }


def _fraction_text(value: Fraction | None) -> str | None:
    if value is None:
        return None
    return f"{value.numerator}/{value.denominator}"


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, test_id: str) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid time attribute for test {test_id!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid time attribute for test {test_id!r}")
    return value


def _case_result(testcase: ET.Element) -> CaseResult:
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
    return CaseResult(test_id, status, _parse_duration(testcase.get("time"), test_id))


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case results, in report order.

    The root must be ``<testsuites>`` or ``<testsuite>``; nested suites are
    walked recursively and namespaces ignored.  A case with a ``<failure>`` or
    ``<error>`` child failed, one with ``<skipped>`` was skipped, and any other
    case passed.  An empty suite yields an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has an unexpected root, or carries an invalid
            ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECL_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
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


def _merge_run(cases: Iterable[CaseResult]) -> dict[str, CaseResult]:
    """Collapse duplicate test ids in one run: worst status, summed duration."""
    merged: dict[str, CaseResult] = {}
    for case in cases:
        previous = merged.get(case.test_id)
        if previous is None:
            merged[case.test_id] = case
            continue
        status = max(previous.status, case.status, key=_SEVERITY.__getitem__)
        durations = [d for d in (previous.duration, case.duration) if d is not None]
        merged[case.test_id] = CaseResult(
            case.test_id, status, sum(durations) if durations else None
        )
    return merged


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile."""
    if not durations:
        return None
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    if not executed:
        return NEVER_RUN
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _triage_key(report: TestFlakiness) -> tuple[Fraction, int, str]:
    return (-report.flakiness, -report.failures, report.test_id)


def classify_runs(runs: Sequence[Iterable[CaseResult]]) -> tuple[TestFlakiness, ...]:
    """Aggregate ordered runs (oldest first) into per-test verdicts.

    The result is ranked for triage: highest flakiness (transitions between
    pass and fail per possible transition) first, then most failures, then
    test id.
    """
    merged_runs = [_merge_run(run) for run in runs]
    test_ids = sorted({test_id for run in merged_runs for test_id in run})

    reports = []
    for test_id in test_ids:
        results = [run.get(test_id) for run in merged_runs]
        history = tuple(r.status if r is not None else None for r in results)
        executed = [s for s in history if s in (PASSED, FAILED)]
        passes = executed.count(PASSED)
        transitions = sum(a != b for a, b in zip(executed, executed[1:]))
        durations = [
            r.duration
            for r in results
            if r is not None and r.status != SKIPPED and r.duration is not None
        ]
        reports.append(
            TestFlakiness(
                test_id=test_id,
                classification=_classify(executed),
                history=history,
                passes=passes,
                failures=len(executed) - passes,
                skips=history.count(SKIPPED),
                transitions=transitions,
                pass_rate=Fraction(passes, len(executed)) if executed else None,
                flakiness=Fraction(transitions, max(len(executed) - 1, 1)),
                duration_p95=_p95(durations),
            )
        )
    return tuple(sorted(reports, key=_triage_key))


def analyze_junit_runs(xml_texts: Sequence[str]) -> tuple[TestFlakiness, ...]:
    """Parse JUnit XML reports of ordered runs (oldest first) and classify."""
    return classify_runs([parse_junit_xml(text) for text in xml_texts])


def render_json(reports: Iterable[TestFlakiness]) -> str:
    """Render verdicts as deterministic JSON, preserving triage order."""
    payload = {"tests": [report.to_dict() for report in reports]}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def render_markdown(reports: Iterable[TestFlakiness]) -> str:
    """Render verdicts as a Markdown triage table, preserving triage order."""
    lines = [
        "| Rank | Test | Classification | History | Pass rate | Failures "
        "| Flakiness | p95 (s) |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, report in enumerate(reports, start=1):
        data = report.to_dict()
        pass_rate = (
            f"{data['pass_rate']} ({float(report.pass_rate):.2%})"
            if report.pass_rate is not None
            else "n/a"
        )
        p95 = f"{report.duration_p95:.3f}" if report.duration_p95 is not None else "n/a"
        lines.append(
            f"| {rank} | {_md_cell(report.test_id)} | {report.classification} "
            f"| `{data['history']}` | {pass_rate} | {report.failures} "
            f"| {data['flakiness']} | {p95} |"
        )
    return "\n".join(lines) + "\n"
