"""Classify JUnit test histories and render deterministic triage reports.

Supply one XML document per CI run, oldest first. A test's identity is
(classname, name), with the enclosing suite path used when classname is
missing. Missing and skipped results do not affect classification. A test
that never ran (only skipped or missing) has no triage row.

A newly regressed test failed for the first time on its latest execution,
after one or more passes. Other histories with both passes and failures
are flaky. A failure or error counts as a failure.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from fractions import Fraction
from html import escape
from typing import Literal

Outcome = Literal["pass", "fail", "skip"]
Classification = Literal["stable_pass", "stable_fail", "flaky", "newly_regressed"]

@dataclass(frozen=True)
class TestResult:
    classname: str
    name: str
    outcome: Outcome
    duration: float | None = None

@dataclass(frozen=True)
class TestSummary:
    classname: str
    name: str
    classification: Classification
    passes: int
    failures: int
    skipped: int
    duration_p95: float | None

    @property
    def pass_rate(self) -> Fraction:
        """Return the exact proportion of executed runs that passed."""
        return Fraction(self.passes, self.passes + self.failures)

class _NoDTDBuilder(ET.TreeBuilder):
    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        # The XML parser calls this when it opens the declaration, before
        # processing the internal subset. This also works for encoded bytes.
        raise ValueError("JUnit XML must not contain DOCTYPE or ENTITY declarations")

def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]

def _parse_testcase(element: ET.Element, suite_path: tuple[str, ...]) -> TestResult:
    name = element.get("name")
    if name is None or not name.strip():
        raise ValueError("JUnit testcase must have a non-empty name")
    classname = element.get("classname") or "/".join(suite_path)

    children = {_local_name(child.tag) for child in element}
    outcome: Outcome = "pass"
    if children.intersection(("failure", "error")):
        outcome = "fail"
    elif "skipped" in children:
        outcome = "skip"

    duration = None
    raw_time = element.get("time")
    if raw_time is not None:
        try:
            duration = float(raw_time)
        except ValueError as exc:
            raise ValueError(f"Invalid JUnit time for {name!r}: {raw_time!r}") from exc
        if not math.isfinite(duration) or duration < 0:
            raise ValueError(f"Invalid JUnit time for {name!r}: {raw_time!r}")
        if duration == 0:
            duration = 0.0
    return TestResult(classname, name, outcome, duration)

def parse_junit_xml(xml: str | bytes) -> tuple[TestResult, ...]:
    """Parse one report in document order, accepting testsuite or testsuites.

    Namespaced reports and nested suites are supported. Malformed XML, DTDs,
    and invalid testcase attributes raise ValueError.
    """
    try:
        root = ET.fromstring(xml, parser=ET.XMLParser(target=_NoDTDBuilder()))
    except ET.ParseError as exc:
        raise ValueError(f"Invalid JUnit XML: {exc}") from exc

    if _local_name(root.tag) not in {"testsuite", "testsuites"}:
        raise ValueError("JUnit XML root must be testsuite or testsuites")

    results = []
    pending: list[tuple[ET.Element, tuple[str, ...]]] = [(root, ())]
    while pending:
        element, suite_path = pending.pop()
        tag = _local_name(element.tag)
        if tag == "testcase":
            results.append(_parse_testcase(element, suite_path))
        elif tag in {"testsuite", "testsuites"}:
            suite_name = element.get("name")
            if tag == "testsuite" and suite_name:
                suite_path = (*suite_path, suite_name)
            pending.extend((child, suite_path) for child in reversed(element))
    return tuple(results)

_OUTCOME_PRIORITY = {"skip": 0, "pass": 1, "fail": 2}
_TRIAGE_PRIORITY = {"flaky": 0, "newly_regressed": 1, "stable_fail": 2, "stable_pass": 3}

def _run_result_key(result: TestResult) -> tuple[int, float]:
    return (
        _OUTCOME_PRIORITY[result.outcome],
        -1.0 if result.duration is None else result.duration,
    )

def _triage_key(row: TestSummary) -> tuple[int, int, str, str]:
    return (
        _TRIAGE_PRIORITY[row.classification],
        -row.failures,
        row.classname,
        row.name,
    )

def _p95(durations: list[float]) -> float | None:
    if not durations:
        return None
    # Nearest rank: ceil(0.95 * n), using integer arithmetic.
    rank = (95 * len(durations) + 99) // 100
    return sorted(durations)[rank - 1]

def classify_tests(runs: Iterable[Iterable[TestResult]]) -> tuple[TestSummary, ...]:
    """Classify parsed runs in chronological order and return ranked rows.

    Within a run, duplicate identities count once: fail beats pass beats
    skip, and the longest reported duration for the winning outcome is used.
    The p95 uses one duration per non-skipped run that reported a time.
    """
    histories: dict[tuple[str, str], list[TestResult]] = defaultdict(list)
    for run in runs:
        by_test: dict[tuple[str, str], TestResult] = {}
        for result in run:
            key = (result.classname, result.name)
            previous = by_test.get(key)
            if previous is None or _run_result_key(result) > _run_result_key(previous):
                by_test[key] = result
        for key, result in by_test.items():
            histories[key].append(result)

    rows = []
    for (classname, name), history in histories.items():
        executed = [result for result in history if result.outcome != "skip"]
        if not executed:
            continue
        passes = sum(result.outcome == "pass" for result in executed)
        failures = len(executed) - passes
        classification: Classification
        if failures == 0:
            classification = "stable_pass"
        elif passes == 0:
            classification = "stable_fail"
        elif failures == 1 and executed[-1].outcome == "fail":
            classification = "newly_regressed"
        else:
            classification = "flaky"
        rows.append(
            TestSummary(
                classname=classname,
                name=name,
                classification=classification,
                passes=passes,
                failures=failures,
                skipped=len(history) - len(executed),
                duration_p95=_p95(
                    [result.duration for result in executed if result.duration is not None]
                ),
            )
        )
    return tuple(sorted(rows, key=_triage_key))

def analyze_runs(reports: Iterable[str | bytes]) -> tuple[TestSummary, ...]:
    """Parse and classify XML reports supplied oldest first."""
    return classify_tests(parse_junit_xml(report) for report in reports)

def render_json(rows: Iterable[TestSummary]) -> str:
    """Render a ranked JSON array with numeric and exact rational pass rates."""
    records = []
    for row in sorted(rows, key=_triage_key):
        records.append(
            {**asdict(row), "pass_rate": float(row.pass_rate), "pass_rate_exact": str(row.pass_rate)}
        )
    return json.dumps(records, indent=2, sort_keys=True, allow_nan=False) + "\n"

def _markdown_cell(text: str) -> str:
    text = escape(" ".join(text.splitlines()), quote=False)
    return text.translate({ord(char): f"&#{ord(char)};" for char in "\\|`*_[]~"})

def render_markdown(rows: Iterable[TestSummary]) -> str:
    """Render a ranked Markdown table with an exact passed/executed column."""
    lines = [
        "| Class | Test | Classification | Passed/executed | Failures | Skips | p95 (s) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(rows, key=_triage_key):
        p95 = "—" if row.duration_p95 is None else str(row.duration_p95)
        lines.append(
            f"| {_markdown_cell(row.classname)} | {_markdown_cell(row.name)} "
            f"| {row.classification} | {row.passes}/{row.passes + row.failures} "
            f"| {row.failures} | {row.skipped} | {p95} |"
        )
    return "\n".join(lines) + "\n"
