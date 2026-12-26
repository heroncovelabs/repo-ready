"""Parse ordered JUnit reports and rank tests for triage.

Use ``analyze_runs`` with one XML document per CI run, oldest first. A
testsuites document can contain multiple suites from the same run. Use
``parse_junit_xml`` and ``classify_tests`` separately to combine shards from
the same run before classification.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

Outcome = Literal["passed", "failed", "skipped"]
Classification = Literal["stable_pass", "stable_fail", "flaky", "newly_regressed"]

@dataclass(frozen=True)
class TestResult:
    """One testcase observation. Duration is in seconds, if valid."""

    classname: str
    name: str
    outcome: Outcome
    duration: float | None = None

@dataclass(frozen=True)
class TestSummary:
    """Statistics for a test with at least one non-skipped observation."""

    classname: str
    name: str
    classification: Classification
    passes: int
    failures: int
    skips: int
    duration_p95: float | None

    @property
    def pass_rate(self) -> Fraction:
        """Exact fraction of executed runs that passed."""
        return Fraction(self.passes, self.passes + self.failures)

class _NoDTDTreeBuilder(ET.TreeBuilder):
    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise ET.ParseError("DOCTYPE and ENTITY declarations are not allowed")

def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]

def _duration(raw: str | None) -> float | None:
    if raw is None:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return seconds if seconds else 0.0

def parse_junit_xml(xml: str | bytes) -> tuple[TestResult, ...]:
    """Parse a testsuite or testsuites document in document order.

    Reject DTDs at the parser level, before processing their entity
    declarations. Invalid XML and unexpected root tags raise ParseError.
    The nearest named suite is used when a testcase has no classname.
    """
    parser = ET.XMLParser(target=_NoDTDTreeBuilder())
    root = ET.fromstring(xml, parser=parser)
    if _local_name(root.tag) not in {"testsuite", "testsuites"}:
        raise ET.ParseError("expected a JUnit testsuite or testsuites root")

    results: list[TestResult] = []
    pending = [(root, "")]
    while pending:
        element, suite = pending.pop()
        kind = _local_name(element.tag)
        if kind == "testcase":
            name = element.get("name")
            if not name:
                raise ET.ParseError("JUnit testcase is missing a name")
            markers = {_local_name(child.tag) for child in element}
            outcome: Outcome
            if markers & {"failure", "error"}:
                outcome = "failed"
            elif "skipped" in markers:
                outcome = "skipped"
            else:
                outcome = "passed"
            results.append(
                TestResult(
                    element.get("classname") or suite,
                    name,
                    outcome,
                    _duration(element.get("time")),
                )
            )
        elif kind in {"testsuite", "testsuites"}:
            if kind == "testsuite":
                suite = element.get("name") or suite
            pending.extend((child, suite) for child in reversed(element))
    return tuple(results)

_OUTCOME_PRIORITY = {"skipped": 0, "passed": 1, "failed": 2}

def _rank(summary: TestSummary) -> tuple[bool, int, str, str]:
    return (
        summary.classification != "flaky",
        -summary.failures,
        summary.classname,
        summary.name,
    )

def _p95(durations: list[float]) -> float | None:
    if not durations:
        return None
    # Nearest-rank p95: ceil(0.95 * n), converted to a zero-based index.
    return sorted(durations)[(95 * len(durations) + 99) // 100 - 1]

def classify_tests(runs: Iterable[Iterable[TestResult]]) -> tuple[TestSummary, ...]:
    """Summarize runs supplied oldest to newest.

    A mixed history is newly regressed if its last executed result is a
    failure and all earlier executions passed. Other mixed histories are
    flaky. Missing and skipped runs do not interrupt execution history, and
    skip-only tests are omitted because they have no classifiable history.

    Duplicate identities in a single run count once: failure beats pass,
    which beats skip. For the winning outcome, take the longest recorded
    duration. The p95 uses one duration per executed run when available.
    """
    histories: dict[tuple[str, str], list[TestResult]] = defaultdict(list)
    for run in runs:
        by_test: dict[tuple[str, str], TestResult] = {}
        for result in run:
            key = (result.classname, result.name)
            previous = by_test.get(key)
            if previous is None or _observation_rank(result) > _observation_rank(previous):
                by_test[key] = result
        for key, result in by_test.items():
            histories[key].append(result)

    summaries: list[TestSummary] = []
    for (classname, name), history in histories.items():
        executed = [result for result in history if result.outcome != "skipped"]
        if not executed:
            continue
        passes = sum(result.outcome == "passed" for result in executed)
        failures = len(executed) - passes
        classification: Classification
        if failures == 0:
            classification = "stable_pass"
        elif passes == 0:
            classification = "stable_fail"
        elif failures == 1 and executed[-1].outcome == "failed":
            classification = "newly_regressed"
        else:
            classification = "flaky"
        summaries.append(
            TestSummary(
                classname=classname,
                name=name,
                classification=classification,
                passes=passes,
                failures=failures,
                skips=len(history) - len(executed),
                duration_p95=_p95(
                    [result.duration for result in executed if result.duration is not None]
                ),
            )
        )
    return tuple(sorted(summaries, key=_rank))

def _observation_rank(result: TestResult) -> tuple[int, float]:
    duration = result.duration if result.duration is not None else -1.0
    return _OUTCOME_PRIORITY[result.outcome], duration

def analyze_runs(xml_runs: Iterable[str | bytes]) -> tuple[TestSummary, ...]:
    """Parse and classify one JUnit document per run, oldest first."""
    return classify_tests(parse_junit_xml(xml) for xml in xml_runs)

def render_json(summaries: Iterable[TestSummary]) -> str:
    """Render ranked rows, including a lossless fraction for each pass rate."""
    rows = [
        {
            "classname": summary.classname,
            "name": summary.name,
            "classification": summary.classification,
            "passes": summary.passes,
            "failures": summary.failures,
            "skips": summary.skips,
            "pass_rate": float(summary.pass_rate),
            "pass_rate_exact": str(summary.pass_rate),
            "duration_p95": summary.duration_p95,
        }
        for summary in sorted(summaries, key=_rank)
    ]
    return json.dumps(rows, indent=2, sort_keys=True, allow_nan=False) + "\n"

def _markdown_cell(text: str) -> str:
    return "".join(
        " " if char in "\r\n\t" else f"&#{ord(char)};" if char in r"\|`*_[]<>&~!" else char
        for char in text
    )

def render_markdown(summaries: Iterable[TestSummary]) -> str:
    """Render the same ranked rows as a Markdown triage table."""
    lines = [
        "| Class | Test | Classification | Passes | Failures | Skips | Pass rate | p95 (s) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in sorted(summaries, key=_rank):
        duration = "—" if summary.duration_p95 is None else str(summary.duration_p95)
        lines.append(
            f"| {_markdown_cell(summary.classname)} | {_markdown_cell(summary.name)} "
            f"| {summary.classification} | {summary.passes} | {summary.failures} "
            f"| {summary.skips} | {summary.pass_rate} | {duration} |"
        )
    return "\n".join(lines) + "\n"
