"""Classify JUnit test outcomes across CI runs supplied oldest first.

Use ``analyze_runs`` with XML documents, or run this module with report paths.
Each document represents one CI run, even if it contains multiple suites.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal

Outcome = Literal["pass", "fail", "skip"]
Classification = Literal["stable_pass", "stable_fail", "flaky", "newly_regressed"]

class JUnitParseError(ValueError):
    """The input is malformed, unsafe, or not a supported JUnit report."""

class _NoDoctypeBuilder(ET.TreeBuilder):
    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        # Reject at the declaration, before the parser reads the internal subset.
        raise JUnitParseError("DOCTYPE and entity declarations are not allowed")

@dataclass(frozen=True)
class TestObservation:
    """One testcase element from a JUnit report."""

    classname: str
    name: str
    outcome: Outcome
    duration: float | None = None

@dataclass(frozen=True)
class TestSummary:
    """Decisive outcome counts, skip count, and measured p95 in seconds."""

    classname: str
    name: str
    classification: Classification
    passes: int
    failures: int
    skips: int
    duration_p95: float | None

    @property
    def pass_rate(self) -> Fraction:
        """The exact ratio of passing runs to executed runs."""
        return Fraction(self.passes, self.passes + self.failures)

def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]

def _parse_case(case: ET.Element, suite_name: str) -> TestObservation:
    name = case.get("name")
    if name is None or not name.strip():
        raise JUnitParseError("testcase requires a nonblank name")

    classname = case.get("classname") or suite_name
    markers = {_local_name(child.tag) for child in case}
    outcome: Outcome
    if markers.intersection(("error", "failure")):
        outcome = "fail"
    elif "skipped" in markers:
        outcome = "skip"
    else:
        outcome = "pass"

    time = case.get("time")
    duration = None
    if time is not None:
        try:
            duration = float(time)
        except ValueError as exc:
            raise JUnitParseError(f"invalid testcase time for {name!r}: {time!r}") from exc
        if not math.isfinite(duration) or duration < 0:
            raise JUnitParseError(f"invalid testcase time for {name!r}: {time!r}")
        if duration == 0:
            duration = 0.0
    return TestObservation(classname, name, outcome, duration)

def parse_junit_xml(xml: str | bytes) -> list[TestObservation]:
    """Parse a testsuite or testsuites document, including nested suites.

    A missing classname falls back to the nearest named suite. A missing
    duration is unknown, not zero. DTDs are prohibited regardless of encoding;
    ordinary XML character references and predefined entities are allowed.
    """
    try:
        root = ET.fromstring(xml, parser=ET.XMLParser(target=_NoDoctypeBuilder()))
    except (ET.ParseError, LookupError, ValueError) as exc:
        if isinstance(exc, JUnitParseError):
            raise
        raise JUnitParseError(f"invalid JUnit XML: {exc}") from exc

    suite_tags = {"testsuite", "testsuites"}
    if _local_name(root.tag) not in suite_tags:
        raise JUnitParseError("expected a testsuite or testsuites root")

    cases = []
    pending = [(root, "")]
    while pending:
        element, suite_name = pending.pop()
        tag = _local_name(element.tag)
        if tag == "testcase":
            cases.append(_parse_case(element, suite_name))
        elif tag in suite_tags:
            suite_name = element.get("name") or suite_name
            pending.extend((child, suite_name) for child in reversed(element))
    return cases

_OUTCOME_PRIORITY = {"skip": 0, "pass": 1, "fail": 2}

def _rank(row: TestSummary) -> tuple[bool, int, str, str]:
    return (row.classification != "flaky", -row.failures, row.classname, row.name)

def classify_tests(runs: Iterable[Iterable[TestObservation]]) -> list[TestSummary]:
    """Aggregate parsed runs supplied oldest first and return triage-ranked rows.

    An identity is the (classname, name) pair. Duplicate observations in one
    run count once: fail wins over pass, which wins over skip, and the run's
    duration is the maximum measured duration among its executed observations.

    Missing and skipped runs do not affect transitions or pass rates. Tests
    without any executed outcomes are omitted. The latest pass-to-fail
    transition takes precedence over flaky; other mixed histories are flaky.
    Duration p95 uses nearest rank over measured, executed runs only.
    """
    histories: dict[tuple[str, str], list[tuple[Outcome, float | None]]] = defaultdict(list)
    for run in runs:
        per_run: dict[tuple[str, str], tuple[Outcome, float | None]] = {}
        for case in run:
            key = (case.classname, case.name)
            outcome, duration = per_run.get(key, ("skip", None))
            if _OUTCOME_PRIORITY[case.outcome] > _OUTCOME_PRIORITY[outcome]:
                outcome = case.outcome
            if case.outcome != "skip" and case.duration is not None:
                if duration is None or case.duration > duration:
                    duration = case.duration
            per_run[key] = outcome, duration
        for key, observation in per_run.items():
            histories[key].append(observation)

    rows = []
    for (classname, name), history in histories.items():
        outcomes = [outcome for outcome, _ in history if outcome != "skip"]
        if not outcomes:
            continue
        passes = outcomes.count("pass")
        failures = len(outcomes) - passes
        classification: Classification
        if failures == 0:
            classification = "stable_pass"
        elif passes == 0:
            classification = "stable_fail"
        elif outcomes[-2:] == ["pass", "fail"]:
            classification = "newly_regressed"
        else:
            classification = "flaky"

        durations = sorted(
            duration
            for outcome, duration in history
            if outcome != "skip" and duration is not None
        )
        p95 = durations[(95 * len(durations) + 99) // 100 - 1] if durations else None
        rows.append(
            TestSummary(
                classname, name, classification, passes, failures,
                len(history) - len(outcomes), p95,
            )
        )
    return sorted(rows, key=_rank)

def analyze_runs(reports: Iterable[str | bytes]) -> list[TestSummary]:
    """Parse and classify an iterable of ordered JUnit XML documents."""
    return classify_tests(parse_junit_xml(report) for report in reports)

def render_json(rows: Iterable[TestSummary]) -> str:
    """Render ranked rows with sorted keys and an exact pass-rate fraction.

    ``pass_rate`` is a JSON number for convenience; ``pass_rate_exact`` is
    the fraction as a string so repeating rates can be recovered losslessly.
    """
    records = [
        {
            "classname": row.classname,
            "name": row.name,
            "classification": row.classification,
            "passes": row.passes,
            "failures": row.failures,
            "skips": row.skips,
            "pass_rate": float(row.pass_rate),
            "pass_rate_exact": str(row.pass_rate),
            "duration_p95": row.duration_p95,
        }
        for row in sorted(rows, key=_rank)
    ]
    return json.dumps(records, indent=2, sort_keys=True, allow_nan=False) + "\n"

def _markdown_cell(text: str) -> str:
    # Character references keep names literal without introducing table
    # delimiters, raw HTML, links, or other Markdown syntax.
    return re.sub(
        r"[&<>\\|`*_~\[\]!]",
        lambda match: f"&#{ord(match[0])};",
        " ".join(text.splitlines()),
    )

def render_markdown(rows: Iterable[TestSummary]) -> str:
    """Render a triage table, ranked by flaky status, failures, and identity."""
    lines = [
        "| Class | Test | Classification | Passes | Failures | Skips | Pass rate | p95 (s) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(rows, key=_rank):
        duration = "—" if row.duration_p95 is None else str(row.duration_p95)
        rate = f"{row.passes}/{row.passes + row.failures}"
        lines.append(
            f"| {_markdown_cell(row.classname)} | {_markdown_cell(row.name)} "
            f"| {row.classification} | {row.passes} | {row.failures} | {row.skips} "
            f"| {rate} | {duration} |"
        )
    return "\n".join(lines) + "\n"

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", help="JUnit reports, oldest first")
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    args = parser.parse_args(argv)

    def read_runs() -> Iterable[list[TestObservation]]:
        for report in args.reports:
            try:
                yield parse_junit_xml(report.read_bytes())
            except (OSError, JUnitParseError) as exc:
                parser.error(f"{report}: {exc}")

    rows = classify_tests(read_runs())
    renderer = render_json if args.format == "json" else render_markdown
    print(renderer(rows), end="")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
