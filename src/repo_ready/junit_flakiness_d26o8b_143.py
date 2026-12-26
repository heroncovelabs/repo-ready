"""Classify JUnit test histories and render deterministic triage reports.

Each input document is one CI run. Supply runs oldest first, including empty
runs if present. Missing and skipped results are not treated as passes or
failures. Run this module directly to report on a sequence of XML files.
"""

from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal

Outcome = Literal["pass", "fail", "skip"]
Classification = Literal["stable_pass", "stable_fail", "flaky", "newly_regressed"]
TestKey = tuple[str, str]

@dataclass(frozen=True)
class TestResult:
    """One test case. Durations are in seconds; None means not reported."""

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
    def pass_rate_exact(self) -> Fraction:
        """Passes divided by the number of runs with an executed result."""
        return Fraction(self.passes, self.passes + self.failures)

    @property
    def pass_rate(self) -> float:
        return float(self.pass_rate_exact)

class _NoDoctypeBuilder(ET.TreeBuilder):
    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        # Reject the declaration itself, even if it has no entity references.
        # Entity declarations are only legal inside a DTD.
        raise ValueError("JUnit XML must not contain a DOCTYPE or ENTITY declaration")

def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]

def _parse_duration(raw: str | None) -> float | None:
    if raw is None:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None

def parse_junit_xml(xml: str | bytes) -> list[TestResult]:
    """Parse one JUnit document, accepting testsuite and testsuites roots.

    Malformed XML, prohibited declarations, and unsupported roots raise
    ValueError. Invalid durations are treated as missing. A testcase without
    a classname uses the enclosing suite name, if any.
    """
    parser = ET.XMLParser(target=_NoDoctypeBuilder())
    try:
        root = ET.fromstring(xml, parser=parser)
    except (ET.ParseError, LookupError, ValueError) as exc:
        raise ValueError(f"Invalid JUnit XML: {exc}") from exc

    if _local_name(root.tag) not in {"testsuite", "testsuites"}:
        raise ValueError("Expected a JUnit testsuite or testsuites root")

    results: list[TestResult] = []
    stack = [(root, "")]
    while stack:
        node, suite_name = stack.pop()
        if _local_name(node.tag) == "testsuite":
            suite_name = node.get("name") or suite_name
        for child in node:
            tag = _local_name(child.tag)
            if tag != "testcase":
                continue
            name = child.get("name")
            if not name:
                raise ValueError("JUnit testcase is missing its name")
            markers = {_local_name(marker.tag) for marker in child}
            outcome: Outcome = "pass"
            if markers & {"failure", "error"}:
                outcome = "fail"
            elif "skipped" in markers:
                outcome = "skip"
            results.append(
                TestResult(
                    child.get("classname") or suite_name,
                    name,
                    outcome,
                    _parse_duration(child.get("time")),
                )
            )
        for child in reversed(node):
            if _local_name(child.tag) in {"testsuite", "testsuites"}:
                stack.append((child, suite_name))
    return results

_SEVERITY: dict[Outcome, int] = {"skip": 0, "pass": 1, "fail": 2}

@dataclass
class _RunResult:
    outcome: Outcome
    duration: float | None = None

    def record(self, result: TestResult) -> None:
        if _SEVERITY[result.outcome] > _SEVERITY[self.outcome]:
            self.outcome = result.outcome
        if result.outcome != "skip" and result.duration is not None:
            if self.duration is None or result.duration > self.duration:
                self.duration = result.duration

@dataclass
class _History:
    passes: int = 0
    failures: int = 0
    skipped: int = 0
    last_executed: Outcome | None = None

def _rank(summary: TestSummary) -> tuple[bool, int, str, str]:
    return (
        summary.classification != "flaky",
        -summary.failures,
        summary.classname,
        summary.name,
    )

def classify_runs(runs: Iterable[Iterable[TestResult]]) -> list[TestSummary]:
    """Aggregate parsed runs, oldest first, and return ranked summaries.

    Repeated cases in one run contribute one outcome: fail beats pass, which
    beats skip. Use the longest reported executed duration for that run.
    Omit tests with no executed results. A test is newly regressed if its
    latest executed outcome is its first failure after one or more passes.
    Other mixed histories are flaky. Compute p95 by nearest rank over the
    reported executed durations, with one sample per run.
    """
    histories: dict[TestKey, _History] = {}
    durations: dict[TestKey, list[float]] = {}
    for run in runs:
        combined: dict[TestKey, _RunResult] = {}
        for case in run:
            key = (case.classname, case.name)
            combined.setdefault(key, _RunResult(case.outcome)).record(case)
        for key, observation in combined.items():
            history = histories.setdefault(key, _History())
            if observation.outcome == "skip":
                history.skipped += 1
                continue
            if observation.outcome == "pass":
                history.passes += 1
            else:
                history.failures += 1
            history.last_executed = observation.outcome
            if observation.duration is not None:
                durations.setdefault(key, []).append(observation.duration)

    summaries: list[TestSummary] = []
    for (classname, name), history in histories.items():
        if not (history.passes or history.failures):
            continue
        classification: Classification
        if not history.failures:
            classification = "stable_pass"
        elif not history.passes:
            classification = "stable_fail"
        elif history.failures == 1 and history.last_executed == "fail":
            classification = "newly_regressed"
        else:
            classification = "flaky"

        samples = sorted(durations.get((classname, name), ()))
        p95 = samples[(95 * len(samples) + 99) // 100 - 1] if samples else None
        summaries.append(
            TestSummary(
                classname, name, classification, history.passes,
                history.failures, history.skipped, p95,
            )
        )
    return sorted(summaries, key=_rank)

def analyze_runs(xml_runs: Iterable[str | bytes]) -> list[TestSummary]:
    """Parse and classify an iterable of JUnit XML documents."""
    return classify_runs(parse_junit_xml(xml) for xml in xml_runs)

def render_json(summaries: Iterable[TestSummary]) -> str:
    """Render ranked rows with sorted keys and both forms of the pass rate."""
    rows = [
        {
            **asdict(summary),
            "pass_rate": summary.pass_rate,
            "pass_rate_exact": str(summary.pass_rate_exact),
        }
        for summary in sorted(summaries, key=_rank)
    ]
    return json.dumps(rows, sort_keys=True, indent=2, allow_nan=False) + "\n"

def _markdown_cell(value: str) -> str:
    # Escape table delimiters and inline Markdown/HTML syntax in test IDs.
    punctuation = frozenset(r"\|`*_~<>&[]!$()")
    return "".join(
        f"&#{ord(char)};" if char in punctuation else char
        for char in " ".join(value.splitlines())
    )

def render_markdown(summaries: Iterable[TestSummary]) -> str:
    """Render a ranked Markdown table with exact pass fractions."""
    lines = [
        "| Class | Test | Classification | Passes | Failures | Skips | Pass rate | p95 (s) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in sorted(summaries, key=_rank):
        p95 = "—" if summary.duration_p95 is None else str(summary.duration_p95)
        lines.append(
            f"| {_markdown_cell(summary.classname)} | {_markdown_cell(summary.name)} "
            f"| {summary.classification} | {summary.passes} | {summary.failures} "
            f"| {summary.skipped} | {summary.pass_rate_exact} | {p95} |"
        )
    return "\n".join(lines) + "\n"

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("runs", nargs="+", type=Path, help="JUnit XML files, oldest first")
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    args = parser.parse_args(argv)

    def read_runs() -> Iterable[list[TestResult]]:
        for path in args.runs:
            try:
                yield parse_junit_xml(path.read_bytes())
            except (OSError, ValueError) as exc:
                parser.error(f"{path}: {exc}")

    summaries = classify_runs(read_runs())
    render = render_json if args.format == "json" else render_markdown
    print(render(summaries), end="")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
