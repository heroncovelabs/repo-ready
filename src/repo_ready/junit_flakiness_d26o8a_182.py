"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` turns one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>``) into per-test outcomes using the stdlib ElementTree parser.
Documents containing a DOCTYPE or ENTITY declaration are rejected before
parsing, so entity-expansion payloads never reach the parser.

``classify_runs`` aggregates outcomes across CI runs ordered oldest first.
Skipped runs, and runs where a test is absent, are ignored. Each test with at
least one executed run gets one classification:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

Tests that were never executed are listed separately as skipped-only.
Pass rates are exact fractions and the duration p95 uses the nearest-rank
method. Entries are ranked by outcome flips, then failure count, then test id,
and ``render_json`` / ``render_markdown`` produce byte-stable output.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FORBIDDEN_DECLARATION = re.compile(rb"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit document is malformed or unsafe to parse."""


class _NoDoctypeTreeBuilder(ET.TreeBuilder):
    """Backstop for encodings (e.g. UTF-16) that hide DOCTYPE from the byte scan."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")


@dataclass(frozen=True)
class CaseResult:
    outcome: str
    duration: float


@dataclass(frozen=True)
class FlakinessEntry:
    test_id: str
    classification: str
    executed: int
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    duration_p95: float
    history: tuple[str, ...]


@dataclass(frozen=True)
class FlakinessReport:
    runs: int
    tests: tuple[FlakinessEntry, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(source: str | bytes) -> dict[str, CaseResult]:
    """Parse one JUnit XML document into ``{test_id: CaseResult}``.

    A test reported more than once in the same document is merged: any
    failure wins over a pass, and a pass wins over a skip; durations add up.
    """
    data = source.encode("utf-8") if isinstance(source, str) else source
    if _FORBIDDEN_DECLARATION.search(data):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(data, parser=ET.XMLParser(target=_NoDoctypeTreeBuilder()))
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        name = case.get("name")
        if not name:
            raise JUnitParseError("<testcase> without a name attribute")
        classname = case.get("classname")
        test_id = f"{classname}::{name}" if classname else name
        current = CaseResult(_case_outcome(case), _case_duration(case, test_id))
        previous = results.get(test_id)
        if previous is not None:
            current = _merge(previous, current)
        results[test_id] = current
    return results


def _case_outcome(case: ET.Element) -> str:
    if case.find("failure") is not None or case.find("error") is not None:
        return FAILED
    if case.find("skipped") is not None:
        return SKIPPED
    return PASSED


def _case_duration(case: ET.Element, test_id: str) -> float:
    raw = case.get("time")
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw.replace(",", ""))
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}")
    return duration


_OUTCOME_PRIORITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


def _merge(first: CaseResult, second: CaseResult) -> CaseResult:
    outcome = max(first.outcome, second.outcome, key=_OUTCOME_PRIORITY.__getitem__)
    return CaseResult(outcome, first.duration + second.duration)


def classify_history(history: Sequence[str]) -> str:
    """Classify executed outcomes (``passed``/``failed``, oldest first)."""
    if not history:
        raise ValueError("history must contain at least one executed run")
    if FAILED not in history:
        return STABLE_PASS
    if PASSED not in history:
        return STABLE_FAIL
    first_failure = history.index(FAILED)
    if all(outcome == FAILED for outcome in history[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def duration_p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; ``0.0`` for an empty sequence."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def classify_runs(runs: Sequence[Mapping[str, CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs, ordered oldest first, into a ranked report."""
    test_ids = sorted({test_id for run in runs for test_id in run})
    entries: list[FlakinessEntry] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        seen = [run[test_id] for run in runs if test_id in run]
        executed = [result for result in seen if result.outcome != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        history = tuple(result.outcome for result in executed)
        passed = history.count(PASSED)
        entries.append(
            FlakinessEntry(
                test_id=test_id,
                classification=classify_history(history),
                executed=len(executed),
                passed=passed,
                failed=len(history) - passed,
                skipped=len(seen) - len(executed),
                flips=sum(1 for a, b in zip(history, history[1:]) if a != b),
                pass_rate=Fraction(passed, len(history)),
                duration_p95=duration_p95([result.duration for result in executed]),
                history=history,
            )
        )
    entries.sort(key=lambda entry: (-entry.flips, -entry.failed, entry.test_id))
    return FlakinessReport(len(runs), tuple(entries), tuple(skipped_only))


def analyze_junit_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit documents, ordered oldest first, and classify them."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    counts = {
        name: 0 for name in (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)
    }
    for entry in report.tests:
        counts[entry.classification] += 1
    return {
        "runs": report.runs,
        "summary": counts,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "test_id": entry.test_id,
                "classification": entry.classification,
                "executed": entry.executed,
                "passed": entry.passed,
                "failed": entry.failed,
                "skipped": entry.skipped,
                "flips": entry.flips,
                "pass_rate": f"{entry.passed}/{entry.executed}",
                "pass_rate_pct": round(float(entry.pass_rate) * 100, 2),
                "duration_p95": round(entry.duration_p95, 6),
                "history": list(entry.history),
            }
            for entry in report.tests
        ],
    }


def render_json(report: FlakinessReport) -> str:
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.runs}",
        "",
    ]
    if report.tests:
        lines += [
            "| Rank | Test | Classification | Flips | Failed | Pass rate | p95 (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for rank, entry in enumerate(report.tests, start=1):
            pass_rate = f"{entry.passed}/{entry.executed}"
            lines.append(
                f"| {rank} | {_md_cell(entry.test_id)} | {entry.classification} "
                f"| {entry.flips} | {entry.failed} | {pass_rate} "
                f"| {entry.duration_p95:.3f} |"
            )
    else:
        lines.append("No executed tests found.")
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- `{test_id}`" for test_id in report.skipped_only]
    return "\n".join(lines) + "\n"


def _md_cell(text: str) -> str:
    return "`" + text.replace("|", "\\|").replace("`", "'") + "`"
