"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

Pure standard library.  Reports from several ordered CI runs are parsed with
:mod:`xml.etree.ElementTree` (DOCTYPE and ENTITY payloads are rejected before
parsing), outcomes are aggregated per test and each test is classified as
``stable_pass``, ``stable_fail``, ``flaky`` or ``newly_regressed``.

Classification looks at executed (non-skipped) runs only, in run order:

* all passed -> ``stable_pass``; all failed/errored -> ``stable_fail``;
* passes followed by failures with exactly one transition -> ``newly_regressed``;
* any other mix -> ``flaky``;
* never executed (only skipped) -> ``skipped``.

Pass rates are exact :class:`fractions.Fraction` values; the duration p95 uses
the nearest-rank method.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Sequence

PASS = "pass"
FAIL = "fail"
SKIP = "skip"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
SKIPPED = "skipped"

_FORBIDDEN = re.compile(rb"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised for malformed or unsafe JUnit XML."""


@dataclass(frozen=True)
class TestResult:
    __test__ = False

    test_id: str
    outcome: str
    duration: float = 0.0


def parse_junit_xml(source: str | bytes) -> list[TestResult]:
    """Parse one JUnit XML document into test results (fail-closed on DTDs)."""
    data = source.encode("utf-8") if isinstance(source, str) else bytes(source)
    if _FORBIDDEN.search(data) or _FORBIDDEN.search(data.replace(b"\x00", b"")):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise JUnitParseError(f"invalid XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element: {root.tag}")
    results: list[TestResult] = []
    for case in root.iter("testcase"):
        name = case.get("name") or ""
        classname = case.get("classname") or ""
        test_id = f"{classname}::{name}" if classname else name
        if not test_id:
            continue
        if case.find("failure") is not None or case.find("error") is not None:
            outcome = FAIL
        elif case.find("skipped") is not None:
            outcome = SKIP
        else:
            outcome = PASS
        try:
            duration = max(0.0, float(case.get("time") or 0.0))
        except ValueError:
            duration = 0.0
        if not math.isfinite(duration):
            duration = 0.0
        results.append(TestResult(test_id, outcome, duration))
    return results


def _p95(durations: Sequence[float]) -> float:
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[max(rank, 1) - 1]


def _classify(outcomes: Sequence[str]) -> str:
    if not outcomes:
        return SKIPPED
    if all(o == PASS for o in outcomes):
        return STABLE_PASS
    if all(o == FAIL for o in outcomes):
        return STABLE_FAIL
    transitions = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
    if transitions == 1 and outcomes[0] == PASS:
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(runs: Iterable[str | bytes]) -> list[dict]:
    """Aggregate ordered CI runs (oldest first) into ranked per-test records."""
    per_test: dict[str, list[TestResult]] = {}
    for run in runs:
        seen: dict[str, TestResult] = {}
        for res in parse_junit_xml(run):
            seen[res.test_id] = res  # last occurrence within a run wins
        for test_id, res in seen.items():
            per_test.setdefault(test_id, []).append(res)
    records = []
    for test_id, results in per_test.items():
        executed = [r.outcome for r in results if r.outcome != SKIP]
        passes = executed.count(PASS)
        rate = Fraction(passes, len(executed)) if executed else None
        flips = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
        records.append(
            {
                "test": test_id,
                "classification": _classify(executed),
                "runs": len(results),
                "executed": len(executed),
                "passes": passes,
                "failures": executed.count(FAIL),
                "skipped": len(results) - len(executed),
                "transitions": flips,
                "pass_rate": None if rate is None else f"{rate.numerator}/{rate.denominator}",
                "pass_rate_value": None if rate is None else round(float(rate), 6),
                "duration_p95": round(_p95([r.duration for r in results if r.outcome != SKIP]), 6),
            }
        )
    records.sort(key=_rank_key)
    return records


def _flakiness(rec: dict) -> Fraction:
    if rec["executed"] == 0:
        return Fraction(0)
    return Fraction(rec["transitions"], max(rec["executed"] - 1, 1))


def _rank_key(rec: dict):
    return (-_flakiness(rec), -rec["failures"], rec["test"])


def render_json(records: Sequence[dict]) -> str:
    """Deterministic JSON (sorted keys, ranked records)."""
    ordered = sorted(records, key=_rank_key)
    return json.dumps(ordered, indent=2, sort_keys=True) + "\n"


def render_markdown(records: Sequence[dict]) -> str:
    """Markdown triage table ranked by flakiness, then failure count."""
    lines = [
        "| Test | Class | Pass rate | Failures | Flips | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for rec in sorted(records, key=_rank_key):
        test = rec["test"].replace("|", "\\|")
        rate = rec["pass_rate"] if rec["pass_rate"] is not None else "n/a"
        lines.append(
            f"| {test} | {rec['classification']} | {rate} | {rec['failures']} "
            f"| {rec['transitions']} | {rec['duration_p95']} |"
        )
    return "\n".join(lines) + "\n"
