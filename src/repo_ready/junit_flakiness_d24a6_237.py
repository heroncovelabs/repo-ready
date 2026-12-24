"""Multi-run JUnit XML parser and deterministic flaky-test classifier."""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

PASS, FAIL, SKIP = "pass", "fail", "skip"
_FORBIDDEN = re.compile(rb"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised for malformed or unsafe JUnit XML."""


@dataclass(frozen=True)
class TestResult:
    __test__ = False
    test_id: str
    outcome: str
    duration: float = 0.0


@dataclass
class TestSummary:
    __test__ = False
    test_id: str
    outcomes: list[str] = field(default_factory=list)
    durations: list[float] = field(default_factory=list)


def parse_junit_xml(data: str | bytes) -> list[TestResult]:
    """Parse one JUnit XML document; DOCTYPE/ENTITY payloads are rejected."""
    raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    if _FORBIDDEN.search(raw):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    # UTF-16 payloads could hide declarations from the byte scan.
    if b"\x00" in raw:
        raise JUnitParseError("unsupported encoding")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise JUnitParseError("invalid XML: " + str(exc)) from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError("unexpected root element: " + root.tag)
    results: list[TestResult] = []
    for case in root.iter("testcase"):
        classname = case.get("classname") or ""
        name = case.get("name") or ""
        test_id = classname + "." + name if classname else name
        if not test_id:
            continue
        if case.find("skipped") is not None:
            outcome = SKIP
        elif case.find("failure") is not None or case.find("error") is not None:
            outcome = FAIL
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


def p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile; 0.0 for empty input."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def classify(outcomes: list[str]) -> str:
    """Classify an ordered outcome sequence (skips are ignored)."""
    seq = [o for o in outcomes if o != SKIP]
    if not seq:
        return "skipped"
    if all(o == PASS for o in seq):
        return "stable_pass"
    if all(o == FAIL for o in seq):
        return "stable_fail"
    if seq[-1] == FAIL and all(o == PASS for o in seq[:-1]):
        return "newly_regressed"
    return "flaky"


def _flip_count(outcomes: list[str]) -> int:
    seq = [o for o in outcomes if o != SKIP]
    return sum(1 for a, b in zip(seq, seq[1:]) if a != b)


_RANK = {SKIP: 0, PASS: 1, FAIL: 2}


def analyze_runs(runs: list[str | bytes]) -> dict:
    """Aggregate ordered CI runs (oldest first) into a deterministic report."""
    summaries: dict[str, TestSummary] = {}
    for run in runs:
        seen: dict[str, TestResult] = {}
        for res in parse_junit_xml(run):
            prev = seen.get(res.test_id)
            # Within one run a failure wins over pass over skip.
            if prev is None:
                seen[res.test_id] = res
            else:
                best = res if _RANK[res.outcome] > _RANK[prev.outcome] else prev
                seen[res.test_id] = TestResult(
                    res.test_id, best.outcome, max(res.duration, prev.duration)
                )
        for tid, res in seen.items():
            s = summaries.setdefault(tid, TestSummary(tid))
            s.outcomes.append(res.outcome)
            s.durations.append(res.duration)
    tests = []
    for tid in sorted(summaries):
        s = summaries[tid]
        executed = sum(1 for o in s.outcomes if o != SKIP)
        passes = s.outcomes.count(PASS)
        fails = s.outcomes.count(FAIL)
        rate = passes / executed if executed else None
        tests.append({
            "test_id": tid,
            "classification": classify(s.outcomes),
            "runs": len(s.outcomes),
            "executed": executed,
            "passes": passes,
            "failures": fails,
            "skips": len(s.outcomes) - executed,
            "pass_rate": None if rate is None else round(rate, 6),
            "flakiness": 0.0 if not executed else round(min(passes, fails) / executed, 6),
            "transitions": _flip_count(s.outcomes),
            "duration_p95": round(p95(s.durations), 6),
        })
    tests.sort(key=lambda t: (-t["flakiness"], -t["transitions"], -t["failures"], t["test_id"]))
    counts: dict[str, int] = {}
    for t in tests:
        counts[t["classification"]] = counts.get(t["classification"], 0) + 1
    return {"run_count": len(runs), "counts": dict(sorted(counts.items())), "tests": tests}


def to_json(report: dict) -> str:
    return json.dumps(report, sort_keys=True, indent=2) + "\n"


def to_markdown(report: dict) -> str:
    lines = [
        "| Test | Class | Pass rate | Failures | Flips | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for t in report["tests"]:
        rate = "n/a" if t["pass_rate"] is None else "%.1f%%" % (t["pass_rate"] * 100)
        name = t["test_id"].replace("|", "\\|")
        lines.append(
            "| %s | %s | %s | %d | %d | %.3f |"
            % (name, t["classification"], rate, t["failures"], t["transitions"],
               t["duration_p95"])
        )
    return "\n".join(lines) + "\n"
