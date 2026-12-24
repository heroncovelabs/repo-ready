"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML document (``<testsuites>`` or a single
``<testsuite>``) with the stdlib ``xml.etree.ElementTree`` parser.  Documents
containing a DOCTYPE or ENTITY declaration are rejected before parsing
(fail-closed).  ``analyze_runs`` aggregates ordered runs and classifies each
test as ``stable_pass``, ``stable_fail``, ``flaky`` or ``newly_regressed``.
Skipped results are excluded from pass rates.  Output is deterministic.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass

PASS = "pass"
FAIL = "fail"
SKIP = "skip"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FORBIDDEN = re.compile(rb"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised for malformed or unsafe JUnit XML."""


@dataclass(frozen=True)
class TestCaseResult:
    __test__ = False

    name: str
    outcome: str
    duration_s: float


@dataclass(frozen=True)
class TestStats:
    __test__ = False

    name: str
    classification: str
    runs: int
    passes: int
    failures: int
    skips: int
    pass_rate: float
    flip_count: int
    duration_p95_s: float


def parse_junit_xml(data: str | bytes) -> list[TestCaseResult]:
    """Parse one JUnit XML document into test case results."""
    raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    # Check raw bytes and a UTF-16 decoding so encoded payloads cannot slip by.
    if _FORBIDDEN.search(raw) or _FORBIDDEN.search(
        raw.replace(b"\x00", b"")
    ):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise JUnitParseError("malformed XML") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError("root element must be testsuites or testsuite")
    results: list[TestCaseResult] = []
    for case in root.iter("testcase"):
        name = case.get("name") or ""
        cls = case.get("classname") or ""
        if not name:
            continue
        full = f"{cls}.{name}" if cls else name
        try:
            duration = float(case.get("time") or 0.0)
        except ValueError:
            duration = 0.0
        if not math.isfinite(duration) or duration < 0:
            duration = 0.0
        if case.find("skipped") is not None:
            outcome = SKIP
        elif case.find("failure") is not None or case.find("error") is not None:
            outcome = FAIL
        else:
            outcome = PASS
        results.append(TestCaseResult(full, outcome, duration))
    return results


def _p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[max(rank, 1) - 1]


def _classify(outcomes: Sequence[str]) -> tuple[str, int]:
    ran = [o for o in outcomes if o != SKIP]
    flips = sum(1 for a, b in zip(ran, ran[1:]) if a != b)
    if not ran or all(o == PASS for o in ran):
        return STABLE_PASS, flips
    if all(o == FAIL for o in ran):
        return STABLE_FAIL, flips
    # Single transition pass -> fail that persists through the last run.
    if flips == 1 and ran[0] == PASS and ran[-1] == FAIL:
        return NEWLY_REGRESSED, flips
    return FLAKY, flips


def analyze_runs(runs: Sequence[Sequence[TestCaseResult]]) -> list[TestStats]:
    """Aggregate ordered runs; return stats ranked for triage."""
    history: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for run in runs:
        for result in run:
            history.setdefault(result.name, []).append(result.outcome)
            durations.setdefault(result.name, []).append(result.duration_s)
    stats: list[TestStats] = []
    for name, outcomes in history.items():
        classification, flips = _classify(outcomes)
        passes = outcomes.count(PASS)
        failures = outcomes.count(FAIL)
        executed = passes + failures
        rate = round(passes / executed, 6) if executed else 1.0
        stats.append(
            TestStats(
                name=name,
                classification=classification,
                runs=len(outcomes),
                passes=passes,
                failures=failures,
                skips=outcomes.count(SKIP),
                pass_rate=rate,
                flip_count=flips,
                duration_p95_s=round(_p95(durations[name]), 6),
            )
        )
    stats.sort(key=lambda s: (-s.flip_count, -s.failures, s.name))
    return stats


def analyze_documents(documents: Sequence[str | bytes]) -> list[TestStats]:
    """Parse ordered JUnit XML documents and analyze them."""
    return analyze_runs([parse_junit_xml(d) for d in documents])


def to_json(stats: Sequence[TestStats]) -> str:
    payload = [
        {
            "name": s.name,
            "classification": s.classification,
            "runs": s.runs,
            "passes": s.passes,
            "failures": s.failures,
            "skips": s.skips,
            "pass_rate": s.pass_rate,
            "flip_count": s.flip_count,
            "duration_p95_s": s.duration_p95_s,
        }
        for s in stats
    ]
    return json.dumps(payload, sort_keys=True, indent=2)


def to_markdown(stats: Sequence[TestStats]) -> str:
    lines = [
        "| Test | Class | Runs | Failures | Pass rate | Flips | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in stats:
        name = s.name.replace("|", "\\|")
        lines.append(
            f"| {name} | {s.classification} | {s.runs} | {s.failures} "
            f"| {s.pass_rate:.4f} | {s.flip_count} | {s.duration_p95_s:.3f} |"
        )
    return "\n".join(lines) + "\n"
