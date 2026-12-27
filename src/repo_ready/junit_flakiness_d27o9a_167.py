"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

Reports are parsed with :mod:`xml.etree.ElementTree`; any document that
contains a DOCTYPE or ENTITY declaration is rejected before parsing.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fractions import Fraction

PASS = "pass"
FAIL = "fail"
SKIP = "skip"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FORBIDDEN_RE = re.compile(rb"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)
_FAIL_TAGS = frozenset({"failure", "error"})


class JUnitError(ValueError):
    """Raised for malformed or unsafe JUnit input."""


@dataclass(frozen=True)
class CaseResult:
    test_id: str
    status: str
    duration: float


def _to_bytes(data: str | bytes) -> bytes:
    if isinstance(data, str):
        return data.encode("utf-8")
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    raise JUnitError("XML input must be str or bytes")


def parse_junit_xml(data: str | bytes) -> list[CaseResult]:
    """Parse one JUnit report into case results in document order."""
    raw = _to_bytes(data)
    # UTF-16 payloads could hide declarations from a byte scan.
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\x00" in raw:
        raise JUnitError("unsupported encoding")
    if _FORBIDDEN_RE.search(raw):
        raise JUnitError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise JUnitError(f"malformed XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitError(f"unexpected root element: {root.tag}")
    results: list[CaseResult] = []
    for case in root.iter("testcase"):
        name = case.get("name")
        if not name:
            raise JUnitError("testcase without name")
        classname = case.get("classname")
        test_id = f"{classname}.{name}" if classname else name
        raw_time = case.get("time", "0") or "0"
        try:
            duration = float(raw_time)
        except ValueError as exc:
            raise JUnitError(f"invalid time {raw_time!r} for {test_id}") from exc
        if not math.isfinite(duration) or duration < 0:
            raise JUnitError(f"invalid time {raw_time!r} for {test_id}")
        tags = {child.tag for child in case}
        if tags & _FAIL_TAGS:
            status = FAIL
        elif "skipped" in tags:
            status = SKIP
        else:
            status = PASS
        results.append(CaseResult(test_id, status, duration))
    return results


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n), nearest rank
    return ordered[max(rank, 1) - 1]


def classify_runs(runs: list[list[CaseResult]]) -> dict:
    """Classify tests across ordered runs (oldest first)."""
    history: dict[str, list[CaseResult]] = {}
    for run in runs:
        for case in run:
            history.setdefault(case.test_id, []).append(case)
    tests = []
    skipped_only = []
    for test_id in sorted(history):
        cases = history[test_id]
        executed = [c for c in cases if c.status != SKIP]
        if not executed:
            skipped_only.append(test_id)
            continue
        seq = [c.status for c in executed]
        passes = seq.count(PASS)
        fails = len(seq) - passes
        if fails == 0:
            label = STABLE_PASS
        elif passes == 0:
            label = STABLE_FAIL
        elif seq[-1] == FAIL and all(s == PASS for s in seq[:-1]):
            label = NEWLY_REGRESSED
        else:
            label = FLAKY
        transitions = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        flakiness = Fraction(transitions, len(seq) - 1) if len(seq) > 1 else Fraction(0)
        rate = Fraction(passes, len(seq))
        tests.append(
            {
                "test_id": test_id,
                "classification": label,
                "runs": len(cases),
                "executed": len(seq),
                "passed": passes,
                "failed": fails,
                "skipped": len(cases) - len(seq),
                "pass_rate": round(float(rate), 6),
                "pass_rate_fraction": f"{rate.numerator}/{rate.denominator}",
                "flakiness": round(float(flakiness), 6),
                "duration_p95": round(_p95([c.duration for c in executed]), 6),
            }
        )
    tests.sort(key=lambda t: (-t["flakiness"], -t["failed"], t["test_id"]))
    counts = {k: 0 for k in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)}
    for t in tests:
        counts[t["classification"]] += 1
    return {
        "run_count": len(runs),
        "summary": counts,
        "skipped_only": skipped_only,
        "tests": tests,
    }


def analyze(documents: list[str | bytes]) -> dict:
    """Parse ordered XML documents and classify them."""
    return classify_runs([parse_junit_xml(d) for d in documents])


def to_json(report: dict) -> str:
    return json.dumps(report, sort_keys=True, indent=2) + "\n"


def to_markdown(report: dict) -> str:
    lines = [
        "| Test | Class | Pass rate | Flakiness | Failures | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for t in report["tests"]:
        test_id = t["test_id"].replace("|", "\\|")
        lines.append(
            f"| {test_id} | {t['classification']} | {t['pass_rate_fraction']} "
            f"| {t['flakiness']} | {t['failed']} | {t['duration_p95']} |"
        )
    return "\n".join(lines) + "\n"
