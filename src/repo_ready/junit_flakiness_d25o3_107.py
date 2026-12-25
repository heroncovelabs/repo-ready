"""Multi-run JUnit XML parser and deterministic flaky-test classifier."""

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
NO_DATA = "no_data"

_FORBIDDEN = re.compile(r"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)
_CODES = {PASS: "P", FAIL: "F", SKIP: "S"}


class JUnitParseError(ValueError):
    """Raised for malformed or unsafe JUnit XML."""


@dataclass(frozen=True)
class TestResult:
    __test__ = False
    name: str
    outcome: str
    duration: float = 0.0


def parse_junit(xml_text: str | bytes) -> list[TestResult]:
    """Parse one JUnit XML document; DOCTYPE/ENTITY payloads are rejected."""
    if isinstance(xml_text, bytes):
        xml_text = xml_text.decode("utf-8", errors="replace")
    if _FORBIDDEN.search(xml_text):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"invalid XML: {exc}") from exc
    results: list[TestResult] = []
    for case in root.iter("testcase"):
        classname = case.get("classname") or ""
        name = case.get("name") or ""
        full = f"{classname}.{name}" if classname else name
        if not full:
            continue
        tags = {child.tag for child in case}
        if "failure" in tags or "error" in tags:
            outcome = FAIL
        elif "skipped" in tags:
            outcome = SKIP
        else:
            outcome = PASS
        try:
            duration = float(case.get("time") or 0.0)
        except ValueError:
            duration = 0.0
        if not math.isfinite(duration) or duration < 0:
            duration = 0.0
        results.append(TestResult(full, outcome, duration))
    return results


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))  # nearest-rank
    return ordered[max(rank, 1) - 1]


def _classify(outcomes: list[str]) -> str:
    seq = [o for o in outcomes if o != SKIP]
    if not seq:
        return NO_DATA
    if all(o == PASS for o in seq):
        return STABLE_PASS
    if all(o == FAIL for o in seq):
        return STABLE_FAIL
    # passes followed only by failures: a regression, not flakiness
    first_fail = seq.index(FAIL)
    if all(o == FAIL for o in seq[first_fail:]):
        return NEWLY_REGRESSED
    return FLAKY


def _transitions(outcomes: list[str]) -> int:
    seq = [o for o in outcomes if o != SKIP]
    return sum(1 for a, b in zip(seq, seq[1:]) if a != b)


def analyze_runs(runs: list[list[TestResult]]) -> list[dict]:
    """Aggregate ordered runs into per-test records sorted by triage rank."""
    history: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for index, run in enumerate(runs):
        seen: dict[str, TestResult] = {}
        for res in run:
            prev = seen.get(res.name)
            # duplicate within a run: failure wins
            if prev is None or (prev.outcome != FAIL and res.outcome == FAIL):
                seen[res.name] = res
        for name in history:
            if name not in seen:
                history[name].append(SKIP)
        for name, res in seen.items():
            if name not in history:
                history[name] = [SKIP] * index
                durations[name] = []
            history[name].append(res.outcome)
            if res.outcome != SKIP:
                durations[name].append(res.duration)
    records = []
    for name, outcomes in history.items():
        passes = outcomes.count(PASS)
        fails = outcomes.count(FAIL)
        executed = passes + fails
        rate = Fraction(passes, executed) if executed else Fraction(0)
        classification = _classify(outcomes)
        if classification in (STABLE_PASS, STABLE_FAIL, NO_DATA):
            flakiness = 0.0
        else:
            flakiness = float(1 - abs(2 * rate - 1))
        records.append(
            {
                "name": name,
                "classification": classification,
                "runs": len(outcomes),
                "passed": passes,
                "failed": fails,
                "skipped": outcomes.count(SKIP),
                "pass_rate": round(float(rate), 6),
                "pass_rate_fraction": f"{rate.numerator}/{rate.denominator}",
                "flakiness": round(flakiness, 6),
                "transitions": _transitions(outcomes),
                "duration_p95": round(_p95(durations[name]), 6),
                "history": "".join(_CODES[o] for o in outcomes),
            }
        )
    records.sort(
        key=lambda r: (-r["flakiness"], -r["failed"], -r["transitions"], r["name"])
    )
    return records


def analyze_xml_runs(xml_documents: list[str]) -> list[dict]:
    return analyze_runs([parse_junit(doc) for doc in xml_documents])


def to_json(records: list[dict]) -> str:
    return json.dumps(records, indent=2, sort_keys=True) + "\n"


def to_markdown(records: list[dict]) -> str:
    lines = [
        "| Test | Class | Pass rate | Failures | Flakiness | p95 (s) | History |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in records:
        name = r["name"].replace("|", "\\|")
        lines.append(
            f"| {name} | {r['classification']} | {r['pass_rate_fraction']} "
            f"| {r['failed']} | {r['flakiness']:.3f} | {r['duration_p95']:.3f} "
            f"| {r['history']} |"
        )
    return "\n".join(lines) + "\n"
