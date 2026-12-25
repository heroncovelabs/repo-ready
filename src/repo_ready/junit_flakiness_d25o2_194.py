"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit report (``<testsuites>`` or ``<testsuite>``)
with the stdlib ``xml.etree.ElementTree`` and returns a list of
``TestResult``.  Any DOCTYPE or ENTITY declaration is rejected before parsing.

``analyze_runs`` takes ordered runs (oldest first), each a list of
``TestResult``, and classifies every test as ``stable_pass``, ``stable_fail``,
``flaky`` or ``newly_regressed``.  Skipped results are ignored for
classification.  Output is deterministic and independent of dict ordering.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FORBIDDEN = re.compile(rb"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised for malformed or unsafe JUnit XML."""


@dataclass(frozen=True)
class TestResult:
    __test__ = False

    name: str
    status: str
    duration_s: float = 0.0


@dataclass(frozen=True)
class TestSummary:
    __test__ = False

    name: str
    classification: str
    runs: int
    passes: int
    failures: int
    skipped: int
    pass_rate: float
    pass_rate_exact: str
    p95_duration_s: float
    transitions: int


def parse_junit_xml(data: str | bytes) -> list[TestResult]:
    """Parse one JUnit XML document; reject DOCTYPE/ENTITY fail-closed."""
    raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    if _FORBIDDEN.search(raw) or _FORBIDDEN.search(raw.decode("utf-16", "ignore").encode("utf-8", "ignore")):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise JUnitParseError("malformed XML") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError("root element must be testsuites or testsuite")
    results: list[TestResult] = []
    for case in root.iter("testcase"):
        name = case.get("name") or ""
        if not name:
            continue
        classname = case.get("classname")
        full = f"{classname}.{name}" if classname else name
        if case.find("skipped") is not None:
            status = SKIPPED
        elif case.find("failure") is not None or case.find("error") is not None:
            status = FAILED
        else:
            status = PASSED
        try:
            duration = float(case.get("time") or 0.0)
        except ValueError:
            duration = 0.0
        if not math.isfinite(duration) or duration < 0:
            duration = 0.0
        results.append(TestResult(full, status, duration))
    return results


def _p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[max(rank, 1) - 1]


def _classify(outcomes: Sequence[bool]) -> str:
    if all(outcomes):
        return STABLE_PASS
    if not any(outcomes):
        return STABLE_FAIL
    # Passed earlier, then failing consistently to the end: a regression.
    first_fail = outcomes.index(False)
    if all(outcomes[:first_fail]) and not any(outcomes[first_fail:]):
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(runs: Iterable[Iterable[TestResult]]) -> list[TestSummary]:
    """Classify tests across ordered runs; sorted by flakiness then failures."""
    outcomes: dict[str, list[bool]] = {}
    durations: dict[str, list[float]] = {}
    skips: dict[str, int] = {}
    for run in runs:
        last: dict[str, TestResult] = {}
        for result in run:
            last[result.name] = result
        for name in sorted(last):
            result = last[name]
            outcomes.setdefault(name, [])
            durations.setdefault(name, [])
            skips.setdefault(name, 0)
            if result.status == SKIPPED:
                skips[name] += 1
                continue
            outcomes[name].append(result.status == PASSED)
            durations[name].append(result.duration_s)
    summaries: list[TestSummary] = []
    for name in outcomes:
        seq = outcomes[name]
        if not seq:
            continue  # only ever skipped
        passes = sum(seq)
        rate = Fraction(passes, len(seq))
        summaries.append(
            TestSummary(
                name=name,
                classification=_classify(seq),
                runs=len(seq),
                passes=passes,
                failures=len(seq) - passes,
                skipped=skips[name],
                pass_rate=float(rate),
                pass_rate_exact=f"{passes}/{len(seq)}",
                p95_duration_s=_p95(durations[name]),
                transitions=sum(1 for a, b in zip(seq, seq[1:]) if a != b),
            )
        )
    summaries.sort(key=_rank_key)
    return summaries


def _flakiness(s: TestSummary) -> Fraction:
    # 0 for stable tests, peaks at 1 when pass rate is one half.
    rate = Fraction(s.passes, s.runs)
    return 2 * min(rate, 1 - rate)


def _rank_key(s: TestSummary) -> tuple:
    return (-_flakiness(s), -s.failures, s.name)


def to_json(summaries: Sequence[TestSummary]) -> str:
    payload = [
        {
            "name": s.name,
            "classification": s.classification,
            "runs": s.runs,
            "passes": s.passes,
            "failures": s.failures,
            "skipped": s.skipped,
            "pass_rate": s.pass_rate,
            "pass_rate_exact": s.pass_rate_exact,
            "p95_duration_s": s.p95_duration_s,
            "transitions": s.transitions,
        }
        for s in sorted(summaries, key=_rank_key)
    ]
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def to_markdown(summaries: Sequence[TestSummary]) -> str:
    lines = [
        "| Test | Class | Runs | Failures | Pass rate | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for s in sorted(summaries, key=_rank_key):
        name = s.name.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {name} | {s.classification} | {s.runs} | {s.failures} "
            f"| {s.pass_rate_exact} | {s.p95_duration_s:.3f} |"
        )
    return "\n".join(lines) + "\n"
