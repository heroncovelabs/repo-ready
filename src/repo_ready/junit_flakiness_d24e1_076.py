"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit report with :mod:`xml.etree.ElementTree`
after rejecting any DOCTYPE or ENTITY declaration (fail-closed).
``classify_runs`` aggregates ordered CI runs into one record per test with an
exact pass rate and a nearest-rank duration p95, and assigns one of
``stable_pass``, ``stable_fail``, ``flaky`` or ``newly_regressed``.  Skipped
results are ignored for classification; tests that were only ever skipped are
omitted.  ``render_json`` and ``render_markdown`` emit deterministic output.
Only the standard library is used.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Sequence

__all__ = [
    "CATEGORIES",
    "JUnitParseError",
    "TestResult",
    "classify_runs",
    "duration_p95",
    "parse_junit_xml",
    "render_json",
    "render_markdown",
]

PASS = "pass"
FAIL = "fail"
SKIP = "skipped"
CATEGORIES = ("stable_pass", "stable_fail", "flaky", "newly_regressed")

_FORBIDDEN = re.compile(rb"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised for malformed or unsafe JUnit XML."""


@dataclass(frozen=True)
class TestResult:
    __test__ = False  # not a pytest test class

    name: str
    outcome: str
    duration: float = 0.0


def parse_junit_xml(data: str | bytes) -> list[TestResult]:
    """Parse one JUnit report into results; empty suites yield ``[]``."""
    raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    # Also catch UTF-16 style payloads by scanning a NUL-stripped copy.
    if _FORBIDDEN.search(raw) or _FORBIDDEN.search(raw.replace(b"\x00", b"")):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise JUnitParseError(f"invalid XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element {root.tag!r}")
    results: list[TestResult] = []
    for case in root.iter("testcase"):
        name = case.get("name") or ""
        classname = case.get("classname")
        full = f"{classname}.{name}" if classname else name
        if not full:
            raise JUnitParseError("testcase without a name")
        if case.find("skipped") is not None:
            outcome = SKIP
        elif case.find("failure") is not None or case.find("error") is not None:
            outcome = FAIL
        else:
            outcome = PASS
        try:
            duration = float(case.get("time") or 0.0)
        except ValueError as exc:
            raise JUnitParseError(f"bad time for {full!r}") from exc
        if not math.isfinite(duration) or duration < 0:
            raise JUnitParseError(f"bad time for {full!r}")
        results.append(TestResult(full, outcome, duration))
    return results


def duration_p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; ``0.0`` for no samples."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[max(rank, 1) - 1]


def _category(outcomes: Sequence[str]) -> str:
    if all(o == PASS for o in outcomes):
        return "stable_pass"
    if all(o == FAIL for o in outcomes):
        return "stable_fail"
    first_fail = outcomes.index(FAIL)
    if first_fail > 0 and all(o == FAIL for o in outcomes[first_fail:]):
        return "newly_regressed"
    return "flaky"


def classify_runs(runs: Iterable[Sequence[TestResult]]) -> list[dict]:
    """Classify tests across ordered runs; result sorted by triage rank."""
    history: dict[str, list[tuple[str, float]]] = {}
    for run in runs:
        for res in run:
            history.setdefault(res.name, []).append((res.outcome, res.duration))
    records = []
    for name, entries in history.items():
        executed = [(o, d) for o, d in entries if o != SKIP]
        if not executed:
            continue
        outcomes = [o for o, _ in executed]
        passes = outcomes.count(PASS)
        fails = outcomes.count(FAIL)
        rate = Fraction(passes, len(outcomes))
        records.append(
            {
                "name": name,
                "category": _category(outcomes),
                "runs": len(outcomes),
                "skipped": len(entries) - len(executed),
                "passes": passes,
                "failures": fails,
                "pass_rate": f"{rate.numerator}/{rate.denominator}",
                "pass_rate_value": round(float(rate), 6),
                "duration_p95": duration_p95([d for _, d in executed]),
            }
        )
    records.sort(key=_rank_key)
    return records


def _flakiness(record: dict) -> Fraction:
    # 0 for stable tests; peaks at a 50% pass rate.
    if record["category"] in ("stable_pass", "stable_fail"):
        return Fraction(0)
    rate = Fraction(record["passes"], record["runs"])
    return min(rate, 1 - rate)


def _rank_key(record: dict) -> tuple:
    return (-_flakiness(record), -record["failures"], record["name"])


def render_json(records: Sequence[dict]) -> str:
    """Deterministic JSON: ranked records plus per-category counts."""
    ranked = sorted(records, key=_rank_key)
    counts = {c: 0 for c in CATEGORIES}
    for rec in ranked:
        counts[rec["category"]] += 1
    payload = {"summary": counts, "tests": ranked}
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(records: Sequence[dict]) -> str:
    """Markdown triage table ranked by flakiness, then failure count."""
    lines = [
        "| Test | Category | Runs | Failures | Pass rate | p95 (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rec in sorted(records, key=_rank_key):
        lines.append(
            f"| {_cell(rec['name'])} | {rec['category']} | {rec['runs']} "
            f"| {rec['failures']} | {rec['pass_rate']} "
            f"| {rec['duration_p95']:.3f} |"
        )
    return "\n".join(lines) + "\n"
