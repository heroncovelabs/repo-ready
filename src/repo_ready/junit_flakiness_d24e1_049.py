"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

Each CI run is one JUnit XML document.  Runs are given in chronological order
and every test is classified from its executed (non-skipped) outcomes:

* ``stable_pass``      -- passed in every executed run.
* ``stable_fail``      -- failed in every executed run.
* ``newly_regressed``  -- passed, then failed from some run onwards and never
  recovered (a single pass-to-fail transition).
* ``flaky``            -- any other mix of passes and failures.
* ``skipped``          -- never executed (skipped in every run it appeared in).

XML is parsed with :mod:`xml.etree.ElementTree`; documents containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration are rejected before parsing.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
NEVER_RAN = "skipped"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_CATEGORY_ORDER = {
    FLAKY: 0,
    NEWLY_REGRESSED: 1,
    STABLE_FAIL: 2,
    STABLE_PASS: 3,
    NEVER_RAN: 4,
}


@dataclass(frozen=True)
class TestResult:
    """One test case outcome from one run."""

    __test__ = False

    identifier: str
    status: str
    duration: float = 0.0


@dataclass(frozen=True)
class TestStats:
    """Aggregated statistics for one test across runs."""

    __test__ = False

    identifier: str
    classification: str
    passes: int
    failures: int
    skips: int
    pass_rate: str  # exact fraction "n/d" ("" if never executed)
    pass_rate_value: float
    flakiness: float
    duration_p95: float

    def to_dict(self) -> dict:
        return {
            "id": self.identifier,
            "classification": self.classification,
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "pass_rate": self.pass_rate,
            "pass_rate_value": self.pass_rate_value,
            "flakiness": self.flakiness,
            "duration_p95": self.duration_p95,
        }


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _reject_dtd(text: str) -> None:
    upper = text.upper()
    if "<!DOCTYPE" in upper or "<!ENTITY" in upper:
        raise ValueError("JUnit XML with DOCTYPE/ENTITY declarations is not supported")


def parse_junit_xml(xml_text: str) -> list[TestResult]:
    """Parse one JUnit report into results in document order.

    Empty input yields no results.  Raises ``TypeError`` for non-str input and
    ``ValueError`` for DOCTYPE/ENTITY payloads or malformed XML.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return []
    _reject_dtd(text)
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError(f"malformed JUnit XML: {exc}") from None
    results: list[TestResult] = []
    for case in root.iter():
        if _local_name(case.tag) != "testcase":
            continue
        name = (case.get("name") or "").strip()
        classname = (case.get("classname") or "").strip()
        identifier = ".".join(p for p in (classname, name) if p) or "<unnamed>"
        tags = {_local_name(c.tag) for c in case}
        if tags & _FAILURE_TAGS:
            status = FAILED
        elif "skipped" in tags:
            status = SKIPPED
        else:
            status = PASSED
        try:
            duration = float(case.get("time") or 0.0)
        except ValueError:
            duration = 0.0
        if not math.isfinite(duration) or duration < 0:
            duration = 0.0
        results.append(TestResult(identifier, status, duration))
    return results


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile (0.0 for no data)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[max(rank, 1) - 1]


def _classify(executed: Sequence[str]) -> str:
    if not executed:
        return NEVER_RAN
    if all(s == PASSED for s in executed):
        return STABLE_PASS
    if all(s == FAILED for s in executed):
        return STABLE_FAIL
    first_fail = executed.index(FAILED)
    if all(s == FAILED for s in executed[first_fail:]):
        return NEWLY_REGRESSED
    return FLAKY


def _flakiness(executed: Sequence[str]) -> float:
    """Fraction of adjacent executed outcomes that changed status."""
    if len(executed) < 2:
        return 0.0
    flips = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
    return round(flips / (len(executed) - 1), 6)


def analyze_results(runs: Sequence[Sequence[TestResult]]) -> list[TestStats]:
    """Classify tests across ordered runs; output is deterministically ranked."""
    history: dict[str, list[TestResult]] = {}
    for run in runs:
        for result in run:
            history.setdefault(result.identifier, []).append(result)
    stats: list[TestStats] = []
    for identifier, items in history.items():
        executed = [r.status for r in items if r.status != SKIPPED]
        passes = executed.count(PASSED)
        failures = executed.count(FAILED)
        if executed:
            rate = Fraction(passes, len(executed))
            rate_text = f"{rate.numerator}/{rate.denominator}"
            rate_value = round(float(rate), 6)
        else:
            rate_text, rate_value = "", 0.0
        durations = [r.duration for r in items if r.status != SKIPPED]
        stats.append(
            TestStats(
                identifier=identifier,
                classification=_classify(executed),
                passes=passes,
                failures=failures,
                skips=len(items) - len(executed),
                pass_rate=rate_text,
                pass_rate_value=rate_value,
                flakiness=_flakiness(executed),
                duration_p95=round(_p95(durations), 6),
            )
        )
    stats.sort(
        key=lambda s: (
            _CATEGORY_ORDER[s.classification],
            -s.flakiness,
            -s.failures,
            s.identifier,
        )
    )
    return stats


def analyze_reports(reports: Sequence[str]) -> list[TestStats]:
    """Parse ordered JUnit XML documents and classify their tests."""
    return analyze_results([parse_junit_xml(text) for text in reports])


def to_json(stats: Sequence[TestStats]) -> str:
    """Deterministic JSON (sorted keys, fixed indentation, trailing newline)."""
    counts: dict[str, int] = {}
    for s in stats:
        counts[s.classification] = counts.get(s.classification, 0) + 1
    payload = {"summary": counts, "tests": [s.to_dict() for s in stats]}
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(stats: Sequence[TestStats]) -> str:
    """Markdown triage table ranked by flakiness and failure count."""
    lines = [
        "| Test | Class | Pass rate | Flakiness | Failures | Skips | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in stats:
        lines.append(
            f"| {_cell(s.identifier)} | {s.classification} | {s.pass_rate or 'n/a'} "
            f"| {s.flakiness:.3f} | {s.failures} | {s.skips} | {s.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
