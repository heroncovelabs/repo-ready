"""Parse JUnit XML across ordered CI runs and classify flaky tests.

Each run is one JUnit XML document, supplied oldest first.  For every test
the executed outcomes (skipped cases are ignored for rates) are classified:

* ``stable_pass``      - every executed run passed (or it only ever skipped);
* ``stable_fail``      - every executed run failed;
* ``newly_regressed``  - passed first, then failed in every later run;
* ``flaky``            - any other mix of passes and failures.

Parsing uses :mod:`xml.etree.ElementTree`.  Any document containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before parsing so no
entity is ever defined or expanded (fail-closed).  Output is deterministic:
sorted keys, fixed ordering, no timestamps.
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

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FORBIDDEN_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})


@dataclass(frozen=True)
class CaseResult:
    """One test case result from a single run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated history of one test across runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction | None
    duration_p95: float | None
    history: tuple[str, ...]

    @property
    def executions(self) -> int:
        return self.passes + self.failures

    @property
    def flakiness(self) -> Fraction:
        """0 for stable tests, up to 1 for an evenly split pass/fail record."""
        if self.pass_rate is None:
            return Fraction(0)
        return 2 * min(self.pass_rate, 1 - self.pass_rate)


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _duration(value: str | None) -> float:
    try:
        number = float(value) if value is not None else 0.0
    except ValueError:
        return 0.0
    return number if math.isfinite(number) and number >= 0 else 0.0


def parse_junit_run(xml_text: str) -> list[CaseResult]:
    """Parse one JUnit XML document into case results in report order.

    Empty or whitespace-only input yields no cases.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: on DOCTYPE/ENTITY declarations or malformed XML.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return []
    if _FORBIDDEN_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        raise ValueError("malformed JUnit XML") from None

    results: list[CaseResult] = []
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        name = (element.get("name") or "").strip()
        classname = (element.get("classname") or "").strip()
        identifier = ".".join(p for p in (classname, name) if p) or "<unnamed>"
        tags = {_local_name(child.tag) for child in element}
        if tags & _FAILURE_TAGS:
            status = FAILED
        elif "skipped" in tags:
            status = SKIPPED
        else:
            status = PASSED
        results.append(CaseResult(identifier, status, _duration(element.get("time"))))
    return results


def percentile_95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[max(rank, 1) - 1]


def _classify(executed: Sequence[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_fail = executed.index(FAILED)
    if PASSED not in executed[first_fail:]:
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(run_documents: Iterable[str]) -> list[TestStats]:
    """Classify every test seen across ``run_documents`` (oldest first).

    The result is ranked by flakiness (descending), then failure count
    (descending), then identifier.  A test that appears more than once in a
    run contributes each occurrence as a separate execution.
    """
    history: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for document in run_documents:
        for case in parse_junit_run(document):
            history.setdefault(case.identifier, []).append(case.status)
            durations.setdefault(case.identifier, []).append(case.duration)

    stats: list[TestStats] = []
    for identifier, statuses in history.items():
        executed = [s for s in statuses if s != SKIPPED]
        passes = executed.count(PASSED)
        failures = executed.count(FAILED)
        stats.append(
            TestStats(
                identifier=identifier,
                classification=_classify(executed),
                passes=passes,
                failures=failures,
                skips=len(statuses) - len(executed),
                pass_rate=Fraction(passes, len(executed)) if executed else None,
                duration_p95=percentile_95(durations[identifier]),
                history=tuple(statuses),
            )
        )
    stats.sort(key=lambda s: (-s.flakiness, -s.failures, s.identifier))
    return stats


def _stat_dict(stat: TestStats) -> dict[str, object]:
    rate = stat.pass_rate
    return {
        "classification": stat.classification,
        "duration_p95": stat.duration_p95,
        "failures": stat.failures,
        "flakiness": float(stat.flakiness),
        "history": list(stat.history),
        "identifier": stat.identifier,
        "pass_rate": None if rate is None else float(rate),
        "pass_rate_exact": None if rate is None else f"{rate.numerator}/{rate.denominator}",
        "passes": stat.passes,
        "skips": stat.skips,
    }


def to_json(stats: Sequence[TestStats], runs: int | None = None) -> str:
    """Render deterministic, key-sorted JSON in the given (ranked) order."""
    counts: dict[str, int] = {}
    for stat in stats:
        counts[stat.classification] = counts.get(stat.classification, 0) + 1
    payload = {
        "counts": counts,
        "runs": runs,
        "tests": [_stat_dict(stat) for stat in stats],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(stats: Sequence[TestStats]) -> str:
    """Render a Markdown triage table in the given (ranked) order."""
    lines = [
        "| Test | Class | Pass rate | Failures | Skips | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for stat in stats:
        rate = (
            "n/a"
            if stat.pass_rate is None
            else f"{stat.pass_rate.numerator}/{stat.pass_rate.denominator}"
            f" ({float(stat.pass_rate) * 100:.1f}%)"
        )
        p95 = "n/a" if stat.duration_p95 is None else f"{stat.duration_p95:.3f}"
        lines.append(
            f"| {_cell(stat.identifier)} | {stat.classification} | {rate} "
            f"| {stat.failures} | {stat.skips} | {p95} |"
        )
    return "\n".join(lines) + "\n"
