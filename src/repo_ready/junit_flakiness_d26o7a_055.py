"""Aggregate JUnit XML from ordered CI runs and classify tests deterministically.

Each CI run is a JUnit XML document parsed with :mod:`xml.etree.ElementTree`.
Documents carrying a ``<!DOCTYPE>`` declaration are rejected before parsing so
no entities are defined or expanded.  Only identifiers, outcomes and ``time``
attributes are kept; failure messages and captured output are dropped.

Outcomes are aggregated per test across the ordered runs.  Skipped runs are
not executed and are excluded from pass rates and classification.  Tests that
were skipped in every run have no executed outcome and are not classified.

Categories:

* ``stable_pass``: every executed run passed.
* ``stable_fail``: every executed run failed.
* ``newly_regressed``: every executed run before the latest one passed, and
  the latest executed run failed.
* ``flaky``: any other mix of passed and failed executed runs.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CATEGORIES = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_DOCTYPE_RE = re.compile(r"\A\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!DOCTYPE", re.DOTALL)
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})


@dataclass(frozen=True)
class CaseResult:
    """One test identifier's aggregated outcome within a single run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestHistory:
    """Cross-run classification of one executed test.

    ``runs`` counts executed runs (passed or failed), ``skipped`` counts runs
    where the test was skipped.  ``pass_rate`` is ``passed / runs`` and
    ``flip_rate`` is the share of consecutive executed run pairs whose outcome
    changed.  ``duration_p95`` is the nearest-rank 95th percentile of the
    durations of the executed runs.
    """

    identifier: str
    category: str
    runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _duration(testcase: ET.Element) -> float:
    """Return the ``time`` attribute of a testcase (0.0 when absent)."""
    raw = (testcase.get("time") or "").strip()
    if not raw:
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("testcase time attribute must be a number") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("testcase time attribute must be finite and non-negative")
    return value


def _testcase_status(testcase: ET.Element) -> str:
    """Classify one ``<testcase>`` element by its child elements."""
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        return FAILED
    if child_tags & _SKIPPED_TAGS:
        return SKIPPED
    return PASSED


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML run into one :class:`CaseResult` per identifier.

    The identifier is ``classname.name`` (``name`` alone without a class, or
    ``<unnamed>``).  Repeated identifiers within one run are merged: failed if
    any occurrence failed, else passed if any occurrence passed, else skipped;
    durations are summed.  Results are sorted by identifier.  Empty or
    whitespace-only input yields an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE, is not well-formed,
            or a ``time`` attribute is not a finite non-negative number.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _DOCTYPE_RE.match(text):
        raise ValueError("JUnit XML with a DOCTYPE declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    grouped: dict[str, list[tuple[str, float]]] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        name = (element.get("name") or "").strip()
        classname = (element.get("classname") or "").strip()
        identifier = ".".join(p for p in (classname, name) if p) or "<unnamed>"
        grouped.setdefault(identifier, []).append(
            (_testcase_status(element), _duration(element))
        )

    results = []
    for identifier in sorted(grouped):
        entries = grouped[identifier]
        statuses = {status for status, _ in entries}
        if FAILED in statuses:
            status = FAILED
        elif PASSED in statuses:
            status = PASSED
        else:
            status = SKIPPED
        duration = sum(seconds for _, seconds in entries)
        results.append(CaseResult(identifier, status, duration))
    return tuple(results)


def _nearest_rank_p95(values: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    rank = math.ceil(95 * len(ordered) / 100)
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify a chronological sequence of executed PASSED/FAILED statuses."""
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    if (
        len(statuses) >= 2
        and all(status == PASSED for status in statuses[:-1])
        and statuses[-1] == FAILED
    ):
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(run_xml_texts: Sequence[str]) -> tuple[TestHistory, ...]:
    """Aggregate ordered JUnit XML runs and classify every executed test.

    ``run_xml_texts`` is ordered oldest first.  A test is executed in a run
    when it has a passed or failed outcome there; skipped or absent runs are
    ignored.  Tests never executed are left out of the result.  Results are
    sorted by identifier.

    Raises:
        TypeError: if ``run_xml_texts`` is not a sequence of strings (a bare
            string is rejected).
        ValueError: if no runs are given, or a run is malformed (see
            :func:`parse_junit_run`).
    """
    if isinstance(run_xml_texts, (str, bytes)) or not isinstance(run_xml_texts, Sequence):
        raise TypeError("run_xml_texts must be a sequence of XML strings")
    if not run_xml_texts:
        raise ValueError("at least one run is required")

    runs = [parse_junit_run(text) for text in run_xml_texts]
    histories: dict[str, list[CaseResult]] = {}
    skipped_counts: dict[str, int] = {}
    for run in runs:
        for case in run:
            if case.status == SKIPPED:
                skipped_counts[case.identifier] = skipped_counts.get(case.identifier, 0) + 1
            else:
                histories.setdefault(case.identifier, []).append(case)

    result = []
    for identifier in sorted(histories):
        executed = histories[identifier]
        statuses = [case.status for case in executed]
        runs_count = len(statuses)
        passed = statuses.count(PASSED)
        failed = runs_count - passed
        flips = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
        flip_rate = Fraction(flips, runs_count - 1) if runs_count > 1 else Fraction(0)
        result.append(
            TestHistory(
                identifier=identifier,
                category=_classify(statuses),
                runs=runs_count,
                passed=passed,
                failed=failed,
                skipped=skipped_counts.get(identifier, 0),
                pass_rate=Fraction(passed, runs_count),
                flip_rate=flip_rate,
                duration_p95=_nearest_rank_p95([case.duration for case in executed]),
            )
        )
    return tuple(result)


def rank_histories(histories: Sequence[TestHistory]) -> tuple[TestHistory, ...]:
    """Order histories by flakiness, then failure count, then identifier.

    Higher ``flip_rate`` ranks first, then more ``failed`` runs, then the
    identifier ascending, so the order is fully deterministic.
    """
    return tuple(
        sorted(histories, key=lambda h: (-h.flip_rate, -h.failed, h.identifier))
    )


def _rate(value: Fraction) -> str:
    """Render a fraction as a percentage with two decimals, e.g. ``66.67%``."""
    hundredths = (value * 10000 + Fraction(1, 2)).__floor__()
    return f"{hundredths // 100}.{hundredths % 100:02d}%"


def render_json(histories: Sequence[TestHistory]) -> str:
    """Return a deterministic JSON document of the ranked histories.

    Rates are exact strings (``"numerator/denominator"``); durations are
    rounded to six decimals.  Keys are sorted.
    """
    entries = [
        {
            "identifier": h.identifier,
            "category": h.category,
            "runs": h.runs,
            "passed": h.passed,
            "failed": h.failed,
            "skipped": h.skipped,
            "pass_rate": f"{h.pass_rate.numerator}/{h.pass_rate.denominator}",
            "flip_rate": f"{h.flip_rate.numerator}/{h.flip_rate.denominator}",
            "duration_p95": round(h.duration_p95, 6),
        }
        for h in rank_histories(histories)
    ]
    return json.dumps({"tests": entries}, indent=2, sort_keys=True) + "\n"


def render_markdown(histories: Sequence[TestHistory]) -> str:
    """Return a Markdown triage table of the ranked histories."""
    lines = [
        "| Rank | Test | Category | Runs | Failed | Pass rate | Flip rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, h in enumerate(rank_histories(histories), start=1):
        lines.append(
            f"| {rank} | {h.identifier} | {h.category} | {h.runs} | {h.failed} | "
            f"{_rate(h.pass_rate)} | {_rate(h.flip_rate)} | {h.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
