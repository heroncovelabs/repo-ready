"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

Each CI run is one JUnit XML report (``<testsuites>`` or ``<testsuite>`` root).
Runs are given in chronological order and their outcomes are aggregated per
test identifier into one of four categories:

``stable_pass``
    every executed run passed.
``stable_fail``
    every executed run failed.
``newly_regressed``
    the test passed in one or more earlier executed runs, then failed in every
    executed run since, and never failed before that streak.
``flaky``
    any other test whose executed outcomes changed status (both passes and
    failures observed, not matching the patterns above).

Skipped outcomes and tests that never executed in any run are excluded from
the classification; tests with no executed run are listed separately as
``not_executed``.

XML is parsed with :mod:`xml.etree.ElementTree`.  Any document containing a
``<!DOCTYPE`` or ``<!ENTITY`` marker is rejected before parsing (fail-closed),
so no entity is ever defined or expanded.  Failure messages and captured output
are dropped so secrets printed by tests never reach the report.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

SCHEMA = "junit-flakiness/1"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CATEGORIES = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class JUnitCase:
    """One ``<testcase>`` from a single report.

    ``duration_seconds`` is ``None`` when the ``time`` attribute is absent.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration_seconds: float | None


@dataclass(frozen=True)
class TestHistory:
    """Aggregated outcomes of one test across ordered runs."""

    identifier: str
    category: str
    outcomes: tuple[str, ...]  # per run, in run order; "absent" if not reported
    runs_executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flip_rate: float
    p95_duration_seconds: float | None

    @property
    def failure_count(self) -> int:
        return self.failed


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every test seen in the ordered runs."""

    run_ids: tuple[str, ...]
    tests: tuple[TestHistory, ...]  # ranked: most flaky, then most failures
    not_executed: tuple[str, ...]
    counts: dict[str, int]


_ABSENT = "absent"


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _case_from_element(element: ET.Element) -> JUnitCase:
    name = (element.get("name") or "").strip()
    classname = (element.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in element}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED

    raw_time = element.get("time")
    duration: float | None = None
    if raw_time is not None:
        try:
            duration = float(raw_time)
        except ValueError:
            raise ValueError(f"invalid time attribute on test {identifier!r}") from None
        if not math.isfinite(duration) or duration < 0:
            raise ValueError(f"invalid time attribute on test {identifier!r}")
    return JUnitCase(identifier=identifier, status=status, duration_seconds=duration)


def parse_junit_cases(xml_text: str) -> tuple[JUnitCase, ...]:
    """Parse one JUnit XML report into its test cases, in document order.

    Every ``<testcase>`` at any depth under the root is included; namespaces are
    ignored.  An empty ``<testsuites/>`` or ``<testsuite/>`` yields no cases.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document is blank, declares a DOCTYPE or ENTITY,
            is not well-formed, has an unexpected root element, or has an
            invalid ``time`` attribute.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        raise ValueError("JUnit XML report is empty")
    if _FORBIDDEN_DECL_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    return tuple(
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge_run(cases: Iterable[JUnitCase]) -> dict[str, JUnitCase]:
    """Collapse duplicate identifiers within one run.

    Failed beats passed beats skipped; durations of duplicates are summed.
    """
    merged: dict[str, JUnitCase] = {}
    rank = {SKIPPED: 0, PASSED: 1, FAILED: 2}
    for case in cases:
        previous = merged.get(case.identifier)
        if previous is None:
            merged[case.identifier] = case
            continue
        status = max(previous.status, case.status, key=rank.__getitem__)
        if previous.duration_seconds is None:
            duration = case.duration_seconds
        elif case.duration_seconds is None:
            duration = previous.duration_seconds
        else:
            duration = previous.duration_seconds + case.duration_seconds
        merged[case.identifier] = JUnitCase(case.identifier, status, duration)
    return merged


def _categorize(executed: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed statuses (run order)."""
    if all(status == PASSED for status in executed):
        return STABLE_PASS
    if all(status == FAILED for status in executed):
        return STABLE_FAIL
    # Trailing failure streak preceded only by passes -> newly regressed.
    end = len(executed)
    while end > 0 and executed[end - 1] == FAILED:
        end -= 1
    prefix = executed[:end]
    if end < len(executed) and prefix and all(s == PASSED for s in prefix):
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile: sorted[ceil(0.95 * n) - 1]."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def aggregate_runs(runs: Sequence[tuple[str, str]]) -> FlakinessReport:
    """Aggregate ordered CI runs given as ``(run_id, junit_xml_text)`` pairs.

    Runs must be supplied oldest first; that order drives the transition
    rules.  A test absent from a run is not counted for that run.

    Raises:
        ValueError: if a report fails :func:`parse_junit_cases`, or two runs
            share a run id.
    """
    run_ids: list[str] = []
    per_run: list[dict[str, JUnitCase]] = []
    for run_id, xml_text in runs:
        if run_id in run_ids:
            raise ValueError(f"duplicate run id {run_id!r}")
        run_ids.append(run_id)
        per_run.append(_merge_run(parse_junit_cases(xml_text)))

    identifiers = sorted({ident for run in per_run for ident in run})

    ranked_histories: list[tuple[Fraction, TestHistory]] = []
    not_executed: list[str] = []
    for identifier in identifiers:
        outcomes: list[str] = []
        durations: list[float] = []
        for run in per_run:
            case = run.get(identifier)
            if case is None:
                outcomes.append(_ABSENT)
                continue
            outcomes.append(case.status)
            if case.status in (PASSED, FAILED) and case.duration_seconds is not None:
                durations.append(case.duration_seconds)

        executed = [o for o in outcomes if o in (PASSED, FAILED)]
        if not executed:
            not_executed.append(identifier)
            continue

        passed = executed.count(PASSED)
        failed = executed.count(FAILED)
        transitions = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
        flip = (
            Fraction(transitions, len(executed) - 1) if len(executed) > 1 else Fraction(0)
        )
        history = TestHistory(
            identifier=identifier,
            category=_categorize(executed),
            outcomes=tuple(outcomes),
            runs_executed=len(executed),
            passed=passed,
            failed=failed,
            skipped=outcomes.count(SKIPPED),
            pass_rate=passed / len(executed),
            flip_rate=float(flip),
            p95_duration_seconds=_p95(durations),
        )
        ranked_histories.append((flip, history))

    ranked = tuple(
        history
        for _, history in sorted(
            ranked_histories,
            key=lambda item: (-item[0], -item[1].failed, item[1].identifier),
        )
    )
    counts = {category: 0 for category in CATEGORIES}
    for history in ranked:
        counts[history.category] += 1
    return FlakinessReport(
        run_ids=tuple(run_ids),
        tests=ranked,
        not_executed=tuple(not_executed),
        counts=counts,
    )


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-ready mapping with deterministic key and row order."""
    return {
        "schema": SCHEMA,
        "runs": list(report.run_ids),
        "counts": {category: report.counts.get(category, 0) for category in CATEGORIES},
        "tests": [
            {
                "identifier": t.identifier,
                "category": t.category,
                "outcomes": list(t.outcomes),
                "runs_executed": t.runs_executed,
                "passed": t.passed,
                "failed": t.failed,
                "skipped": t.skipped,
                "pass_rate": t.pass_rate,
                "flip_rate": t.flip_rate,
                "p95_duration_seconds": t.p95_duration_seconds,
            }
            for t in report.tests
        ],
        "not_executed": sorted(report.not_executed),
    }


def render_json(report: FlakinessReport) -> str:
    """Serialize the report as sorted, indented JSON with a trailing newline."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render a triage table ranked by flip rate, then failure count."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs (oldest first): {len(report.run_ids)}",
        "",
        "| Category | Tests |",
        "| --- | ---: |",
    ]
    for category in CATEGORIES:
        lines.append(f"| {category} | {report.counts.get(category, 0)} |")
    lines += [
        "",
        "| Rank | Test | Category | Passed | Failed | Pass rate | Flip rate | p95 duration (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, t in enumerate(report.tests, start=1):
        p95 = "" if t.p95_duration_seconds is None else f"{t.p95_duration_seconds:.3f}"
        lines.append(
            f"| {rank} | {_md_cell(t.identifier)} | {t.category} | "
            f"{t.passed}/{t.runs_executed} | {t.failed} | {t.pass_rate * 100:.2f}% | "
            f"{t.flip_rate * 100:.2f}% | {p95} |"
        )
    if report.not_executed:
        lines += ["", "Not executed in any run: " + ", ".join(
            f"`{_md_cell(name)}`" for name in sorted(report.not_executed)
        )]
    return "\n".join(lines) + "\n"
